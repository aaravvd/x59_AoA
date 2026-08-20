#!/usr/bin/env bash
set -euo pipefail

WORKFLOW_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CASE_DIR="$WORKFLOW_DIR/case"
MESH_DIR="$WORKFLOW_DIR/mesh"
LOG_DIR="$MESH_DIR/logs"
UNIFORM_DIR="$WORKFLOW_DIR/run/uniform_initial_fields"
FORCE="${1:-}"
MPI_RANKS="${C608_MPI_RANKS:-10}"
PYTHON_EXECUTABLE="${PYTHON_EXECUTABLE:-python3}"
AVAILABLE_RAM_GIB="${C608_AVAILABLE_RAM_GIB:-36}"
RAM_LIMIT_GIB="${C608_RAM_LIMIT_GIB:-25.2}"
DISK_RESERVE_GIB="${C608_DISK_RESERVE_GIB:-12}"
MAX_CELL_COUNT="${C608_MAX_CELL_COUNT:-10000000}"
MAX_RUNTIME_HOURS="${C608_MAX_RUNTIME_HOURS:-72}"
source "$WORKFLOW_DIR/scripts/openfoam_env.sh"

mkdir -p "$LOG_DIR"

if compgen -G "$CASE_DIR/processor*/constant/polyMesh" >/dev/null && [[ "$FORCE" != "--force" ]]; then
    echo "A decomposed mesh already exists. Pass --force to rebuild it." >&2
    exit 2
fi

if [[ "$FORCE" == "--force" ]]; then
    rm -rf "$CASE_DIR"/processor* "$CASE_DIR/constant/polyMesh"
fi

for field in T U alphat nuTilda nut p; do
    cp -p "$UNIFORM_DIR/$field" "$CASE_DIR/0/$field"
done

if [[ ! -f "$CASE_DIR/constant/triSurface/c608_source_metric.stl" ]]; then
    echo "missing approved source geometry: $CASE_DIR/constant/triSurface/c608_source_metric.stl" >&2
    exit 3
fi

"$PYTHON_EXECUTABLE" "$MESH_DIR/generate_corridors.py"
cp -p "$CASE_DIR/constant/triSurface/c608_source_metric.stl" "$CASE_DIR/constant/triSurface/c608.stl"

surfaceCheck "$CASE_DIR/constant/triSurface/c608.stl" > "$LOG_DIR/surfaceCheck_c608.log" 2>&1
for region in halo shoulder core; do
    surfaceCheck "$CASE_DIR/constant/triSurface/corridor_${region}.stl" > "$LOG_DIR/surfaceCheck_corridor_${region}.log" 2>&1
done

if ! grep -q "Surface is closed" "$LOG_DIR/surfaceCheck_c608.log"; then
    echo "Critical gate failed: aircraft surface is not closed." >&2
    exit 3
fi

surfaceFeatureExtract -case "$CASE_DIR" > "$LOG_DIR/surfaceFeatureExtract.log" 2>&1
blockMesh -case "$CASE_DIR" > "$LOG_DIR/blockMesh.log" 2>&1
decomposePar -case "$CASE_DIR" -force > "$LOG_DIR/decomposePar.log" 2>&1

mpirun -np "$MPI_RANKS" snappyHexMesh -case "$CASE_DIR" -parallel -overwrite > "$LOG_DIR/snappyHexMesh.log" 2>&1

find "$CASE_DIR" -path '*/constant/polyMesh/pointZones' -delete
mpirun -np "$MPI_RANKS" checkMesh -case "$CASE_DIR" -parallel > "$LOG_DIR/checkMesh.log" 2>&1
mpirun -np "$MPI_RANKS" checkMesh -case "$CASE_DIR" -parallel -allTopology -allGeometry > "$LOG_DIR/checkMesh_strict.log" 2>&1

max_skew="$(grep 'Max skewness' "$LOG_DIR/checkMesh.log" | tail -1 | sed -E 's/.*Max skewness = ([0-9.eE+-]+).*/\1/')"
skew_faces="$(grep 'highly skew faces' "$LOG_DIR/checkMesh.log" | tail -1 | sed -E 's/.* ([0-9]+) highly.*/\1/')"
underdetermined="$(grep 'under-determined cells' "$LOG_DIR/checkMesh_strict.log" | tail -1 | sed -E 's/.*Writing ([0-9]+) under.*/\1/')"
max_skew="${max_skew:-0}"
skew_faces="${skew_faces:-0}"
underdetermined="${underdetermined:-0}"

if [[ ! "$max_skew" =~ ^[0-9.eE+-]+$ || ! "$skew_faces" =~ ^[0-9]+$ || ! "$underdetermined" =~ ^[0-9]+$ ]]; then
    echo "Critical gate failed: could not parse mesh-quality diagnostics." >&2
    exit 4
fi

if grep -Eq "negative volume|FOAM FATAL|Number of regions: [^1]" "$LOG_DIR/checkMesh_strict.log"; then
    echo "Critical gate failed: topology, region, or volume error." >&2
    exit 4
fi
if awk -v s="$max_skew" 'BEGIN {exit !(s > 6.0)}'; then
    echo "Critical gate failed: max skewness $max_skew exceeds 6.0." >&2
    exit 4
fi
if (( skew_faces > 10 || underdetermined > 25 )); then
    echo "Critical gate failed: skew/underdetermined cell limits exceeded." >&2
    exit 4
fi

cells="$(grep 'cells:' "$LOG_DIR/checkMesh.log" | tail -1 | awk '{print $2}')"
if [[ -z "$cells" || ! "$cells" =~ ^[0-9]+$ ]]; then
    echo "Could not parse total cell count from checkMesh." >&2
    exit 5
fi

read -r ram_gib ram_fraction runtime_h <<< "$(awk -v n="$cells" -v available="$AVAILABLE_RAM_GIB" 'BEGIN { ram=n*3481.6/1073741824+1.5; frac=ram/available; runtime=5.73*(n/1597383)*1.9; printf "%.3f %.4f %.2f",ram,frac,runtime }')"
disk_free_gib="$(df -k "$CASE_DIR" | awk 'NR==2 {printf "%.3f", $4/1048576}')"

status=pass
reason=none
if (( cells > MAX_CELL_COUNT )); then status=fail; reason=cell_cap; fi
if awk -v r="$ram_gib" -v limit="$RAM_LIMIT_GIB" 'BEGIN {exit !(r >= limit)}'; then status=fail; reason=ram_gate; fi
if awk -v h="$runtime_h" -v limit="$MAX_RUNTIME_HOURS" 'BEGIN {exit !(h > limit)}'; then status=fail; reason=runtime_gate; fi
if awk -v d="$disk_free_gib" -v reserve="$DISK_RESERVE_GIB" 'BEGIN {exit !(d < reserve)}'; then status=fail; reason=disk_gate; fi

cat > "$MESH_DIR/resource_gate.json" <<EOF
{
  "cell_count": $cells,
  "predicted_peak_ram_gib": $ram_gib,
  "predicted_ram_fraction": $ram_fraction,
  "predicted_runtime_hours": $runtime_h,
  "disk_free_after_mesh_gib": $disk_free_gib,
  "mpi_ranks": $MPI_RANKS,
  "configured_available_ram_gib": $AVAILABLE_RAM_GIB,
  "configured_ram_limit_gib": $RAM_LIMIT_GIB,
  "configured_disk_reserve_gib": $DISK_RESERVE_GIB,
  "max_skewness": $max_skew,
  "highly_skew_faces": $skew_faces,
  "underdetermined_cells": $underdetermined,
  "status": "$status",
  "reason": "$reason"
}
EOF

touch "$CASE_DIR/case.foam"
echo "cells=$cells predicted_ram_gib=$ram_gib predicted_runtime_h=$runtime_h disk_free_gib=$disk_free_gib status=$status"

if [[ "$status" != "pass" ]]; then
    exit 6
fi

# snappy's load balancing changes processor interfaces after the original
# zero fields were decomposed. Reconstruct once, then make a clean solver
# decomposition so every field has the final procBoundary entries.
reconstructParMesh -case "$CASE_DIR" -constant -mergeTol 1e-6 > "$LOG_DIR/reconstructParMesh.log" 2>&1
rm -rf "$CASE_DIR"/processor*
echo "mesh build complete; initialize with 02_prepare_initial_condition.sh"
