#!/usr/bin/env bash
set -euo pipefail

WORKFLOW_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CASE_DIR="$WORKFLOW_DIR/case"
RUN_DIR="$WORKFLOW_DIR/run"
OUTPUT_DIR="$WORKFLOW_DIR/outputs"
SOURCE_CASE="${C608_RANS_SOURCE_CASE:-}"
SOURCE_TIME="${C608_RANS_SOURCE_TIME:-0.6}"
PYTHON_EXECUTABLE="${PYTHON_EXECUTABLE:-python3}"
PV_PYTHON="${C608_PVPYTHON_EXECUTABLE:-${PV_PYTHON:-pvpython}}"
FORCE_MESH=0
REINITIALIZE=0
SKIP_CHECKSUMS=0

usage() {
    cat >&2 <<'EOF'
usage: run_refine_to_0p65.sh [options]

  --source-case PATH   external coarse case containing the mapped checkpoint
  --source-time TIME   checkpoint time (default: 0.6)
  --skip-checksums     allow an intentional noncanonical checkpoint variant
  --force-mesh         rebuild the generated mesh
  --reinitialize       remap the checkpoint even if processor fields exist
EOF
}

while (( $# )); do
    case "$1" in
        --source-case)
            [[ $# -ge 2 ]] || { usage; exit 2; }
            SOURCE_CASE="$2"
            shift 2
            ;;
        --source-time)
            [[ $# -ge 2 ]] || { usage; exit 2; }
            SOURCE_TIME="$2"
            shift 2
            ;;
        --skip-checksums)
            SKIP_CHECKSUMS=1
            shift
            ;;
        --force-mesh)
            FORCE_MESH=1
            shift
            ;;
        --reinitialize)
            REINITIALIZE=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "unknown argument: $1" >&2
            usage
            exit 2
            ;;
    esac
done

source "$WORKFLOW_DIR/scripts/openfoam_env.sh"
mkdir -p "$RUN_DIR" "$OUTPUT_DIR"

lock="$RUN_DIR/.refine_to_0p65.lock"
if ! mkdir "$lock" 2>/dev/null; then
    echo "workflow lock exists: $lock" >&2
    exit 3
fi
trap 'rmdir "$lock" 2>/dev/null || true' EXIT INT TERM

if (( FORCE_MESH )) || [[ ! -d "$CASE_DIR/constant/polyMesh" ]]; then
    if (( FORCE_MESH )); then
        "$WORKFLOW_DIR/scripts/01_build_mesh.sh" --force
    else
        "$WORKFLOW_DIR/scripts/01_build_mesh.sh"
    fi
fi

if (( REINITIALIZE )) || [[ ! -f "$CASE_DIR/processor0/0/p" ]]; then
    if [[ -z "$SOURCE_CASE" ]]; then
        echo "initialization requires --source-case; no checkpoint result is bundled" >&2
        exit 2
    fi
    init_args=(--source-case "$SOURCE_CASE" --source-time "$SOURCE_TIME")
    if (( SKIP_CHECKSUMS )); then
        init_args+=(--skip-checksums)
    fi
    "$WORKFLOW_DIR/scripts/02_prepare_initial_condition.sh" "${init_args[@]}"
fi

latest_time() {
    foamListTimes -case "$CASE_DIR" -processor -latestTime | tail -1
}

reached() {
    awk -v current="$(latest_time)" -v target="$1" \
        'BEGIN { exit !(current + 1e-9 >= target) }'
}

safe_label() {
    printf '%s' "$1" | tr '.-' 'pm'
}

run_to() {
    local stage="$1" target="$2" max_co="$3" write_interval="$4"
    if reached "$target"; then
        echo "skip $stage: latest=$(latest_time) target=$target"
        return
    fi
    local start label
    start="$(latest_time)"
    label="$(safe_label "${stage}_from_${start}_to_${target}")"
    "$WORKFLOW_DIR/scripts/run_one_segment.sh" \
        "$label" "$target" "$max_co" "$write_interval"
    printf '%s,%s,%s,vanLeer/vanLeerV,%s,accepted\n' \
        "$label" "$start" "$(latest_time)" "$max_co" \
        >> "$RUN_DIR/scheme_timeline.csv"
}

if ! grep -Eq 'reconstruct\(rho\)[[:space:]]+vanLeer;' "$CASE_DIR/system/fvSchemes" || \
   ! grep -Eq 'reconstruct\(U\)[[:space:]]+vanLeerV;' "$CASE_DIR/system/fvSchemes"; then
    echo "canonical vanLeer/vanLeerV production reconstruction is missing" >&2
    exit 5
fi

run_to stage1 0.005 0.04 0.001
run_to stage2a 0.015 0.10 0.005
run_to stage2b 0.025 0.10 0.005
run_to stage2c 0.040 0.10 0.005
run_to stage3a 0.100 0.18 0.020
run_to stage3b 0.200 0.18 0.025
run_to stage3c 0.300 0.20 0.025
run_to stage3d 0.400 0.20 0.025
run_to clean_window_start 0.450 0.20 0.025
for target in 0.475 0.500 0.525 0.550 0.575 0.600 0.625 0.650; do
    run_to production "$target" 0.20 0.025
done

reconstruct_pressure() {
    local time_value="$1" tag
    if [[ -s "$CASE_DIR/$time_value/p" ]]; then
        return
    fi
    tag="$(safe_label "$time_value")"
    reconstructPar -case "$CASE_DIR" -fields '(p)' -time "$time_value" \
        > "$RUN_DIR/log.reconstructPar.pressure.$tag" 2>&1
}

for time_value in 0.600 0.625 0.650; do
    reconstruct_pressure "$time_value"
done

"$PV_PYTHON" "$WORKFLOW_DIR/postprocessing/sample_radial_signatures_pv.py" \
    --case "$CASE_DIR" \
    --output "$OUTPUT_DIR/paraview_radial_signatures.csv" \
    --output-dir "$OUTPUT_DIR/signatures_paraview" \
    --times 0.600 0.625 0.650 \
    > "$RUN_DIR/log.sample_paraview_radial" 2>&1

"$PYTHON_EXECUTABLE" "$WORKFLOW_DIR/postprocessing/check_paraview_convergence.py" \
    --input "$OUTPUT_DIR/paraview_radial_signatures.csv" \
    --output "$RUN_DIR/paraview_convergence_status.json" \
    --csv "$OUTPUT_DIR/paraview_time_stability_by_radius.csv" \
    > "$RUN_DIR/log.check_paraview_convergence" 2>&1

status="$("$PYTHON_EXECUTABLE" -c \
    'import json,sys; print(json.load(open(sys.argv[1]))["status"])' \
    "$RUN_DIR/paraview_convergence_status.json")"
printf '{\n  "status": "%s",\n  "stop_time_s": 0.65,\n  "evidence": "reconstructed_ParaView_pressure"\n}\n' \
    "$status" > "$RUN_DIR/refine_to_0p65_status.json"

if [[ "$status" != "converged" ]]; then
    echo "0.65 s reconstructed-ParaView gate status: $status" >&2
    exit 6
fi

echo "0.65 s reconstructed-ParaView convergence gate passed"
