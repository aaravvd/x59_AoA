#!/usr/bin/env bash
set -euo pipefail

WORKFLOW_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CASE_DIR="$WORKFLOW_DIR/case"
RUN_DIR="$WORKFLOW_DIR/run"
MESH_LOG_DIR="$WORKFLOW_DIR/mesh/logs"
UNIFORM_DIR="$RUN_DIR/uniform_initial_fields"
SOURCE_CASE="${C608_RANS_SOURCE_CASE:-}"
SOURCE_TIME="${C608_RANS_SOURCE_TIME:-0.6}"
VERIFY_CHECKSUMS=1

usage() {
    echo "usage: $0 --source-case PATH [--source-time TIME] [--skip-checksums]" >&2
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
            VERIFY_CHECKSUMS=0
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

if [[ -z "$SOURCE_CASE" ]]; then
    echo "an external coarse checkpoint is required; pass --source-case" >&2
    usage
    exit 2
fi

source "$WORKFLOW_DIR/scripts/openfoam_env.sh"

mkdir -p "$RUN_DIR" "$MESH_LOG_DIR" "$CASE_DIR/0"

if pgrep -f "rhoCentralFoam.*$CASE_DIR" >/dev/null; then
    echo "refusing to replace initial fields while this case is running" >&2
    exit 2
fi
if [[ ! -d "$CASE_DIR/constant/polyMesh" ]]; then
    echo "target global mesh is missing: $CASE_DIR/constant/polyMesh" >&2
    exit 3
fi
if [[ ! -d "$SOURCE_CASE/$SOURCE_TIME" ]]; then
    echo "verified source checkpoint is missing: $SOURCE_CASE/$SOURCE_TIME" >&2
    exit 3
fi

if (( VERIFY_CHECKSUMS )); then
    if [[ "$SOURCE_TIME" != "0.6" ]]; then
        echo "verified hashes are defined only for source time 0.6; use --skip-checksums for a deliberate variant" >&2
        exit 3
    fi
    (
        cd "$SOURCE_CASE/$SOURCE_TIME"
        checksum_manifest="$(printf '%s  %s\n' \
            0e953568844ef726239714a526dff60fd5d43ce94992dc8a8bc844dbbf14992f T \
            d2f2036597c0ee456d6a53f316a0e64166bdfa5cb6470593100a6904807bb580 U \
            74aad8aa042735708a83372a847c57f1c1e0040da387eaca26b9fe17b5402efb alphat \
            c8a2c862d1091fbded05fd03833a49048331127e692e10b6f7eb2e98f62d20ed nuTilda \
            1d15de66e5eb49aafbef8700683a39f6b60bb6a441c57adb58c6d1dccab92dbc nut \
            95c34c0ff5e6a2a7b9d6a3df8a4a3c2d96e1e216fc3234deea57d2e2209a3156 p)"
        if command -v sha256sum >/dev/null 2>&1; then
            printf '%s\n' "$checksum_manifest" | sha256sum -c -
        elif command -v shasum >/dev/null 2>&1; then
            printf '%s\n' "$checksum_manifest" | shasum -a 256 -c -
        else
            echo "neither sha256sum nor shasum is available" >&2
            exit 3
        fi
    )
else
    echo "WARNING: source checkpoint checksum verification is disabled" >&2
fi

for field in T U alphat nuTilda nut p; do
    cp -p "$UNIFORM_DIR/$field" "$CASE_DIR/0/$field"
done
rm -rf "$CASE_DIR"/processor*

mapFields "$SOURCE_CASE" \
    -case "$CASE_DIR" \
    -sourceTime "$SOURCE_TIME" \
    -mapMethod interpolate \
    > "$RUN_DIR/log.mapFields.coarse_preconditioner" 2>&1

postProcess -case "$CASE_DIR" -func fieldMinMax -time 0 \
    > "$RUN_DIR/log.postProcess.mapped_extrema" 2>&1

min_t="$(grep 'min(T)' "$RUN_DIR/log.postProcess.mapped_extrema" | tail -1 | awk '{print $3}')"
min_p="$(grep 'min(p)' "$RUN_DIR/log.postProcess.mapped_extrema" | tail -1 | awk '{print $3}')"
min_nu="$(grep 'min(nuTilda)' "$RUN_DIR/log.postProcess.mapped_extrema" | tail -1 | awk '{print $3}')"
if [[ -z "$min_t" || -z "$min_p" || -z "$min_nu" ]]; then
    echo "failed to parse mapped initial extrema" >&2
    exit 4
fi
if ! awk -v t="$min_t" -v p="$min_p" -v nu="$min_nu" \
    'BEGIN { exit !(t > 100 && p > 0 && nu >= -1e-12) }'; then
    echo "mapped initial fields failed physical gate: T=$min_t p=$min_p nuTilda=$min_nu" >&2
    exit 4
fi

decomposePar -case "$CASE_DIR" -force > "$MESH_LOG_DIR/decomposePar_solver.log" 2>&1
echo "mapped initializer passed: T_min=$min_t p_min=$min_p nuTilda_min=$min_nu"
