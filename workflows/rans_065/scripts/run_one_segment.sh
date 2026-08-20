#!/usr/bin/env bash
set -euo pipefail

if (( $# != 4 )); then
    echo "usage: $0 LABEL END_TIME MAX_CO WRITE_INTERVAL" >&2
    exit 2
fi

LABEL="$1"
END_TIME="$2"
MAX_CO="$3"
WRITE_INTERVAL="$4"
WORKFLOW_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CASE_DIR="$WORKFLOW_DIR/case"
RUN_DIR="$WORKFLOW_DIR/run"
LOG="$RUN_DIR/log.rhoCentralFoam.${LABEL}"
MONITOR="$RUN_DIR/resource_monitor_${LABEL}.csv"
MPI_RANKS="${C608_MPI_RANKS:-10}"
RAM_LIMIT_GIB="${C608_RAM_LIMIT_GIB:-25.2}"
DISK_RESERVE_GIB="${C608_DISK_RESERVE_GIB:-12}"
MONITOR_INTERVAL_S="${C608_MONITOR_INTERVAL_S:-2}"
source "$WORKFLOW_DIR/scripts/openfoam_env.sh"

mkdir -p "$RUN_DIR"

if ! grep -q '"status": "pass"' "$WORKFLOW_DIR/mesh/resource_gate.json"; then
    echo "Resource gate is not passed." >&2
    exit 3
fi

foamDictionary "$CASE_DIR/system/controlDict" -entry endTime -set "$END_TIME"
foamDictionary "$CASE_DIR/system/controlDict" -entry maxCo -set "$MAX_CO"
foamDictionary "$CASE_DIR/system/controlDict" -entry writeInterval -set "$WRITE_INTERVAL"

# A write-alignment step can leave an enlarged deltaT in uniform/time. Cap the
# first restart step; adjustable stepping recovers the requested Co immediately.
latest_restart="$(foamListTimes -case "$CASE_DIR" -processor -latestTime | tail -1)"
for time_file in "$CASE_DIR"/processor*/"$latest_restart"/uniform/time; do
    foamDictionary "$time_file" -entry deltaT -set 4.5e-06 >/dev/null
    foamDictionary "$time_file" -entry deltaT0 -set 4.5e-06 >/dev/null
done

echo "epoch_s,rhoCentralFoam_rss_kib,disk_free_kib" > "$MONITOR"
set +e
mpirun -np "$MPI_RANKS" rhoCentralFoam -case "$CASE_DIR" -parallel > "$LOG" 2>&1 &
solver_pid=$!
terminate_solver() {
    kill -TERM "$solver_pid" 2>/dev/null || true
    wait "$solver_pid" 2>/dev/null || true
    exit 130
}
trap terminate_solver INT TERM
set -e
peak_rss=0
rss_limit_kib="$(awk -v value="$RAM_LIMIT_GIB" 'BEGIN {printf "%.0f", value*1048576}')"
disk_reserve_kib="$(awk -v value="$DISK_RESERVE_GIB" 'BEGIN {printf "%.0f", value*1048576}')"
while kill -0 "$solver_pid" 2>/dev/null; do
    rss="$(ps -axo rss=,command= | awk '/[r]hoCentralFoam/ && /-parallel/ {sum += $1} END {print sum+0}')"
    disk="$(df -k "$CASE_DIR" | awk 'NR==2 {print $4}')"
    epoch="$(date +%s)"
    echo "$epoch,$rss,$disk" >> "$MONITOR"
    if (( rss > peak_rss )); then peak_rss=$rss; fi
    if (( rss > rss_limit_kib )); then
        kill -TERM "$solver_pid" 2>/dev/null || true
        wait "$solver_pid" 2>/dev/null || true
        echo "Solver RSS exceeded the ${RAM_LIMIT_GIB} GiB resource gate." >&2
        exit 6
    fi
    if (( disk < disk_reserve_kib )); then
        kill -TERM "$solver_pid" 2>/dev/null || true
        wait "$solver_pid" 2>/dev/null || true
        echo "Disk free space crossed the ${DISK_RESERVE_GIB} GiB reserve." >&2
        exit 7
    fi
    sleep "$MONITOR_INTERVAL_S"
done

set +e
wait "$solver_pid"
status=$?
set -e
trap - INT TERM
if (( status != 0 )); then
    echo "Solver segment $LABEL failed with status $status." >&2
    exit "$status"
fi
if grep -Eq 'FOAM FATAL|Negative initial temperature|(^|[^A-Za-z])nan([^A-Za-z]|$)|(^|[^A-Za-z])inf([^A-Za-z]|$)' "$LOG"; then
    echo "Solver segment $LABEL contains a fatal/nonphysical marker." >&2
    exit 4
fi

"$WORKFLOW_DIR/scripts/health_check.py" "$LOG" "$RUN_DIR/health_${LABEL}.json"
latest="$(foamListTimes -case "$CASE_DIR" -processor -latestTime | tail -1)"
if ! awk -v latest="$latest" -v requested="$END_TIME" \
    'BEGIN { exit !(latest + 1e-8 >= requested) }'; then
    echo "Latest checkpoint $latest did not reach requested end $END_TIME." >&2
    exit 5
fi
wall="$(grep 'ClockTime =' "$LOG" | tail -1 | sed -E 's/.*ClockTime = ([0-9]+) s.*/\1/')"
cat > "$RUN_DIR/segment_${LABEL}.json" <<EOF
{
  "label": "$LABEL",
  "end_time_requested_s": $END_TIME,
  "latest_time_s": $latest,
  "maxCo": $MAX_CO,
  "restart_deltaT_cap_s": 4.5e-06,
  "write_interval_s": $WRITE_INTERVAL,
  "clock_time_s": ${wall:-0},
  "peak_summed_process_rss_kib": $peak_rss,
  "peak_summed_process_rss_gib": $(awk -v x="$peak_rss" 'BEGIN {printf "%.4f", x/1048576}')
}
EOF
echo "segment=$LABEL latest=$latest wall_s=${wall:-0} peak_rss_kib=$peak_rss"
