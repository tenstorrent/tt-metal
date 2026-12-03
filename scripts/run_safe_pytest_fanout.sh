#!/bin/bash
# run_safe_pytest_fanout.sh - lab: run_safe_pytest.sh on ONE chip, so several agents can test at once (one a chip).
#
# Usage: scripts/run_safe_pytest_fanout.sh --chip N [--slow] [--timeout S] [--profile] [--dev] [--run-all] \
#            <test_path> [pytest args...]
#        scripts/run_safe_pytest_fanout.sh --status      (who holds which chip)
#
#   --chip N     the chip (UMD id, tt-smi -ls); the run sees only it (TT_METAL_VISIBLE_DEVICES=N)
#   --slow       slow dispatch (TT_METAL_SLOW_DISPATCH_MODE=1): the full 12 x 10 grid on a p300c, a Galaxy chip's
#                (fast dispatch leaves 11 x 10). No traces then; measure with --profile (device kernel durations).
#   --timeout S  wall-clock limit (default 900 s). Slow dispatch has no dispatch timeout, so this is its hang check.
#   --profile    Tracy device profiler (python -m tracy -r); reports under generated/profiler-chipN/reports
#
# Locks: every fan-out run holds /tmp/tt-device.lock SHARED (so the plain run_safe_pytest.sh, which takes it
# exclusive, waits for all of them, and they wait for it) and /tmp/tt-device-chipN.lock exclusive. A reset (after a
# hang, or a dirty flag) takes /tmp/tt-device.lock EXCLUSIVE - it waits for the other chips' runs to end, since a
# reset may disturb a neighbour chip of the board - and resets only that chip.
#
# Per chip: kernel cache TT_METAL_CACHE=~/.cache/tt-metal-cache-chipN (no JIT races between processes),
# profiler dir generated/profiler-chipN, log /tmp/fanout-chipN.log (the last run's output, also printed).
#
# Exit codes as run_safe_pytest.sh: 0 pass, 1 fail, 2 hang (or timeout), 3 setup error.

set -o pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GLOBAL_LOCK=/tmp/tt-device.lock
GLOBAL_DIRTY=/tmp/tt-device.dirty

if [[ "${1:-}" == "--status" ]]; then
    for f in /tmp/tt-device-chip*.lock; do
        [[ -e "$f" ]] || continue
        if flock -n "$f" true 2>/dev/null; then st=free; else st=busy; fi
        owner=$(cat "${f%.lock}.owner" 2>/dev/null)
        echo "$(basename "$f" .lock): $st ${owner}"
    done
    [[ -f "$GLOBAL_DIRTY" ]] && echo "global dirty flag set"
    exit 0
fi

CHIP="" SLOW=false TIMEOUT=900 PROFILE=false DEV=false FAIL_FAST=true
while [[ $# -gt 0 ]]; do
    case "$1" in
        --chip) CHIP="$2"; shift 2 ;;
        --slow) SLOW=true; shift ;;
        --timeout) TIMEOUT="$2"; shift 2 ;;
        --profile) PROFILE=true; shift ;;
        --dev) DEV=true; shift ;;
        --run-all) FAIL_FAST=false; shift ;;
        *) break ;;
    esac
done
if [[ -z "$CHIP" || $# -eq 0 ]]; then
    echo "SAFE_PYTEST_ERROR: usage: $0 --chip N [--slow] [--timeout S] [--profile] [--dev] <test> [args]"
    exit 3
fi
TEST_PATH="$1"; shift

CHIP_LOCK=/tmp/tt-device-chip${CHIP}.lock
CHIP_DIRTY=/tmp/tt-device-chip${CHIP}.dirty
CHIP_OWNER=/tmp/tt-device-chip${CHIP}.owner
LOG=/tmp/fanout-chip${CHIP}.log
TRIAGE_LOG=/tmp/fanout-chip${CHIP}-triage.log

board_peers() {  # every chip on CHIP's board (a p300c carries 2 chips; resetting one alone leaves it unable to init FW)
    COLUMNS=250 tt-smi -ls 2>/dev/null | awk -F'│' -v c="$CHIP" '
        NF > 6 { id = $2; gsub(/ /, "", id); b = $7; gsub(/ /, "", b); if (id ~ /^[0-9]+$/ && !(id in seen)) { seen[id] = 1; board[id] = b } }
        END { for (i in board) if (board[i] == board[c]) printf "%s ", i }'
}

reset_chip() {  # (exclusive global lock: no other chip's run is in flight)
    local peers
    peers=$(board_peers)
    [[ -z "$peers" ]] && peers="$CHIP"
    echo "SAFE_PYTEST[chip $CHIP]: resetting board chips ${peers}(waiting for the other chips' runs)..."
    flock -x 8
    # shellcheck disable=SC2086
    if tt-smi -r $peers; then
        sleep 2
        for c in $peers; do rm -f "/tmp/tt-device-chip${c}.dirty"; done
        echo "SAFE_PYTEST[chip $CHIP]: reset done"
        rc=0
    else
        echo "SAFE_PYTEST[chip $CHIP]: reset FAILED; chip left dirty"
        rc=1
    fi
    flock -s 8
    return $rc
}

exec 9>"$CHIP_LOCK"
echo "SAFE_PYTEST[chip $CHIP]: waiting for chip $CHIP..."
flock -x 9
exec 8>"$GLOBAL_LOCK"
flock -s 8
echo "pid $$ $(date +%T) ${TEST_PATH} $*" >"$CHIP_OWNER"
echo "SAFE_PYTEST[chip $CHIP]: chip locked"

if [[ -f "$GLOBAL_DIRTY" ]]; then
    echo "SAFE_PYTEST[chip $CHIP]: the plain runner left the device dirty; resetting every chip"
    flock -x 8
    [[ -f "$GLOBAL_DIRTY" ]] && tt-smi -r && rm -f "$GLOBAL_DIRTY"
    flock -s 8
fi
if [[ -f "$CHIP_DIRTY" ]]; then
    reset_chip || exit 3
fi

cd "$REPO_DIR"
[[ -f python_env/bin/activate ]] && source python_env/bin/activate

export TT_METAL_VISIBLE_DEVICES="$CHIP"
export TT_METAL_CACHE="${HOME}/.cache/tt-metal-cache-chip${CHIP}"
export TT_METAL_PROFILER_DIR="${REPO_DIR}/generated/profiler-chip${CHIP}"
mkdir -p "$TT_METAL_CACHE" "$TT_METAL_PROFILER_DIR"
rm -f "$TRIAGE_LOG"
if [[ "$SLOW" == true ]]; then
    export TT_METAL_SLOW_DISPATCH_MODE=1
else
    unset TT_METAL_SLOW_DISPATCH_MODE
    export TT_METAL_OPERATION_TIMEOUT_SECONDS=5
    export TT_METAL_DISPATCH_TIMEOUT_COMMAND_TO_EXECUTE="python3 ${REPO_DIR}/tools/tt-triage.py --disable-progress --skip-version-check > ${TRIAGE_LOG} 2>&1"
fi
if [[ "$DEV" == true ]]; then
    export TT_METAL_LIGHTWEIGHT_KERNEL_ASSERTS=1 TT_METAL_LLK_ASSERTS=1 TT_METAL_WATCHER=1 TT_METAL_WATCHER_NOINLINE=1
    export TT_METAL_WATCHER_DISABLE_ASSERT=1 TT_METAL_WATCHER_DISABLE_DISPATCH=1
fi

if [[ "$PROFILE" == true ]]; then
    CMD=(python -m tracy -r -t $((8100 + CHIP)) -m pytest "$TEST_PATH")  # (a port a chip: concurrent captures collide on one)
else
    CMD=(pytest "$TEST_PATH")
fi
[[ "$FAIL_FAST" == true ]] && CMD+=(-x)
CMD+=("$@")
echo "SAFE_PYTEST[chip $CHIP]: slow=$SLOW timeout=${TIMEOUT}s ${CMD[*]}"
echo "========================================"

touch "$CHIP_DIRTY"
timeout --kill-after=10 "$TIMEOUT" "${CMD[@]}" 2>&1 | tee "$LOG"
EXIT_CODE=${PIPESTATUS[0]}
echo "========================================"

if [[ "$PROFILE" == true ]]; then
    csv=$(ls -t "${TT_METAL_PROFILER_DIR}"/reports/*/ops_perf_results*.csv 2>/dev/null | head -1)
    [[ -n "$csv" ]] && echo "SAFE_PYTEST[chip $CHIP]: PROFILER CSV: $csv"
    # (tracy masks pytest's exit code)
    if [[ $EXIT_CODE -eq 0 ]] && grep -q -E '(FAILED|ERROR) ' "$LOG"; then EXIT_CODE=1; fi
fi

# (a teardown timeout or a chip that can't init its firmware leaves the chip unusable: reset it like a hang)
DEVICE_BAD=false
grep -q -E 'failed to initialize FW|device timeout, potential hang detected' "$LOG" && DEVICE_BAD=true
if [[ $EXIT_CODE -eq 124 || $EXIT_CODE -eq 137 || -s "$TRIAGE_LOG" || "$DEVICE_BAD" == true ]]; then
    pkill -9 -P $$ 2>/dev/null || true
    [[ -s "$TRIAGE_LOG" ]] && { echo "=== TRIAGE LOG ==="; cat "$TRIAGE_LOG"; echo "=== END TRIAGE LOG ==="; }
    reset_chip
    echo "SAFE_PYTEST_RESULT[chip $CHIP]: HANG (exit $EXIT_CODE)"
    exit 2
fi
rm -f "$CHIP_DIRTY" "$TRIAGE_LOG"
if [[ $EXIT_CODE -eq 0 ]]; then
    echo "SAFE_PYTEST_RESULT[chip $CHIP]: PASS"
    exit 0
fi
if [[ $EXIT_CODE -eq 4 || $EXIT_CODE -eq 5 ]]; then
    echo "SAFE_PYTEST_ERROR[chip $CHIP]: pytest usage error / no tests collected"
    exit 3
fi
echo "SAFE_PYTEST_RESULT[chip $CHIP]: FAIL (exit $EXIT_CODE)"
exit 1
