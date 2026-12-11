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
# reset may disturb a neighbour chip of the board - and resets every chip (a lone board's reset leaves its links to the
# other boards untrained). When several runners need a reset at once, the one on the lowest chip does it (reset_chip).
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

board_peers() {  # every chip on chip $1's board (a p300c carries 2 chips; resetting one alone leaves it unable to init FW)
    COLUMNS=250 tt-smi -ls 2>/dev/null | awk -F'│' -v c="$1" '
        NF > 6 { id = $2; gsub(/ /, "", id); b = $7; gsub(/ /, "", b); if (id ~ /^[0-9]+$/ && !(id in seen)) { seen[id] = 1; board[id] = b } }
        END { found = 0; for (i in board) if (board[i] == board[c]) { printf "%s ", i; found = 1 } if (!found) printf "%s ", c }'
}

# Reset requests: a runner that needs a reset writes its pid to /tmp/tt-device-chipN.resetreq and drops its shared hold
# of the global lock. The lowest-numbered chip with a live request does ONE reset for every request pending when it gets
# the global lock exclusive (so after the other chips' runs end), then posts the outcome (0 / 1) to each requester's
# /tmp/tt-device-chipN.resetdone. The other requesters wait for theirs.
REQ_DIR=/tmp
lowest_request() {  # the lowest chip with a live request (stale ones, from killed runners, removed)
    local f c low=""
    for f in "$REQ_DIR"/tt-device-chip*.resetreq; do
        [[ -f "$f" ]] || continue
        c=${f##*/tt-device-chip}; c=${c%.resetreq}
        if ! kill -0 "$(cat "$f" 2>/dev/null)" 2>/dev/null; then rm -f "$f"; continue; fi
        if [[ -z "$low" || $c -lt $low ]]; then low=$c; fi
    done
    echo "$low"
}

do_reset() {  # (the lowest requester, global lock exclusive) reset every pending request's board in one tt-smi call
    local f c chips="" peers="" out
    for f in "$REQ_DIR"/tt-device-chip*.resetreq; do
        [[ -f "$f" ]] || continue
        c=${f##*/tt-device-chip}; c=${c%.resetreq}
        kill -0 "$(cat "$f" 2>/dev/null)" 2>/dev/null || { rm -f "$f"; continue; }
        chips+="$c "
        peers+="$(board_peers "$c")"
    done
    peers=$(tr ' ' '\n' <<<"$peers" | grep -E '^[0-9]+$' | sort -nu | tr '\n' ' ')
    # (every chip, not just the requesters' boards: a board reset alone leaves its ethernet links to the other boards
    # untrained - a QuietBox's 1 x 4 ring then fails placement. No other run is in flight here, so it costs nothing.)
    echo "SAFE_PYTEST[chip $CHIP]: resetting every chip for the requests of chips ${chips}(boards ${peers})"
    if tt-smi -r; then
        sleep 2
        rm -f /tmp/tt-device-chip*.dirty
        out=0
    else
        out=1
    fi
    for c in $chips; do
        echo $out >"$REQ_DIR/tt-device-chip${c}.resetdone"
        rm -f "$REQ_DIR/tt-device-chip${c}.resetreq"
    done
}

reset_chip() {  # -> 0 the chip was reset (by this runner or the lowest requester), 1 the reset failed
    local req="$REQ_DIR/tt-device-chip${CHIP}.resetreq" done="$REQ_DIR/tt-device-chip${CHIP}.resetdone"
    rm -f "$done"
    echo $$ >"$req"
    flock -u 8  # (never wait holding the shared hold: the resetting runner needs the lock exclusive)
    echo "SAFE_PYTEST[chip $CHIP]: reset requested (the lowest requesting chip resets, after the other chips' runs)..."
    while [[ ! -f "$done" ]]; do
        if [[ "$(lowest_request)" == "$CHIP" ]]; then
            flock -x 8
            # (re-check under the lock: every other runner has ended or written its request and dropped its hold by
            # now, so the requests are complete; a lower chip that asked meanwhile does the reset)
            if [[ ! -f "$done" && "$(lowest_request)" == "$CHIP" ]]; then do_reset; fi
            flock -u 8
            [[ -f "$done" ]] || sleep 1
        else
            sleep 1
        fi
    done
    rc=$(cat "$done"); rm -f "$done"
    flock -s 8
    if [[ "$rc" == 0 ]]; then
        echo "SAFE_PYTEST[chip $CHIP]: reset done"
    else
        echo "SAFE_PYTEST[chip $CHIP]: reset FAILED; chip left dirty"
        rc=1
    fi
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
    flock -u 8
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
# (this build selects chips by TT_VISIBLE_DEVICES; one visible chip is a CUSTOM cluster that needs a 1 x 1 mesh graph
# descriptor. The run sees the chip as device 0.)
export TT_VISIBLE_DEVICES="$CHIP"
export TT_MESH_GRAPH_DESC_PATH="${TT_MESH_GRAPH_DESC_PATH:-${REPO_DIR}/generated/mgd/p300_1x1_mesh_graph_descriptor.textproto}"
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
