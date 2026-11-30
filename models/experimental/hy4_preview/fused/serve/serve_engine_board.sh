#!/usr/bin/env bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
#
# The serving loop on the real engine (server.py --engine board: the paged KV store, the prefill stack in a workbench,
# the fused decode model on pool frames) as a long-running BOARD job: it holds the Galaxy lock for as long as the
# server process lives. serve_board.sh's steps (environment, lock, quiet check, exec with the lock's fd open); the
# quiet check is for the DEVICE only (no holder of /dev/tenstorrent, no foreign tmux): others' queued or mock pytest
# processes do not stop a start.
#
#   serve_engine_board.sh <log-name> [port] [server.py arguments ...]
#
#   serve_engine_board.sh g50e_serve 18760 --engine-arg layers=78 --engine-arg max_positions=262144 \
#       --engine-arg check_every=512 --set policy=ratio --set policy_k=4 --out $HY4_HOST_ROOT/hy4/serve_runs/<dir>
#   kill -TERM <pid>          the loop finishes the pass it is in, ends its requests, closes the device and exits; the
#                             lock is free when the process is gone. Never kill -9.
# Ready when /health answers 200 (nothing listens while the engine is built: 4 minutes at 6 layers, 18 at 78); a
# waiter must also watch the pid (kill -0): a failed build ends the process.
# The log is $HY4_HOST_ROOT/hy4/logs/<log-name>.log (appended).
# Env: HY4_KTREE, HY4_KBUILD, HY4_LOCK_WAIT, HY4_MOE_STREAMS, HY4_SHARED_STREAMS; tests only: HY4_LOGS, HY4_LOCK, HY4_QUIET_CMD.
: "${HY4_HOST_ROOT:?set HY4_HOST_ROOT to the directory that holds the work area of this host}"
set -u
[ $# -ge 1 ] || { sed -n '5,18p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
name=$1; PORT=${2:-18760}
shift $(( $# >= 2 ? 2 : 1 ))
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
BUILD=${HY4_KBUILD:-$HY4_HOST_ROOT/hy4/kernel/tt-metal}
tree=$(readlink -f "${HY4_KTREE:-$HERE/../../../../..}")
LOGS=${HY4_LOGS:-$HY4_HOST_ROOT/hy4/logs}
LOCK=${HY4_LOCK:-$LOGS/galaxy.lock}
log=$LOGS/$name.log
[ -f "$tree/conftest.py" ] || { echo "[serve] $tree is not a tt-metal tree"; exit 2; }
ss -ltn 2>/dev/null | grep -q ":$PORT " && { echo "[serve] port $PORT is in use"; exit 2; }
cd "$tree" || exit 2
source $HY4_HOST_ROOT/hy4/tt-metal/python_env/bin/activate
export TT_METAL_HOME=$BUILD TT_METAL_RUNTIME_ROOT=$BUILD PYTHONPATH=$tree:$BUILD/ttnn:$BUILD/tools
export TT_METAL_CACHE=$HY4_HOST_ROOT/hy4/kernel/jit-cache
export HY4_HF_MODEL=${HY4_HF_MODEL:-$HY4_HOST_ROOT/models/Hy4-preview}
export HY4_DECODE_WEIGHT_CACHE=${HY4_DECODE_WEIGHT_CACHE:-$HY4_HOST_ROOT/hy4/decode-cache/weights}
export PREFILL_TTNN_CACHE=${PREFILL_TTNN_CACHE:-$HY4_HOST_ROOT/hy4/prefill-cache/weights}
export TT_METAL_OPERATION_TIMEOUT_SECONDS=${TT_METAL_OPERATION_TIMEOUT_SECONDS:-120}
export HY4_ROPE_PAIRING=${HY4_ROPE_PAIRING:-interleaved}
export TOKENIZERS_PARALLELISM=false
unset TT_METAL_MOCK_CLUSTER_DESC_PATH

exec 9>"$LOCK"
if ! flock -n 9; then
    if [ "${HY4_LOCK_WAIT:-1}" = 0 ]; then
        echo "[serve] another Hy4 device job holds the Galaxy; not waiting (HY4_LOCK_WAIT=0)"
        exit 75
    fi
    echo "[serve] another Hy4 device job holds the Galaxy; waiting for the lock"
    flock 9
fi
if [ -n "${HY4_QUIET_CMD:-}" ]; then
    quiet=$($HY4_QUIET_CMD "$tree" 2>&1); rc=$?
else
    me=$(id -un)
    busy=$(ps -eo user:32,pid,etime,cmd | grep -E "pytest|vllm|tt-smi|ttnn" | grep -v grep | awk -v me="$me" '$1 != me' | cut -c1-200)
    if [ -n "$busy" ]; then
        quiet="the Galaxy is in use by another user:"$'\n'"$busy"; rc=75
    else
        # (nobody else on the DEVICE: no process holds /dev/tenstorrent, no foreign tmux session jw*. Other
        # worktrees' pytest processes that wait for the lock or run on the mock hold no device and do not count:
        # with board_quiet.sh's rule for them the server could not start while anyone queued behind it)
        quiet=""; rc=0
        for d in /proc/[0-9]*; do
            if ls -l $d/fd 2>/dev/null | grep -q "/dev/tenstorrent"; then
                quiet="$quiet"$'\n'"pid ${d#/proc/} holds /dev/tenstorrent: $(tr '\0' ' ' < $d/cmdline 2>/dev/null | cut -c1-140)"; rc=75
            fi
        done
        jw=$(tmux ls 2>/dev/null | grep -E "^jw" | cut -c1-80)
        [ -n "$jw" ] && { quiet="$quiet"$'\n'"tmux $jw"; rc=75; }
        [ $rc -eq 0 ] && quiet="quiet at $(date -u +%H:%M:%S) (no device holder, no foreign tmux)"
    fi
fi
if [ $rc -ne 0 ]; then
    echo "[serve] the board is not quiet; not starting (exit 75)"
    echo "$quiet"
    exit 75
fi
echo "$quiet"
echo "[serve] pid=$$ engine=board port=$PORT tree=$tree lock=$LOCK log=$log (SIGTERM ends it cleanly)"
{
    echo "==== $(date -u +%FT%TZ) serve_engine_board.sh pid=$$ port=$PORT tree=$tree ($(git -C "$tree" rev-parse --short HEAD 2>/dev/null)) $*"
    echo "$quiet"
} >> "$log"
exec python -m models.experimental.hy4_preview.fused.serve.server --port "$PORT" --engine board "$@" >> "$log" 2>&1
