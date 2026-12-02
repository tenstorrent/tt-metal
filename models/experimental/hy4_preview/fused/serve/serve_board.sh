#!/usr/bin/env bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
#
# The decode-only server (decode_server.py) as a long-running BOARD job: it holds the Galaxy lock for as long as the
# server process lives.
#
#   serve_board.sh <log-name> <model> [port] [decode_server.py arguments ...]
#
#   serve_board.sh serve_dev1 device 18750 --model-arg <key>=<value> --out $HY4_HOST_ROOT/hy4/serve_runs/dev1
#   kill -TERM <pid>          the server finishes the pass it is in, ends its requests, closes the model (the
#                             device) and exits; the lock is free when the process is gone. Never kill -9.
#
# What it does, in order (the board side follows $HY4_HOST_ROOT/hy4/tools/run_in_ktree.sh):
#   1. the environment of a board job: the kernel tree's build (HY4_KBUILD) and JIT cache, the weight caches,
#      TT_METAL_OPERATION_TIMEOUT_SECONDS (default 120: a stuck program raises instead of waiting for ever);
#      one addition, HY4_ROPE_PAIRING=interleaved (the checkpoint's pairing, REFERENCE_HEALTH.md) unless set
#   2. the lock every Hy4 device job takes: $HY4_HOST_ROOT/hy4/logs/galaxy.lock, flock on fd 9. If another job holds
#      it, it waits (HY4_LOCK_WAIT=0: exit 75 instead)
#   3. under the lock: nobody else may be on the board: run_in_ktree.sh's check for another user's pytest / vllm /
#      tt-smi / ttnn processes, then $HY4_HOST_ROOT/hy4/kernel/board_quiet.sh <tree>. Not quiet: exit 75, nothing started
#   4. exec of the server with fd 9 open: the process that owns the device is the process that holds the lock, and
#      the pid this script printed is the server's (SIGTERM goes to it directly)
# The log is $HY4_HOST_ROOT/hy4/logs/<log-name>.log (appended).
# Env: HY4_KTREE (the tree to import from; default: the one this file is in), HY4_KBUILD, HY4_LOCK_WAIT, and for the
# tests of this script only: HY4_LOGS, HY4_LOCK, HY4_QUIET_CMD (a command that replaces step 3's two checks).
: "${HY4_HOST_ROOT:?set HY4_HOST_ROOT to the directory that holds the work area of this host}"
set -u
[ $# -ge 2 ] || { sed -n '5,28p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
name=$1; MODEL=$2; PORT=${3:-18750}
shift $(( $# >= 3 ? 3 : 2 ))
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
        quiet=$($HY4_HOST_ROOT/hy4/kernel/board_quiet.sh "$tree" 2>&1); rc=$?
    fi
fi
if [ $rc -ne 0 ]; then
    echo "[serve] the board is not quiet; not starting (exit 75)"
    echo "$quiet"
    exit 75
fi
echo "$quiet"
[ "$MODEL" = device ] && export HY4_DEVICE_OK=1
echo "[serve] pid=$$ model=$MODEL port=$PORT tree=$tree lock=$LOCK log=$log (SIGTERM ends it cleanly)"
{
    echo "==== $(date -u +%FT%TZ) serve_board.sh pid=$$ model=$MODEL port=$PORT tree=$tree ($(git -C "$tree" rev-parse --short HEAD 2>/dev/null))"
    echo "$quiet"
} >> "$log"
exec python -m models.experimental.hy4_preview.fused.serve.decode_server --port "$PORT" --model "$MODEL" "$@" >> "$log" 2>&1
