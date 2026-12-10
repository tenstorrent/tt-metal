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
#                             lock is free when the process is gone. While the expert files are built (below) it ends
#                             that build and this script, before the lock is taken. Never kill -9.
# Ready when /health answers 200 (nothing listens while the engine is built: 4 minutes at 6 layers, 18 at 78); a
# waiter must also watch the pid (kill -0): a failed build ends the process.
# The log is $HY4_HOST_ROOT/hy4/logs/<log-name>.log (appended).
# Env: HY4_KTREE, HY4_KBUILD, HY4_LOCK_WAIT; tests only: HY4_LOGS, HY4_LOCK, HY4_QUIET_CMD.
# The expert files of the model the --engine-arg arguments describe (prepare_on_start.py), under the roots the caller
# exported (serve_r30.sh sets all three; a root not set is not looked at), are checked, and built where missing, BEFORE
# the Galaxy lock is taken, as serve_vllm.sh does; BoardEngine.open only checks them again. The step assumes the
# default engine (PrefillDecodeModel) and reads the options spelled exactly --engine-arg KEY=VALUE or
# --engine-arg=KEY=VALUE.
# HY4_PREPARE_EXPERTS=0: only checked (an error names what is missing); rebuild: also a layer of another container
# stamp, in place; HY4_PREPARE_WORKERS (3), HY4_PREPARE_LAYER_TIMEOUT_S (1800), HY4_PREPARE_LOCK_TIMEOUT_S (7200).
# HY4_SERVE_MOCK=1: the simulated 32-chip mesh (TT_METAL_MOCK_CLUSTER_DESC_PATH): no board, no lock; for a dry run of
# a life's scripts. The engine has to be one that builds there (--engine-class / HY4_ENGINE_CLASS: PrefillDecodeModel
# builds no prefill stack on the simulated mesh and takes its workbench from the caller).
# Where the weights are read from (each has its default in the file that reads it, and the model logs the directory it
# loaded from at the build: "weight sources", "shared experts", "token table", "pre table"):
#   HY4_HF_MODEL            the checkpoint: the decode side's attention, indexer, router, norm and head weights are
#                           converted from it at every build (no cache of converted decode weights is read)
#   PREFILL_TTNN_CACHE      the prefill stack's converted weights (its MTP level's lie beside it)
#   HY4_MOE_STREAMS         the dense FFN of layer 0; every MoE layer of a model WITHOUT shared layers
#   HY4_SHARED_STREAMS      the MoE layers of a model with shared layers (the serving form): the shared-order files
#   HY4_MTP_SHARED_STREAMS  the MTP layer's experts in that form (HY4_MTP_STREAMS: a model without shared layers)
#   HY4_MTP_TABLE_DIR       the MTP token table (made there when it is not, or not of this checkpoint)
#   HY4_MLP2_PRE_TABLE      the pick counts behind HY4_MLP2_PRE (a file)
: "${HY4_HOST_ROOT:?set HY4_HOST_ROOT to the directory that holds the work area of this host}"
set -u
[ $# -ge 1 ] || { sed -n '5,19p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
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
export PREFILL_TTNN_CACHE=${PREFILL_TTNN_CACHE:-$HY4_HOST_ROOT/hy4/prefill-cache/weights}
export TT_METAL_OPERATION_TIMEOUT_SECONDS=${TT_METAL_OPERATION_TIMEOUT_SECONDS:-120}
export HY4_ROPE_PAIRING=${HY4_ROPE_PAIRING:-interleaved}
export TOKENIZERS_PARALLELISM=false
MOCK=${HY4_SERVE_MOCK:-0}
# The name the server answers with: the checkpoint's (checkpoint.py model_name of $HY4_HF_MODEL/config.json, what
# CheckpointInfo.name is; tencent/Hy4-preview for the preview), read after the expert files' step and before the
# Galaxy lock. $HY4_HF_MODEL must hold a config.json that model_name names, on the mock path too (HY4_SERVE_MOCK):
# anything else ends the start (exit 2). Only the last line of the lookup's stdout is read; its stderr goes to the log.
# A --served-name in the caller's arguments comes behind it and wins.
served_name() {
    local rc
    SERVED=$(python -c 'import sys
from models.experimental.hy4_preview import checkpoint as C
print(C.model_name(C.read_config(sys.argv[1])))' "$HY4_HF_MODEL" 2>> "$log"); rc=$?
    SERVED=${SERVED##*$'\n'}
    if [ $rc != 0 ] || [ -z "$SERVED" ]; then
        echo "[serve] $HY4_HF_MODEL/config.json does not name a checkpoint this engine runs; not starting (exit 2):"
        tail -1 "$log" 2>/dev/null  # (the error: the last line of the lookup's stderr)
        exit 2
    fi
}
if [ "$MOCK" = 1 ]; then
    # the simulated 32-chip mesh: no board, so no lock and no quiet check (serve_vllm.sh's HY4_VLLM_MOCK)
    export TT_METAL_MOCK_CLUSTER_DESC_PATH=$BUILD/tt_metal/third_party/umd/tests/cluster_descriptor_examples/blackhole_galaxy.yaml
    [ -f "$TT_METAL_MOCK_CLUSTER_DESC_PATH" ] || { echo "[serve] no $TT_METAL_MOCK_CLUSTER_DESC_PATH"; exit 2; }
    served_name
    LOCK="none (mock)"
else
unset TT_METAL_MOCK_CLUSTER_DESC_PATH

# The prepared expert files, before the lock (a first start: about 30 minutes for 432 GB, with the board free for
# others). In the background with a trap that passes a SIGTERM / SIGINT / SIGHUP on (bash runs no trap while a
# FOREGROUND child runs): a SIGTERM ends the build (prepare_on_start ends its builders and releases its locks) and this
# script.
PREP=(--model-args '{}'); prev=
for a in "$@"; do  # (the model's arguments: the server's --engine-arg KEY=VALUE, as it parses them)
    case "$a" in --engine-arg=*) PREP+=("$a") ;; esac
    [ "$prev" = --engine-arg ] && PREP+=(--engine-arg "$a")
    prev=$a
done
echo "[serve] the expert files: checked, and built where missing (log $log)"
prep_stop=0; prep=
trap '[ $prep_stop = 1 ] || { prep_stop=1; [ -z "$prep" ] || kill -TERM "$prep" 2>/dev/null; }' TERM INT HUP
python -m models.experimental.hy4_preview.fused.serve.prepare_on_start "${PREP[@]}" >> "$log" 2>&1 &
prep=$!
[ $prep_stop = 0 ] || kill -TERM "$prep" 2>/dev/null  # (a signal before its pid was known)
wait "$prep"; prep_rc=$?
while [ $prep_stop = 1 ] && kill -0 "$prep" 2>/dev/null; do wait "$prep"; prep_rc=$?; done
trap - TERM INT HUP
if [ $prep_stop = 1 ]; then
    echo "==== $(date -u +%FT%TZ) serve_engine_board.sh: SIGTERM while the expert files were checked or built: the build is ended (status $prep_rc); nothing was started" >> "$log"
    echo "[serve] stopped while the expert files were checked or built; nothing was started (exit 143)"
    exit 143
fi
if [ $prep_rc != 0 ]; then
    echo "[serve] the expert files are not ready; not starting (exit 2; the step's status $prep_rc):"
    # (the step's error; the end of the log when it ended without one, e.g. no python on PATH)
    grep "HY4_PREPARE error" -A8 "$log" 2>/dev/null | tail -9 | grep . || tail -5 "$log" 2>/dev/null
    exit 2
fi
served_name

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
fi  # (HY4_SERVE_MOCK)
[ "$MOCK" = 1 ] && { quiet="the simulated mesh (HY4_SERVE_MOCK=1): no board, no lock, no quiet check"; rc=0; }
if [ $rc -ne 0 ]; then
    echo "[serve] the board is not quiet; not starting (exit 75)"
    echo "$quiet"
    exit 75
fi
echo "$quiet"
echo "[serve] pid=$$ engine=board port=$PORT mock=$MOCK model=$SERVED tree=$tree lock=$LOCK log=$log (SIGTERM ends it cleanly)"
{
    echo "==== $(date -u +%FT%TZ) serve_engine_board.sh pid=$$ port=$PORT tree=$tree ($(git -C "$tree" rev-parse --short HEAD 2>/dev/null)) $*"
    echo "$quiet"
    # (the model-build switches and the weights' places of this life, as serve_vllm.sh writes them)
    echo "switches: $(env | grep -E '^HY4_' | grep -vE '^HY4_(KTREE|KBUILD|HF_MODEL|LOGS|LOCK|LOCK_WAIT|PLUGIN|QUIET_CMD)=' | sort | tr '\n' ' ')PREFILL_TTNN_CACHE=$PREFILL_TTNN_CACHE HY4_HF_MODEL=$HY4_HF_MODEL plugin=${HY4_PLUGIN:-found by serve/_plugin.py}"
} >> "$log"
exec python -m models.experimental.hy4_preview.fused.serve.server --port "$PORT" --engine board --served-name "$SERVED" "$@" >> "$log" 2>&1
