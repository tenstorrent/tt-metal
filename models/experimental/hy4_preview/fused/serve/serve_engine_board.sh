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
# Env: HY4_KTREE, HY4_KBUILD, HY4_LOCK_WAIT; tests only: HY4_LOGS, HY4_LOCK, HY4_QUIET_CMD.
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
# The KV tiers (more conversations than the pool holds: kv_store/README.md; the plugin's docs/hy4-preview.md):
#   serve_engine_board.sh g50e_tiers 18760 <the form's arguments> \
#       --engine-arg host_frames=284 --engine-arg disk_frames=2000 --engine-arg disk_dir=$HY4_HOST_ROOT/hy4/kv_disk \
#       --set host_slice_s=0.006
#   host_frames  host memory behind the pool, pinned in 1 GiB huge pages, one region of 71 frames (72 without the draft
#                layer) a chip: 284 = 4 regions = 128 free pages; the model refuses to build when fewer are free
#                (/sys/kernel/mm/hugepages/hugepages-1048576kB/free_hugepages); env HY4_HOST_FRAMES
#   disk_frames, disk_dir (disk_workers 8, disk_direct true)   the disk tier behind it, 479 MB a frame in
#                <disk_dir>/frames.bin; the directory is checked before the build (made, writable, not in use, room);
#                a host tier below twice the longest conversation logs a warning; env HY4_DISK_FRAMES, HY4_DISK_DIR
#   --set host_slice_s / host_slice_prefill_s / host_slice_idle_s / tier_patience_s / pool_clean_tokens: the loop's
#                tier settings (ServeConfig); /stats "tiers" and the hy4_serve_kv_* / tier_* lines of /metrics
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
export PREFILL_TTNN_CACHE=${PREFILL_TTNN_CACHE:-$HY4_HOST_ROOT/hy4/prefill-cache/weights}
export TT_METAL_OPERATION_TIMEOUT_SECONDS=${TT_METAL_OPERATION_TIMEOUT_SECONDS:-120}
export HY4_ROPE_PAIRING=${HY4_ROPE_PAIRING:-interleaved}
export TOKENIZERS_PARALLELISM=false
MOCK=${HY4_SERVE_MOCK:-0}
if [ "$MOCK" = 1 ]; then
    # the simulated 32-chip mesh: no board, so no lock and no quiet check (serve_vllm.sh's HY4_VLLM_MOCK)
    export TT_METAL_MOCK_CLUSTER_DESC_PATH=$BUILD/tt_metal/third_party/umd/tests/cluster_descriptor_examples/blackhole_galaxy.yaml
    [ -f "$TT_METAL_MOCK_CLUSTER_DESC_PATH" ] || { echo "[serve] no $TT_METAL_MOCK_CLUSTER_DESC_PATH"; exit 2; }
    LOCK="none (mock)"
else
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
fi  # (HY4_SERVE_MOCK)
[ "$MOCK" = 1 ] && { quiet="the simulated mesh (HY4_SERVE_MOCK=1): no board, no lock, no quiet check"; rc=0; }
if [ $rc -ne 0 ]; then
    echo "[serve] the board is not quiet; not starting (exit 75)"
    echo "$quiet"
    exit 75
fi
echo "$quiet"
echo "[serve] pid=$$ engine=board port=$PORT mock=$MOCK tree=$tree lock=$LOCK log=$log (SIGTERM ends it cleanly)"
{
    echo "==== $(date -u +%FT%TZ) serve_engine_board.sh pid=$$ port=$PORT tree=$tree ($(git -C "$tree" rev-parse --short HEAD 2>/dev/null)) $*"
    echo "$quiet"
    # (the model-build switches and the weights' places of this life, as serve_vllm.sh writes them)
    echo "switches: $(env | grep -E '^HY4_' | grep -vE '^HY4_(KTREE|KBUILD|HF_MODEL|LOGS|LOCK|LOCK_WAIT|PLUGIN|QUIET_CMD)=' | sort | tr '\n' ' ')PREFILL_TTNN_CACHE=$PREFILL_TTNN_CACHE HY4_HF_MODEL=$HY4_HF_MODEL plugin=${HY4_PLUGIN:-found by serve/_plugin.py}"
} >> "$log"
exec python -m models.experimental.hy4_preview.fused.serve.server --port "$PORT" --engine board "$@" >> "$log" 2>&1
