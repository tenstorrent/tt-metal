#!/usr/bin/env bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
#
# `vllm serve` with the Hy4 plugin class (generator_vllm.py HYV4ForCausalLM) over the DEVICE model, as a long-running
# board job: the vLLM form of serve_board.sh. The plugin's worker opens the 8x4 mesh in the engine process.
#
#   serve_vllm_board.sh <log-name> [port] [vllm serve arguments ...]            (port default 18760)
#
#   HY4_LAYERS=6 serve_vllm_board.sh vllm_dev_L6 18760      the first board job: 6 layers
#   serve_vllm_board.sh vllm_dev_L78 18760                  the model
#   kill -TERM <the pid this script prints>                 the clean stop; never kill -9, never signal the engine
#
# What it does, in order:
#   1. the environment: vllm_env.sh (vLLM + plugin from the MiMo tree's environment, ttnn from the Hy4 kernel build,
#      the class, the mesh's parameters) + a board job's TT_METAL_OPERATION_TIMEOUT_SECONDS (default 120)
#   2. the Galaxy lock (/mnt/data/zni/hy4/logs/galaxy.lock, flock on fd 9); waits when it is taken
#      (HY4_LOCK_WAIT=0: exit 75). THIS script holds it until every process it started is gone.
#   3. under the lock: run_in_ktree.sh's other-user check, then board_quiet.sh <tree>; not quiet: exit 75
#   4. vllm serve as a child, its output in /mnt/data/zni/hy4/logs/<log-name>.log. The model:
#      HY4_VLLM_MODEL_ARGS, default {"layers": HY4_LAYERS (78), "trace": true, "keep_logits": true}
#      (keep_logits: the plugin's host sampler needs logits for the prefill's token and for every sampled request)
#   5. SIGTERM / SIGINT to this script: SIGTERM to the API server, once. vLLM then drains (requests in flight run to
#      their end), the ENGINE process leaves its loop, the class closes the model, the plugin closes the mesh, and
#      the engine exits by itself, in its main thread, which is also the thread that opened the mesh. This script
#      waits for the API server AND the engine process to be gone, without a limit, and only then gives the lock
#      back. --shutdown-timeout (HY4_SHUTDOWN_TIMEOUT, default 3600 s) is what keeps vLLM from force-killing the
#      engine: with vLLM's default 0 it is killed the moment the API server has sent it SIGTERM. A request can take
#      16,384 passes; if a stop must not wait for it, close the client connections first (vLLM aborts a request
#      whose client is gone), then signal.
# Env for the tests of this script only: HY4_LOGS, HY4_LOCK, HY4_QUIET_CMD, and HY4_VLLM_DRY=scripted|host|device,
# which runs the same script on the MOCK Galaxy (a stand-in model, or the device model compiled and not executed) and
# refuses to do so on the real lock.
set -u
[ $# -ge 1 ] || { sed -n '5,31p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
if [ -n "${HY4_VLLM_DRY:-}" ] && [ -z "${HY4_DEVICE_HIDDEN:-}" ]; then
    [ -n "${HY4_LOCK:-}" ] || { echo "[vllm] HY4_VLLM_DRY needs a lock file of its own (HY4_LOCK): the Galaxy lock is not for a dry run"; exit 2; }
    exec unshare --user --map-root-user --mount sh -c 'mount -t tmpfs none /dev/tenstorrent && HY4_DEVICE_HIDDEN=1 exec "$0" "$@"' "$0" "$@"
fi
name=$1; PORT=${2:-18760}
shift $(( $# >= 2 ? 2 : 1 ))
. "$(dirname "${BASH_SOURCE[0]}")/vllm_env.sh"
LOGS=${HY4_LOGS:-/mnt/data/zni/hy4/logs}
LOCK=${HY4_LOCK:-$LOGS/galaxy.lock}
log=$LOGS/$name.log
export TT_METAL_OPERATION_TIMEOUT_SECONDS=${TT_METAL_OPERATION_TIMEOUT_SECONDS:-120}
if [ -n "${HY4_VLLM_DRY:-}" ]; then
    [ -z "$(ls -A /dev/tenstorrent)" ] || { echo "[vllm] dry run: /dev/tenstorrent is not hidden; not starting"; exit 2; }
    export TT_METAL_MOCK_CLUSTER_DESC_PATH=$BUILD/tt_metal/third_party/umd/tests/cluster_descriptor_examples/blackhole_galaxy.yaml
    case $HY4_VLLM_DRY in
        scripted) export HY4_VLLM_MODEL=models.experimental.hy4_preview.fused.serve.scripted_model:ScriptedChatModel.on_mesh
                  export HY4_VLLM_MODEL_ARGS=${HY4_VLLM_MODEL_ARGS:-'{"rows": 8}'} ;;
        host)     export HY4_VLLM_MODEL=models.experimental.hy4_preview.fused.serve.host_model:HostDecodeModel.on_mesh
                  export HY4_VLLM_MODEL_ARGS=${HY4_VLLM_MODEL_ARGS:-'{"rows": 8, "layers": 2, "threads": 8}'} HY4_MAX_LEN=${HY4_MAX_LEN:-2048} ;;
        device)   # the DEVICE model itself, built on the mock mesh the plugin opens: kernels are compiled and
                  # resources checked, nothing executes (its ids are not a model's)
                  unset HY4_VLLM_MODEL
                  export HY4_VLLM_MODEL_ARGS=${HY4_VLLM_MODEL_ARGS:-"{\"layers\": ${HY4_LAYERS:-2}, \"trace\": true, \"keep_logits\": true}"} ;;
        *) echo "[vllm] HY4_VLLM_DRY=$HY4_VLLM_DRY (scripted | host | device)"; exit 2 ;;
    esac
else
    unset TT_METAL_MOCK_CLUSTER_DESC_PATH HY4_VLLM_MODEL
    export HY4_VLLM_MODEL_ARGS=${HY4_VLLM_MODEL_ARGS:-"{\"layers\": ${HY4_LAYERS:-78}, \"trace\": true, \"keep_logits\": true}"}
fi
ss -ltn 2>/dev/null | grep -q ":$PORT " && { echo "[vllm] port $PORT is in use"; exit 2; }
hy4_vllm_args "$PORT" "$@"
cd "$tree" || exit 2

exec 9>"$LOCK"
if ! flock -n 9; then
    if [ "${HY4_LOCK_WAIT:-1}" = 0 ]; then
        echo "[vllm] another Hy4 device job holds the Galaxy; not waiting (HY4_LOCK_WAIT=0)"
        exit 75
    fi
    echo "[vllm] another Hy4 device job holds the Galaxy; waiting for the lock"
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
        quiet=$(/mnt/data/zni/hy4/kernel/board_quiet.sh "$tree" 2>&1); rc=$?
    fi
fi
if [ $rc -ne 0 ]; then
    echo "[vllm] the board is not quiet; not starting (exit 75)"
    echo "$quiet"
    exit 75
fi
echo "$quiet"
{
    echo "==== $(date -u +%FT%TZ) serve_vllm_board.sh pid=$$ port=$PORT tree=$tree ($(git -C "$tree" rev-parse --short HEAD 2>/dev/null)) model args $HY4_VLLM_MODEL_ARGS${HY4_VLLM_DRY:+ DRY RUN on the mock: $HY4_VLLM_DRY}"
    echo "$quiet"
} >> "$log"

"$VLLM_ENV/bin/vllm" serve "${HY4_VLLM_ARGV[@]}" >> "$log" 2>&1 &
API=$!
echo "[vllm] pid=$$ api=$API port=$PORT tree=$tree lock=$LOCK log=$log (SIGTERM to $$ ends it cleanly)"
seen=""          # every child the API server ever had: the engine process among them
asked=0
note_children() { for p in $(pgrep -P "$API" 2>/dev/null); do case " $seen " in *" $p "*) ;; *) seen="$seen $p" ;; esac; done; }
alive() { local out="" p; for p in $seen; do kill -0 "$p" 2>/dev/null && out="$out $p"; done; echo "$out"; }
on_stop() {
    [ $asked = 1 ] && { echo "[vllm] already stopping: waiting for the engine to close the device; not signalling again" | tee -a "$log"; return; }
    asked=1
    note_children
    if kill -0 "$API" 2>/dev/null; then
        echo "[vllm] $(date -u +%T) stop asked: SIGTERM to the API server $API (it drains, then the engine closes the device)" | tee -a "$log"
        kill -TERM "$API"
    else  # the API server is gone and an engine is still there: ask the engine itself (its handler is the same clean stop)
        for p in $(alive); do echo "[vllm] stop asked: the API server is gone, SIGTERM to $p" | tee -a "$log"; kill -TERM "$p"; done
    fi
}
trap on_stop TERM INT
while kill -0 "$API" 2>/dev/null; do
    note_children
    sleep 1 &
    wait $! 2>/dev/null
done
wait "$API" 2>/dev/null; rc=$?
t0=$(date +%s)
while [ -n "$(alive)" ]; do  # the API server is gone: the engine may still be closing the device
    now=$(date +%s)
    [ $(( (now - t0) % 30 )) = 0 ] && echo "[vllm] the API server exited ($rc); waiting for$(alive) to end ($((now - t0)) s)" | tee -a "$log"
    sleep 1 &
    wait $! 2>/dev/null
done
echo "[vllm] $(date -u +%T) exit=$rc: the API server and every process it started are gone; the lock is released" | tee -a "$log"
exit $rc
