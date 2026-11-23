#!/usr/bin/env bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
#
# `vllm serve` with the Hy4 plugin class (generator_vllm.py HYV4ForCausalLM) on the HOST: the plugin's worker opens
# the MOCK Galaxy (the Hy4 kernel build's ttnn with TT_METAL_MOCK_CLUSTER_DESC_PATH: 32 simulated chips, nothing
# executes) and the class runs a stand-in model that ignores the mesh. No board, no lock.
#
#   serve_vllm_host.sh scripted|host [port] [vllm serve arguments ...]      (port default 18770)
#     scripted   ScriptedChatModel (canned replies)
#     host       HostDecodeModel: the torch reference on the first HY4_HOST_LAYERS (default 2) layers of the checkpoint
#
# It cannot reach the device even by mistake: the whole process tree runs in a private mount namespace in which
# /dev/tenstorrent is an empty tmpfs (unshare --user --mount; checked before anything is started).
# kill -TERM <the pid it prints> stops it (the engine process closes the mock mesh itself: --shutdown-timeout).
set -u
if [ -z "${HY4_DEVICE_HIDDEN:-}" ]; then
    exec unshare --user --map-root-user --mount sh -c 'mount -t tmpfs none /dev/tenstorrent && HY4_DEVICE_HIDDEN=1 exec "$0" "$@"' "$0" "$@"
fi
[ -z "$(ls -A /dev/tenstorrent)" ] || { echo "[vllm-host] /dev/tenstorrent is not hidden; not starting"; exit 2; }
[ $# -ge 1 ] || { sed -n '5,16p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
KIND=$1; PORT=${2:-18770}
shift $(( $# >= 2 ? 2 : 1 ))
. "$(dirname "${BASH_SOURCE[0]}")/vllm_env.sh"
export TT_METAL_MOCK_CLUSTER_DESC_PATH=$BUILD/tt_metal/third_party/umd/tests/cluster_descriptor_examples/blackhole_galaxy.yaml
[ -f "$TT_METAL_MOCK_CLUSTER_DESC_PATH" ] || { echo "[vllm-host] no mock cluster descriptor"; exit 2; }
unset TT_METAL_WATCHER
case $KIND in
    scripted)
        export HY4_VLLM_MODEL=models.experimental.hy4_preview.fused.serve.scripted_model:ScriptedChatModel.on_mesh
        export HY4_VLLM_MODEL_ARGS=${HY4_VLLM_MODEL_ARGS:-'{"rows": 8}'} ;;
    host)
        export HY4_VLLM_MODEL=models.experimental.hy4_preview.fused.serve.host_model:HostDecodeModel.on_mesh
        export HY4_VLLM_MODEL_ARGS=${HY4_VLLM_MODEL_ARGS:-"{\"rows\": 8, \"layers\": ${HY4_HOST_LAYERS:-2}, \"threads\": 8}"}
        export HY4_MAX_LEN=${HY4_MAX_LEN:-2048} ;;
    *) echo "[vllm-host] unknown model $KIND (scripted | host)"; exit 2 ;;
esac
ss -ltn 2>/dev/null | grep -q ":$PORT " && { echo "[vllm-host] port $PORT is in use"; exit 2; }
hy4_vllm_args "$PORT" "$@"
cd "$tree" || exit 2
echo "[vllm-host] pid=$$ model=$KIND port=$PORT tree=$tree mock=$TT_METAL_MOCK_CLUSTER_DESC_PATH"
exec "$VLLM_ENV/bin/vllm" serve "${HY4_VLLM_ARGV[@]}"
