# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
#
# Sourced by serve_vllm_host.sh and serve_vllm_board.sh: the ONE combination in which a process imports vLLM, the
# TT vLLM plugin and the Hy4 kernel tree's ttnn build (PLAN.md 18.1; measured 2026-11-23 on the mock Galaxy):
#   interpreter    the MiMo tree's environment (vLLM 0.31.0 "empty" build, vllm_tt_plugin installed editable from
#                  /mnt/data/zni/mm/vllm-tt-plugin); used as it is, nothing in it is changed
#   ttnn           the Hy4 kernel build, put BEFORE that environment's own (editable) ttnn by PYTHONPATH:
#                  <tree>:<build>/ttnn:<build>/tools, with TT_METAL_HOME / TT_METAL_RUNTIME_ROOT on the build
# Both environments are the same Python 3.10.19 with the same torch / numpy / transformers, which is why this works.
# Sets nothing about the board (no lock, no mock): the two launchers do that.
HY4_SERVE_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
VLLM_ENV=${VLLM_ENV:-/mnt/data/zni/mm/tt-metal/python_env}
BUILD=${HY4_KBUILD:-/mnt/data/zni/hy4/kernel/tt-metal}
tree=$(readlink -f "${HY4_KTREE:-$HY4_SERVE_DIR/../../../../..}")
[ -x "$VLLM_ENV/bin/vllm" ] || { echo "[vllm] no vllm in $VLLM_ENV"; exit 2; }
[ -f "$BUILD/ttnn/ttnn/_ttnn.so" ] || { echo "[vllm] no ttnn build in $BUILD"; exit 2; }
[ -f "$tree/conftest.py" ] || { echo "[vllm] $tree is not a tt-metal tree"; exit 2; }
export TT_METAL_HOME=$BUILD TT_METAL_RUNTIME_ROOT=$BUILD PYTHONPATH=$tree:$BUILD/ttnn:$BUILD/tools
export TT_METAL_CACHE=${TT_METAL_CACHE:-/mnt/data/zni/hy4/kernel/jit-cache}
export HY4_HF_MODEL=${HY4_HF_MODEL:-/mnt/data/zni/models/Hy4-preview}
export HY4_DECODE_WEIGHT_CACHE=${HY4_DECODE_WEIGHT_CACHE:-/mnt/data/zni/hy4/decode-cache/weights}
export PREFILL_TTNN_CACHE=${PREFILL_TTNN_CACHE:-/mnt/data/zni/hy4/prefill-cache/weights}
export HY4_ROPE_PAIRING=${HY4_ROPE_PAIRING:-interleaved}
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} MKL_NUM_THREADS=${MKL_NUM_THREADS:-8}
# nothing leaves the host: the checkpoint is a local directory, vLLM's usage report is off
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
# the plugin and the class
export VLLM_PLUGINS=tt,tt_model_registry MESH_DEVICE="(8,4)" VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
export VLLM_ENGINE_READY_TIMEOUT_S=${VLLM_ENGINE_READY_TIMEOUT_S:-3600}
export TT_MODEL_CLASS_OVERRIDES="HYV4ForCausalLM=models.experimental.hy4_preview.fused.serve.generator_vllm:HYV4ForCausalLM"
# what the plugin's worker opens the mesh with besides the class's fabric_config (fused/model/decode_model.py
# mesh_requirements()): the trace region, L1_SMALL, the dispatch axis; device sampling for greedy decode steps
HY4_TT_CONFIG=${HY4_TT_CONFIG:-'{"tt": {"trace_mode": "decode_only", "sample_on_device_mode": "decode_only", "trace_region_size": 67108864, "l1_small_size": 32768, "dispatch_core_axis": "col"}}'}
# --shutdown-timeout > 0 is what makes a stop clean: with vLLM's default 0 the API server force-kills the engine
# process (the device holder) the moment it has sent it SIGTERM (PLAN.md 18.3)
HY4_SHUTDOWN_TIMEOUT=${HY4_SHUTDOWN_TIMEOUT:-3600}
hy4_vllm_args() {  # <port> [more vllm serve arguments]: the argv after "vllm serve"
    local port=$1; shift
    HY4_VLLM_ARGV=("$HY4_HF_MODEL" --served-model-name tencent/Hy4-preview --host "${HY4_VLLM_HOST:-127.0.0.1}" --port "$port"
        --data-parallel-size 1 --max-num-seqs "${HY4_SEQS:-8}" --max-model-len "${HY4_MAX_LEN:-16384}"
        --reasoning-parser hy_v4 --tool-call-parser hy_v4 --enable-auto-tool-choice
        --additional-config "$HY4_TT_CONFIG" --override-generation-config '{"max_new_tokens": null}'
        --shutdown-timeout "$HY4_SHUTDOWN_TIMEOUT" "$@")
}
