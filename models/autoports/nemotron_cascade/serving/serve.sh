#!/usr/bin/env bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
root=${TT_METAL_HOME:?launch via job.py}
revision=382ac0c782af4bf77e1648df08cbfd219b99dcf1
ckpt="${CASCADE_CHECKPOINT:-$root/../hf/hub/models--nvidia--Nemotron-Labs-Cascade-3-30B-A3B/snapshots/$revision}"
name=nemotron-cascade-3
class=tt.generator_vllm:CascadeForCausalLM
if [[ ${1:-} == --standin ]]; then
    name=cascade-standin
    class=serving.standin:StandinForCausalLM
fi
export VLLM_PLUGINS=tt,tt_model_registry MESH_DEVICE=P300x2 TT_METAL_TRACE_ALLOC_TRACKING=1
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export CASCADE_SAMPLING_COUNTS="$PWD/sampling_counts.bin"
export TT_MODEL_CLASS_OVERRIDES="TTNemotronHForCausalLM=models.autoports.nemotron_cascade.$class"
worker_l1=$("$root/python_env/bin/python" -c "import ttnn; print(ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024)" | tail -1)
[[ $worker_l1 =~ ^[0-9]+$ ]]
exec "$root/python_env/bin/python" -m vllm.entrypoints.openai.api_server \
    --model "$ckpt" --served-model-name "$name" --host 127.0.0.1 --port 8394 \
    --tensor-parallel-size 1 --dtype bfloat16 --max-model-len 1048576 --block-size 128 \
    --max-num-seqs 16 --max-num-batched-tokens 4096 --enable-chunked-prefill \
    --no-enable-prefix-caching --no-async-scheduling --trust-remote-code \
    --default-chat-template-kwargs '{"enable_thinking":true,"truncate_history_thinking":false}' \
    --reasoning-parser nano_v3 --reasoning-parser-plugin "$ckpt/scripts/nano_v3_reasoning_parser.py" \
    --enable-auto-tool-choice --tool-call-parser qwen3_coder --max-logprobs 20 --enable-prompt-tokens-details \
    --generation-config vllm --override-generation-config '{"temperature":1.0,"top_p":0.95,"top_k":-1}' \
    --additional-config '{"tt":{"fabric_config":"FABRIC_1D_RING","l1_small_size":24576,"worker_l1_size":'"$worker_l1"',"trace_mode":"none","dispatch_core_axis":"col"}}'
