#!/usr/bin/env bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
root=${TT_METAL_HOME:?launch via job.py}
revision=382ac0c782af4bf77e1648df08cbfd219b99dcf1
ckpt="${CASCADE_CHECKPOINT:-$root/../hf/hub/models--nvidia--Nemotron-Labs-Cascade-3-30B-A3B/snapshots/$revision}"
name=nemotron-cascade-3
if (( $# == 0 )); then
    set -- --prefix
fi
scheduling=--no-async-scheduling
sampling=
prefix=--no-enable-prefix-caching
class=tt.generator_vllm:CascadeForCausalLM
if [[ ${1:-} == --standin ]]; then
    name=cascade-standin
    class=serving.standin:StandinForCausalLM
elif [[ ${1:-} == --device-sampling || ${1:-} == --prefix ]]; then
    class=tt.generator_vllm:DeviceCascadeForCausalLM
    if [[ $1 == --prefix ]]; then
        class=tt.generator_vllm:CachedCascadeForCausalLM
        prefix=--enable-prefix-caching
    fi
    scheduling=--async-scheduling
    sampling='"sample_on_device_mode":"decode_only",'
    if [[ $1 == --prefix && ${CASCADE_DEVICE_PREFILL:-1} == 1 ]]; then
        class=tt.generator_vllm:PromptCascadeForCausalLM
        sampling='"sample_on_device_mode":"all",'
    fi
elif [[ $1 == --teacher-replay ]]; then
    # The diagnostic has a fixed, local request sequence and must never
    # process ordinary traffic. An HTTP request cannot enable this mode.
    [[ -s teacher-plan.jsonl && ! -e teacher-logits.bf16 && ! -e teacher-logits.fp32 ]]
    class=serving.teacher:TeacherCascadeForCausalLM
    prefix=--enable-prefix-caching
    scheduling=--async-scheduling
    sampling='"sample_on_device_mode":"all",'
elif [[ $1 != --host-sampling ]]; then
    echo "Unknown serving mode" >&2
    exit 2
fi
export VLLM_PLUGINS=tt,tt_model_registry MESH_DEVICE=P300x2 TT_METAL_TRACE_ALLOC_TRACKING=1
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
# The qualification runs and the normal endpoint collect the same
# timing and union counters. No prompts or generated text in these files.
export CASCADE_PROFILE_DECODE=${CASCADE_PROFILE_DECODE:-1}
export CASCADE_PROFILE_PREFILL=${CASCADE_PROFILE_PREFILL:-1}
export CASCADE_PROFILE_PREFILL_EVENTS=${CASCADE_PROFILE_PREFILL_EVENTS:-1}
export CASCADE_SAMPLING_COUNTS="$PWD/sampling_counts.bin"
export TT_MODEL_CLASS_OVERRIDES="TTNemotronHForCausalLM=models.autoports.nemotron_cascade.$class"
worker_l1=$("$root/python_env/bin/python" -c "import ttnn; print(ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024)" | grep -E '^[0-9]+$' | tail -1)
[[ $worker_l1 =~ ^[0-9]+$ ]]
trace_region="${CASCADE_TRACE_REGION_SIZE:-256000000}"
[[ $trace_region =~ ^[1-9][0-9]*$ ]]
server=(vllm.entrypoints.openai.api_server)
if [[ $1 == --prefix && ${CASCADE_CACHE_CHAT_TOKENS:-1} == 1 ]]; then
    server=(models.autoports.nemotron_cascade.serving.cached_server --tokenizer-mode cascade_chat)
fi
# Give EngineCore time to release TT traces and close the fabric before worker exit.
set -- -m "${server[@]}" \
    --model "$ckpt" --served-model-name "$name" --host 127.0.0.1 --port 8394 \
    --shutdown-timeout 60 --tensor-parallel-size 1 --dtype bfloat16 --max-model-len 1048576 --block-size 128 \
    --max-num-seqs 16 --max-num-batched-tokens 1024 --enable-chunked-prefill \
    --scheduler-cls models.autoports.nemotron_cascade.serving.scheduler.CascadeScheduler \
    "$prefix" "$scheduling" --trust-remote-code \
    --default-chat-template-kwargs '{"enable_thinking":true,"truncate_history_thinking":false}' \
    --reasoning-parser nano_v3 --reasoning-parser-plugin "$ckpt/scripts/nano_v3_reasoning_parser.py" \
    --enable-auto-tool-choice --tool-call-parser qwen3_coder --max-logprobs 20 --enable-prompt-tokens-details \
    --generation-config vllm --override-generation-config '{"temperature":1.0,"top_p":0.95,"top_k":-1}' \
    --additional-config '{"tt":{"fabric_config":"FABRIC_1D_RING","l1_small_size":24576,"worker_l1_size":'"$worker_l1"','"$sampling"'"prefill_chunk_alignment":128,"decode_interleave_prefill_steps":1,"decode_interleave_decode_steps":3,"trace_mode":"decode_only","trace_region_size":'"$trace_region"',"dispatch_core_axis":"col"}}'
if [[ -f job.log && -f models/autoports/nemotron_cascade/serving/settings.py ]]; then
    "$root/python_env/bin/python" -m models.autoports.nemotron_cascade.serving.settings capture "$@"
fi
exec "$root/python_env/bin/python" "$@"
