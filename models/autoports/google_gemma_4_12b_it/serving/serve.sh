#!/usr/bin/env bash
# Launch the vLLM OpenAI server on the p300 target through the shared device runner.
# Usage: [MODEL=gemma4|standin] [PORT=8011] [MAX_NUM_SEQS=16] [MAX_MODEL_LEN=262144] [TIMEOUT_S=0] [HANG_S=0] serve.sh
# Defaults serve gemma-4-12B-it at its full 262144 context (KV pool GEMMA4_KV_GB=14 per chip, tt/generator_vllm.py);
# TIMEOUT_S / HANG_S (devjob.sh: total seconds / seconds without log growth before kill + card reset) are off by
# default for a long-running server; eval and validation scripts set both.
# The server runs in the foreground under devjob.sh (holds the device lock); run this script in the
# background, wait for /v1/models, run clients, then kill the devjob.sh process group (see stop_server.sh).
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
TT=/home/ttuser/bringup-gemma4-12b-p300/tt-metal
MODEL=${MODEL:-gemma4}
PORT=${PORT:-8011}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-16}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-}             # default: standin 8192, gemma4 262144 (its full context)
BLOCK_SIZE=${BLOCK_SIZE:-64}
MAX_BATCHED=${MAX_BATCHED:-}               # default: standin 2048, gemma4 4096 (prefill chunk: 32K TTFT 5.92 -> 5.32 s, short points equal)
TOPK_DEFAULT=${TOPK_DEFAULT:-}         # default: standin 32 (its device sampler bound), gemma4 64 (card; device sampler covers 64)
TIMEOUT_S=${TIMEOUT_S:-0}
HANG_S=${HANG_S:-0}
LOG=${LOG:-$HERE/logs/server_${MODEL}_$(date -u +%Y%m%dT%H%M%S).log}
SNAPSHOT=${SNAPSHOT:-$TT}               # tt-metal checkout (or frozen snapshot) the server imports from

export HF_HOME=${HF_HOME:-/home/ttuser/bringup-gemma4-12b-p300/hf}
export TT_VISIBLE_DEVICES=${TT_VISIBLE_DEVICES:-0,1}
export TT_MESH_GRAPH_DESC_PATH=${TT_MESH_GRAPH_DESC_PATH:-$TT/tt_metal/fabric/mesh_graph_descriptors/p300_mesh_graph_descriptor.textproto}
export MESH_DEVICE=P300
export TT_METAL_TRACE_ALLOC_TRACKING=${TT_METAL_TRACE_ALLOC_TRACKING:-1}   # standin: ttt_compat chunked prefill leaks SDPA/slice buffers into the tracker; use 0 there
export VLLM_SERVER_DEV_MODE=${VLLM_SERVER_DEV_MODE:-1}   # exposes POST /reset_prefix_cache
export PYTHONPATH=$SNAPSHOT:${PYTHONPATH:-}

EXTRA=()
case "$MODEL" in
  standin)  # Llama-3.2-1B via ttt_compat: vocab 128256/2 chips fits the device sampler (Qwen's 151936 does not; gemma4's 262144 does not either)
    SNAP=$(ls -d $HF_HOME/hub/models--meta-llama--Llama-3.2-1B-Instruct/snapshots/*/ | head -1)
    MODEL_PATH=${MODEL_PATH:-$SNAP}
    export HF_MODEL=$MODEL_PATH
    SERVED_NAME=${SERVED_NAME:-meta-llama/Llama-3.2-1B-Instruct}
    TOPK_DEFAULT=${TOPK_DEFAULT:-32}
    MAX_BATCHED=${MAX_BATCHED:-2048}
    MAX_MODEL_LEN=${MAX_MODEL_LEN:-8192}
    TT_CFG='{"tt":{"sample_on_device_mode":"all","trace_mode":"all","trace_region_size":134217728,"l1_small_size":24576}}'
    ;;
  gemma4)
    SNAP=$(ls -d $HF_HOME/hub/models--google--gemma-4-12B-it/snapshots/*/ | head -1)
    MODEL_PATH=${MODEL_PATH:-$SNAP}
    SERVED_NAME=${SERVED_NAME:-google/gemma-4-12B-it}
    TOPK_DEFAULT=${TOPK_DEFAULT:-64}
    MAX_BATCHED=${MAX_BATCHED:-4096}
    MAX_MODEL_LEN=${MAX_MODEL_LEN:-262144}
    export TT_MODEL_CLASS_OVERRIDES="TTGemma4UnifiedForConditionalGeneration=models.autoports.google_gemma_4_12b_it.tt.generator_vllm:Gemma4ForCausalLM"
    # SEEDED_POLICY=host: requests with an API seed (and their whole batch) sample on vLLM's host sampler, prefill and
    # decode, so a seed means the same random stream whatever else shares the batch (auto: seeded requests sample on
    # the device until a logprobs/penalty request moves their batch to the host, which switches streams mid-request).
    # Default auto: host costs a seeded request 47.3 vs 15.6 ms per token (logs/seedcost_g29.log) and does not change
    # the API suite's result (REPORT.md, served checks c651c24e994)
    SEEDED_POLICY=${SEEDED_POLICY:-auto}
    TT_CFG=${TT_CFG:-'{"tt":{"sample_on_device_mode":"all","trace_mode":"all","trace_region_size":536870912,"l1_small_size":24576,"worker_l1_size":1427552,"seeded_sampling_policy":"'$SEEDED_POLICY'"}}'}   # worker_l1_size = tt/model_config.py WORKER_L1_SIZE
    EXTRA+=(--reasoning-parser gemma4 --enable-auto-tool-choice --tool-call-parser gemma4)
    ;;
  *) echo "MODEL must be standin or gemma4" >&2; exit 2;;
esac

# REPLY_LOG=1: the server log keeps every reply (request id, output text, finish reason; prompts cut at 2000 chars;
# streamed replies logged once at the end, not per delta) for the evals' reply scans
if [ "${REPLY_LOG:-0}" = 1 ]; then
  EXTRA+=(--enable-log-requests --enable-log-outputs --no-enable-log-deltas --max-log-len 2000)
fi
mkdir -p "$(dirname "$LOG")"
echo "[serve.sh] model=$MODEL port=$PORT seqs=$MAX_NUM_SEQS len=$MAX_MODEL_LEN log=$LOG" >&2
exec "$TT/models/autoports/google_gemma_4_12b_it/scripts/devjob.sh" "$TIMEOUT_S" "$HANG_S" "$LOG" -- \
  "$TT/python_env/bin/python" -m vllm.entrypoints.openai.api_server \
    --model "$MODEL_PATH" --served-model-name "$SERVED_NAME" \
    --host 127.0.0.1 --port "$PORT" \
    --block-size "$BLOCK_SIZE" --max-num-seqs "$MAX_NUM_SEQS" --max-model-len "$MAX_MODEL_LEN" \
    --max-num-batched-tokens "$MAX_BATCHED" \
    --async-scheduling --enable-prefix-caching --enable-chunked-prefill \
    --enable-prompt-tokens-details --max-logprobs -1 \
    --override-generation-config "{\"top_k\": $TOPK_DEFAULT}" \
    --additional-config "$TT_CFG" "${EXTRA[@]}"
