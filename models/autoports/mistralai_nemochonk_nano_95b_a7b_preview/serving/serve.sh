#!/bin/bash
# Launch the vLLM server for mistralai/NemoChonk-Nano-95B-A7B-Preview on the QB2 mesh (P300x2, TP=4).
#   bash tools/devjob.sh server 36000 1800 -- bash serving/serve.sh        # real model (device job: holds the boards)
#   ADAPTER=stub bash serving/serve.sh                                      # stub adapter, fake ttnn, NO device
# Every knob below is an env var with the default we ship. The real adapter is
# models/autoports/<model>/tt/generator_vllm.py:NemoChonkForCausalLM (to be written; interface in serving/README.md).
set -eu
ROOT=/home/ttuser/bringup-nemochonk-claude
M=${SNAP:-$ROOT/tt-metal}/models/autoports/mistralai_nemochonk_nano_95b_a7b_preview  # the snapshot under snapjob
cd $ROOT/tt-metal
source python_env/bin/activate

ADAPTER=${ADAPTER:-real}                       # real | stub
SERVED_NAME=${SERVED_NAME:-mistralai/NemoChonk-Nano-95B-A7B-Preview}
HOST=${HOST:-127.0.0.1}
# a free port unless PORT is given (other runs share this host)
PORT=${PORT:-$(python - <<'PY'
import socket
s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1]); s.close()
PY
)}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-1048576}        # the checkpoint's max_position_embeddings; lower it if free DRAM after load says so
MAX_NUM_SEQS=${MAX_NUM_SEQS:-16}               # run_spec batch_sizes upper bound; the largest size that runs well is the lead's call
BLOCK_SIZE=${BLOCK_SIZE:-128}                   # KV page size in tokens (the adapter must accept it; tile multiple)
MAX_BATCHED_TOKENS=${MAX_BATCHED_TOKENS:-8192} # chunked-prefill budget per step (plugin default for `vllm serve` is 2048)
PREFIX_CACHING=${PREFIX_CACHING:-1}            # needs model_capabilities supports_prefix_caching (+ model-owned GDP state snapshots)
TRACE_REGION=${TRACE_REGION:-268435456}
L1_SMALL=${L1_SMALL:-24576}
WORKER_L1=${WORKER_L1:-1394752}                # 1460288 - 64 KB: kernel-config ring +64 KB (tt/common.py default_worker_l1)
# Sampling recipe. Unset top_k with temperature>0 and NO min_p moves the step's whole batch to the HOST sampler (exact;
# plugin check_perform_device_sampling). Unset top_k WITH min_p>0 (the card recipe) stays on the device
# (supports_device_min_p_unset_top_k): exact while <= 32 tokens pass min_p, counted in the stats (minp_bound_may_bite).
# DEVICE_TOP_K=32 would set a default top_k for every request without one: an approximation, NOT shipped as default.
DEVICE_TOP_K=${DEVICE_TOP_K:-}                 # e.g. 32
GEN_CONFIG=${GEN_CONFIG:-}                     # e.g. '{"temperature":1.0,"top_p":1.0,"min_p":0.005}' (card recipe as server default)
TT_EXTRA=${TT_EXTRA:-}                         # extra plugin tt keys, each with a trailing comma, e.g. '"decode_interleave_enabled":false,'


export HF_HOME=${HF_HOME:-$ROOT/hf} HF_HUB_OFFLINE=1 MESH_DEVICE=P300x2
export VLLM_SERVER_DEV_MODE=1                  # POST /reset_prefix_cache for cold-vs-warm checks
export TT_METAL_TRACE_ALLOC_TRACKING=1         # before ttnn is imported (ttnn-traps)
export SERVING_COMPAT_MISTRAL=1                # no-op unless mistral_common needs the force_tool_names shim (STACK.md)
python $M/serving/make_model_dir.py > /dev/null

if [ "$ADAPTER" = stub ]; then
  export PYTHONPATH=$M/serving/fake_ttnn:$M/serving/compat:$ROOT/tt-metal:$M/serving
  export TT_MODEL_CLASS_OVERRIDES="NemoChonkForCausalLM=stub_adapter:NemoChonkStubForCausalLM"
  TRACE_MODE='"trace_mode":"none",'
  export STUB_STATS_PATH=${STUB_STATS_PATH:-/tmp/nemochonk_stub_stats.json}
else
  # inside tools/snapjob.sh the frozen snapshot ($SNAP) is imported, not the live working tree
  export PYTHONPATH=$M/serving/compat:${SNAP:-$ROOT/tt-metal}
  export TT_MODEL_CLASS_OVERRIDES="NemoChonkForCausalLM=models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.generator_vllm:NemoChonkForCausalLM"
  TRACE_MODE=''
fi

ARGS=(--served-model-name "$SERVED_NAME" --host "$HOST" --port "$PORT"
  --config-format hf --tokenizer-mode mistral
  --block-size "$BLOCK_SIZE" --max-model-len "$MAX_MODEL_LEN" --max-num-seqs "$MAX_NUM_SEQS"
  --max-num-batched-tokens "$MAX_BATCHED_TOKENS" --enable-chunked-prefill
  --async-scheduling --enable-prompt-tokens-details
  --additional-config "{\"tt\":{${TRACE_MODE}${TT_EXTRA}\"sample_on_device_mode\":\"all\",\"trace_region_size\":$TRACE_REGION,\"l1_small_size\":$L1_SMALL,\"worker_l1_size\":$WORKER_L1}}")
# Parsers (card setting: both mistral + auto tool choice). With a grammar-capable tekken tokenizer vLLM 0.32.0's mistral
# parser attaches a llguidance grammar to EVERY chat request, which the plugin routes to host sampling unless the model
# declares supports_device_grammar (README, "Grammar problem"). Set REASONING_PARSER/TOOL_PARSER empty to compare.
REASONING_PARSER=${REASONING_PARSER-mistral}
TOOL_PARSER=${TOOL_PARSER-mistral}
[ -n "$REASONING_PARSER" ] && ARGS+=(--reasoning-parser "$REASONING_PARSER")
[ -n "$TOOL_PARSER" ] && ARGS+=(--tool-call-parser "$TOOL_PARSER" --enable-auto-tool-choice)
[ "$PREFIX_CACHING" = 1 ] && ARGS+=(--enable-prefix-caching) || ARGS+=(--no-enable-prefix-caching)
if [ -n "$DEVICE_TOP_K" ] || [ -n "$GEN_CONFIG" ]; then   # one merged --override-generation-config
  OVR=$(GC="${GEN_CONFIG:-{\}}" K="$DEVICE_TOP_K" python -c "import json,os;d=json.loads(os.environ['GC']);k=os.environ['K'];d.update({'top_k':int(k)} if k else {});print(json.dumps(d))")
  ARGS+=(--override-generation-config "$OVR")
fi
echo "[serve.sh] adapter=$ADAPTER port=$PORT served_name=$SERVED_NAME" >&2
exec vllm serve "$M/serving/model_dir" "${ARGS[@]}"
