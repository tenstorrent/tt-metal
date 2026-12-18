#!/bin/bash
# Device-free server for OUR model's tokenizer/template/parsers with the stub adapter and a fake ttnn mesh.
# Needs no devjob lock (touches no board). Env: PORT (default 8021), EXTRA_ARGS.
set -eu
ROOT=/home/ttuser/bringup-nemochonk-claude
M=$ROOT/tt-metal/models/autoports/mistralai_nemochonk_nano_95b_a7b_preview
cd $ROOT/tt-metal
source python_env/bin/activate
python $M/serving/make_model_dir.py >/dev/null
export HF_HOME=$ROOT/hf HF_HUB_OFFLINE=1 MESH_DEVICE=P300x2
export PYTHONPATH=$M/serving/fake_ttnn:$M/serving/compat:$ROOT/tt-metal:$M/serving
export VLLM_SERVER_DEV_MODE=1
export SERVING_COMPAT_MISTRAL=${SERVING_COMPAT_MISTRAL:-1}
export TT_MODEL_CLASS_OVERRIDES="NemoChonkForCausalLM=stub_adapter:NemoChonkStubForCausalLM"
export STUB_STATS_PATH=${STUB_STATS_PATH:-/tmp/nemochonk_stub_stats.json}
PORT=${PORT:-8021}
exec vllm serve $M/serving/model_dir --served-model-name mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --config-format hf --tokenizer-mode mistral --reasoning-parser mistral --tool-call-parser mistral \
  --enable-auto-tool-choice --host 127.0.0.1 --port $PORT \
  --block-size 128 --max-num-seqs 16 --max-model-len 131072 --async-scheduling \
  --additional-config '{"tt":{"sample_on_device_mode":"all","trace_mode":"none"}}' ${EXTRA_ARGS:-}
