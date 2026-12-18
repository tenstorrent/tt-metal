#!/bin/bash
# Stand-in server: Llama-3.1-8B-Instruct (ungated mirror NousResearch/Meta-Llama-3.1-8B-Instruct, same weights) with
# the in-tree models/demos/llama31_8b_qb2 TP4 adapter on the QB2 mesh through vllm-tt-plugin.
# (IFM/K2-Horizon-7B was tried first: its adapter patches SDPA kernel source that does not match this tt-metal base.)
# Proves the stack, not our model. Run through devjob.sh. Env: PORT (default 8011).
set -eu
ROOT=/home/ttuser/bringup-nemochonk-claude
cd $ROOT/tt-metal
source python_env/bin/activate
export HF_HOME=$ROOT/hf HF_HUB_OFFLINE=1 MESH_DEVICE=P300x2 PYTHONPATH=$ROOT/tt-metal TT_METAL_TRACE_ALLOC_TRACKING=1
export TT_LLAMA_TEXT_VER=llama31_8b_qb2
export LLAMA_MODEL_PATH=$(ls -d $HF_HOME/hub/models--NousResearch--Meta-Llama-3.1-8B-Instruct/snapshots/*)
PORT=${PORT:-8011}
exec vllm serve "$LLAMA_MODEL_PATH" --served-model-name meta-llama/Llama-3.1-8B-Instruct \
  --host 127.0.0.1 --port $PORT \
  --block-size 128 --max-num-seqs 32 --max-model-len 131072 \
  --max-logprobs -1 --async-scheduling \
  --additional-config '{"tt":{"sample_on_device_mode":"all","trace_region_size":268435456,"l1_small_size":16384}}'
