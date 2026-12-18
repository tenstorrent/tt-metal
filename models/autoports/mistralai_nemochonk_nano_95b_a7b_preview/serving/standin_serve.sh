#!/bin/bash
# Stand-in server: IFM/K2-Horizon-7B on the QB2 mesh through vllm-tt-plugin (proves the stack, not our model).
# Run through devjob.sh: bash tools/devjob.sh standin_server 3600 900 -- bash serving/standin_serve.sh
# Env: PORT (default 8011)
set -eu
ROOT=/home/ttuser/bringup-nemochonk-claude
cd $ROOT/tt-metal
source python_env/bin/activate
export HF_HOME=$ROOT/hf HF_HUB_OFFLINE=1 MESH_DEVICE=P300x2 PYTHONPATH=$ROOT/tt-metal TT_METAL_TRACE_ALLOC_TRACKING=1
export TT_MODEL_CLASS_OVERRIDES="TTK2HorizonForCausalLM=models.demos.k2_horizon_7b_qb2.tt.generator_vllm:K2HorizonForCausalLM"
PORT=${PORT:-8011}
exec vllm serve IFM/K2-Horizon-7B --revision 036114ce8d46c32b24c15423211069abb9c5d25e \
  --served-model-name IFM/K2-Horizon-7B --trust-remote-code \
  --hf-overrides '{"architectures":["K2HorizonForCausalLM"]}' \
  --host 127.0.0.1 --port $PORT \
  --block-size 32 --max-num-seqs 32 --max-model-len 32768 \
  --async-scheduling --no-enable-prefix-caching \
  --reasoning-parser k2_horizon --tool-call-parser k2_horizon --enable-auto-tool-choice \
  --additional-config '{"tt":{"sample_on_device_mode":"all","trace_region_size":200000000}}'
