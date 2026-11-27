# fh-h3-env.sh: the 10Eros-Max H3 run environment on an exabox node, the same flags as blx04's run764.sh.
# Source it in a job script, then call: fh_h3_env <tree dir>   (once per arm, in its own process for an A/B)
. /data/smarton/fasth3/bin/fh-lib.sh
fh_h3_env() {
  local W=${1:?tree dir}
  export PATH=$F/python_env/bin:$PATH VIRTUAL_ENV=$F/python_env
  export LD_LIBRARY_PATH=$W/build_Release/lib
  export TT_METAL_HOME=$W PYTHONPATH=$W:$W/ttnn:$W/tools PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
  export TT_METAL_CACHE=$F/jit/$(basename $W)
  unset H3_SOL_ATTN H3_SOL_TAU MINIMAX_H3_SDPA_MM_FIDELITY MINIMAX_H3_RECAPTURE_KEEPS_AUDIO MINIMAX_H3_DIT_FSDP MINIMAX_H3_TOPOLOGY \
    MINIMAX_H3_ADALN_PRECOMPUTE MINIMAX_H3_ADALN_PRECOMPUTE_ROWS
  export MINIMAX_H3_MODEL_PATH=$F/models/minimax-h3
  export H3_TRANSFORMER_FILE=$F/models/10eros-max/10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors
  export H3_TRANSFORMER_LAYOUT=comfy_pruned MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1
  export TT_DIT_CACHE_DIR=$F/dit_cache/eros MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
  mkdir -p $TT_METAL_CACHE $TT_DIT_CACHE_DIR
  local f; for f in $W/ttnn/ttnn/_ttnn.so $W/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/transformer $H3_TRANSFORMER_FILE $H3_TRANSFORMER_FILE.sha256ok; do
    [ -r $f ] || { echo "[fh] missing $f"; return 3; }; done
}
