# fh-h3-env.sh: the 10Eros-Max H3 run environment on an exabox node, the same flags as blx04's run764.sh.
# Source it in a job script, then call: fh_h3_env <tree dir>   (once per arm, in its own process for an A/B)
. /data/smarton/fasth3/bin/fh-lib.sh
# FH_SHARE_KERNELS (submit.sh --env FH_SHARE_KERNELS=1): one kernel cache per build key and node, not one per tree.
# tt-metal keys a compiled kernel by its compile command, which holds the tree's path, so two trees never reuse
# each other's kernels (about 1200 kernels, 8 min, for every new tree). With this switch the tree is reached
# through a link whose path is the same for every tree of one build key (/tmp/fasth3-roots/<key>, made on the
# node at each call; tt-metal takes TT_METAL_RUNTIME_ROOT as given), so a tree whose non-Python sources match a
# tree that already ran on this node starts with warm kernels. One cache per node: a node runs one job at a
# time, so a cache has one writer. 1 = always; auto = only for a tree that has no kernel cache of its own yet.
fh_share_kernels() {
  local W=$1 t n k L
  t=$(basename $W); n=${SLURMD_NODENAME:-$(hostname -s)}
  k=$(sed -n 's/^build_key=//p' $F/trees/.$t.built 2>/dev/null | cut -c1-12)
  [ "$W" = "$F/trees/$t" ] && [ -n "$k" ] || { echo "[fh] kernels: no build record for $W: the tree's own cache is kept"; return 0; }
  L=/tmp/fasth3-roots/$k
  mkdir -p /tmp/fasth3-roots $F/jit/key-$k.$n && ln -s $W $L.$$ && mv -T $L.$$ $L || { rm -f $L.$$; echo "[fh] kernels: link $L failed: the tree's own cache is kept"; return 0; }
  export TT_METAL_RUNTIME_ROOT=$L TT_METAL_CACHE=$F/jit/key-$k.$n
  echo "[fh] kernels: cache $TT_METAL_CACHE (build key $k on $n; root $L -> $W)"
}
fh_h3_env() {
  local W=${1:?tree dir}
  export PATH=$F/python_env/bin:$PATH VIRTUAL_ENV=$F/python_env
  export LD_LIBRARY_PATH=$W/build_Release/lib
  export TT_METAL_HOME=$W PYTHONPATH=$W:$W/ttnn:$W/tools PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
  export TT_METAL_CACHE=$F/jit/$(basename $W)
  case ${FH_SHARE_KERNELS:-} in
    1) fh_share_kernels $W;;
    auto) [ -n "$(ls -A $TT_METAL_CACHE 2>/dev/null | head -1)" ] || fh_share_kernels $W;;
  esac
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
