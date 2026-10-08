#!/bin/bash
# t293: the repo's standard LTX e2e test, unmodified, at 8+3 (8 stage-1 + 3 stage-2 steps), one arm per process.
#   best: t48 tip Python (ttp/t48-ltx25-integrated) on the t48 build, production defaults (bf16, gate fold on),
#         plus LTX_S2_SIGMAS=0.909375,0.725,0.421875,0.0 (t48's own default is 2 stage-2 steps).
#         Warm table = gen #1 (pure replay, seed 10, default prompt).
#   main: origin/main tree + its own lean build. Its default is already 8+3. TT_DIT_CACHE_DIR is unset, so main
#         loads straight from the checkpoint and writes no 50 GB DiT cache. Warm table = gen #2 (pure replay).
# Both: LTX-2.3 22B distilled 1.1, 1088x1920, 145 frames, seed 10, 4x8 bh_4x8sp1tp0_ring, RUN_VBENCH=0 RUN_CLIP=0.
# Usage (broker -w <tree> -t 600): run293.sh best|main
set -o pipefail
A=${1:?best|main}; F=/var/tmp/fasth3; D=$F/t293; OUT=$D/out_$A
case $A in
  best) W=$F/t48; O=$D/t48tree; PP=$O:$W:$W/ttnn:$W/tools
        export LTX_S2_SIGMAS=0.909375,0.725,0.421875,0.0
        export TT_DIT_CACHE_DIR=$F/t220/cache/dit-ltx23 TT_METAL_CACHE=$F/cache/tt-metal-cache;;
  main) W=$D/main; O=$W; PP=$W:$W/ttnn:$W/tools
        unset TT_DIT_CACHE_DIR LTX_S2_SIGMAS
        export TT_METAL_CACHE=$D/jit-main;;
  *) echo "bad arm $A"; exit 2;;
esac
rm -rf $OUT; mkdir -p $OUT $D/tmp
export HOME=$F/home XDG_CACHE_HOME=$F/home/.cache TMPDIR=$D/tmp TORCH_HOME=$F/home/.cache/torch HF_HOME=/home/sulphur/hf
source $F/t48/python_env/bin/activate
export TT_METAL_HOME=$W PYTHONPATH=$PP HF_HUB_OFFLINE=1
export LTX_CHECKPOINT=$F/models/ltx-checkpoints/ltx-2.3-22b-distilled-1.1.safetensors
export GEMMA_PATH=$F/models/gemma-3-12b-it-qat-q4_0-unquantized
export RUN_VBENCH=0 RUN_CLIP=0 LTX_OUT_DIR=$OUT
unset LTX_FUSE_GATE_ON_DEVICE LTX_QUANT LTX_QUANT_ACTIVATIONS LTX_QUALITY LTX_FAST LTX_S1_SIGMAS LTX_TRACED LTX_VERSION \
  LTX_ITER_ENV NO_PROMPT SEED RUN_WARMUP PROMPT OUTPUT_PATH LTX_E2E_SEEDS LTX_E2E_EXTRA_REPLAYS LTX_FRESH_PROMPTS
cd $OUT || exit 3
T=$O/models/tt_dit/tests/models/ltx/test_pipeline_ltx_distilled.py
{ echo "[t293] arm=$A host=$(hostname) build=$(git -C $W rev-parse --short=11 HEAD 2>/dev/null) py=$(cat $O/OVERLAY_COMMIT 2>/dev/null || git -C $O rev-parse --short=11 HEAD) test_md5=$(md5sum < $T | cut -c1-32) $(date -u '+%F %T') UTC"
  env | grep -E '^(LTX_|TT_|HF_|GEMMA|NUM_FRAMES|HEIGHT|WIDTH|FPS|SEED|RUN_|NO_PROMPT|PYTHONPATH)' | sort; } | tee run.log
for f in $W/ttnn/ttnn/_ttnn.so $LTX_CHECKPOINT $GEMMA_PATH $T ${TT_DIT_CACHE_DIR:-}; do
  [ -e $f ] || { echo "missing $f" | tee -a run.log; exit 3; }
done
T0=$(date +%s)
python -u -m pytest -c $O/pytest.ini --rootdir=$O -sv -p no:cacheprovider --timeout=570 "$T::test_pipeline_distilled" -k bh_4x8sp1tp0_ring 2>&1 | tee -a run.log
rc=${PIPESTATUS[0]}
echo "[t293] process wall $(( $(date +%s) - T0 )) s" | tee -a run.log
echo "T293_EXIT=$rc" | tee -a run.log
exit $rc
