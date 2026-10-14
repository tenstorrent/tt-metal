#!/bin/bash
# t496 smoke e2e on one exabox dit BH Galaxy (full 4x8 mesh): the repo's standard LTX-2.3 e2e test, unmodified, 8+3
# default, from /data/smarton/fasth3/t496/src built at 762cb541151 (= origin/ltx-rt f6547442b30 + 17 t48 commits +
# test fix). Same settings as run496.sh on g15blx02: LTX-2.3 22B distilled 1.1, 1088x1920, 145 frames, seed 10,
# default prompt, bh_4x8sp1tp0_ring, RUN_VBENCH=0 RUN_CLIP=0, TT_DIT_CACHE_DIR unset, cold JIT.
# Weights, JIT cache, HOME and output on the node's local disk (cp496.sh copied the weights there first).
# Pass reference: #313 job 356 (f6547442b30) mp4 md5 df83c3e0... usage: e2e496.sh <node-local dir>
set -o pipefail
F=/data/smarton/fasth3; T=$F/t496; W=$T/src; L=${1:?node-local dir}; OUT=$L/out
WANT=762cb5411515c172d282811a4dac58df38cafe00; K=bh_4x8sp1tp0_ring
avail=$(df --output=avail -BG $L | tail -1 | tr -dc 0-9); [ "$avail" -ge 40 ] || { echo "[t496] $L ${avail}G free < 40G"; exit 5; }
gb=$(timeout 120 du -sxBG $L | cut -f1 | tr -dc 0-9); [ "${gb:-0}" -le 120 ] || { echo "[t496] $L ${gb}G > 120G"; exit 5; }
rm -rf $OUT; mkdir -p $OUT $L/tmp $L/jit $L/home
export HOME=$L/home XDG_CACHE_HOME=$L/home/.cache TMPDIR=$L/tmp HF_HOME=$L/hf HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
source $F/python_env/bin/activate || exit 3
export TT_METAL_HOME=$W PYTHONPATH=$W:$W/ttnn:$W/tools:$T/pydeps TT_METAL_CACHE=$L/jit
export LTX_CHECKPOINT=$L/w/ltx-2.3-22b-distilled-1.1.safetensors GEMMA_PATH=$L/w/gemma
export RUN_VBENCH=0 RUN_CLIP=0 LTX_OUT_DIR=$OUT
unset TT_DIT_CACHE_DIR LTX_FUSE_GATE_ON_DEVICE LTX_QUANT LTX_QUANT_ACTIVATIONS LTX_QUALITY LTX_FAST LTX_S1_SIGMAS LTX_S2_SIGMAS \
  LTX_TRACED LTX_VERSION LTX_ITER_ENV NO_PROMPT SEED RUN_WARMUP PROMPT OUTPUT_PATH LTX_E2E_SEEDS LTX_E2E_EXTRA_REPLAYS LTX_FRESH_PROMPTS
# Run from the source root with the test path relative to it (as #482); the mp4 goes to LTX_OUT_DIR.
cd $W || exit 3
TEST=models/tt_dit/tests/models/ltx/test_pipeline_ltx_distilled.py
{ echo "[t496] host=$(hostname) job=$SLURM_JOB_ID commit=$(git -C $W rev-parse HEAD) dirty=$(git -C $W status --porcelain --untracked-files=no | wc -l) test_md5=$(md5sum < $TEST | cut -c1-32) $(date -u '+%F %T') UTC"
  env | grep -E '^(LTX_|TT_|HF_|GEMMA|NUM_FRAMES|HEIGHT|WIDTH|FPS|SEED|RUN_|NO_PROMPT|PYTHONPATH)' | sort; } | tee $OUT/run.log
[ "$(git -C $W rev-parse HEAD)" = $WANT ] && [ -z "$(git -C $W status --porcelain --untracked-files=no)" ] \
  || { echo "[t496] tree is not a clean $WANT" | tee -a $OUT/run.log; exit 3; }
for f in $W/ttnn/ttnn/_ttnn.so $LTX_CHECKPOINT $GEMMA_PATH/config.json $TEST; do
  [ -r $f ] || { echo "[t496] missing $f" | tee -a $OUT/run.log; exit 3; }
done
T0=$(date +%s)
timeout --foreground -k 10 580 python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider --timeout=560 \
  "$TEST::test_pipeline_distilled" -k $K 2>&1 | tee -a $OUT/run.log; rc=${PIPESTATUS[0]}
echo "[t496] process wall $(( $(date +%s) - T0 )) s" | tee -a $OUT/run.log
md5sum $OUT/ltx_av_fast_*.mp4 2>/dev/null | tee -a $OUT/run.log
echo "T496_EXIT=$rc" | tee -a $OUT/run.log
exit $rc
