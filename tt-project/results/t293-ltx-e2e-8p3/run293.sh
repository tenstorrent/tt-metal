#!/bin/bash
# t293: the repo's standard LTX e2e test, unmodified, at 8+3 (8 stage-1 + 3 stage-2 steps), one arm per process.
#   best: t48 tip Python (ttp/t48-ltx25-integrated) on the t48 build, production defaults (bf16, gate fold on,
#         3 stage-2 steps since f6547442b30, so no sigma override). TT_DIT_CACHE_DIR unset like main: the fold-on
#         cold cache save fails ('parameter has no data', #283 job 060, t293 job 145) and the old bf16 cache is gone.
#         Warm table = gen #1 (pure replay, seed 10, default prompt).
#   main: origin/main tree + its own lean build. Its default is already 8+3. TT_DIT_CACHE_DIR is unset, so main
#         loads straight from the checkpoint and writes no 50 GB DiT cache. Warm table = gen #2 (pure replay).
#         JIT cache t293/jit-main = reflink copy of t301/jit-main (same main build, filled by t301 job 126).
# Both: LTX-2.3 22B distilled 1.1, 1088x1920, 145 frames, seed 10, 4x8 bh_4x8sp1tp0_ring, RUN_VBENCH=0 RUN_CLIP=0.
#   Test ids: ltx-rt/t48 'bh_4x8sp1tp0_ring' = main '4x8sp1tp0nl2_ring_is_fsdp0' (same (4,8) sp1 tp0 nl2 ring fsdp0).
# Usage (broker -e env.yaml -t 570): run293.sh best|main
set -o pipefail
A=${1:?best|main}; F=/var/tmp/fasth3; D=$F/t293; OUT=$D/out_$A
# blx01 caps: / at most 70% used, project data under /var/tmp/fasth3 at most 150G.
use=$(df --output=pcent / | tail -1 | tr -dc 0-9); [ "$use" -le 70 ] || { echo "df / $use% > 70%"; exit 5; }
gb=$(timeout 120 du -sxBG $F | cut -f1 | tr -dc 0-9); [ "${gb:-0}" -le 150 ] || { echo "$F ${gb}G > 150G"; exit 5; }
case $A in
  best) W=$F/t48; O=$D/t48tree; PP=$O:$W:$W/ttnn:$W/tools; K=bh_4x8sp1tp0_ring
        unset TT_DIT_CACHE_DIR
        export TT_METAL_CACHE=$F/cache/tt-metal-cache;;
  main) W=$D/main; O=$W; PP=$W:$W/ttnn:$W/tools; K=4x8sp1tp0nl2_ring_is_fsdp0
        unset TT_DIT_CACHE_DIR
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
unset LTX_FUSE_GATE_ON_DEVICE LTX_QUANT LTX_QUANT_ACTIVATIONS LTX_QUALITY LTX_FAST LTX_S1_SIGMAS LTX_S2_SIGMAS LTX_TRACED LTX_VERSION \
  LTX_ITER_ENV NO_PROMPT SEED RUN_WARMUP PROMPT OUTPUT_PATH LTX_E2E_SEEDS LTX_E2E_EXTRA_REPLAYS LTX_FRESH_PROMPTS
cd $OUT || exit 3
T=$O/models/tt_dit/tests/models/ltx/test_pipeline_ltx_distilled.py
{ echo "[t293] arm=$A host=$(hostname) build=$(git -C $W rev-parse --short=11 HEAD 2>/dev/null) py=$(cat $O/OVERLAY_COMMIT 2>/dev/null || git -C $O rev-parse --short=11 HEAD) test_md5=$(md5sum < $T | cut -c1-32) $(date -u '+%F %T') UTC"
  env | grep -E '^(LTX_|TT_|HF_|GEMMA|NUM_FRAMES|HEIGHT|WIDTH|FPS|SEED|RUN_|NO_PROMPT|PYTHONPATH)' | sort; } | tee run.log
for f in $W/ttnn/ttnn/_ttnn.so $LTX_CHECKPOINT $GEMMA_PATH $T ${TT_DIT_CACHE_DIR:-}; do
  [ -e $f ] || { echo "missing $f" | tee -a run.log; exit 3; }
done
T0=$(date +%s)
# pytest runs in its own process group; any exit or broker kill takes the whole group (no orphan holds the device).
export O T K
setsid bash -c 'python -u -m pytest -c $O/pytest.ini --rootdir=$O -sv -p no:cacheprovider --timeout=540 "$T::test_pipeline_distilled" -k $K 2>&1 | tee -a run.log; exit ${PIPESTATUS[0]}' &
PG=$!
trap 'kill -TERM -- -$PG 2>/dev/null; sleep 5; kill -KILL -- -$PG 2>/dev/null' EXIT
trap 'exit 143' TERM INT
wait $PG; rc=$?
echo "[t293] process wall $(( $(date +%s) - T0 )) s" | tee -a run.log
echo "T293_EXIT=$rc" | tee -a run.log
exit $rc
