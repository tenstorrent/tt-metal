#!/bin/bash
# t512 on blx01, PR 60209 head 2981ef5d2a9 + t512 commits (tree in want_tree), 4x8 mesh.
# Usage: run512.sh <unit|e2e> <tag>.
#   unit = models/tt_dit/tests/models/ltx/test_yuv_export_ltx.py (T=145 export vs 32-frame chunks: bytes + timing).
#   e2e  = the repo's standard LTX-2.3 e2e test, unmodified: test_pipeline_ltx_distilled.py::test_pipeline_distilled
#          -k 4x8sp1tp0nl2_ring_is_fsdp0, 8+3, 1088x1920, 145 frames, LTX_YUV_EXPORT unset (the new default, on),
#          SEED=0 RUN_VBENCH=0 RUN_CLIP=0. No hook: plain standard run, export path as the PR ships it.
# Stall watchdog TERMs the run when the log has not grown for IDLE s. Everything stays in the broker's process group.
set -o pipefail
M=${1:?unit|e2e}; TAG=${2:-$M}; F=/var/tmp/fasth3; D=$F/t512; W=$D/pr; OUT=$D/out_$TAG
ID=4x8sp1tp0nl2_ring_is_fsdp0
use=$(df --output=pcent / | tail -1 | tr -dc 0-9); [ "$use" -le 88 ] || { echo "df / $use% > 88%"; exit 5; }
gb=$(timeout 30 du -sxBG $F 2>/dev/null | cut -f1 | tr -dc 0-9); [ "${gb:-0}" -le 445 ] || { echo "$F ${gb}G > 445G"; exit 5; }
case $M in
  unit) LIM=560; IDLE=240; T=$W/models/tt_dit/tests/models/ltx/test_yuv_export_ltx.py; SEL="$T::test_yuv_export_matches_32_frame_chunks";;
  e2e) LIM=560; IDLE=240; T=$W/models/tt_dit/tests/models/ltx/test_pipeline_ltx_distilled.py; SEL="$T::test_pipeline_distilled -k $ID";;
  *) echo "bad mode $M"; exit 2;;
esac
PTO=$((LIM - 10))
rm -rf $OUT; mkdir -p $OUT $D/tmp
export HOME=$F/home XDG_CACHE_HOME=$F/home/.cache TMPDIR=$D/tmp TORCH_HOME=$F/home/.cache/torch HF_HOME=/home/sulphur/hf
source $F/t48/python_env/bin/activate
export TT_METAL_HOME=$W PYTHONPATH=$W:$W/ttnn:$W/tools HF_HUB_OFFLINE=1 TT_METAL_CACHE=$D/jit-pr
export LTX_CHECKPOINT=$F/models/ltx-checkpoints/ltx-2.3-22b-distilled-1.1.safetensors
export GEMMA_PATH=$F/models/gemma-3-12b-it-qat-q4_0-unquantized
unset TT_DIT_CACHE_DIR LTX_FUSE_GATE_ON_DEVICE LTX_QUANT LTX_QUANT_ACTIVATIONS LTX_QUALITY LTX_FAST LTX_S1_SIGMAS LTX_S2_SIGMAS \
  LTX_TRACED LTX_VERSION DISABLE_FABRIC_AGMM LTX_ITER_ENV NO_PROMPT SEED RUN_WARMUP PROMPT OUTPUT_PATH LTX_E2E_SEEDS \
  LTX_E2E_EXTRA_REPLAYS LTX_FRESH_PROMPTS VBENCH_SEEDS VBENCH_TEMPORAL_WIDTH VBENCH_EXPORT_DIR PROMPT_STEADY_STATE NUM_FRAMES \
  HEIGHT WIDTH FPS LTX_I2V_IMAGE T446_LOSSLESS T446_YUV_NARROW LTX_YUV_EXPORT
export RUN_CLIP=0 RUN_VBENCH=0 LTX_OUT_DIR=$OUT
[ $M = e2e ] && export SEED=0
cd $OUT || exit 3
TREE=$(git -C $W rev-parse HEAD^{tree} 2>/dev/null)
{ echo "[t512] mode=$M host=$(hostname) commit=$(git -C $W rev-parse HEAD) tree=$TREE dirty=$(git -C $W status --porcelain -uno | wc -l) $(date -u '+%F %T') UTC"
  git -C $W log --oneline -3
  echo "[t512] cmd: python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider --timeout=$PTO $SEL"
  env | grep -E '^(T446_|VBENCH_|LTX_|TT_|HF_|GEMMA|NUM_FRAMES|HEIGHT|WIDTH|FPS|SEED|RUN_|NO_PROMPT|PYTHONPATH)' | sort; } | tee run.log
[ "$TREE" = "$(cat $D/want_tree)" ] || { echo "wrong tree $TREE" | tee -a run.log; exit 3; }
for f in $W/ttnn/ttnn/_ttnn.so $LTX_CHECKPOINT $GEMMA_PATH $T; do
  [ -r $f ] || { echo "missing $f" | tee -a run.log; exit 3; }
done
T0=$(date +%s)
timeout --foreground -k 10 $LIM python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider --timeout=$PTO \
  $SEL > >(tee -a run.log) 2>&1 & TP=$!
( last=-1; idle=0
  while sleep 15; do
    sz=$(stat -c %s run.log 2>/dev/null || echo 0)
    if [ "$sz" = "$last" ]; then idle=$((idle + 15)); else idle=0; last=$sz; fi
    if [ $idle -ge $IDLE ]; then echo "T512_STALL no log output for $IDLE s" >> run.log; kill -TERM $TP; exit 0; fi
  done ) & WD=$!
trap 'kill $WD $TP 2>/dev/null' EXIT
wait $TP; rc=$?
kill $WD 2>/dev/null
sleep 2
echo "[t512] process wall $(( $(date +%s) - T0 )) s" | tee -a run.log
echo "[t512] aiclk clamp lines: $(grep -c 'AICLK failed to settle' run.log)" | tee -a run.log
md5sum *.mp4 2>/dev/null | tee -a run.log
rm -f $OUT/ltx_av_fast_1920x1088_0.mp4 $OUT/ltx_av_fast_1920x1088_1.mp4
echo "T512_EXIT=$rc" | tee -a run.log
exit $rc
