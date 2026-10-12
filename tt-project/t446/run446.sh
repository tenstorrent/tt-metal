#!/bin/bash
# t446: the repo's standard LTX-2.3 e2e test (models/tt_dit/tests/models/ltx/test_pipeline_ltx_distilled.py::
# test_pipeline_distilled -k 4x8sp1tp0nl2_ring_is_fsdp0), unmodified, on PR 60209 head 2981ef5d2a9, 8+3, 1088x1920,
# 145 frames. One arm per broker job: off = LTX_YUV_EXPORT=0 (float bf16 readback, host rgb24 -> yuv420p),
# on = LTX_YUV_EXPORT=1 (on-device rgb_to_yuv, uint8 yuv420p readback).
# Usage: run446.sh <off|on> <fill|timed> <tag>.
#   fill  = cold run that fills the JIT cache (3 gens, RUN_VBENCH=0, normal export; step 560 s).
#   timed = warm run (step 400 s): SEED=0 RUN_VBENCH=1 VBENCH_EXPORT_DIR make the test render gen #2 (replay prompt,
#           seed 0) and seeds 1-4 as warm replays (_1001.._1004) and export the bundle without scoring. T446_LOSSLESS=1
#           (hook/sitecustomize.py) makes every mp4 lossless (x264 qp 0) so its frames are the pre-encode yuv420p.
# A stall watchdog TERMs pytest's timeout when the log has not grown for 240 s (fill) or 120 s (timed). Output also goes to stdout (the
# broker reaps a job with no stdout for 300 s). Everything stays in the broker's process group.
set -o pipefail
A=${1:?off|on}; M=${2:?fill|timed}; TAG=${3:-$A-$M}; F=/var/tmp/fasth3; D=$F/t446; W=$D/pr; OUT=$D/out_$TAG
WANT=2981ef5d2a9a41394689f68197d90e6ddea711c4; ID=4x8sp1tp0nl2_ring_is_fsdp0
use=$(df --output=pcent / | tail -1 | tr -dc 0-9); [ "$use" -le 88 ] || { echo "df / $use% > 88%"; exit 5; }
gb=$(timeout 30 du -sxBG $F 2>/dev/null | cut -f1 | tr -dc 0-9); [ "${gb:-0}" -le 445 ] || { echo "$F ${gb}G > 445G"; exit 5; }
case $A in off) YUV=0;; on) YUV=1;; *) echo "bad arm $A"; exit 2;; esac
case $M in fill) LIM=560; PTO=540; IDLE=240;; timed) LIM=400; PTO=390; IDLE=120;; *) echo "bad mode $M"; exit 2;; esac
rm -rf $OUT; mkdir -p $OUT $D/tmp
export HOME=$F/home XDG_CACHE_HOME=$F/home/.cache TMPDIR=$D/tmp TORCH_HOME=$F/home/.cache/torch HF_HOME=/home/sulphur/hf
source $F/t48/python_env/bin/activate
export TT_METAL_HOME=$W PYTHONPATH=$D/hook:$W:$W/ttnn:$W/tools HF_HUB_OFFLINE=1 TT_METAL_CACHE=$D/jit-pr
export LTX_CHECKPOINT=$F/models/ltx-checkpoints/ltx-2.3-22b-distilled-1.1.safetensors
export GEMMA_PATH=$F/models/gemma-3-12b-it-qat-q4_0-unquantized
unset TT_DIT_CACHE_DIR LTX_FUSE_GATE_ON_DEVICE LTX_QUANT LTX_QUANT_ACTIVATIONS LTX_QUALITY LTX_FAST LTX_S1_SIGMAS LTX_S2_SIGMAS \
  LTX_TRACED LTX_VERSION DISABLE_FABRIC_AGMM LTX_ITER_ENV NO_PROMPT SEED RUN_WARMUP PROMPT OUTPUT_PATH LTX_E2E_SEEDS \
  LTX_E2E_EXTRA_REPLAYS LTX_FRESH_PROMPTS VBENCH_SEEDS VBENCH_TEMPORAL_WIDTH VBENCH_EXPORT_DIR PROMPT_STEADY_STATE NUM_FRAMES \
  HEIGHT WIDTH FPS LTX_I2V_IMAGE T446_LOSSLESS T446_YUV_NARROW
export LTX_YUV_EXPORT=$YUV RUN_CLIP=0 LTX_OUT_DIR=$OUT
[ $A = on ] && export T446_YUV_NARROW=1
if [ $M = timed ]; then export RUN_VBENCH=1 SEED=0 VBENCH_EXPORT_DIR=$OUT/vbench T446_LOSSLESS=1; else export RUN_VBENCH=0; fi
cd $OUT || exit 3
T=$W/models/tt_dit/tests/models/ltx/test_pipeline_ltx_distilled.py
HEAD=$(git -C $W rev-parse HEAD 2>/dev/null)
{ echo "[t446] arm=$A mode=$M host=$(hostname) commit=$HEAD dirty=$(git -C $W status --porcelain -uno | wc -l) test_md5=$(md5sum < $T | cut -c1-32) $(date -u '+%F %T') UTC"
  echo "[t446] cmd: python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider --timeout=$PTO $T::test_pipeline_distilled -k $ID"
  env | grep -E '^(T446_|VBENCH_|LTX_|TT_|HF_|GEMMA|NUM_FRAMES|HEIGHT|WIDTH|FPS|SEED|RUN_|NO_PROMPT|PYTHONPATH)' | sort; } | tee run.log
[ "$HEAD" = $WANT ] || { echo "wrong commit $HEAD != $WANT" | tee -a run.log; exit 3; }
for f in $W/ttnn/ttnn/_ttnn.so $LTX_CHECKPOINT $GEMMA_PATH $T $D/hook/sitecustomize.py; do
  [ -r $f ] || { echo "missing $f" | tee -a run.log; exit 3; }
done
T0=$(date +%s)
timeout --foreground -k 10 $LIM python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider --timeout=$PTO \
  "$T::test_pipeline_distilled" -k $ID > >(tee -a run.log) 2>&1 & TP=$!
( last=-1; idle=0
  while sleep 15; do
    sz=$(stat -c %s run.log 2>/dev/null || echo 0)
    if [ "$sz" = "$last" ]; then idle=$((idle + 15)); else idle=0; last=$sz; fi
    if [ $idle -ge $IDLE ]; then echo "T446_STALL no log output for $IDLE s" >> run.log; kill -TERM $TP; exit 0; fi
  done ) & WD=$!
trap 'kill $WD $TP 2>/dev/null' EXIT
wait $TP; rc=$?
kill $WD 2>/dev/null
sleep 2
echo "[t446] process wall $(( $(date +%s) - T0 )) s" | tee -a run.log
echo "[t446] aiclk clamp lines: $(grep -c 'AICLK failed to settle' run.log)" | tee -a run.log
md5sum *.mp4 2>/dev/null | tee -a run.log
ls -l *.mp4 2>/dev/null | tee -a run.log
# Keep only the 5 seed clips (_2 = seed 0, _1001.._1004 = seeds 1-4); gens #0/#1 and the bundle copy are not needed.
rm -rf $OUT/vbench $OUT/ltx_av_fast_1920x1088_0.mp4 $OUT/ltx_av_fast_1920x1088_1.mp4
[ $M = timed ] || rm -f $OUT/*.mp4
echo "T446_EXIT=$rc" | tee -a run.log
exit $rc
