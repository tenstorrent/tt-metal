#!/bin/bash
# t444: 5-seed quality check of LTX-2.3 8+3 full bf8 vs bf16 (main 3ba039aee20, #435's tree, JIT dir and arms).
# One arm per job: SEED=0 and RUN_VBENCH=1 with VBENCH_EXPORT_DIR make the unmodified test render gen #2 (replay
# prompt, seed 0) plus seeds 1-4 as warm replays (_1001.._1004.mp4) and copy them into a bundle; VBench itself is
# scored on g15blx02, off the device. RUN_CLIP=0. Outputs under /var/tmp/fasth3/t444.
# Usage: run444.sh main fill <tag> <bf16|bf16nf|bf8nf|...>.
set -o pipefail
A=${1:?main}; M=${2:?fill|timed}; TAG=${3:-$M}; Q=${4:-all_bf8_lofi}; F=/var/tmp/fasth3; D=$F/t444; OUT=$D/out_${A}_$TAG
use=$(df --output=pcent / | tail -1 | tr -dc 0-9); [ "$use" -le 88 ] || { echo "df / $use% > 88%"; exit 5; }
gb=$(timeout 30 du -sxBG $F | cut -f1 | tr -dc 0-9); [ "${gb:-0}" -le 450 ] || { echo "$F ${gb}G > 450G"; exit 5; }
case $A in
  main) WANT=3ba039aee20b946489dd863e5f04f808d072f8a9; ID=4x8sp1tp0nl2_ring_is_fsdp0;;
  *) echo "bad arm $A"; exit 2;;
esac
case $M in fill) LIM=560; PTO=540;; timed) LIM=400; PTO=390;; *) echo "bad mode $M"; exit 2;; esac
W=$F/t428/$A
rm -rf $OUT; mkdir -p $OUT $D/tmp
export HOME=$F/home XDG_CACHE_HOME=$F/home/.cache TMPDIR=$D/tmp TORCH_HOME=$F/home/.cache/torch HF_HOME=/home/sulphur/hf
source $F/t48/python_env/bin/activate
export TT_METAL_HOME=$W PYTHONPATH=$W:$W/ttnn:$W/tools HF_HUB_OFFLINE=1 TT_METAL_CACHE=$F/t428/jit-$A
export LTX_CHECKPOINT=$F/models/ltx-checkpoints/ltx-2.3-22b-distilled-1.1.safetensors
export GEMMA_PATH=$F/models/gemma-3-12b-it-qat-q4_0-unquantized
unset TT_DIT_CACHE_DIR LTX_FUSE_GATE_ON_DEVICE LTX_QUANT LTX_QUANT_ACTIVATIONS LTX_QUALITY LTX_FAST LTX_S1_SIGMAS LTX_S2_SIGMAS \
  LTX_TRACED LTX_VERSION DISABLE_FABRIC_AGMM LTX_ITER_ENV NO_PROMPT SEED RUN_WARMUP PROMPT OUTPUT_PATH LTX_E2E_SEEDS LTX_E2E_EXTRA_REPLAYS LTX_FRESH_PROMPTS \
  VBENCH_SEEDS VBENCH_TEMPORAL_WIDTH PROMPT_STEADY_STATE NUM_FRAMES HEIGHT WIDTH FPS LTX_I2V_IMAGE
export RUN_VBENCH=1 RUN_CLIP=0 LTX_OUT_DIR=$OUT SEED=0 VBENCH_EXPORT_DIR=$OUT/vbench
# bf8w = PR 50361's weight-only variant (bf8 weights + LoFi, bf16 activations): main's full tier crashes (job 895).
# *nf = DISABLE_FABRIC_AGMM=1: to_out leaves the strided AG-matmul, which ignores the bf16 output pin, so the
# full bf8 tier can run; bf16nf is its matched 16-bit arm.
case $Q in
  bf16) ;;
  bf8w) export LTX_QUANT=all_bf8_lofi LTX_QUANT_ACTIVATIONS=0;;
  bf16nf) export DISABLE_FABRIC_AGMM=1;;
  bf8nf) export LTX_QUANT=all_bf8_lofi DISABLE_FABRIC_AGMM=1;;
  *) export LTX_QUANT=$Q;;
esac
cd $OUT || exit 3
T=$W/models/tt_dit/tests/models/ltx/test_pipeline_ltx_distilled.py
HEAD=$(git -C $W rev-parse HEAD 2>/dev/null)
{ echo "[t444] arm=$A mode=$M host=$(hostname) commit=$HEAD dirty=$(git -C $W status --porcelain -uno | wc -l) test_md5=$(md5sum < $T | cut -c1-32) $(date -u '+%F %T') UTC"
  echo "[t444] cmd: python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider --timeout=$PTO $T::test_pipeline_distilled -k $ID"
  env | grep -E '^(VBENCH_|DISABLE_|LTX_|TT_|HF_|GEMMA|NUM_FRAMES|HEIGHT|WIDTH|FPS|SEED|RUN_|NO_PROMPT|PYTHONPATH)' | sort; } | tee run.log
[ "$HEAD" = $WANT ] || { echo "wrong commit $HEAD != $WANT" | tee -a run.log; exit 3; }
[ ! -e $W/tmp/ltx_env_prewarm.yaml ] || { echo "local iter env present: $W/tmp/ltx_env_prewarm.yaml" | tee -a run.log; exit 3; }
for f in $W/ttnn/ttnn/_ttnn.so $LTX_CHECKPOINT $GEMMA_PATH $T; do
  [ -r $f ] || { echo "missing $f" | tee -a run.log; exit 3; }
done
T0=$(date +%s)
timeout --foreground -k 10 $LIM python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider --timeout=$PTO \
  "$T::test_pipeline_distilled" -k $ID > >(tee -a run.log) 2>&1 & TP=$!
# Output goes to stdout too: the broker reaps a job as hung after 300 s with no stdout (t428 job 884 died so).
# Stall watchdog: TERM the timeout (it forwards to pytest, KILL 10 s later) when run.log has not grown for 90 s.
( last=-1; idle=0
  while sleep 15; do
    sz=$(stat -c %s run.log 2>/dev/null || echo 0)
    if [ "$sz" = "$last" ]; then idle=$((idle + 15)); else idle=0; last=$sz; fi
    if [ $idle -ge 90 ]; then echo "T444_STALL no log output for 90 s" >> run.log; kill -TERM $TP; exit 0; fi
  done ) & WD=$!
trap 'kill $WD $TP 2>/dev/null' EXIT
wait $TP; rc=$?
kill $WD 2>/dev/null
sleep 2
echo "[t444] process wall $(( $(date +%s) - T0 )) s" | tee -a run.log
echo "[t444] aiclk clamp lines: $(grep -c 'AICLK failed to settle' run.log)" | tee -a run.log
md5sum *.mp4 2>/dev/null | tee -a run.log
echo "T444_EXIT=$rc" | tee -a run.log
exit $rc
