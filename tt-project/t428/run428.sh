#!/bin/bash
# t428: the repo's standard LTX-2.3 e2e test (models/tt_dit/tests/models/ltx/test_pipeline_ltx_distilled.py::
# test_pipeline_distilled), unmodified, each arm's own copy, 8+3 (each tree's default), one arm per broker job.
#   main: origin/main 3ba039aee20   t48: ttp/t48-ltx25-integrated 1c5a2127400   pr: PR 60209 head 2981ef5d2a9
# LTX-2.3 22B distilled 1.1, bf16, 1088x1920, 145 frames, seed 10, 4x8 ring nl2 fsdp0
#   (main/pr id 4x8sp1tp0nl2_ring_is_fsdp0 = t48 id bh_4x8sp1tp0_ring); TT_DIT_CACHE_DIR unset, RUN_VBENCH=0 RUN_CLIP=0.
# Usage: run428.sh <main|t48|pr> <fill|timed> [tag]. fill = cold run that fills the arm's JIT cache (step 560 s);
# timed = warm run (step 400 s). A stall watchdog TERMs pytest's timeout when the log has not grown for 240 s.
# pytest output also goes to stdout: the broker kills a job with no stdout for 300 s (job 884).
# Everything stays in the broker's process group.
set -o pipefail
A=${1:?main|t48|pr}; M=${2:?fill|timed}; TAG=${3:-$M}; F=/var/tmp/fasth3; D=$F/t428; OUT=$D/out_${A}_$TAG
use=$(df --output=pcent / | tail -1 | tr -dc 0-9); [ "$use" -le 88 ] || { echo "df / $use% > 88%"; exit 5; }
gb=$(timeout 30 du -sxBG $F 2>/dev/null | cut -f1 | tr -dc 0-9); [ "${gb:-0}" -le 450 ] || { echo "$F ${gb}G > 450G"; exit 5; }
case $A in
  main) WANT=3ba039aee20b946489dd863e5f04f808d072f8a9; ID=4x8sp1tp0nl2_ring_is_fsdp0;;
  pr)   WANT=2981ef5d2a9a41394689f68197d90e6ddea711c4; ID=4x8sp1tp0nl2_ring_is_fsdp0;;
  t48)  WANT=1c5a2127400ecf94c95c5dcf5f35e9307efa9ebf; ID=bh_4x8sp1tp0_ring;;
  *) echo "bad arm $A"; exit 2;;
esac
case $M in fill) LIM=560; PTO=540;; timed) LIM=400; PTO=390;; *) echo "bad mode $M"; exit 2;; esac
W=$D/$A
rm -rf $OUT; mkdir -p $OUT $D/tmp
export HOME=$F/home XDG_CACHE_HOME=$F/home/.cache TMPDIR=$D/tmp TORCH_HOME=$F/home/.cache/torch HF_HOME=/home/sulphur/hf
source $F/t48/python_env/bin/activate
export TT_METAL_HOME=$W PYTHONPATH=$W:$W/ttnn:$W/tools HF_HUB_OFFLINE=1 TT_METAL_CACHE=$D/jit-$A
export LTX_CHECKPOINT=$F/models/ltx-checkpoints/ltx-2.3-22b-distilled-1.1.safetensors
export GEMMA_PATH=$F/models/gemma-3-12b-it-qat-q4_0-unquantized
export RUN_VBENCH=0 RUN_CLIP=0 LTX_OUT_DIR=$OUT
unset TT_DIT_CACHE_DIR LTX_FUSE_GATE_ON_DEVICE LTX_QUANT LTX_QUANT_ACTIVATIONS LTX_QUALITY LTX_FAST LTX_S1_SIGMAS LTX_S2_SIGMAS \
  LTX_TRACED LTX_VERSION LTX_ITER_ENV NO_PROMPT SEED RUN_WARMUP PROMPT OUTPUT_PATH LTX_E2E_SEEDS LTX_E2E_EXTRA_REPLAYS LTX_FRESH_PROMPTS
cd $OUT || exit 3
T=$W/models/tt_dit/tests/models/ltx/test_pipeline_ltx_distilled.py
HEAD=$(git -C $W rev-parse HEAD 2>/dev/null)
{ echo "[t428] arm=$A mode=$M host=$(hostname) commit=$HEAD dirty=$(git -C $W status --porcelain -uno | wc -l) test_md5=$(md5sum < $T | cut -c1-32) $(date -u '+%F %T') UTC"
  echo "[t428] cmd: python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider --timeout=$PTO $T::test_pipeline_distilled -k $ID"
  env | grep -E '^(LTX_|TT_|HF_|GEMMA|NUM_FRAMES|HEIGHT|WIDTH|FPS|SEED|RUN_|NO_PROMPT|PYTHONPATH)' | sort; } | tee run.log
[ "$HEAD" = $WANT ] || { echo "wrong commit $HEAD != $WANT" | tee -a run.log; exit 3; }
[ ! -e $W/tmp/ltx_env_prewarm.yaml ] || { echo "local iter env present: $W/tmp/ltx_env_prewarm.yaml" | tee -a run.log; exit 3; }
for f in $W/ttnn/ttnn/_ttnn.so $LTX_CHECKPOINT $GEMMA_PATH $T; do
  [ -r $f ] || { echo "missing $f" | tee -a run.log; exit 3; }
done
T0=$(date +%s)
timeout --foreground -k 10 $LIM python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider --timeout=$PTO \
  "$T::test_pipeline_distilled" -k $ID > >(tee -a run.log) 2>&1 & TP=$!
# Stall watchdog: TERM the timeout (it forwards to pytest, KILL 10 s later) when run.log has not grown for 240 s.
( last=-1; idle=0
  while sleep 15; do
    sz=$(stat -c %s run.log 2>/dev/null || echo 0)
    if [ "$sz" = "$last" ]; then idle=$((idle + 15)); else idle=0; last=$sz; fi
    if [ $idle -ge 240 ]; then echo "T428_STALL no log output for 240 s" >> run.log; kill -TERM $TP; exit 0; fi
  done ) & WD=$!
trap 'kill $WD $TP 2>/dev/null' EXIT
wait $TP; rc=$?
kill $WD 2>/dev/null
echo "[t428] process wall $(( $(date +%s) - T0 )) s" | tee -a run.log
echo "[t428] aiclk clamp lines: $(grep -c 'AICLK failed to settle' run.log)" | tee -a run.log
md5sum *.mp4 2>/dev/null | tee -a run.log
echo "T428_EXIT=$rc" | tee -a run.log
exit $rc
