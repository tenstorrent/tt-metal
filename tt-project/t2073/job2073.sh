#!/bin/bash
# Task 2073: one blx04 broker job = the sound arms of the HyperFlow-Flash first + last picture clip with a voice, from the
# start noise and inputs of blx04 job 432 (task ref2va, 6 forwards, 10 s = 243 frames, 1344x768, seed 42; one unsaved
# warm clip of seed 41 before the first clip, as job 432 had). From task 2069's job2069.sh.
#   job2073.sh <phase> <budget seconds> <tree commit, 12 digits>
# Phase sound1: control (no sound key set), level, ownlen, clamp, bind: drive2073.py sets each arm's keys around its request.
# A clip on disk is skipped, so a resend resumes. Exit 0 = the phase is complete, 7 = more to do (send again), 6 = failed.
set -uo pipefail
START=$(date +%s)
PHASE=${1:?phase}; BUDGET=${2:?budget}
[ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ] || { echo "job2073: budget 150..570, got $BUDGET"; exit 2; }
case $PHASE in
  sound1) ARMS=control,level,ownlen,clamp,bind;;   # the pair first (keys unset, then the level key), the cold-prone arm last
  voice1) ARMS=both,plain,first,last,nokf,plainboth; export T2073_RAW=0;;   # where the voice is lost: job 432's form first (sha check), then the supported form, one input at a time; no raw frames
  f8) ARMS=f8,f8nv,f8b,f8c; export T2073_RAW=0;;   # step 4: job 432's request at the card's 8 forwards, seed 42, its no-voice twin, seeds 43-44; no raw frames
  default1) ARMS=control;;   # the default path on a later head: keys unset, against job 432's control
  *) echo "job2073: unknown phase $PHASE"; exit 2;;
esac
Q=/home/smarton/fasth3/data/t2073; D=$Q/kit; O=$Q/out/$PHASE
PYBIN=/home/smarton/fasth3/tt-metal/python_env/bin; MP=/home/smarton/models/minimax-h3; F=/home/smarton/fasth3/data/flash
IN=/home/smarton/fasth3/data/flash-fl-voice-packet/fixture   # anchor-first.png, anchor-last.png, voice.wav, prompt-served.txt
V6=/home/smarton/fasth3/data/flash-fl-voice-packet/v6/dump/meta.json   # the first render's start-noise hashes
SHA=${3:?tree commit, 12 digits (the staged tree)}
# The tree of the task's commit (stage-tree.sh), the shared build of its key (fasth3-build --key 2e7c94ca15d4 =
# 91b739f8f40b, the build job2058.sh ran 0f426385c2fe on: the two commits differ in Python files only), and the weight
# cache job2058.sh used for our tree (it holds the Flash ref2va leaf of jobs 413-415; leaf writes are allowed as in
# job2058.sh, T2073_NO_LEAF=0: a leaf this tree lacked would be added there. T2073_NO_LEAF=1 refuses instead).
W=$Q/tree-$SHA; B=/home/smarton/fasth3/data/builds/91b739f8f40b; CACHE=/home/smarton/fasth3/data/t2058/dit_ours
DRV=$D/drive2073.py; ENVF=$D/env2073.yaml
for f in $W/pytest.ini $W/TREE_COMMIT $W/models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3_flash.py $B/build_Release/lib \
         $CACHE/minimax-h3 $DRV $ENVF $D/fasth3_ab.py $IN/anchor-first.png $IN/anchor-last.png $IN/voice.wav \
         $IN/prompt-served.txt $MP $F/fl2va_bf16 $F/ref2va_bf16; do
  [ -e $f ] || { echo "job2073: missing $f"; exit 3; }
done
JOB=${BROKER_JOB_TAG:-${TT_DEVICE_MCP_JOB_TAG:-nojob}}; JOB=${JOB%%-*}
source $PYBIN/activate
source /home/smarton/fasth3/data/t2029/unset.inc
unset MINIMAX_H3_SOL_ATTN MINIMAX_H3_SOL_TAU MINIMAX_H3_SOL_SINK MINIMAX_H3_SOL_PREFIX MINIMAX_H3_SOL_LENGTH_TENSOR \
  MINIMAX_H3_SOL_K_CHUNK MINIMAX_H3_SOL_KEEP_REFERENCE_DENSE MINIMAX_H3_DYNAMIC_LENGTH LTX_TRACED H3_SOL_DENSE_BLOCKS \
  TT_METAL_OPERATION_TIMEOUT_SECONDS MINIMAX_H3_AUDIO_T_SHARD TT_DIT_HOST_WEIGHT_CACHE MINIMAX_H3_WARMUP_SKIP_DECODE_WARM \
  MINIMAX_H3_DIT_FSDP MINIMAX_H3_FLASH_C2S MINIMAX_H3_FLASH_AUDIO_LEVEL MINIMAX_H3_FLASH_AUDIO_LIMIT \
  MINIMAX_H3_FLASH_VOICE_OWN_LENGTH MINIMAX_H3_FLASH_STEPS_JOB
export LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B PYTHONDONTWRITEBYTECODE=1 TMPDIR=$Q/tmp HF_HUB_OFFLINE=1
export PYTHONPATH=$W:$B/ttnn:$B/tools MINIMAX_H3_MODEL_PATH=$MP TT_DIT_CACHE_DIR=$CACHE MINIMAX_H3_FLASH_PATH=$F
# as served on the tip (job2058.sh's keys for our tree, arm ovd), the same for both arms
export MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=60
export MINIMAX_H3_AUDIO_T_SHARD=0 TT_DIT_HOST_WEIGHT_CACHE=1 MINIMAX_H3_LORA_STRENGTH=1.0 MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0
mkdir -p $Q/cwd $Q/tmp $O
rm -f $O/stop
[ -e $O/complete-$PHASE ] && { echo "job2073: $PHASE complete already"; exit 0; }
[ -e $O/failed-$PHASE ] && { echo "job2073: $PHASE failed earlier: $(head -c 300 $O/failed-$PHASE)"; exit 6; }
TRIES=$(( $(cat $O/tries-$PHASE 2>/dev/null || echo 0) + 1 )); echo $TRIES > $O/tries-$PHASE
MAXT=4; MAXTO=3
if [ $TRIES -gt $MAXT ] && [ ! -s $O/setup.jsonl ]; then
  echo "the pipeline was not built in $MAXT jobs of 570 s (cold weight or kernel build does not fit)" > $O/failed-$PHASE
  cat $O/failed-$PHASE; exit 6
fi
JDL=$((START + BUDGET - 30))
if [ -n "${BROKER_JOB_DEADLINE:-}" ] && [ $((BROKER_JOB_DEADLINE - 30)) -lt $JDL ]; then JDL=$((BROKER_JOB_DEADLINE - 30)); fi
trap 'touch $O/stop 2>/dev/null' TERM INT
aiclk() { echo "T2073 AICLK $1 $(cat /sys/class/tenstorrent/*/tt_aiclk 2>/dev/null | sort -n | sed -n '1p;$p' | tr '\n' ' ') load $(cut -d' ' -f1-3 /proc/loadavg) $(TZ=America/Los_Angeles date +%H:%M:%S) PST"; }
AICLK=$(aiclk "start $PHASE try $TRIES job $JOB"); echo "$AICLK"
left=$((JDL - $(date +%s)))
[ $left -ge 120 ] || { echo "job2073: only $left s left"; exit 7; }
RUNLOG=$O/run-$PHASE-$(TZ=America/Los_Angeles date +%m%d-%H%M%S).log
(
  cd $Q/cwd
  export T2073_OUT=$O T2073_IN=$IN T2073_ARMS=$ARMS T2073_FRAMES=243 T2073_SEED=42 T2073_WARM_SEED=41 T2073_JOB=$JOB
  export T2073_DEADLINE=$JDL T2073_STOP_FILE=$O/stop T2073_FLASH=$F T2073_TREE=$W T2073_ENV_YAML=$ENVF T2073_V6_META=$V6
  export T2073_NO_LEAF=0 T2073_AICLK="$AICLK"
  exec nice -n 5 timeout --foreground -k 10 $((left + 25)) $PYBIN/python -u -X faulthandler -m pytest -c $W/pytest.ini --rootdir=$W \
    -p conftest -sv -p no:cacheprovider $DRV -k test_t2073 --timeout=$((left + 20)) > $RUNLOG 2>&1
) &
PID=$!
wait $PID; rc=$?
[ -e $O/stop ] && { wait $PID; rc=$?; }
aiclk "end rc $rc"
grep -n -m 3 -E "Traceback|Error|FAILED|refus" $RUNLOG | cut -c1-300
grep -E "^T2073 " $RUNLOG | cut -c1-900 | tail -n 40
if [ -e $O/done ] && [ $rc = 0 ]; then
  n=0; want=0
  for a in ${ARMS//,/ }; do want=$((want + 1)); ls $O/$a-s4[234].json >/dev/null 2>&1 && ls $O/$a-s4[234].mp4 >/dev/null 2>&1 && n=$((n + 1)); done
  [ $n = $want ] && { echo "$JOB" > $O/complete-$PHASE; echo "job2073: $PHASE complete, $n clips"; exit 0; }
fi
echo "---- last 20 lines of $RUNLOG"; tail -n 20 $RUNLOG | cut -c1-400
if [ -e $O/stopped ] && [ $rc = 0 ]; then exit 7; fi
if grep -q -E "Failed: Timeout \(>" $RUNLOG; then   # a cold clip that did not fit (kernels now on disk): send again, at most 3 times
  TO=$(( $(cat $O/timeouts-$PHASE 2>/dev/null || echo 0) + 1 )); echo $TO > $O/timeouts-$PHASE
  [ $TO -lt $MAXTO ] && exit 7
  echo "$MAXTO jobs ran into the job's time limit inside one clip (a cold build does not fit in 570 s)" > $O/failed-$PHASE
  exit 6
fi
ERRS=$(( $(cat $O/errors-$PHASE 2>/dev/null || echo 0) + 1 )); echo $ERRS > $O/errors-$PHASE
if [ $ERRS -ge 2 ]; then
  { echo "two jobs ended with an error; first error line of the last:"; grep -n -m 1 -E "Traceback|Error|FAILED|refus" $RUNLOG | cut -c1-300; } > $O/failed-$PHASE
  exit 6
fi
exit 7
