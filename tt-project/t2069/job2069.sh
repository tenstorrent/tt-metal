#!/bin/bash
# Task 2069: one blx04 broker job = both arms of the C2S pair on HyperFlow-Flash, first + last picture with a voice
# (task ref2va, 6 forwards, 10 s = 243 frames, 1344x768, seed 42; per arm an unsaved warm clip of seed 41 first).
#   job2069.sh <phase> <budget seconds> <tree commit, 12 digits>
# Phase coarse1: arm control (MINIMAX_H3_FLASH_C2S not set), then arm coarse (the driver sets MINIMAX_H3_FLASH_C2S=coarse
# around that arm's requests only), one model load. From tt-project/t2058/job2058.sh (arm ovd: ours, as served).
# A clip on disk is skipped, so a resend resumes. Exit 0 = the phase is complete, 7 = more to do (send again), 6 = failed.
set -uo pipefail
START=$(date +%s)
PHASE=${1:?phase}; BUDGET=${2:?budget}
[ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ] || { echo "job2069: budget 150..570, got $BUDGET"; exit 2; }
case $PHASE in
  coarse1) ARMS=control,coarse;;
  full1) ARMS=full,control;;   # the new arm first: a failure of it shows before the control's two minutes
  # mode full under tt-metal's streaming profiler (the 12:55 PST update): the clips stop at the audio section's start
  profprime) ARMS=fullprof; FIFO=1;;   # fills the profiled kernels' cache ($Q/jit_prof); no op table
  prof1) ARMS=fullprof; FIFO=32;;      # the op table of the newest forwards, written when the device closes
  # step 3: 10 requests of each arm at once (the control block first, then mode full), both arms in one job
  batch1) ARMS=control,full; BATCH=10;;
  # step 2d: the sound-hold key (arm hold = mode full + MINIMAX_H3_FLASH_C2S_SOUND_HOLD=1), the new arm first, seeds 42-44
  hold1) ARMS=hold,full,control; SEEDS=42,43,44;;
  *) echo "job2069: unknown phase $PHASE"; exit 2;;
esac
Q=/home/smarton/fasth3/data/t2069; D=$Q/kit; O=$Q/out/$PHASE
PYBIN=/home/smarton/fasth3/tt-metal/python_env/bin; MP=/home/smarton/models/minimax-h3; F=/home/smarton/fasth3/data/flash
IN=/home/smarton/fasth3/data/flash-fl-voice-packet/fixture   # anchor-first.png, anchor-last.png, voice.wav, prompt-served.txt
V6=/home/smarton/fasth3/data/flash-fl-voice-packet/v6/dump/meta.json   # the first render's start-noise hashes
SHA=${3:?tree commit, 12 digits (chain2069.sh passes it)}
# The tree of the task's commit (stage-tree.sh), the shared build of its key (fasth3-build --key 2e7c94ca15d4 =
# 91b739f8f40b, the build job2058.sh ran 0f426385c2fe on: the two commits differ in Python files only), and the weight
# cache job2058.sh used for our tree (it holds the Flash ref2va leaf of jobs 413-415; leaf writes are allowed as in
# job2058.sh, T2069_NO_LEAF=0: a leaf this tree lacked would be added there. T2069_NO_LEAF=1 refuses instead).
W=$Q/tree-$SHA; B=/home/smarton/fasth3/data/builds/91b739f8f40b; CACHE=/home/smarton/fasth3/data/t2058/dit_ours
DRV=$D/drive2069.py; ENVF=$D/env2069.yaml
for f in $W/pytest.ini $W/TREE_COMMIT $W/models/tt_dit/pipelines/minimax_h3/c2s_minimax_h3.py $B/build_Release/lib \
         $CACHE/minimax-h3 $DRV $ENVF $D/fasth3_ab.py $IN/anchor-first.png $IN/anchor-last.png $IN/voice.wav \
         $IN/prompt-served.txt $MP $F/fl2va_bf16 $F/ref2va_bf16; do
  [ -e $f ] || { echo "job2069: missing $f"; exit 3; }
done
JOB=${BROKER_JOB_TAG:-${TT_DEVICE_MCP_JOB_TAG:-nojob}}; JOB=${JOB%%-*}
source $PYBIN/activate
source /home/smarton/fasth3/data/t2029/unset.inc
unset MINIMAX_H3_SOL_ATTN MINIMAX_H3_SOL_TAU MINIMAX_H3_SOL_SINK MINIMAX_H3_SOL_PREFIX MINIMAX_H3_SOL_LENGTH_TENSOR \
  MINIMAX_H3_SOL_K_CHUNK MINIMAX_H3_SOL_KEEP_REFERENCE_DENSE MINIMAX_H3_DYNAMIC_LENGTH LTX_TRACED H3_SOL_DENSE_BLOCKS \
  TT_METAL_OPERATION_TIMEOUT_SECONDS MINIMAX_H3_AUDIO_T_SHARD TT_DIT_HOST_WEIGHT_CACHE MINIMAX_H3_WARMUP_SKIP_DECODE_WARM \
  MINIMAX_H3_DIT_FSDP MINIMAX_H3_FLASH_C2S MINIMAX_H3_FLASH_C2S_SOUND_HOLD
export LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B PYTHONDONTWRITEBYTECODE=1 TMPDIR=$Q/tmp HF_HUB_OFFLINE=1
export PYTHONPATH=$W:$B/ttnn:$B/tools MINIMAX_H3_MODEL_PATH=$MP TT_DIT_CACHE_DIR=$CACHE MINIMAX_H3_FLASH_PATH=$F
# as served on the tip (job2058.sh's keys for our tree, arm ovd), the same for both arms
export MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=60
export MINIMAX_H3_AUDIO_T_SHARD=0 TT_DIT_HOST_WEIGHT_CACHE=1 MINIMAX_H3_LORA_STRENGTH=1.0 MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0
mkdir -p $Q/cwd $Q/tmp $O
rm -f $O/stop
PEX=()
if [ -n "${FIFO:-}" ]; then
  [ -e $D/prof2069.py ] || { echo "job2069: missing $D/prof2069.py"; exit 3; }
  CLOSE_S=$((5 * FIFO + 30)); JIT=$Q/jit_prof; mkdir -p $JIT
  PEX=(TT_METAL_STREAMING_PROFILER=1 TT_METAL_STREAMING_PROFILER_FIFO_MB=$FIFO TT_METAL_CACHE=$JIT
    T2069_PROF=$D/prof2069.py T2069_PROF_STOP=audio T2069_PROF_CLOSE=$CLOSE_S)
  [ $PHASE = prof1 ] && PEX+=(TT_METAL_STREAMING_PROFILER_OPS_CSV=$O/ops.$JOB.csv)
  [ -e $O/complete-$PHASE ] || rm -f $O/fullprof-s42.json   # a job sent again renders its profiled clips again
  echo "job2069: profiler FIFO $FIFO MiB, close $CLOSE_S s, jit ${JIT##*/} ($(ls $JIT 2>/dev/null | wc -l) entries)"
fi
# a batch job sent again runs both arms again (one job holds both arms)
[ -n "${BATCH:-}" ] && [ ! -e $O/complete-$PHASE ] && rm -f $O/control-s42.json $O/full-s42.json
[ -e $O/complete-$PHASE ] && { echo "job2069: $PHASE complete already"; exit 0; }
[ -e $O/failed-$PHASE ] && { echo "job2069: $PHASE failed earlier: $(head -c 300 $O/failed-$PHASE)"; exit 6; }
TRIES=$(( $(cat $O/tries-$PHASE 2>/dev/null || echo 0) + 1 )); echo $TRIES > $O/tries-$PHASE
MAXT=4; MAXTO=3
if [ $TRIES -gt $MAXT ] && [ ! -s $O/setup.jsonl ]; then
  echo "the pipeline was not built in $MAXT jobs of 570 s (cold weight or kernel build does not fit)" > $O/failed-$PHASE
  cat $O/failed-$PHASE; exit 6
fi
JDL=$((START + BUDGET - 30))
if [ -n "${BROKER_JOB_DEADLINE:-}" ] && [ $((BROKER_JOB_DEADLINE - 30)) -lt $JDL ]; then JDL=$((BROKER_JOB_DEADLINE - 30)); fi
trap 'touch $O/stop 2>/dev/null' TERM INT
aiclk() { echo "T2069 AICLK $1 $(cat /sys/class/tenstorrent/*/tt_aiclk 2>/dev/null | sort -n | sed -n '1p;$p' | tr '\n' ' ') load $(cut -d' ' -f1-3 /proc/loadavg) $(TZ=America/Los_Angeles date +%H:%M:%S) PST"; }
AICLK=$(aiclk "start $PHASE try $TRIES job $JOB"); echo "$AICLK"
left=$((JDL - $(date +%s)))
[ $left -ge 120 ] || { echo "job2069: only $left s left"; exit 7; }
RUNLOG=$O/run-$PHASE-$(TZ=America/Los_Angeles date +%m%d-%H%M%S).log
(
  cd $Q/cwd
  [ -n "${BATCH:-}" ] && export T2069_BATCH=$BATCH T2069_BATCH_REF=$Q/out/full1
  export T2069_OUT=$O T2069_IN=$IN T2069_ARMS=$ARMS T2069_FRAMES=243 T2069_SEED=42 T2069_WARM_SEED=41 T2069_JOB=$JOB T2069_SEEDS=${SEEDS:-42}
  export T2069_DEADLINE=$JDL T2069_STOP_FILE=$O/stop T2069_FLASH=$F T2069_TREE=$W T2069_ENV_YAML=$ENVF T2069_V6_META=$V6
  export T2069_NO_LEAF=0 T2069_AICLK="$AICLK"
  [ ${#PEX[@]} -gt 0 ] && export "${PEX[@]}"
  exec nice -n 5 timeout --foreground -k 10 $((left + 25)) $PYBIN/python -u -X faulthandler -m pytest -c $W/pytest.ini --rootdir=$W \
    -p conftest -sv -p no:cacheprovider $DRV -k test_t2069 --timeout=$((left + 20)) > $RUNLOG 2>&1
) &
PID=$!
wait $PID; rc=$?
[ -e $O/stop ] && { wait $PID; rc=$?; }
aiclk "end rc $rc"
grep -n -m 3 -E "Traceback|Error|FAILED|refus" $RUNLOG | cut -c1-300
grep -E "^T2069 " $RUNLOG | cut -c1-900 | tail -n 40
if [ -e $O/done ] && [ $rc = 0 ] && [ -n "${FIFO:-}" ]; then
  ok=1; [ -e $O/fullprof-s42.json ] || ok=0
  [ $PHASE = prof1 ] && { [ -s $O/ops.$JOB.csv ] || ok=0; }
  ls -l $O/ops.$JOB.csv $O/prof.$JOB.*.json 2>/dev/null
  [ $ok = 1 ] && { echo "$JOB" > $O/complete-$PHASE; echo "job2069: $PHASE complete"; exit 0; }
elif [ -e $O/done ] && [ $rc = 0 ] && [ -n "${BATCH:-}" ]; then
  n=$(grep -c '"row": "batch", "arm": "[a-z]*", "job": "'$JOB'"' $O/results.jsonl)
  [ "$n" = 2 ] && { echo "$JOB" > $O/complete-$PHASE; echo "job2069: $PHASE complete, $n batch rows"; exit 0; }
elif [ -e $O/done ] && [ $rc = 0 ]; then
  n=0; want=0
  for a in ${ARMS//,/ }; do for s in ${SEEDS:-42}; do s=${s//,/ }; for x in $s; do
    want=$((want + 1)); [ -e $O/$a-s$x.json ] && [ -s $O/$a-s$x.mp4 ] && n=$((n + 1)); done; done; done
  [ $n = $want ] && { echo "$JOB" > $O/complete-$PHASE; echo "job2069: $PHASE complete, $n clips"; exit 0; }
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
