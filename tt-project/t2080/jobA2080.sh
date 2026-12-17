#!/bin/bash
# Task 2080, job A: one blx04 broker job = job 432's request (hedgehog first + last picture, 243 frames, 1344x768, 24 fps)
# on another model, raw frames kept. From task 2073's job2073.sh.
#   jobA2080.sh <hf|lx> <budget seconds 150..570>
#   hf: HyperFlow 8 forwards as served (Turbo pipeline, task ref2va, shifts 12/3, fsdp on; task 1785's form), first +
#       last picture + voice.wav, seeds 42, 43, 44: frames/hf8-s<seed>.yuv, sound/hf8-s<seed>-raw.wav, rows.jsonl
#   lx: LightX2V 4 forwards as served (Turbo pipeline, task t2va, adapter fl2v v1.3), first + last picture, no voice,
#       seed 42: frames/lx4-s42.yuv, rows.jsonl
# A clip on disk is skipped, so a resend resumes. The weight cache is the task's own (links to task 2058's leaves):
# a leaf this form lacks is built there, tensor by tensor, and a resend goes on with the build.
# Exit 0 = the phase is complete, 7 = more to do (send again), 6 = failed, 3 = a file is missing, 2 = usage.
set -uo pipefail
START=$(date +%s)
PHASE=${1:?phase hf or lx}; BUDGET=${2:?budget}
[ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ] || { echo "jobA2080: budget 150..570, got $BUDGET"; exit 2; }
AD=/home/smarton/models/lightx2v-h3-turbo
case $PHASE in
  hf) SEEDS=42,43,44; ADAPTER=$AD/minimax_h3_hyperflow_8step_v1.0.safetensors; PRE=hf8;;
  lx) SEEDS=42; ADAPTER=$AD/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors; PRE=lx4;;
  *) echo "jobA2080: unknown phase $PHASE (hf or lx)"; exit 2;;
esac
Q=/home/smarton/fasth3/data/t2080; D=$Q/kit; O=$Q/out/$PHASE
PYBIN=/home/smarton/fasth3/tt-metal/python_env/bin; MP=/home/smarton/models/minimax-h3
IN=/home/smarton/fasth3/data/flash-fl-voice-packet/fixture   # anchor-first.png, anchor-last.png, voice.wav, prompt-served.txt
# Job 432's tree and its build; the task's own weight cache beside task 2058's (read only, linked leaf by leaf).
W=/home/smarton/fasth3/data/t2069/tree-2e7c94ca15d4; B=/home/smarton/fasth3/data/builds/91b739f8f40b
CACHE=$Q/dit_ours; SRC=/home/smarton/fasth3/data/t2058/dit_ours
DRV=$D/driveA2080.py; ENVF=$D/env2080.yaml
for f in $W/pytest.ini $W/TREE_COMMIT $W/models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3_turbo.py $B/build_Release/lib \
         $SRC/minimax-h3 $DRV $ENVF $IN/anchor-first.png $IN/anchor-last.png $IN/voice.wav $IN/prompt-served.txt \
         $MP/transformer $MP/transformer_ref $ADAPTER; do
  [ -e $f ] || { echo "jobA2080: missing $f"; exit 3; }
done
JOB=${BROKER_JOB_TAG:-${TT_DEVICE_MCP_JOB_TAG:-nojob}}; JOB=${JOB%%-*}
source $PYBIN/activate
source /home/smarton/fasth3/data/t2029/unset.inc
unset MINIMAX_H3_SOL_ATTN MINIMAX_H3_SOL_TAU MINIMAX_H3_SOL_SINK MINIMAX_H3_SOL_PREFIX MINIMAX_H3_SOL_LENGTH_TENSOR \
  MINIMAX_H3_SOL_K_CHUNK MINIMAX_H3_SOL_KEEP_REFERENCE_DENSE MINIMAX_H3_DYNAMIC_LENGTH LTX_TRACED H3_SOL_DENSE_BLOCKS \
  TT_METAL_OPERATION_TIMEOUT_SECONDS MINIMAX_H3_AUDIO_T_SHARD TT_DIT_HOST_WEIGHT_CACHE MINIMAX_H3_WARMUP_SKIP_DECODE_WARM \
  MINIMAX_H3_DIT_FSDP MINIMAX_H3_FLASH_C2S MINIMAX_H3_FLASH_AUDIO_LEVEL MINIMAX_H3_FLASH_AUDIO_LIMIT \
  MINIMAX_H3_FLASH_VOICE_OWN_LENGTH MINIMAX_H3_FLASH_STEPS_JOB MINIMAX_H3_FLASH_PATH MINIMAX_H3_LORA_PATH \
  MINIMAX_H3_LORA_STRENGTH MINIMAX_H3_VIDEO_SHIFT MINIMAX_H3_AUDIO_SHIFT MINIMAX_H3_PROMPT_KEYFRAMES H3_BUCKET_STEP \
  H3_TRANSFORMER_LAYOUT H3_TRANSFORMER_FILE MINIMAX_H3_LOWRES_STEPS H3_SOL_ATTN
export LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B PYTHONDONTWRITEBYTECODE=1 TMPDIR=$Q/tmp HF_HUB_OFFLINE=1
export PYTHONPATH=$W:$B/ttnn:$B/tools MINIMAX_H3_MODEL_PATH=$MP TT_DIT_CACHE_DIR=$CACHE
# as served (task 1900's r1900.sh and task 1785's job1785.sh): the same four keys for both models
export H3_SOL_ATTN=0 MINIMAX_H3_LOWRES_STEPS=0 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1
export MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=60
EAGER=0
if [ $PHASE = hf ]; then   # job1785.sh's hf ref cell: fsdp on for ref2va (as served), eager sound decode (its driver's setting)
  export MINIMAX_H3_DIT_FSDP=1
  EAGER=${T2080_AUDIO_EAGER:-1}
fi
mkdir -p $Q/cwd $Q/tmp $O $CACHE/minimax-h3
for d in $SRC/minimax-h3/*; do   # links to the leaves task 2058's cache has; nothing is written into that cache
  n=${d##*/}
  [ -e $CACHE/minimax-h3/$n ] || [ -L $CACHE/minimax-h3/$n ] || ln -s $d $CACHE/minimax-h3/$n
done
rm -f $O/stop
[ -e $O/complete-$PHASE ] && { echo "jobA2080: $PHASE complete already"; exit 0; }
[ -e $O/failed-$PHASE ] && { echo "jobA2080: $PHASE failed earlier: $(head -c 300 $O/failed-$PHASE)"; exit 6; }
TRIES=$(( $(cat $O/tries-$PHASE 2>/dev/null || echo 0) + 1 )); echo $TRIES > $O/tries-$PHASE
MAXT=6; MAXTO=3
if [ $TRIES -gt $MAXT ]; then
  echo "$PHASE was not complete after $MAXT jobs of 570 s (a cold weight or kernel build does not fit)" > $O/failed-$PHASE
  cat $O/failed-$PHASE; exit 6
fi
JDL=$((START + BUDGET - 30))
if [ -n "${BROKER_JOB_DEADLINE:-}" ] && [ $((BROKER_JOB_DEADLINE - 30)) -lt $JDL ]; then JDL=$((BROKER_JOB_DEADLINE - 30)); fi
trap 'touch $O/stop 2>/dev/null' TERM INT
aiclk() { echo "T2080 AICLK $1 $(cat /sys/class/tenstorrent/*/tt_aiclk 2>/dev/null | sort -n | sed -n '1p;$p' | tr '\n' ' ') load $(cut -d' ' -f1-3 /proc/loadavg) $(TZ=America/Los_Angeles date +%H:%M:%S) PST"; }
AICLK=$(aiclk "start $PHASE try $TRIES job $JOB"); echo "$AICLK"
left=$((JDL - $(date +%s)))
[ $left -ge 120 ] || { echo "jobA2080: only $left s left"; exit 7; }
RUNLOG=$O/run-$PHASE-$(TZ=America/Los_Angeles date +%m%d-%H%M%S).log
(
  cd $Q/cwd
  export T2080_MODEL=$PHASE T2080_OUT=$O T2080_IN=$IN T2080_SEEDS=$SEEDS T2080_FRAMES=243 T2080_JOB=$JOB
  export T2080_DEADLINE=$JDL T2080_STOP_FILE=$O/stop T2080_ADAPTER=$ADAPTER T2080_TREE=$W T2080_ENV_YAML=$ENVF
  export T2080_OWN=$Q T2080_AUDIO_EAGER=$EAGER T2080_AICLK="$AICLK"
  exec nice -n 5 timeout --foreground -k 10 $((left + 25)) $PYBIN/python -u -X faulthandler -m pytest -c $W/pytest.ini --rootdir=$W \
    -p conftest -sv -p no:cacheprovider $DRV -k test_a2080 --timeout=$((left + 20)) > $RUNLOG 2>&1
) &
PID=$!
wait $PID; rc=$?
[ -e $O/stop ] && { wait $PID; rc=$?; }
aiclk "end rc $rc"
grep -n -m 3 -E "Traceback|Error|FAILED|refus" $RUNLOG | cut -c1-300
grep -E "^T2080 " $RUNLOG | cut -c1-900 | tail -n 40
if [ -e $O/done ] && [ $rc = 0 ]; then
  n=0; want=0
  for s in ${SEEDS//,/ }; do
    want=$((want + 1)); ok=1
    [ -s $O/frames/$PRE-s$s.yuv ] || ok=0
    grep -q "\"name\": \"$PRE-s$s\"" $O/rows.jsonl 2>/dev/null || ok=0
    if [ $PHASE = hf ]; then [ -s $O/sound/$PRE-s$s-raw.wav ] || ok=0; fi
    n=$((n + ok))
  done
  [ $n = $want ] && { echo "$JOB" > $O/complete-$PHASE; echo "jobA2080: $PHASE complete, $n clips"; exit 0; }
fi
echo "---- last 20 lines of $RUNLOG"; tail -n 20 $RUNLOG | cut -c1-400
if [ -e $O/stopped ] && [ $rc = 0 ]; then exit 7; fi
if grep -q -E "Failed: Timeout \(>" $RUNLOG; then   # a cold clip or build that did not fit: send again, at most 3 times
  TO=$(( $(cat $O/timeouts-$PHASE 2>/dev/null || echo 0) + 1 )); echo $TO > $O/timeouts-$PHASE
  [ $TO -lt $MAXTO ] && exit 7
  echo "$MAXTO jobs ran into the job's time limit inside one clip or build (it does not fit in 570 s)" > $O/failed-$PHASE
  exit 6
fi
ERRS=$(( $(cat $O/errors-$PHASE 2>/dev/null || echo 0) + 1 )); echo $ERRS > $O/errors-$PHASE
if [ $ERRS -ge 2 ]; then
  { echo "two jobs ended with an error; first error line of the last:"; grep -n -m 1 -E "Traceback|Error|FAILED|refus" $RUNLOG | cut -c1-300; } > $O/failed-$PHASE
  exit 6
fi
exit 7
