#!/bin/bash
# Task 2091, Flash job (kit of task 2089): job2091.sh <name> <budget seconds 150..570> <clips arm:seed,...>
# One blx04 broker job = HyperFlow-Flash clips (task ref2va, ref2va_bf16, 6 forwards, dense, 243 frames, 1344x768) of
# driveS2089.py's arms: J = job 432's request, K = task 1785's, P / L / V / E = job 432's with only the prompt / the
# voice level / the voice file / the two pictures swapped, Kp / Kl / Ke = task 1785's with one input swapped back.
# One unsaved warm clip of job 432's request (seed 41) before the process's first clip, as job 432 had.
# From task 2080's job B script (phase b): the tree, build, weight cache and keys are job 432's.
# Per clip: frames/flash-twin-<arm>-s<seed>.yuv, sound/flash-twin-<arm>-s<seed>-raw.wav, a row in rows.jsonl.
# A clip whose row is in rows.jsonl is skipped, so a resend resumes.
# Exit 0 = complete, 7 = more to do (send again), 6 = failed, 3 = a file is missing, 2 = usage.
set -uo pipefail
START=$(date +%s)
PHASE=${1:?name of the job folder}; BUDGET=${2:?budget}; CLIPS=${3:?clips arm:seed,...}
[ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ] || { echo "job2091: budget 150..570, got $BUDGET"; exit 2; }
for c in ${CLIPS//,/ }; do
  [[ $c =~ ^(W2v|W2n|W3n|F2|M2):[0-9]+$ ]] || { echo "job2091: clip $c is not arm:seed of W2v W2n W3n F2 M2"; exit 2; }
done
Q=/home/smarton/fasth3/data/t2091; D=$Q/kit; Q0=/home/smarton/fasth3/data/t2089; O=$Q/out/$PHASE
PYBIN=/home/smarton/fasth3/tt-metal/python_env/bin; MP=/home/smarton/models/minimax-h3; F=/home/smarton/fasth3/data/flash
IN=/home/smarton/fasth3/data/t2082/in; WORDS=$Q0/in; IN2=$Q/in; FX=/home/smarton/fasth3/data/flash-fl-voice-packet/fixture   # task 1785's inputs and the lowered voice; job 432's: anchor-first.png, anchor-last.png, voice.wav, prompt-served.txt
V6=/home/smarton/fasth3/data/flash-fl-voice-packet/v6/dump/meta.json   # the first render's start-noise hashes (job 432's)
# Job 432's tree (read only), the shared build of its key and the weight cache it ran on (task 2058's: it holds the
# Flash ref2va leaf). T2089_NO_LEAF=1: this job writes no leaf there; a leaf the tree lacked would end the job instead.
W=/home/smarton/fasth3/data/t2069/tree-2e7c94ca15d4; B=/home/smarton/fasth3/data/builds/91b739f8f40b
CACHE=/home/smarton/fasth3/data/t2058/dit_ours
DRV=$D/drive2091.py; ENVF=$D/env2089.yaml
for f in $W/pytest.ini $W/TREE_COMMIT $W/models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3_flash.py $B/build_Release/lib \
         $CACHE/minimax-h3 $DRV $ENVF $FX/anchor-first.png $FX/anchor-last.png $FX/voice.wav $FX/prompt-served.txt \
         $IN/ex4-first.png $IN/ex4-last.png $IN/voiceA.wav $IN/prompt-1785.txt $IN2/voiceB.wav $IN2/prompt-F2.txt $WORDS/prompt-W2.txt $WORDS/prompt-W3.txt \
         $V6 $MP $F/ref2va_bf16 /home/smarton/fasth3/data/t2029/unset.inc; do
  [ -e $f ] || { echo "job2091: missing $f"; exit 3; }
done
JOB=${BROKER_JOB_TAG:-${TT_DEVICE_MCP_JOB_TAG:-nojob}}; JOB=${JOB%%-*}
source $PYBIN/activate
source /home/smarton/fasth3/data/t2029/unset.inc
unset MINIMAX_H3_SOL_ATTN MINIMAX_H3_SOL_TAU MINIMAX_H3_SOL_SINK MINIMAX_H3_SOL_PREFIX MINIMAX_H3_SOL_LENGTH_TENSOR \
  MINIMAX_H3_SOL_K_CHUNK MINIMAX_H3_SOL_KEEP_REFERENCE_DENSE MINIMAX_H3_DYNAMIC_LENGTH LTX_TRACED H3_SOL_DENSE_BLOCKS \
  TT_METAL_OPERATION_TIMEOUT_SECONDS MINIMAX_H3_AUDIO_T_SHARD TT_DIT_HOST_WEIGHT_CACHE MINIMAX_H3_WARMUP_SKIP_DECODE_WARM \
  MINIMAX_H3_DIT_FSDP MINIMAX_H3_FLASH_C2S MINIMAX_H3_FLASH_C2S_SOUND_HOLD MINIMAX_H3_FLASH_AUDIO_LEVEL \
  MINIMAX_H3_FLASH_AUDIO_LIMIT MINIMAX_H3_FLASH_VOICE_OWN_LENGTH MINIMAX_H3_FLASH_STEPS_JOB MINIMAX_H3_PROMPT_KEYFRAMES
export LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B PYTHONDONTWRITEBYTECODE=1 TMPDIR=$Q/tmp HF_HUB_OFFLINE=1
export PYTHONPATH=$W:$B/ttnn:$B/tools MINIMAX_H3_MODEL_PATH=$MP TT_DIT_CACHE_DIR=$CACHE MINIMAX_H3_FLASH_PATH=$F
# job 432's keys (job2069.sh, arm control: as served on the tip), the same for every arm
export MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=60
export MINIMAX_H3_AUDIO_T_SHARD=0 TT_DIT_HOST_WEIGHT_CACHE=1 MINIMAX_H3_LORA_STRENGTH=1.0 MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0
mkdir -p $Q/cwd $Q/tmp $O
rm -f $O/stop
[ -e $O/complete-$PHASE ] && { echo "job2091: $PHASE complete already"; exit 0; }
[ -e $O/failed-$PHASE ] && { echo "job2091: $PHASE failed earlier: $(head -c 300 $O/failed-$PHASE)"; exit 6; }
TRIES=$(( $(cat $O/tries-$PHASE 2>/dev/null || echo 0) + 1 )); echo $TRIES > $O/tries-$PHASE
MAXT=6; MAXTO=3
if [ $TRIES -gt $MAXT ]; then
  echo "$PHASE was not complete after $MAXT jobs of 570 s" > $O/failed-$PHASE
  cat $O/failed-$PHASE; exit 6
fi
JDL=$((START + BUDGET - 30))
if [ -n "${BROKER_JOB_DEADLINE:-}" ] && [ $((BROKER_JOB_DEADLINE - 30)) -lt $JDL ]; then JDL=$((BROKER_JOB_DEADLINE - 30)); fi
trap 'touch $O/stop 2>/dev/null' TERM INT
aiclk() { echo "T2089 AICLK $1 $(cat /sys/class/tenstorrent/*/tt_aiclk 2>/dev/null | sort -n | sed -n '1p;$p' | tr '\n' ' ') load $(cut -d' ' -f1-3 /proc/loadavg) $(TZ=America/Los_Angeles date +%H:%M:%S) PST"; }
AICLK=$(aiclk "start $PHASE try $TRIES job $JOB"); echo "$AICLK"
left=$((JDL - $(date +%s)))
[ $left -ge 120 ] || { echo "job2091: only $left s left"; exit 7; }
RUNLOG=$O/run-$PHASE-$(TZ=America/Los_Angeles date +%m%d-%H%M%S).log
(
  cd $Q/cwd
  export T2089_OUT=$O T2089_IN=$IN T2089_WORDS=$WORDS T2091_IN=$IN2 T2089_CLIPS=$CLIPS T2089_FRAMES=243 T2089_WARM_SEED=41 T2089_WARM=1 T2089_JOB=$JOB
  export T2089_DEADLINE=$JDL T2089_STOP_FILE=$O/stop T2089_FLASH=$F T2089_TREE=$W T2089_ENV_YAML=$ENVF T2089_V6_META=$V6
  export T2089_NO_LEAF=1 T2089_RAW=1 T2089_AICLK="$AICLK"
  exec nice -n 5 timeout --foreground -k 10 $((left + 25)) $PYBIN/python -u -X faulthandler -m pytest -c $W/pytest.ini --rootdir=$W \
    -p conftest -sv -p no:cacheprovider $DRV -k test_f2089 --timeout=$((left + 20)) > $RUNLOG 2>&1
) &
PID=$!
wait $PID; rc=$?
[ -e $O/stop ] && { wait $PID; rc=$?; }
aiclk "end rc $rc"
grep -n -m 3 -E "Traceback|Error|FAILED|refus" $RUNLOG | cut -c1-300
grep -E "^T2089F " $RUNLOG | cut -c1-1300 | tail -n 40
if [ -e $O/done ] && [ $rc = 0 ]; then
  n=0; want=0; nrow=0; nowav=
  for c in ${CLIPS//,/ }; do
    want=$((want + 1)); ok=1; nm=flash-twin-${c%%:*}-s${c##*:}
    [ -s $O/frames/$nm.yuv ] || ok=0
    grep -q "\"name\": \"$nm\"" $O/rows.jsonl 2>/dev/null || ok=0
    nrow=$((nrow + ok))
    [ -s $O/sound/$nm-raw.wav ] || { ok=0; nowav="$nowav $nm"; }
    n=$((n + ok))
  done
  [ $n = $want ] && { echo "$JOB" > $O/complete-$PHASE; echo "job2091: $PHASE complete, $n clips"; exit 0; }
  if [ $nrow = $want ]; then   # every clip has its frames and row, so a resend would skip them all: the sound stays missing
    echo "every clip has its frames and row, but no sound file for:$nowav (wav_error in rows.jsonl)" > $O/failed-$PHASE
    cat $O/failed-$PHASE; exit 6
  fi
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
