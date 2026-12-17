#!/bin/bash
# Task 2076: one blx04 broker job = the dense arm and the C2S coarse-only arm of HyperFlow-Flash (first + last picture
# with a voice, hedgehog packet, seed 42, the same start noise as blx04 job 432) with per-forward dumps of the sound
# rows, the levels and the layout (drive2076.py, read-only hooks around task 2069's clip flow).
#   job2076.sh <phase> <budget seconds>
# Phase dump1: LTX_TRACED=1 as job 432, arms control, coarse, audio4 (audio4: a candidate test by the driver's hook
# alone, last, optional). Phase dump0: the same untraced (the dump path task 1870 proved), if dump1's hooks fail.
# The tree is job 432's, read only: /home/smarton/fasth3/data/t2069/tree-2e7c94ca15d4. No cache leaf is written.
# A clip on disk is skipped, so a resend resumes. Exit 0 = the phase is complete, 7 = more to do (send again), 6 = failed.
# From /home/smarton/fasth3/data/t2069/kit/job2069.sh.
set -uo pipefail
START=$(date +%s)
PHASE=${1:?phase}; BUDGET=${2:?budget}
[ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ] || { echo "job2076: budget 150..570, got $BUDGET"; exit 2; }
case $PHASE in
  dump1) ARMS=control,coarse,audio4; NEED="control coarse"; TRACED=1;;
  dump0) ARMS=control,coarse; NEED="control coarse"; TRACED=0;;
  *) echo "job2076: unknown phase $PHASE"; exit 2;;
esac
Q=/home/smarton/fasth3/data/t2076; D=$Q/kit; O=$Q/out/$PHASE
PYBIN=/home/smarton/fasth3/tt-metal/python_env/bin; MP=/home/smarton/models/minimax-h3; F=/home/smarton/fasth3/data/flash
IN=/home/smarton/fasth3/data/flash-fl-voice-packet/fixture   # anchor-first.png, anchor-last.png, voice.wav, prompt-served.txt
V6=/home/smarton/fasth3/data/flash-fl-voice-packet/v6/dump/meta.json   # the first render's start-noise hashes
W=/home/smarton/fasth3/data/t2069/tree-2e7c94ca15d4; B=/home/smarton/fasth3/data/builds/91b739f8f40b
CACHE=/home/smarton/fasth3/data/t2058/dit_ours   # read only here: T2069_NO_LEAF=1
DRV=$D/drive2076.py; BASE=$D/drive2069.py; ENVF=$D/env2076.yaml
for f in $W/pytest.ini $W/TREE_COMMIT $W/models/tt_dit/pipelines/minimax_h3/c2s_minimax_h3.py $B/build_Release/lib \
         $CACHE/minimax-h3 $DRV $BASE $ENVF $D/fasth3_ab.py $IN/anchor-first.png $IN/anchor-last.png $IN/voice.wav \
         $IN/prompt-served.txt $MP $F/fl2va_bf16 $F/ref2va_bf16; do
  [ -e $f ] || { echo "job2076: missing $f"; exit 3; }
done
JOB=${BROKER_JOB_TAG:-${TT_DEVICE_MCP_JOB_TAG:-nojob}}; JOB=${JOB%%-*}
source $PYBIN/activate
source /home/smarton/fasth3/data/t2029/unset.inc
unset MINIMAX_H3_SOL_ATTN MINIMAX_H3_SOL_TAU MINIMAX_H3_SOL_SINK MINIMAX_H3_SOL_PREFIX MINIMAX_H3_SOL_LENGTH_TENSOR \
  MINIMAX_H3_SOL_K_CHUNK MINIMAX_H3_SOL_KEEP_REFERENCE_DENSE MINIMAX_H3_DYNAMIC_LENGTH LTX_TRACED H3_SOL_DENSE_BLOCKS \
  TT_METAL_OPERATION_TIMEOUT_SECONDS MINIMAX_H3_AUDIO_T_SHARD TT_DIT_HOST_WEIGHT_CACHE MINIMAX_H3_WARMUP_SKIP_DECODE_WARM \
  MINIMAX_H3_DIT_FSDP MINIMAX_H3_FLASH_C2S
export LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B PYTHONDONTWRITEBYTECODE=1 TMPDIR=$Q/tmp HF_HUB_OFFLINE=1
export PYTHONPATH=$W:$B/ttnn:$B/tools MINIMAX_H3_MODEL_PATH=$MP TT_DIT_CACHE_DIR=$CACHE MINIMAX_H3_FLASH_PATH=$F
# the keys of job 432 (job2069.sh), the same for every arm; LTX_TRACED by phase
export MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=$TRACED MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=60
export MINIMAX_H3_AUDIO_T_SHARD=0 TT_DIT_HOST_WEIGHT_CACHE=1 MINIMAX_H3_LORA_STRENGTH=1.0 MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0
mkdir -p $Q/cwd $Q/tmp $O
rm -f $O/stop
[ -e $O/complete-$PHASE ] && { echo "job2076: $PHASE complete already"; exit 0; }
[ -e $O/failed-$PHASE ] && { echo "job2076: $PHASE failed earlier: $(head -c 300 $O/failed-$PHASE)"; exit 6; }
TRIES=$(( $(cat $O/tries-$PHASE 2>/dev/null || echo 0) + 1 )); echo $TRIES > $O/tries-$PHASE
MAXT=4; MAXTO=3
if [ $TRIES -gt $MAXT ] && [ ! -s $O/setup.jsonl ]; then
  echo "the pipeline was not built in $MAXT jobs of 570 s (cold weight or kernel build does not fit)" > $O/failed-$PHASE
  cat $O/failed-$PHASE; exit 6
fi
JDL=$((START + BUDGET - 30))
if [ -n "${BROKER_JOB_DEADLINE:-}" ] && [ $((BROKER_JOB_DEADLINE - 30)) -lt $JDL ]; then JDL=$((BROKER_JOB_DEADLINE - 30)); fi
trap 'touch $O/stop 2>/dev/null' TERM INT
aiclk() { echo "T2076 AICLK $1 $(cat /sys/class/tenstorrent/*/tt_aiclk 2>/dev/null | sort -n | sed -n '1p;$p' | tr '\n' ' ') load $(cut -d' ' -f1-3 /proc/loadavg) $(TZ=America/Los_Angeles date +%H:%M:%S) PST"; }
AICLK=$(aiclk "start $PHASE try $TRIES job $JOB"); echo "$AICLK"
left=$((JDL - $(date +%s)))
[ $left -ge 120 ] || { echo "job2076: only $left s left"; exit 7; }
RUNLOG=$O/run-$PHASE-$(TZ=America/Los_Angeles date +%m%d-%H%M%S).log
(
  cd $Q/cwd
  export T2069_OUT=$O T2069_IN=$IN T2069_ARMS=$ARMS T2069_FRAMES=243 T2069_SEED=42 T2069_WARM_SEED=41 T2069_JOB=$JOB
  export T2069_DEADLINE=$JDL T2069_STOP_FILE=$O/stop T2069_FLASH=$F T2069_TREE=$W T2069_ENV_YAML=$ENVF T2069_V6_META=$V6
  export T2069_NO_LEAF=1 T2069_AICLK="$AICLK" T2076_BASE=$BASE T2076_DUMP_VIDEO=1
  exec nice -n 5 timeout --foreground -k 10 $((left + 25)) $PYBIN/python -u -X faulthandler -m pytest -c $W/pytest.ini --rootdir=$W \
    -p conftest -sv -p no:cacheprovider $DRV -k test_t2076 --timeout=$((left + 20)) > $RUNLOG 2>&1
) &
PID=$!
wait $PID; rc=$?
[ -e $O/stop ] && { wait $PID; rc=$?; }
aiclk "end rc $rc"
grep -n -m 3 -E "Traceback|Error|FAILED|refus" $RUNLOG | cut -c1-300
grep -E "^T2069 |^t2076" $RUNLOG | cut -c1-900 | tail -n 40
if [ -e $O/done ] && [ $rc = 0 ]; then
  n=0; want=0
  for a in $NEED; do want=$((want + 1)); [ -e $O/$a-s42.json ] && [ -s $O/$a-s42.mp4 ] && [ -s $O/dump/$a/meta.json ] && n=$((n + 1)); done
  [ $n = $want ] && { echo "$JOB" > $O/complete-$PHASE; echo "job2076: $PHASE complete, $n of the needed arms on disk with their dumps"; exit 0; }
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
