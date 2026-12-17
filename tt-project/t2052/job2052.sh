#!/bin/bash
# Task 2052: one blx04 broker job of Flash's balanced pins on the 10 s 1344x768 reference form (6 forwards, start + last
# pictures): arm served (MINIMAX_H3_FLASH_VOICE_PINS=0) and arm pins (key unset) of one cell, each arm its own process
# (the pins are read at the build), same noise, one job. A job ends itself before its limit: 600 s, never more (user msg #945).
# usage: job2052.sh <budget s 150..570> <stage> <cell voice|pics> <arm order, e.g. served,pins> [seeds, e.g. 42,43,44,52]
# exit: 0 both arms done, 6 failed, 7 stopped at a clip boundary or by the budget (send the same job again), 2 bad
#       arguments, 3 a path is missing, 4 the tree has uncommitted changes under models.
set -uo pipefail
START=$(date +%s); BUDGET=${1:?budget s}; STAGE=${2:?stage}; CELL=${3:?cell}; ORDER=${4:?arms}; SEEDS=${5:-42,43,44,52}
Q=/home/smarton/fasth3/data/t2052; B=/home/smarton/fasth3/data/builds/91b739f8f40b
W=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t2052; F=/home/smarton/fasth3/data/flash
MP=/home/smarton/models/minimax-h3; PYBIN=/home/smarton/fasth3/tt-metal/python_env/bin; KILL="timeout --foreground -k 10"
CACHE=/home/smarton/fasth3/data/t2003/dit_cache_ref; DRV=$Q/job/drive2052.py; UNSET=/home/smarton/fasth3/data/t2029/unset.inc
IN=$Q/in/$CELL
{ [ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ]; } || { echo "T2052 budget outside 150..570"; exit 2; }
case $CELL in voice) NEED=$IN/voice.wav ;; pics) NEED=$IN/sheet.png ;; *) echo "T2052 cell $CELL?"; exit 2 ;; esac
for a in ${ORDER//,/ }; do [ $a = served ] || [ $a = pins ] || { echo "T2052 arm $a?"; exit 2; }; done
for f in $DRV $W/pytest.ini $B/build_Release/lib $IN/first.png $IN/last.png $IN/prompt.txt $NEED $PYBIN/python $CACHE $MP $F/ref2va_bf16 $UNSET; do
  [ -e $f ] || { echo "T2052 missing $f"; exit 3; }
done
dirty=$(git -C $W status --porcelain -- models 2>&1) || { echo "T2052 refuses: cannot read the tree $W: $dirty"; exit 4; }
[ -z "$dirty" ] || { echo "T2052 refuses: the tree $W has uncommitted changes under models: $dirty" | head -n 5; exit 4; }
JOB=${BROKER_JOB_TAG:-${TT_DEVICE_MCP_JOB_TAG:-nojob}}; JOB=${JOB%%-*}
source $PYBIN/activate
source $UNSET
unset MINIMAX_H3_FLASH_LOWRES_JOB MINIMAX_H3_LOWRES_SIZE MINIMAX_H3_FLASH_VOICE_OWN_LENGTH MINIMAX_H3_FLASH_AUDIO_LIMIT H3_SOL_DENSE_BLOCKS \
  MINIMAX_H3_FLASH_STEPS_JOB MINIMAX_H3_FLASH_VOICE_PINS MINIMAX_H3_AGMM_TABLE_FLOOR
export LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B PYTHONDONTWRITEBYTECODE=1 TMPDIR=$Q/tmp HF_HUB_OFFLINE=1
export MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=60
export PYTHONPATH=$W:$B/ttnn:$B/tools MINIMAX_H3_MODEL_PATH=$MP TT_DIT_CACHE_DIR=$CACHE
# reference arms run as the serving project builds Flash
export MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 MINIMAX_H3_FLASH_PATH=$F
SHA=$(git -C $W rev-parse HEAD)
mkdir -p $Q/job $Q/cwd $Q/tmp $Q/out-$STAGE
JDL=$((START + BUDGET - 30))
[ -z "${BROKER_JOB_DEADLINE:-}" ] || [ $((BROKER_JOB_DEADLINE - 30)) -ge $JDL ] || JDL=$((BROKER_JOB_DEADLINE - 30))
STOP=0; O=; trap 'STOP=1; [ -z "$O" ] || touch $O/stop 2>/dev/null' TERM INT
aiclk() { echo "T2052 aiclk $1 (MHz, lowest and highest chip): $(cat /sys/class/tenstorrent/*/tt_aiclk 2>/dev/null | sort -n | sed -n '1p;$p' | tr '\n' ' '), load $(cut -d' ' -f1-3 /proc/loadavg)"; }
echo "T2052 job $JOB stage $STAGE cell $CELL arms $ORDER seeds $SEEDS tree $SHA: $((JDL - $(date +%s))) s, load $(cut -d' ' -f1 /proc/loadavg), $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
aiclk before
for ARM in ${ORDER//,/ }; do
  O=$Q/out-$STAGE/$CELL-$ARM; mkdir -p $O; rm -f $O/stop
  [ -e $O/done ] && { echo "T2052 $CELL-$ARM: already done"; continue; }
  [ -e $O/failed ] && { echo "T2052 $CELL-$ARM: failed earlier: $(head -c 300 $O/failed)"; exit 6; }
  left=$((JDL - $(date +%s)))
  [ $left -ge 150 ] || { echo "T2052 $CELL-$ARM: $left s left, not started"; exit 7; }
  CMP=; [ $ARM = pins ] && [ -e $Q/out-$STAGE/$CELL-served/done ] && CMP="served=$Q/out-$STAGE/$CELL-served"
  PYT="$PYBIN/python -u -X faulthandler -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider $DRV -k test_t2052"
  RUNLOG=$O/run-$(TZ=America/Los_Angeles date +%m%d-%H%M%S).log
  (
    cd $Q/cwd
    [ $ARM = served ] && export MINIMAX_H3_FLASH_VOICE_PINS=0
    export T2052_ROOT=$O T2052_IN=$IN T2052_ARM=$ARM T2052_CELL=$CELL T2052_FLASH=$F T2052_DEADLINE=$JDL T2052_SHA=$SHA \
      T2052_JOB=$JOB "T2052_CMP=$CMP" T2052_SEEDS=$SEEDS
    exec nice -n 5 $KILL $((left + 25)) $PYT --timeout=$((left + 20)) > $RUNLOG 2>&1
  ) &
  PID=$!; wait $PID; rc=$?
  [ $STOP = 1 ] && { wait $PID; rc=$?; }
  grep -n -m 3 -E "Error|FAILED|Traceback|refus" $RUNLOG | cut -c1-300
  grep -E "T2052 (ROW|loaded|stops|FAILED)|packed sequence" $RUNLOG | cut -c1-700 | head -n 24
  echo "T2052 $CELL-$ARM rc $rc after $(( $(date +%s) - START )) s, log $RUNLOG"
  [ -e $O/done ] && continue
  [ -e $O/failed ] && { tail -n 20 $RUNLOG | cut -c1-300; aiclk after; exit 6; }
  tail -n 20 $RUNLOG | cut -c1-300
  aiclk after
  { [ $rc = 0 ] || [ -e $O/stopped ]; } && exit 7
  exit 6
done
aiclk after
exit 0
