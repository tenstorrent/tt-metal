#!/bin/bash
# Task 2029: one blx04 broker job of the N-E4 arm of the Flash sparse schedule (drive2029.py: task 2011's driver plus
# the N-E4 edge set). One model load a job, as many cells as fit, and the job ends itself before its limit: 600 s,
# never more (user msg #945). Stage ne4 runs task 2011's tree and build (worktrees/t2011 at c24324150f4f, build
# 91b739f8f40b), so its dense clip can be set beside job 236's. Each stage has its own out folder.
# usage: job2029.sh <budget s> <stage> <cells...>     e.g. job2029.sh 570 ne4 D:52 NE4:52 D:52 NE4:52
set -uo pipefail
START=$(date +%s); BUDGET=${1:?budget s}; STAGE=${2:?stage}; shift 2; CELLS="$*"
Q=/home/smarton/fasth3/data/t2029; B=/home/smarton/fasth3/data/builds/91b739f8f40b
W=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t2011; S=/home/smarton/fasth3/tt-metal/tt-project
IN=/home/smarton/fasth3/data/flash-voice-authors/in/voice; F=/home/smarton/fasth3/data/flash
MP=/home/smarton/models/minimax-h3; PYBIN=/home/smarton/fasth3/tt-metal/python_env/bin; KILL="timeout --foreground -k 10"
CACHE=/home/smarton/fasth3/data/t2003/dit_cache_ref; DRV=$Q/job/drive2029.py
# stage key: the landing head's frozen tree (tree-key, same build key) and the driver with arm K, which sets the
# tree's key H3_SOL_DENSE_BLOCKS instead of the driver's override. Cells D:52 N:52 K:52.
[ "$STAGE" != key ] || { W=$Q/tree-key; DRV=$Q/job/drive2029k.py; }
# the drive runs from outside the tree: two conftests in one pytest run clash on --tt-arch
mkdir -p $Q/job $Q/cwd $Q/tmp $Q/out-$STAGE && cp -f $S/t1808/drive1808.py $Q/job/
{ [ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ]; } || { echo "T2011 budget outside 150..570"; exit 2; }
[ -n "$CELLS" ] || { echo "T2011 no cells"; exit 2; }
for f in $DRV $Q/job/drive1808.py $W/pytest.ini $B/build_Release/lib $IN/first.png $IN/prompt.txt $IN/voice.wav \
    $PYBIN/python $CACHE $MP $F/ref2va_bf16 $Q/unset.inc; do
  [ -e $f ] || { echo "T2011 missing $f"; exit 3; }
done
JOB=${BROKER_JOB_TAG:-${TT_DEVICE_MCP_JOB_TAG:-nojob}}; JOB=${JOB%%-*}
source $PYBIN/activate
source $Q/unset.inc
export LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B PYTHONDONTWRITEBYTECODE=1 TMPDIR=$Q/tmp HF_HUB_OFFLINE=1
export MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=60
export PYTHONPATH=$W:$B/ttnn:$B/tools MINIMAX_H3_MODEL_PATH=$MP TT_DIT_CACHE_DIR=$CACHE
export MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0
# stage key: the voice pad and the sound limiter came after task 2011's tree; both off, the clips are set beside job 236's
[ "$STAGE" != key ] || { unset H3_SOL_DENSE_BLOCKS; export MINIMAX_H3_FLASH_VOICE_OWN_LENGTH=1 MINIMAX_H3_FLASH_AUDIO_LIMIT=off; }
export MINIMAX_H3_FLASH_PATH=$F T1808_FLASH=$F T1808_ARMS=a2 T1808_TASK=ref2va T1808_IN_VOICE=$IN T1808_IN_PICS=$IN
export T2011_DIR=$Q/job T2011_CELLS="$CELLS" T2011_STAGE=$STAGE T1808_BUILD=91b739f8f40b
export T1808_SHA=$(git -C $W rev-parse --short=12 HEAD)
[ ! -e $Q/load-sol ] || export T2011_LOAD_SOL=1
JDL=$((START + BUDGET - 30))
[ -z "${BROKER_JOB_DEADLINE:-}" ] || [ $((BROKER_JOB_DEADLINE - 30)) -ge $JDL ] || JDL=$((BROKER_JOB_DEADLINE - 30))
O=$Q/out-$STAGE; rm -f $O/stop $O/failed
export T1808_ROOT=$O T1808_DEADLINE=$JDL
STOP=0; trap 'STOP=1; touch $O/stop 2>/dev/null' TERM INT
left=$((JDL - $(date +%s))); [ $left -ge 120 ] || { echo "T2011 $left s left, nothing started"; exit 7; }
PYT="$PYBIN/python -u -X faulthandler -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider $DRV -k test_t2011"
echo "T2011 job $JOB stage $STAGE cells $CELLS: $left s, load $(cut -d' ' -f1 /proc/loadavg), $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
RUNLOG=$O/run-$STAGE-$(TZ=America/Los_Angeles date +%m%d-%H%M%S).log
( cd $Q/cwd && exec $KILL $((left + 25)) $PYT --timeout=$((left + 20)) > $RUNLOG 2>&1 ) &
PID=$!; wait $PID; r=$?
[ $STOP = 1 ] && { wait $PID; r=$?; }
echo "T2011 pytest exit $r after $(( $(date +%s) - START )) s, log $RUNLOG"
grep -n -m 3 -E "Error|FAILED|Traceback|refus" $RUNLOG | cut -c1-300
grep -e "T2011 ROW" -e "T2011 stops" -e "T2011 arm" $RUNLOG | cut -c1-500 | head -n 24
tail -n 6 $RUNLOG | cut -c1-300
if [ -e $O/done-$STAGE ]; then exit 0; elif [ -e $O/failed ]; then exit 6; else exit 7; fi
