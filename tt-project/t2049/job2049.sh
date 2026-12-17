#!/bin/bash
# Task 2049: one blx04 broker job of the Flash small-first-forward pair (drive2049.py): the voice + anchored start
# picture form, arm D (dense, as served) and arm S (forward 1 at 736x416, learned upscale, forwards 2-6 full size)
# from the same start noise in one process. One model load a job, as many cells as fit, and the job ends itself
# before its limit: 600 s, never more (user msg #945). Each stage has its own out folder.
# usage: job2049.sh <budget s> <stage> <cells...>     e.g. job2049.sh 570 pair D:52 S:52 D:42 S:42
# exit: 0 the stage is done, 6 failed (a clip that is not its arm's, or an error), 7 cells are left (send the next
#       job), 2 bad arguments, 3 a path is missing, 4 the tree has uncommitted changes, 5 no upscaler file.
set -uo pipefail
START=$(date +%s); BUDGET=${1:?budget s}; STAGE=${2:?stage}; shift 2; CELLS="$*"
Q=/home/smarton/fasth3/data/t2049; B=/home/smarton/fasth3/data/builds/91b739f8f40b
W=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t2049; S=/home/smarton/fasth3/tt-metal/tt-project
IN=/home/smarton/fasth3/data/flash-voice-authors/in/voice; F=/home/smarton/fasth3/data/flash
MP=/home/smarton/models/minimax-h3; PYBIN=/home/smarton/fasth3/tt-metal/python_env/bin; KILL="timeout --foreground -k 10"
# Task 2029's cache folder, shared as it is: no leaf in it is named by the request's size (the picture's 736x416
# copy is encoded in the same 256 px tiles; the upscaler reads its own file and keeps no leaf). A leaf this tree does
# not find is added beside the others (task 1808's writer, in parts): none is rewritten, so the folder stays
# readable by task 2029's tree.
CACHE=/home/smarton/fasth3/data/t2003/dit_cache_ref; DRV=$Q/job/drive2049.py
UP=/home/smarton/fasth3/data/t1104/ref/upscaler.safetensors; UNSET=/home/smarton/fasth3/data/t2029/unset.inc
# the drive runs from outside the tree: two conftests in one pytest run clash on --tt-arch
mkdir -p $Q/job $Q/cwd $Q/tmp $Q/out-$STAGE && cp -f $S/t1808/drive1808.py $Q/job/
{ [ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ]; } || { echo "T2049 budget outside 150..570"; exit 2; }
[ -n "$CELLS" ] || { echo "T2049 no cells"; exit 2; }
for f in $DRV $Q/job/drive1808.py $W/pytest.ini $B/build_Release/lib $IN/first.png $IN/prompt.txt $IN/voice.wav \
    $PYBIN/python $CACHE $MP $F/ref2va_bf16 $UNSET; do
  [ -e $f ] || { echo "T2049 missing $f"; exit 3; }
done
# the rows carry the tree's sha: it must be the whole tree the process imports
dirty=$(git -C $W status --porcelain -- models 2>&1) || { echo "T2049 refuses: cannot read the tree $W: $dirty"; exit 4; }
[ -z "$dirty" ] || { echo "T2049 refuses: the tree $W has uncommitted changes under models; commit them first:"; echo "$dirty" | head -n 5; exit 4; }
[ -f $UP ] || { echo "T2049 refuses: the learned upscaler file $UP is missing (MINIMAX_H3_LOWRES_UPSCALER): arm S cannot run"; exit 5; }
JOB=${BROKER_JOB_TAG:-${TT_DEVICE_MCP_JOB_TAG:-nojob}}; JOB=${JOB%%-*}
source $PYBIN/activate
source $UNSET
unset MINIMAX_H3_FLASH_LOWRES_JOB MINIMAX_H3_LOWRES_SIZE MINIMAX_H3_FLASH_VOICE_OWN_LENGTH MINIMAX_H3_FLASH_AUDIO_LIMIT H3_SOL_DENSE_BLOCKS
export LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B PYTHONDONTWRITEBYTECODE=1 TMPDIR=$Q/tmp HF_HUB_OFFLINE=1
export MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=60
export PYTHONPATH=$W:$B/ttnn:$B/tools MINIMAX_H3_MODEL_PATH=$MP TT_DIT_CACHE_DIR=$CACHE
# the load sees the dense keys; the driver sets each arm's keys before its request. The upscaler is read at the load.
export MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 MINIMAX_H3_LOWRES_UPSCALER=$UP
export MINIMAX_H3_FLASH_PATH=$F T1808_FLASH=$F T1808_ARMS=b T1808_TASK=ref2va T1808_IN_VOICE=$IN T1808_IN_PICS=$IN
export T2049_DIR=$Q/job T2049_CELLS="$CELLS" T2049_STAGE=$STAGE T1808_BUILD=91b739f8f40b
export T1808_SHA=$(git -C $W rev-parse HEAD)
JDL=$((START + BUDGET - 30))
[ -z "${BROKER_JOB_DEADLINE:-}" ] || [ $((BROKER_JOB_DEADLINE - 30)) -ge $JDL ] || JDL=$((BROKER_JOB_DEADLINE - 30))
O=$Q/out-$STAGE; rm -f $O/stop $O/failed
export T1808_ROOT=$O T1808_DEADLINE=$JDL
STOP=0; trap 'STOP=1; touch $O/stop 2>/dev/null' TERM INT
left=$((JDL - $(date +%s))); [ $left -ge 120 ] || { echo "T2049 $left s left, nothing started"; exit 7; }
PYT="$PYBIN/python -u -X faulthandler -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider $DRV -k test_t2049"
echo "T2049 job $JOB stage $STAGE tree $T1808_SHA cells $CELLS: $left s, load $(cut -d' ' -f1 /proc/loadavg), $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
aiclk() { echo "T2049 aiclk $1 (MHz, lowest and highest chip): $(cat /sys/class/tenstorrent/*/tt_aiclk 2>/dev/null | sort -n | sed -n '1p;$p' | tr '\n' ' '), load $(cut -d' ' -f1-3 /proc/loadavg)"; }
aiclk before
RUNLOG=$O/run-$STAGE-$(TZ=America/Los_Angeles date +%m%d-%H%M%S).log
( cd $Q/cwd && exec $KILL $((left + 25)) $PYT --timeout=$((left + 20)) > $RUNLOG 2>&1 ) &
PID=$!; wait $PID; r=$?
[ $STOP = 1 ] && { wait $PID; r=$?; }
aiclk after
echo "T2049 pytest exit $r after $(( $(date +%s) - START )) s, log $RUNLOG"
grep -n -m 3 -E "Error|FAILED|Traceback|refus" $RUNLOG | cut -c1-300
grep -e "T2049 ROW" -e "T2049 stops" -e "T2049 arm" -e "T2049 loaded" $RUNLOG | cut -c1-500 | head -n 24
tail -n 6 $RUNLOG | cut -c1-300
if [ -e $O/done-$STAGE ]; then exit 0; elif [ -e $O/failed ]; then exit 6; else exit 7; fi
