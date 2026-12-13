#!/bin/bash
# Task 1722 device job on blx04 (run by the broker; structure of task 1709's run1709b.sh).
# run1722.sh <budget s> split [run id]   the encoder-only stage split (split1722.py), tree 2e1ce1686eb7
# run1722.sh <budget s> check            CPU only: the inputs exist and the driver collects
# Exit: 0 done; 7 stopped or out of time (send it again: it starts over, rows of the try are kept); 6 the test failed; 3 an input is missing.
set -uo pipefail
START=$(date +%s); BUDGET=${1:?budget s}; MODE=${2:-split}
Q=/home/smarton/fasth3/data/t1722; B=/home/smarton/fasth3/data/builds/a29b7b89691c
W=${T1722_TREE:-/home/smarton/fasth3/data/t1709/stage/tree-2e1ce1686eb7}; DRV=$Q/job/split1722.py
WAV=/home/smarton/fasth3/private/audio-ref/t1707/in
for f in $B/build_Release/lib $DRV $W/COMMIT $W/pytest.ini $WAV/ref-a5.wav $WAV/ref-a8.wav /home/smarton/models/minimax-h3; do
  [ -e $f ] || { echo "T1722_INPUT missing $f"; exit 3; }
done
mkdir -p $Q/tmp $Q/cwd $Q/out
{ [ ! -e $Q/cwd/ttnn ] && [ ! -e $Q/cwd/tt_metal ]; } || { echo "T1722 guard: $Q/cwd holds a ttnn or tt_metal folder"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
source $Q/job/unset.inc
unset MINIMAX_H3_AUDIO_T_SHARD
export LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B PYTHONDONTWRITEBYTECODE=1 TMPDIR=$Q/tmp HF_HUB_OFFLINE=1
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1
export TT_DIT_CACHE_DIR=/home/smarton/fasth3/data/t1444/dit_cache
words() { echo python -u -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider --timeout=$(($1 + 20)) $DRV -k test_t1722; }
if [ "$MODE" = check ]; then
  ( cd $Q/cwd && PYTHONPATH=$W:$B/ttnn:$B/tools T1722_A5=$WAV/ref-a5.wav T1722_A8=$WAV/ref-a8.wav $(words 60) --collect-only -q 2>&1 | tail -n 6 )
  exit $?
fi
RUNID=${3:-j$(TZ=America/Los_Angeles date +%m%d-%H%M%S)}; O=$Q/out/$RUNID; mkdir -p $O; ln -sfn $RUNID $Q/out/last
JOB=${TT_DEVICE_MCP_JOB_TAG:-nojob}; JOB=${JOB%%-*}
DL=$((START + BUDGET - 25)); left=$((DL - START))
echo "T1722 $MODE: tree $(cat $W/COMMIT), job $JOB, $left s, load1 $(cut -d' ' -f1 /proc/loadavg), $(TZ=America/Los_Angeles date '+%H:%M:%S PST'), out $O"
# The test runs in the background so a SIGTERM (a preemption) reaches it at once; it is stopped by its own pid.
( cd $Q/cwd && PYTHONPATH=$W:$B/ttnn:$B/tools T1722_OUT=$O T1722_DEADLINE=$DL T1722_SHA=$(cat $W/COMMIT) T1722_JOB=$JOB \
    T1722_A5=$WAV/ref-a5.wav T1722_A8=$WAV/ref-a8.wav \
    exec timeout --foreground -k 10 $((left + 15)) $(words $left) > $O/run.log 2>&1 ) &
PID=$!; STOPPED=0
trap 'STOPPED=1; touch $O/stop; kill -TERM $PID 2>/dev/null' TERM INT
wait $PID; rc=$?
[ $STOPPED = 0 ] || { wait $PID; rc=$?; }
echo "T1722 $MODE: pytest rc $rc, $(grep -c . $O/results.jsonl 2>/dev/null || echo 0) rows, done=$([ -e $O/done ] && echo yes || echo no), stopped=$STOPPED"
grep -n -m 3 -E "Error|FAILED|Traceback|refus" $O/run.log | cut -c1-300
tail -n 20 $O/run.log | cut -c1-300
python $Q/job/rows1722.py $O 2>&1 | cut -c1-1500 || true
echo "T1722 end after $(($(date +%s) - START)) s, out $O"
[ -e $O/done ] && exit 0
{ [ $STOPPED = 1 ] || [ $rc = 124 ] || [ -e $O/stopped ]; } && exit 7
exit 6
