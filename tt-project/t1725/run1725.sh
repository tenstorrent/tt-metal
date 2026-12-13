#!/bin/bash
# Task 1725 device job on blx04 (run by the broker; structure of run1722.sh).
# run1725.sh <budget s> [check]   the device case test_audio_encode_as_the_pipeline_builds_it on the head's tree
# Exit: 0 passed; 7 stopped or out of time (send it again); 6 the test failed; 3 an input is missing.
set -uo pipefail
START=$(date +%s); BUDGET=${1:?budget s}; MODE=${2:-run}
Q=/home/smarton/fasth3/data/t1722; B=/home/smarton/fasth3/data/builds/a29b7b89691c
W=$Q/stage/tree-8a4036214369; T=$W/models/tt_dit/tests/models/minimax_h3/test_audio_minimax_h3.py
for f in $B/build_Release/lib $W/COMMIT $W/pytest.ini $T /home/smarton/models/minimax-h3; do
  [ -e $f ] || { echo "T1725_INPUT missing $f"; exit 3; }
done
O=$Q/out/devtest; mkdir -p $Q/tmp $Q/cwd $O
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
source $Q/job/unset.inc
unset MINIMAX_H3_AUDIO_T_SHARD
export LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B PYTHONDONTWRITEBYTECODE=1 TMPDIR=$Q/tmp HF_HUB_OFFLINE=1
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 TT_DIT_CACHE_DIR=/home/smarton/fasth3/data/t1444/dit_cache
words() { echo python -u -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider $T -k as_the_pipeline_builds_it; }
if [ "$MODE" = check ]; then
  ( cd $Q/cwd && PYTHONPATH=$W:$B/ttnn:$B/tools $(words) --collect-only -q 2>&1 | tail -n 4 ); exit $?
fi
left=$((BUDGET - 25))
echo "T1725 devtest: tree $(cat $W/COMMIT), $left s, load1 $(cut -d' ' -f1 /proc/loadavg), $(TZ=America/Los_Angeles date '+%H:%M:%S PST'), out $O"
# The test runs in the background so a SIGTERM (a preemption) reaches it at once; it is stopped by its own pid.
( cd $Q/cwd && PYTHONPATH=$W:$B/ttnn:$B/tools exec timeout --foreground -k 10 $left $(words) > $O/run.log 2>&1 ) &
PID=$!; STOPPED=0
trap 'STOPPED=1; kill -TERM $PID 2>/dev/null' TERM INT
wait $PID; rc=$?
[ $STOPPED = 0 ] || { wait $PID; rc=$?; }
grep "PERF audio_encode pipeline build" $O/run.log | sed 's/.*PERF/PERF/' > $O/rows.txt
echo "T1725 devtest: pytest rc $rc, stopped=$STOPPED, after $(($(date +%s) - START)) s"; cat $O/rows.txt
grep -n -m 3 -E "Error|FAILED|Traceback|refus" $O/run.log | cut -c1-300
tail -n 20 $O/run.log | cut -c1-300
[ $rc = 0 ] && [ $STOPPED = 0 ] && { touch $O/done; exit 0; }
{ [ $STOPPED = 1 ] || [ $rc = 124 ]; } && exit 7
exit 6
