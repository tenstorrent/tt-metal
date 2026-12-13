#!/bin/bash
# Task 1735, body of one blx04 broker job: bash run1735.sh <budget s> <label> <ref|fl> <plan> [check]
# LightX2V 4 forwards on the ltx-rt tip tree a03c58046a92 (build 7521c0d87053), one process, one label folder that a
# re-sent job goes on in (a clip whose mp4 and raw sound are there is not rendered again).
# Exit: 0 the whole plan ran, 7 stopped or out of time (send again), 6 failed, 3 a file is missing, 2 usage.
set -uo pipefail
START=$(date +%s); BUDGET=${1:?budget s}; L=${2:?label}; MODE=${3:?ref or fl}; PLAN=${4:?plan}; CHECK=${5:-}
Q=/home/smarton/fasth3/data/t1735; B=/home/smarton/fasth3/data/builds/7521c0d87053; DRV=$Q/job/drive1735.py
W=/home/smarton/fasth3/data/t1717/tree-a03c58046a92; S=/home/smarton/fasth3/private/voice-ref/set; SW=/home/smarton/fasth3/private/voice-ref/set-woman
{ [ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ]; } || { echo "T1735: budget $BUDGET is outside 150..570"; exit 2; }
{ [ "$MODE" = ref ] || [ "$MODE" = fl ]; } || { echo "T1735: mode $MODE"; exit 2; }
for f in $DRV $W/COMMIT $W/pytest.ini $B/build_Release/lib $SW/first.jpg $SW/last.jpg $SW/prompt.txt $S/voiceA-ref.wav \
    $S/voiceB-ref.wav $S/voiceA-2nd.wav /home/smarton/models/minimax-h3/transformer_ref /home/smarton/models/lightx2v-h3-turbo \
    /home/smarton/fasth3/data/t1444/dit_cache $Q/job/unset.inc; do
  [ -e $f ] || { echo "T1735: missing $f"; exit 3; }
done
mkdir -p $Q/cwd $Q/tmp $Q/out/$L
{ [ ! -e $Q/cwd/ttnn ] && [ ! -e $Q/cwd/tt_metal ]; } || { echo "T1735: $Q/cwd holds a tree"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
source $Q/job/unset.inc
export LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B PYTHONDONTWRITEBYTECODE=1 TMPDIR=$Q/tmp HF_HUB_OFFLINE=1
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
export TT_DIT_CACHE_DIR=/home/smarton/fasth3/data/t1444/dit_cache T1707_SERVE=1
[ $MODE = ref ] && export T1717_WARM=77824:anc,79872:vw
O=$Q/out/$L; JOB=${TT_DEVICE_MCP_JOB_TAG:-nojob}; JOB=${JOB%%-*}; DL=$((START + BUDGET - 30))
export PYTHONPATH=$W:$B/ttnn:$B/tools T1707_ROOT=$Q T1707_OUT=$O T1707_DEADLINE=$DL T1707_LABEL=$L T1707_MODE=$MODE T1707_PLAN=$PLAN
export T1707_FIRST=$SW/first.jpg T1707_LAST=$SW/last.jpg T1707_PROMPT=$SW/prompt.txt T1707_ADAPTERS=/home/smarton/models/lightx2v-h3-turbo
export T1735_VA=$S/voiceA-ref.wav T1735_VB=$S/voiceB-ref.wav T1735_VW=$S/voiceA-2nd.wav
export T1707_BUILD=1 T1707_STOP=$O/stop T1707_JOB=$JOB T1707_SHA=$(cat $W/COMMIT)
PYT="python -u -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider $DRV -k test_t1707"
if [ "$CHECK" = check ]; then cd $Q/cwd && exec $PYT --collect-only -q; fi
rm -f $O/stop; STOP=0; trap 'STOP=1; touch $O/stop' TERM INT
left=$((DL - $(date +%s)))
echo "T1735 $L: mode $MODE, plan $PLAN, tree $(cat $W/COMMIT), job $JOB, $left s, load1 $(cut -d' ' -f1 /proc/loadavg), $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
RUNLOG=$O/run-$(TZ=America/Los_Angeles date +%m%d-%H%M%S).log
( cd $Q/cwd && timeout --foreground -k 10 $((left + 25)) $PYT --timeout=$((left + 20)) > $RUNLOG 2>&1 ) &
PID=$!; wait $PID; rc=$?
[ $STOP = 1 ] && { wait $PID; rc=$?; }
echo "T1735 $L: pytest rc $rc, $(grep -c . $O/results.jsonl 2>/dev/null || echo 0) result lines, clips $(ls $O/clips 2>/dev/null | grep -c mp4), done=$([ -e $O/done ] && echo yes || echo no), log $RUNLOG"
grep -n -m 3 -E "Error|FAILED|Traceback|refus" $RUNLOG | cut -c1-300
tail -n 20 $RUNLOG | cut -c1-300
echo "T1735 end after $(($(date +%s) - START)) s"
[ -e $O/done ] && exit 0
{ [ $rc = 0 ] || [ $rc = 124 ] || [ -e $O/stopped ]; } && exit 7
exit 6
