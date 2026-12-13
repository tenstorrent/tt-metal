#!/bin/bash
# Task 1716, blx04 broker job: device before/after of the reference-rows cut on the exact landed head. Arm "before" is
# 2714361fe8e8 (the serve line), arm "after" is 2e1ce1686eb7 (the landed cut); each is its own process on a tree copy
# under $Q/stage over build a29b7b89691c (the change touches models/ only). Each runs task 1707's driver (a copy,
# job/drive1707.py) in ref mode (ref2va + the ref2v 4-step adapter, as serving routes an audio-ref request), same plan and seed:
# a5-s42 (first request), a5-s42 again (kept rows in the after arm), a8-s42 (a new soundtrack: a miss); a one-arm job adds
# anc-s42 (the same clip with no audio ref) while time is left.
# Usage: run1716.sh <budget s, 150..570> <before|after|both|check> <tag>. Ends by itself before its limit: 600 s, never more (user msg #945).
# Exit 0: every arm of the job has its three requests in results.jsonl; 7: stopped or out of time (send it again);
# 6: an arm's test failed; 3: an input is missing.
set -uo pipefail
START=$(date +%s); BUDGET=${1:?budget s}; MODE=${2:?before|after|both|check}; TAG=${3:-x}
{ [ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ]; } || { echo "T1716 budget $BUDGET outside 150..570"; exit 2; }
Q=/home/smarton/fasth3/data/t1716; B=/home/smarton/fasth3/data/builds/a29b7b89691c; DRV=$Q/job/drive1707.py
BEFORE=2714361fe8e8; AFTER=2e1ce1686eb7
IN=/home/smarton/fasth3/data/t1663/stage/in/t1663; WAV=/home/smarton/fasth3/private/audio-ref/t1707/in
for f in $B/build_Release/lib $DRV $Q/stage/tree-$BEFORE/COMMIT $Q/stage/tree-$AFTER/COMMIT $IN/first.jpg $IN/last.jpg $IN/prompt.txt \
  $WAV/ref-a5.wav $WAV/ref-a8.wav /home/smarton/models/minimax-h3/transformer_ref /home/smarton/models/lightx2v-h3-turbo \
  /home/smarton/fasth3/data/t1444/dit_cache; do
  [ -e $f ] || { echo "T1716_INPUT missing $f"; exit 3; }
done
mkdir -p $Q/tmp $Q/cwd $Q/out
{ [ ! -e $Q/cwd/ttnn ] && [ ! -e $Q/cwd/tt_metal ]; } || { echo "T1716 guard: $Q/cwd holds a ttnn or tt_metal folder"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
source $Q/job/unset.inc
export LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B PYTHONDONTWRITEBYTECODE=1 TMPDIR=$Q/tmp HF_HUB_OFFLINE=1
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
export TT_DIT_CACHE_DIR=/home/smarton/fasth3/data/t1444/dit_cache
words() {  # <tree> <seconds left>: the pytest line of one arm
  echo python -u -m pytest -c $1/pytest.ini --rootdir=$1 -p conftest -sv -p no:cacheprovider --timeout=$(($2 + 20)) $DRV -k test_t1707
}
if [ "$MODE" = check ]; then  # CPU only: both trees import and collect the driver's test, no device open
  for s in $BEFORE $AFTER; do
    W=$Q/stage/tree-$s; mkdir -p $Q/tmp/collect
    ( cd $Q/cwd && PYTHONPATH=$W:$B/ttnn:$B/tools T1707_ROOT=$Q T1707_OUT=$Q/tmp/collect T1707_DEADLINE=0 T1707_LABEL=check T1707_MODE=ref \
        T1707_PLAN=a5-s42,a5-s42,a8-s42 T1707_FIRST=$IN/first.jpg T1707_LAST=$IN/last.jpg T1707_PROMPT=$IN/prompt.txt T1707_A5=$WAV/ref-a5.wav \
        T1707_A8=$WAV/ref-a8.wav T1707_ADAPTERS=/home/smarton/models/lightx2v-h3-turbo $(words $W 60) --collect-only -q 2>&1 | tail -n 4 )
    echo "check $s rc=$?"
  done
  exit 0
fi
case $MODE in
  before|after|both) PLAN=a5-s42,a5-s42,a8-s42,anc-s42,a5-s43,anc-s43,a5-s44,anc-s44 ;;  # the three judged requests first; the twin and seeds 43, 44 with their twins while time is left (message id 5048)
  *) echo "T1716 mode $MODE: before|after|both|check"; exit 2 ;;
esac
JOB=${TT_DEVICE_MCP_JOB_TAG:-nojob}; JOB=${JOB%%-*}
STOPF=$Q/out/$TAG.stop; rm -f $STOPF; trap 'touch $STOPF' TERM INT
rows() { grep -c '"frames_sha256": "' $1/results.jsonl 2>/dev/null || true; }
arm() {  # <before|after> <tree sha12> <deadline, epoch s>
  local L=$TAG-$1 W=$Q/stage/tree-$2 DL=$3 left rc n O; O=$Q/out/$L; left=$((DL - $(date +%s)))
  [ ! -e $STOPF ] || { echo "T1716 $L: stopped, not started"; return 7; }
  [ $left -ge 90 ] || { echo "T1716 $L: only $left s left, not started"; return 7; }
  mkdir -p $O; echo "T1716 $L: box blx04, tree $2, $left s, load1 $(cut -d' ' -f1 /proc/loadavg), $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
  ( cd $Q/cwd && PYTHONPATH=$W:$B/ttnn:$B/tools T1707_ROOT=$Q T1707_OUT=$O T1707_DEADLINE=$DL T1707_LABEL=$L T1707_MODE=ref \
      T1707_PLAN=$PLAN T1707_BUILD=1 T1707_STOP=$STOPF T1707_JOB=$JOB T1707_SHA=$(cat $W/COMMIT) T1707_FIRST=$IN/first.jpg \
      T1707_LAST=$IN/last.jpg T1707_PROMPT=$IN/prompt.txt T1707_A5=$WAV/ref-a5.wav T1707_A8=$WAV/ref-a8.wav \
      T1707_ADAPTERS=/home/smarton/models/lightx2v-h3-turbo timeout --foreground -k 10 $((left + 25)) $(words $W $left) > $O/run.log 2>&1 )
  rc=$?; n=$(rows $O)
  echo "T1716 $L: pytest rc $rc, ${n:-0} request rows, done=$([ -e $O/done ] && echo yes || echo no), load1 $(cut -d' ' -f1 /proc/loadavg), $(($(date +%s) - START)) s into the job"
  grep -n -m 3 -E "Error|FAILED|Traceback|refus" $O/run.log | cut -c1-300
  tail -n 20 $O/run.log | cut -c1-300
  [ "${n:-0}" -ge 3 ] && ! grep -q '"event": "clip_failed"' $O/results.jsonl && return 0
  grep -q '"event": "clip_failed"' $O/results.jsonl 2>/dev/null && return 6
  [ $rc = 0 ] || [ $rc = 124 ] || [ -e $O/stopped ] && return 7
  return 6
}
R=0
case $MODE in
  before) arm before $BEFORE $((START + BUDGET - 30)) || R=$? ;;
  after) arm after $AFTER $((START + BUDGET - 30)) || R=$? ;;
  both)
    arm before $BEFORE $((START + BUDGET / 2 - 10)) || R=$?
    arm after $AFTER $((START + BUDGET - 30)) || { r=$?; [ $R = 6 ] || R=$r; } ;;
esac
echo "T1716 end rc $R after $(($(date +%s) - START)) s, tag $TAG, mode $MODE"
exit $R
