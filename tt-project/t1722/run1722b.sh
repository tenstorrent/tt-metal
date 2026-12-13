#!/bin/bash
# Task 1722, blx04 broker job: one arm of the audio-ref cut 4 device pair. An arm is one process on a tree copy (<tree>, with its
# COMMIT file) over build a29b7b89691c (the change touches models/ only), running task 1717's clip driver (a copy, job/drive1717.py)
# in ref mode (ref2va + the ref2v 4-step adapter, as serving routes an audio-ref request). Plan: a warm-up clip with a 6.5 s
# soundtrack, then a new 5 s soundtrack, a new 8 s soundtrack, the 5 s one again and the twin without audio, seed 42.
# Usage: run1722b.sh <budget s, 150..570> <label> <tree> <run id> [check]. Ends by itself before its limit (never over 600 s).
# Exit 0: the arm wrote `done`; 7: stopped or out of time (send it again); 6: the arm's test failed; 3: an input is missing.
set -uo pipefail
START=$(date +%s); BUDGET=${1:?budget s}; L=${2:?label}; W=${3:?tree}; RUNID=${4:?run id}; MODE=${5:-run}
{ [ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ]; } || { echo "T1722 budget $BUDGET outside 150..570"; exit 2; }
Q=/home/smarton/fasth3/data/t1722; B=/home/smarton/fasth3/data/builds/a29b7b89691c; DRV=$Q/job/drive1717.py
PLAN=${T1722_PLAN:-wa65-s42,a5-s42,a8-s42,a5-s42,anc-s42}
IN=/home/smarton/fasth3/data/t1663/stage/in/t1663; WAV=/home/smarton/fasth3/private/audio-ref/t1707/in
for f in $B/build_Release/lib $DRV $W/COMMIT $IN/first.jpg $IN/last.jpg $IN/prompt.txt $WAV/ref-a5.wav $WAV/ref-a8.wav \
  $Q/in/ref-a65.wav /home/smarton/models/minimax-h3/transformer_ref /home/smarton/models/lightx2v-h3-turbo \
  /home/smarton/fasth3/data/t1444/dit_cache; do
  [ -e $f ] || { echo "T1722_INPUT missing $f"; exit 3; }
done
mkdir -p $Q/tmp $Q/cwd $Q/out
{ [ ! -e $Q/cwd/ttnn ] && [ ! -e $Q/cwd/tt_metal ]; } || { echo "T1722 guard: $Q/cwd holds a ttnn or tt_metal folder"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
source $Q/job/unset.inc
unset MINIMAX_H3_AUDIO_T_SHARD
export LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B PYTHONDONTWRITEBYTECODE=1 TMPDIR=$Q/tmp HF_HUB_OFFLINE=1
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
export TT_DIT_CACHE_DIR=/home/smarton/fasth3/data/t1444/dit_cache
words() {  # <seconds left>: the pytest line of the arm
  echo python -u -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider --timeout=$(($1 + 20)) $DRV -k test_t1707
}
vars() {  # <out folder> <deadline> <label>: the driver's settings
  echo PYTHONPATH=$W:$B/ttnn:$B/tools T1707_ROOT=$Q T1707_OUT=$1 T1707_DEADLINE=$2 T1707_LABEL=$3 T1707_MODE=ref T1707_PLAN=$PLAN \
    T1707_FIRST=$IN/first.jpg T1707_LAST=$IN/last.jpg T1707_PROMPT=$IN/prompt.txt T1707_A5=$WAV/ref-a5.wav T1707_A8=$WAV/ref-a8.wav \
    T1707_A65=$Q/in/ref-a65.wav T1707_ADAPTERS=/home/smarton/models/lightx2v-h3-turbo
}
if [ "$MODE" = check ]; then  # CPU only: the tree imports and collects the driver's test, no device open
  mkdir -p $Q/tmp/collect
  ( cd $Q/cwd && env $(vars $Q/tmp/collect 0 check) $(words 60) --collect-only -q 2>&1 | tail -n 4 )
  exit 0
fi
O=$Q/out/$RUNID; mkdir -p $O; ln -sfn $RUNID $Q/out/last
JOB=${TT_DEVICE_MCP_JOB_TAG:-nojob}; JOB=${JOB%%-*}
STOP=0; trap 'STOP=1; touch $O/stop' TERM INT
DL=$((START + BUDGET - 30)); left=$((DL - $(date +%s))); R=0
if [ -e $O/$L/done ]; then echo "T1722 $L: already done in $O"
else
  [ ! -e $O/$L ] || mv $O/$L $O/$L.part$(date +%s)  # an unfinished try is set aside
  mkdir -p $O/$L; echo "T1722 $L: tree $(cut -c1-12 $W/COMMIT), $left s, load1 $(cut -d' ' -f1 /proc/loadavg), $(TZ=America/Los_Angeles date '+%H:%M:%S PST'), job $JOB"
  ( cd $Q/cwd && env $(vars $O/$L $DL $L) T1707_BUILD=1 T1707_STOP=$O/stop T1707_JOB=$JOB T1707_SHA=$(cat $W/COMMIT) \
      timeout --foreground -k 10 $((left + 25)) $(words $left) > $O/$L/run.log 2>&1 )
  rc=$?
  echo "T1722 $L: pytest rc $rc, $(grep -c . $O/$L/results.jsonl 2>/dev/null || echo 0) result lines, done=$([ -e $O/$L/done ] && echo yes || echo no)"
  grep -n -m 3 -E "Error|FAILED|Traceback|refus" $O/$L/run.log | cut -c1-300
  tail -n 20 $O/$L/run.log | cut -c1-300
  if [ -e $O/$L/done ]; then R=0; elif [ $rc = 0 ] || [ $rc = 124 ] || [ -e $O/$L/stopped ] || [ $STOP = 1 ]; then R=7; else R=6; fi
fi
python $Q/job/rows1722b.py $O 2>&1 | cut -c1-400 || true
echo "T1722 end rc $R after $(($(date +%s) - START)) s, out $O"
exit $R
