#!/bin/bash
# Task 1717, blx04 broker job: the audio-ref first-step measure and the before/after pair. Each arm is its own process
# on a tree copy under $Q over build a29b7b89691c (models/ changes only), running drive1717.py (task 1707's driver plus
# arm a65 and the denoise-preamble timers) in ref mode: ref2va + the ref2v 4-step adapter, first+last picture anchors.
# Usage: run1717.sh <budget s, 150..570> <plan> <label:tree12> [<label:tree12> ...] [check]
# Ends by itself before its limit: 600 s, never more (user msg #945). The box log line is chainlib's (CHAIN_BOX).
# Exit 0: every arm wrote `done`; 7: stopped or out of time (send it again); 6: an arm's test failed; 3: an input is missing.
set -uo pipefail
START=$(date +%s); BUDGET=${1:?budget s}; PLAN=${2:?plan}; shift 2
MODE=run; ARMS=()
for a in "$@"; do [ "$a" = check ] && MODE=check || ARMS+=("$a"); done
[ ${#ARMS[@]} -ge 1 ] || { echo "T1717 no arm"; exit 2; }
{ [ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ]; } || { echo "T1717 budget $BUDGET outside 150..570"; exit 2; }
Q=/home/smarton/fasth3/data/t1717; B=/home/smarton/fasth3/data/builds/7521c0d87053; DRV=$Q/job/drive1717.py
IN=/home/smarton/fasth3/data/t1663/stage/in/t1663; WAV=/home/smarton/fasth3/private/audio-ref/t1707/in
A65=/home/smarton/fasth3/private/audio-ref/t1717/in/ref-a65.wav
for f in $B/build_Release/lib $DRV $IN/first.jpg $IN/last.jpg $IN/prompt.txt $WAV/ref-a5.wav $WAV/ref-a8.wav $A65 \
  /home/smarton/models/minimax-h3/transformer_ref /home/smarton/models/lightx2v-h3-turbo /home/smarton/fasth3/data/t1444/dit_cache; do
  [ -e $f ] || { echo "T1717_INPUT missing $f"; exit 3; }
done
for a in "${ARMS[@]}"; do [ -e $Q/tree-${a#*:}/COMMIT ] || { echo "T1717_INPUT missing tree of $a"; exit 3; }; done
mkdir -p $Q/tmp $Q/cwd $Q/out
{ [ ! -e $Q/cwd/ttnn ] && [ ! -e $Q/cwd/tt_metal ]; } || { echo "T1717 guard: $Q/cwd holds a ttnn or tt_metal folder"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
source $Q/job/unset.inc
export LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B PYTHONDONTWRITEBYTECODE=1 TMPDIR=$Q/tmp HF_HUB_OFFLINE=1
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
export TT_DIT_CACHE_DIR=/home/smarton/fasth3/data/t1444/dit_cache
words() {  # <tree> <seconds left>: the pytest line of one arm
  echo python -u -m pytest -c $1/pytest.ini --rootdir=$1 -p conftest -sv -p no:cacheprovider --timeout=$(($2 + 20)) $DRV -k test_t1707
}
vars() {  # <tree> <out> <deadline> <label>: the driver's settings of one arm
  echo PYTHONPATH=$1:$B/ttnn:$B/tools T1707_ROOT=$Q T1707_OUT=$2 T1707_DEADLINE=$3 T1707_LABEL=$4 T1707_MODE=ref T1707_PLAN=$PLAN \
    T1707_FIRST=$IN/first.jpg T1707_LAST=$IN/last.jpg T1707_PROMPT=$IN/prompt.txt T1707_A5=$WAV/ref-a5.wav T1707_A8=$WAV/ref-a8.wav \
    T1707_A65=$A65 T1707_ADAPTERS=/home/smarton/models/lightx2v-h3-turbo
}
if [ "$MODE" = check ]; then  # CPU only: each tree imports and collects the driver's test, no device open
  for a in "${ARMS[@]}"; do
    W=$Q/tree-${a#*:}; mkdir -p $Q/tmp/collect
    ( cd $Q/cwd && env $(vars $W $Q/tmp/collect 0 check) $(words $W 60) --collect-only -q 2>&1 | tail -n 4 )
    echo "check $a rc=$?"
  done
  exit 0
fi
RUNID=j$(TZ=America/Los_Angeles date +%m%d-%H%M%S); O=$Q/out/$RUNID; mkdir -p $O; ln -sfn $RUNID $Q/out/last
JOB=${TT_DEVICE_MCP_JOB_TAG:-nojob}; JOB=${JOB%%-*}
STOP=0; trap 'STOP=1; touch $O/stop' TERM INT
arm() {  # <label> <tree sha12> <deadline, epoch s>
  local L=$1 W=$Q/tree-$2 DL=$3 left rc; left=$((DL - $(date +%s)))
  [ $STOP = 0 ] || { echo "T1717 $L: stopped, not started"; return 7; }
  [ $left -ge 90 ] || { echo "T1717 $L: only $left s left, not started"; return 7; }
  mkdir -p $O/$L; echo "T1717 $L: tree $2, $left s, load1 $(cut -d' ' -f1 /proc/loadavg), $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
  ( cd $Q/cwd && env $(vars $W $O/$L $DL $L) T1707_BUILD=1 T1707_STOP=$O/stop T1707_JOB=$JOB T1707_SHA=$(cat $W/COMMIT) \
      timeout --foreground -k 10 $((left + 25)) $(words $W $left) > $O/$L/run.log 2>&1 )
  rc=$?; date -u +%Y-%m-%dT%H:%M:%S.%NZ > $O/$L/exit_at; echo $rc > $O/$L/pytest_rc
  echo "T1717 $L: pytest rc $rc, $(grep -c . $O/$L/results.jsonl 2>/dev/null || echo 0) result lines, done=$([ -e $O/$L/done ] && echo yes || echo no)"
  grep -n -m 3 -E "Error|FAILED|Traceback|refus" $O/$L/run.log | cut -c1-300
  tail -n 20 $O/$L/run.log | cut -c1-300
  [ -e $O/$L/done ] && return 0
  [ $rc = 0 ] || [ $rc = 124 ] || [ -e $O/$L/stopped ] && return 7
  return 6
}
R=0; N=${#ARMS[@]}; i=0
for a in "${ARMS[@]}"; do
  i=$((i + 1))
  arm ${a%%:*} ${a#*:} $((START + BUDGET * i / N - 30)) || { r=$?; [ $R = 6 ] || R=$r; }
done
python $Q/job/rows1717.py $O 2>&1 | cut -c1-600 || true
echo "T1717 end rc $R after $(($(date +%s) - START)) s, out $O"
exit $R
