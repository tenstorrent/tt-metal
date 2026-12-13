#!/bin/bash
# Task 1717 part B (order o675), blx04 broker job: the LightX2V padded-length arms as served, one process, one model
# load. run1717.sh's pattern for the driver drive1717b.py in fl mode (t2va + the fl2v 4-step adapter, leaf already in
# the DiT cache: no build), on the tree copy $Q/tree-<sha12> over build a29b7b89691c, with the serving worker's env
# keys and its rung rule (T1707_SERVE=1: a rung every 2048 rows), read from the serving project and changed nowhere.
# Usage: run1717b.sh <budget s, 150..570> <plan> <label:tree12> [check]
# Plan arms: flp (served-length prompt, 79872), flq (same request, 1024 rungs: 78848), fl (our prompt, 77824), tx.
# Ends by itself before its limit: 600 s, never more (user msg #945). The box log line is chainlib's (CHAIN_BOX).
# Exit 0: the whole plan ran; 7: stopped or out of time (the rows it has count); 6: the test failed; 3: an input is missing.
set -uo pipefail
START=$(date +%s); BUDGET=${1:?budget s}; PLAN=${2:?plan}; ARM=${3:?label:tree12}; MODE=${4:-run}
{ [ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ]; } || { echo "T1717B budget $BUDGET outside 150..570"; exit 2; }
Q=/home/smarton/fasth3/data/t1717; B=/home/smarton/fasth3/data/builds/a29b7b89691c; DRV=$Q/job/drive1717b.py
IN=/home/smarton/fasth3/data/t1663/stage/in/t1663; PLONG=$Q/job/prompt-long.txt
L=${ARM%%:*}; W=$Q/tree-${ARM#*:}
for f in $B/build_Release/lib $DRV $IN/first.jpg $IN/last.jpg $IN/prompt.txt $PLONG $W/COMMIT $W/pytest.ini \
  /home/smarton/models/minimax-h3/transformer \
  /home/smarton/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors \
  /home/smarton/fasth3/data/t1444/dit_cache; do
  [ -e $f ] || { echo "T1717B_INPUT missing $f"; exit 3; }
done
mkdir -p $Q/tmp $Q/cwd $Q/out
{ [ ! -e $Q/cwd/ttnn ] && [ ! -e $Q/cwd/tt_metal ]; } || { echo "T1717B guard: $Q/cwd holds a ttnn or tt_metal folder"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
source $Q/job/unset.inc
export LD_LIBRARY_PATH=$B/build_Release/lib TT_METAL_HOME=$B PYTHONDONTWRITEBYTECODE=1 TMPDIR=$Q/tmp HF_HUB_OFFLINE=1
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
export TT_DIT_CACHE_DIR=/home/smarton/fasth3/data/t1444/dit_cache
# the serving worker's keys for a LightX2V first+last request, as job1717b.sh reads them
export T1707_SERVE=1 MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0 MINIMAX_H3_PROMPT_KEYFRAMES=1 MINIMAX_H3_LORA_STRENGTH=1.0 MINIMAX_H3_VIDEO_SHIFT=6.0
words() {  # <seconds left>: the pytest line
  echo python -u -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider --timeout=$(($1 + 20)) $DRV -k test_t1717b
}
vars() {  # <out> <deadline> <label>: the driver's settings
  echo PYTHONPATH=$W:$B/ttnn:$B/tools T1707_ROOT=$Q T1707_OUT=$1 T1707_DEADLINE=$2 T1707_LABEL=$3 T1707_MODE=fl T1707_PLAN=$PLAN \
    T1707_FIRST=$IN/first.jpg T1707_LAST=$IN/last.jpg T1707_PROMPT=$IN/prompt.txt T1717_PROMPT_LONG=$PLONG \
    T1707_ADAPTERS=/home/smarton/models/lightx2v-h3-turbo T1707_BUILD=0
}
if [ "$MODE" = check ]; then  # CPU only: the tree imports and collects the driver's test, no device open
  mkdir -p $Q/tmp/collect
  ( cd $Q/cwd && env $(vars $Q/tmp/collect 0 check) $(words 60) --collect-only -q 2>&1 | tail -n 4 )
  echo "check $ARM rc=$?"
  exit 0
fi
[ "$MODE" = run ] || { echo "T1717B: run or check"; exit 2; }
RUNID=p$(TZ=America/Los_Angeles date +%m%d-%H%M%S); O=$Q/out/$RUNID; mkdir -p $O/$L; ln -sfn $RUNID $Q/out/lastpad
JOB=${TT_DEVICE_MCP_JOB_TAG:-nojob}; JOB=${JOB%%-*}
trap 'touch $O/stop' TERM INT
DL=$((START + BUDGET - 30)); left=$((DL - $(date +%s)))
echo "T1717B $L: tree ${ARM#*:}, $left s, load1 $(cut -d' ' -f1 /proc/loadavg), $(TZ=America/Los_Angeles date '+%H:%M:%S PST'), plan $PLAN"
( cd $Q/cwd && env $(vars $O/$L $DL $L) T1707_STOP=$O/stop T1707_JOB=$JOB T1707_SHA=$(cat $W/COMMIT) \
    timeout --foreground -k 10 $((left + 25)) $(words $left) > $O/$L/run.log 2>&1 )
rc=$?
echo "T1717B $L: pytest rc $rc, $(grep -c . $O/$L/results.jsonl 2>/dev/null || echo 0) result lines, done=$([ -e $O/$L/done ] && echo yes || echo no)"
grep -n -m 3 -E "Error|FAILED|Traceback|refus" $O/$L/run.log | cut -c1-300
tail -n 20 $O/$L/run.log | cut -c1-300
grep -h -o -E "packed sequence [0-9]+ -> bucket [0-9]+" $O/$L/run.log | sort | uniq -c
python $Q/job/rows1717b.py $O/$L/results.jsonl > $O/rows.md 2>&1; cut -c1-400 $O/rows.md
if [ -e $O/$L/done ]; then R=0; elif [ $rc = 0 ] || [ $rc = 124 ] || [ -e $O/$L/stopped ]; then R=7; else R=6; fi
echo "T1717B end rc $R after $(($(date +%s) - START)) s, out $O"
exit $R
