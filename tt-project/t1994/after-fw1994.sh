#!/bin/bash
# Task 1994: the mechanical reads of job j1 (8 + 3 LCM = w83a, left, against 8 + 2 LCM = w82a, right, same noise), after
# the chain's job ends: the pairs file, clip rows + sheet (stage-pic1994.sh), common-mask flicker (stage-flk1994.sh),
# 2x crops, VBench, the rule's lines (judge1994.py) and the seconds (secs1994.py). t1971's after-fw.sh form.
# It opens no clip to judge it and posts nothing: the look and the ROWS / VERDICT notes are the worker's.
# usage: [T1994_WAIT=1] bash after-fw1994.sh
#   T1994_WAIT=1: first wait (at most 5 h) for the chain t1994-c1 to end: its .done file, written by the chain's EXIT trap.
# Safe to rerun: rows that exist are kept, fasth3-score skips scored clips.
# VBench route: the device backend on yyz2-c21u08 (through its broker, fasth3-score --device) only when one ssh test of
# the box passes (spec update 11:55 PST 12-16); else the CPU route, with 'CPU-scored: yyz2-c21u08 down' beside the rows.
set -u
ROOT=/home/smarton/fasth3/tt-metal
T=$ROOT/tt-project/t1994
D=/home/smarton/fasth3/data/t1994
PY=$ROOT/python_env/bin/python
CPU=$ROOT/tt-project/harness/bin/fasth3-cpu
SCORE=$ROOT/tt-project/harness/bin/fasth3-score
PIC=${T1994_PICTURE:-/home/smarton/fasth3/data/t1912/in/home.png}
SHEETS=/home/smarton/fasth3/private/web-default-forwards
ARM=w82a; REF=w83a
R=$D/read/$ARM
say() { echo "after-fw1994 $(TZ=America/Los_Angeles date '+%H:%M:%S %Z'): $*"; }

if [ "${T1994_WAIT:-0}" = 1 ]; then
  n=0
  while [ ! -f $D/t1994-c1.done ]; do
    n=$((n + 1)); [ $n -gt 300 ] && { say "the chain did not end in 5 h"; exit 4; }
    sleep 60
  done
  say "chain ended with $(cat $D/t1994-c1.done)"
fi
[ -s $D/out/j1/clips.jsonl ] || { say "no $D/out/j1/clips.jsonl"; exit 1; }
[ -f "$PIC" ] || { say "no picture $PIC"; exit 1; }
mkdir -p $R $D/score $SHEETS/$ARM

# 1. the pairs file: one line a seed both arms timed and exported
P=$R/pairs-$REF-$ARM.tsv
$CPU $PY $T/pairs1994.py $D/out/j1 $REF $ARM $R --picture $PIC --name $ARM || { say "pairs1994.py failed"; exit 1; }
[ -s "$P" ] || { say "no pairs file ($P)"; exit 1; }
NP=$(grep -cv '^#' "$P")
say "pairs $P: $NP seed(s)"
[ "$NP" = 3 ] || say "expected 3 seeds, got $NP"

# 2. VBench, in the background: left = l83, right = l82 (judge1994.py's default log names)
LIST=$D/score/list-j1.txt
: > $LIST.new
while IFS=$'\t' read -r l r t rest; do
  [ -z "${l:-}" ] && continue; case "$l" in \#*) continue;; esac
  s=${t##*-s}
  echo "$l t1994-j1-$ARM-l83-s$s - $D/score/j1-$ARM-l83-s$s.log" >> $LIST.new
  echo "$r t1994-j1-$ARM-l82-s$s - $D/score/j1-$ARM-l82-s$s.log" >> $LIST.new
done < "$P"
mv $LIST.new $LIST
(
  timeout 15 ssh -o BatchMode=yes -o ConnectTimeout=10 yyz2-c21u08 true; rc=$?
  say "yyz2-c21u08 ssh test rc=$rc"
  if [ $rc = 0 ]; then
    $SCORE --device --list $LIST; src=$?
    say "score (device backend) exit $src"
    echo "device backend: wide sweeps and first reads" > $D/read/vbench-route-j1.txt
  else
    src=1; echo "yyz2-c21u08 ssh test rc=$rc" > $D/read/vbench-route-j1.txt
  fi
  if [ $src != 0 ]; then
    $SCORE --list $LIST; src=$?
    say "score (CPU route) exit $src"
    echo "CPU-scored: yyz2-c21u08 down" >> $D/read/vbench-route-j1.txt
  fi
  echo $src > $D/score/j1.rc
) &
SP=$!

# 3. clip rows + sheet, flicker, crops (CPU reads on yyz2-c31u02; crops here through fasth3-cpu)
rc=0
if [ ! -s $R/rows-$ARM.jsonl ]; then
  ttp lock --cpu yyz2-c31u02 -- bash $T/stage-pic1994.sh $ARM "$P" $R $SHEETS/$ARM l83 l82 "8 + 3 LCM" "8 + 2 LCM" \
    || { say "stage-pic failed"; rc=2; }
fi
if [ ! -s $R/flk-$ARM.jsonl ]; then
  ttp lock --cpu yyz2-c31u02 -- bash $T/stage-flk1994.sh $ARM "$P" $R || { say "stage-flk failed"; rc=2; }
fi
$CPU $PY $T/crop1994.py "$P" $SHEETS/$ARM "8 + 3 LCM" "8 + 2 LCM" > $R/crops-$ARM.txt 2>&1 || { say "crops failed"; rc=2; }
chmod a+rx $SHEETS/$ARM 2>/dev/null; chmod a+r $SHEETS/$ARM/* 2>/dev/null
wait $SP
[ "$(cat $D/score/j1.rc 2>/dev/null)" = 0 ] || { say "scoring did not finish: $(cat $D/score/j1.rc 2>/dev/null)"; rc=3; }

# 4. the rule's lines and the seconds
if [ -s $R/rows-$ARM.jsonl ]; then
  python3 $T/judge1994.py $ARM --forwards > $R/judge-$ARM.txt 2>&1 || { say "judge failed"; rc=2; }
fi
python3 $T/secs1994.py $D/out/j1/clips.jsonl > $D/read/secs-j1.txt 2>&1 || { say "secs failed"; rc=2; }
say "done rc=$rc: $R/judge-$ARM.txt $D/read/secs-j1.txt sheets $SHEETS/$ARM"
exit $rc
