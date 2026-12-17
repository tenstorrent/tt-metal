#!/bin/bash
# Task 1998: the mechanical reads of one job, after it ends: per arm against `srv` (as served, left) from the same noise,
# the pairs file, clip rows + 2x2 sheet (stage-pic1998.sh, with each side's frame-difference pane), common-mask
# still-pixel flicker (stage-flk1998.sh), the background-stability rows (t990/bgstab.py, order 6745), 2x crops of the
# subject and of the tool's own still-background box (crop1998.py), VBench (fasth3-score), the rule's lines (judge1998.py) and
# the seconds (secs1998.py). It opens no clip to judge it and posts nothing: the look and the ROWS note are the worker's.
# usage: bash after1998.sh <job> <arm> [<arm> ...]      e.g. after1998.sh j1 sol3;  after1998.sh j2 qkv sol3qkv
# AFTER_PARTS=local: only the reads on blx04's own CPUs (pairs, crops, background stability), which seq1998.sh keeps
# off the host while a job of ours is timed; AFTER_PARTS=remote: the rest (scoring, clip rows, sheet, flicker, judge,
# seconds). Safe to rerun: rows that exist are kept, fasth3-score skips scored clips.
set -u
ROOT=/home/smarton/fasth3/tt-metal
T=$ROOT/tt-project/t2034
D=/home/smarton/fasth3/data/t2034
PY=$ROOT/python_env/bin/python
CPU=$ROOT/tt-project/harness/bin/fasth3-cpu
SCORE=$ROOT/tt-project/harness/bin/fasth3-score
TTP=$ROOT/tt-project/harness/bin/ttp
PIC=/home/smarton/fasth3/data/t1912/in/home.png
SHEETS=/home/smarton/fasth3/private/web-default-beyond-list
STAMP=${T1998_STAMP:-"yyz2-c21u08 12-17 4f60c90b109a"}   # render date, box and tree commit, on every pane
JOB=$1; shift
PARTS=${AFTER_PARTS:-all}
say() { echo "after1998 $JOB $(TZ=America/Los_Angeles date '+%H:%M:%S %Z'): $*"; }
label() { case $1 in sol12) echo "Sol on full fwd 1-2, fwd 3 dense";; sol3) echo "Sol on 3 full fwd";; qkv) echo "to_qkv lofi";; sol3qkv) echo "Sol 3 full + qkv lofi";;
  small05) echo "first pass 672x384 proxy";; *) echo "$1";; esac; }
O=$D/out/$JOB
[ -s $O/clips.jsonl ] || { say "no $O/clips.jsonl"; exit 1; }
mkdir -p $D/score $D/read
rc=0

# 1. pairs files and the scoring list (srv's clips once a job)
LIST=$D/score/list-$JOB.txt; : > $LIST.new
for ARM in "$@"; do
  R=$D/read/$ARM; mkdir -p $R $SHEETS/$ARM
  $CPU $PY $T/pairs1998.py $O srv $ARM $R --picture $PIC --name $ARM > $R/pairs.log 2>&1 || { say "pairs1998.py failed for $ARM"; rc=1; continue; }
  P=$R/pairs-srv-$ARM.tsv
  [ -s "$P" ] || { say "no pairs file ($P)"; rc=1; continue; }
  say "$ARM: $(grep -cv '^#' "$P") seed(s) in $P"
  while IFS=$'\t' read -r l r t rest; do
    [ -z "${l:-}" ] && continue; case "$l" in \#*) continue;; esac
    s=${t##*-s}
    grep -q " $D/score/$JOB-srv-s$s.log\$" $LIST.new || echo "$l t1998-$JOB-srv-s$s - $D/score/$JOB-srv-s$s.log" >> $LIST.new
    echo "$r t1998-$JOB-$ARM-s$s - $D/score/$JOB-$ARM-s$s.log" >> $LIST.new
  done < "$P"
done
mv $LIST.new $LIST
SP=
[ $PARTS = local ] || {
(
  timeout 15 ssh -o BatchMode=yes -o ConnectTimeout=10 yyz2-c21u08 true; r=$?
  say "yyz2-c21u08 ssh test rc=$r"
  if [ $r = 0 ]; then
    $SCORE --device --list $LIST; src=$?; say "score (device backend) exit $src"
    echo "device backend (yyz2-c21u08, through its broker)" > $D/read/vbench-route-$JOB.txt
  else
    src=1; echo "yyz2-c21u08 ssh test rc=$r" > $D/read/vbench-route-$JOB.txt
  fi
  if [ $src != 0 ]; then
    $SCORE --list $LIST; src=$?; say "score (CPU route) exit $src"
    echo "CPU-scored" >> $D/read/vbench-route-$JOB.txt
  fi
  echo $src > $D/score/$JOB.rc
) &
SP=$!
}

# 2. per arm: clip rows + sheet, flicker (CPU reads on yyz2-c31u02), crops and background stability (here, fasth3-cpu)
for ARM in "$@"; do
  R=$D/read/$ARM; P=$R/pairs-srv-$ARM.tsv; LL="as served  $STAMP"; RL="$(label $ARM)  $STAMP"
  [ -s "$P" ] || continue
  if [ $PARTS != local ] && [ ! -s $R/rows-$ARM.jsonl ]; then
    $TTP lock --cpu yyz2-c31u02 -- bash $T/stage-pic1998.sh $ARM "$P" $R $SHEETS/$ARM srv $ARM "$LL" "$RL" diff > $R/stage-pic.log 2>&1 \
      || { say "stage-pic failed for $ARM: $(tail -1 $R/stage-pic.log | cut -c1-200)"; rc=2; }
  fi
  if [ $PARTS != local ] && [ ! -s $R/flk-$ARM.jsonl ]; then
    $TTP lock --cpu yyz2-c31u02 -- bash $T/stage-flk1998.sh $ARM "$P" $R > $R/stage-flk.log 2>&1 \
      || { say "stage-flk failed for $ARM: $(tail -1 $R/stage-flk.log | cut -c1-200)"; rc=2; }
  fi
  if [ $PARTS != remote ] && [ ! -s $R/bgstab-$ARM.jsonl ]; then
    awk -F'\t' '!/^#/ && NF {print $3, $1, $2}' "$P" > $R/bgpairs-$ARM.txt
    $CPU $PY $ROOT/tt-project/t990/bgstab.py --pairs $R/bgpairs-$ARM.txt --out $R/bgstab-$ARM.jsonl --viz $SHEETS/$ARM/bg > $R/bgstab.log 2>&1 \
      || { say "bgstab failed for $ARM: $(tail -1 $R/bgstab.log | cut -c1-200)"; rc=2; }
  fi
  [ $PARTS = remote ] || { CROP_BG_ROWS=$R/bgstab-$ARM.jsonl $CPU $PY $T/crop1998.py "$P" $SHEETS/$ARM "$LL" "$RL" > $R/crops-$ARM.txt 2>&1 || { say "crops failed for $ARM"; rc=2; }; }
  chmod -R a+rX $SHEETS/$ARM 2>/dev/null
done
[ $PARTS != local ] || { say "local parts done rc=$rc"; exit $rc; }
wait $SP
[ "$(cat $D/score/$JOB.rc 2>/dev/null)" = 0 ] || { say "scoring did not finish: $(cat $D/score/$JOB.rc 2>/dev/null)"; rc=3; }

# 3. the rule's lines and the seconds
for ARM in "$@"; do
  R=$D/read/$ARM
  [ -s $R/rows-$ARM.jsonl ] || continue
  python3 $T/judge1998.py $ARM --forwards --vb-left "$D/score/$JOB-srv-s%s.log" --vb-right "$D/score/$JOB-$ARM-s%s.log" > $R/judge-$ARM.txt 2>&1 \
    || { say "judge failed for $ARM"; rc=2; }
done
python3 $T/secs1998.py $O/clips.jsonl > $D/read/secs-$JOB.txt 2>&1 || { say "secs failed"; rc=2; }
case $JOB in j5|j6) python3 $T/secs1998.py $O/clips.jsonl srv+srv2 sol12+sol12r > $D/read/secs-$JOB-joined.txt 2>&1;; esac
say "done rc=$rc: $D/read/{$(echo "$@" | tr ' ' ',')}/judge-*.txt $D/read/secs-$JOB.txt sheets $SHEETS"
exit $rc
