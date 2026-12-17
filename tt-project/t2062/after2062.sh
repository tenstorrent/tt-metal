#!/bin/bash
# Task 2062: the mechanical reads of one job, after it ends: per arm against `srv` (as served, left) from the same noise,
# the pairs file, clip rows + 2x2 sheet (stage-pic2062.sh, with each side's frame-difference pane), common-mask
# still-pixel flicker (stage-flk2062.sh), the background-stability rows (t990/bgstab.py, order 6745), 2x crops of the
# subject and of the tool's own still-background box (crop2062.py), VBench (fasth3-score), the rule's lines (judge2062.py) and
# the seconds (secs2062.py). It opens no clip to judge it and posts nothing: the look and the ROWS note are the worker's.
# usage: bash after2062.sh <job> <arm> [<arm> ...]      after2062.sh j1 small03 ssmall;  after2062.sh j2 scard;
#        after2062.sh j3 ssmall (j3 only when j1 failed). Each arm is read against `srv` of the SAME job.
# Pairs land in $SHEETS/t2062-<arm>/, rows in $D/read/<arm>/ (one job an arm folder: its file `job` names it).
# AFTER_PARTS=local: only the reads on blx04's own CPUs (pairs, crops, background stability), which seq2062.sh keeps
# off the host while a job of ours is timed; AFTER_PARTS=remote: the rest (scoring, clip rows, sheet, flicker, judge,
# seconds). Safe to rerun: rows that exist are kept, fasth3-score skips scored clips.
set -u
ROOT=/home/smarton/fasth3/tt-metal
T=$ROOT/tt-project/t2062
D=/home/smarton/fasth3/data/t2062
PY=$ROOT/python_env/bin/python
CPU=$ROOT/tt-project/harness/bin/fasth3-cpu
SCORE=$ROOT/tt-project/harness/bin/fasth3-score
TTP=$ROOT/tt-project/harness/bin/ttp
PIC=/home/smarton/fasth3/data/t1912/in/home.png
SHEETS=/home/smarton/fasth3/private/t2062/pairs
STAMP=${T2062_STAMP:-"yyz2-c21u08 12-17 0f426385c2fe"}   # box, render date (PST) and tree commit, on every pane
JOB=$1; shift
PARTS=${AFTER_PARTS:-all}
say() { echo "after2062 $JOB $(TZ=America/Los_Angeles date '+%H:%M:%S %Z'): $*"; }
label() { case $1 in fast31a) echo "fast 3 + 1 (Fast checkbox)";; e41) echo "4 + 1 + colour step + refine sound";;
  e51) echo "5 + 1 + colour step + refine sound";; e31cs) echo "3 + 1 + colour step + refine sound (by key)";; *) echo "$1";; esac; }
O=$D/out/$JOB
[ -s $O/clips.jsonl ] || { say "no $O/clips.jsonl"; exit 1; }
# one job an arm folder: ssmall is in j1 and in j3, and rows that exist are kept
for ARM in "$@"; do
  [ $ARM != srv ] || { say "srv is the comparison side of every arm, not an arm"; exit 1; }
  J=$(cat $D/read/$ARM/job 2>/dev/null)
  [ "${J:-$JOB}" = $JOB ] || { say "$D/read/$ARM holds job $J's reads of $ARM: move it and $SHEETS/t2062-$ARM away first"; exit 1; }
done
mkdir -p $D/score $D/read
rc=0

# 1. pairs files and the scoring list (srv's clips once a job)
LIST=$D/score/list-$JOB.txt; : > $LIST.new
for ARM in "$@"; do
  R=$D/read/$ARM; mkdir -p $R $SHEETS/t2062-$ARM; echo $JOB > $R/job
  $CPU $PY $T/pairs2062.py $O srv $ARM $R --picture $PIC --name $ARM > $R/pairs.log 2>&1 || { say "pairs2062.py failed for $ARM"; rc=1; continue; }
  P=$R/pairs-srv-$ARM.tsv
  [ -s "$P" ] || { say "no pairs file ($P)"; rc=1; continue; }
  say "$ARM: $(grep -cv '^#' "$P") seed(s) in $P"
  while IFS=$'\t' read -r l r t rest; do
    [ -z "${l:-}" ] && continue; case "$l" in \#*) continue;; esac
    s=${t##*-s}
    grep -q " $D/score/$JOB-srv-s$s.log\$" $LIST.new || echo "$l t2062-$JOB-srv-s$s - $D/score/$JOB-srv-s$s.log" >> $LIST.new
    echo "$r t2062-$JOB-$ARM-s$s - $D/score/$JOB-$ARM-s$s.log" >> $LIST.new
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
  R=$D/read/$ARM; P=$R/pairs-srv-$ARM.tsv; LL="8 + 3 as served  $STAMP"; RL="$(label $ARM)  $STAMP"
  [ -s "$P" ] || continue
  if [ $PARTS != local ] && [ ! -s $R/rows-$ARM.jsonl ]; then
    $TTP lock --cpu yyz2-c31u02 -- bash $T/stage-pic2062.sh $ARM "$P" $R $SHEETS/t2062-$ARM srv $ARM "$LL" "$RL" diff > $R/stage-pic.log 2>&1 \
      || { say "stage-pic failed for $ARM: $(tail -1 $R/stage-pic.log | cut -c1-200)"; rc=2; }
  fi
  if [ $PARTS != local ] && [ ! -s $R/flk-$ARM.jsonl ]; then
    $TTP lock --cpu yyz2-c31u02 -- bash $T/stage-flk2062.sh $ARM "$P" $R > $R/stage-flk.log 2>&1 \
      || { say "stage-flk failed for $ARM: $(tail -1 $R/stage-flk.log | cut -c1-200)"; rc=2; }
  fi
  if [ $PARTS != remote ] && [ ! -s $R/bgstab-$ARM.jsonl ]; then
    awk -F'\t' '!/^#/ && NF {print $3, $1, $2}' "$P" > $R/bgpairs-$ARM.txt
    $CPU $PY $ROOT/tt-project/t990/bgstab.py --pairs $R/bgpairs-$ARM.txt --out $R/bgstab-$ARM.jsonl --viz $SHEETS/t2062-$ARM/bg > $R/bgstab.log 2>&1 \
      || { say "bgstab failed for $ARM: $(tail -1 $R/bgstab.log | cut -c1-200)"; rc=2; }
  fi
  [ $PARTS = remote ] || { CROP_BG_ROWS=$R/bgstab-$ARM.jsonl $CPU $PY $T/crop2062.py "$P" $SHEETS/t2062-$ARM "$LL" "$RL" > $R/crops-$ARM.txt 2>&1 || { say "crops failed for $ARM"; rc=2; }; }
  chmod -R a+rX $SHEETS/t2062-$ARM 2>/dev/null
done
[ $PARTS != local ] || { say "local parts done rc=$rc"; exit $rc; }
wait $SP
[ "$(cat $D/score/$JOB.rc 2>/dev/null)" = 0 ] || { say "scoring did not finish: $(cat $D/score/$JOB.rc 2>/dev/null)"; rc=3; }

# 3. the rule's lines and the seconds
for ARM in "$@"; do
  R=$D/read/$ARM
  [ -s $R/rows-$ARM.jsonl ] || continue
  python3 $T/judge2062.py $ARM --forwards --vb-left "$D/score/$JOB-srv-s%s.log" --vb-right "$D/score/$JOB-$ARM-s%s.log" > $R/judge-$ARM.txt 2>&1 \
    || { say "judge failed for $ARM"; rc=2; }
done
python3 $T/secs2062.py $O/clips.jsonl > $D/read/secs-$JOB.txt 2>&1 || { say "secs failed"; rc=2; }
say "done rc=$rc: $D/read/{$(echo "$@" | tr ' ' ',')}/judge-*.txt $D/read/secs-$JOB.txt sheets $SHEETS/t2062-<arm>"
exit $rc
