#!/bin/bash
# Task 2054: the mechanical reads of one arm (off, ov64) against `srv` (as served, left) of job j1, same seed, noise
# and pictures; what after2040.sh and finish-j3.sh ran for an arm, in their order:
#   1. the pairs file (pairs2054.py) and the scoring list; VBench on the scorer's device backend
#      (fasth3-score --device --list, beside the reads below; the CPU route when the device route gives nothing);
#   2. clip rows + 2x2 sheet (stage-pic2054.sh) and common-mask still-pixel flicker (stage-flk2054.sh), CPU reads on
#      yyz2-c31u02; the background-stability rows (t990/bgstab.py) and the 2x crops of the subject and of the tool's
#      own still-background box (crop2054.py), here through fasth3-cpu;
#   3. the pass line (judge2054.py) -> $D/read/<arm>/judge-<arm>.txt; when a line asks a CPU rescore, its list
#      $D/score/list-cpu-<arm>.txt is written (NOT run: the command is printed); when the rescore's logs are there,
#      judge-<arm>-cpu.txt is written from them (kept only when its rows are CPU rows).
# It opens no clip to judge it and posts nothing: the look is the worker's. The seconds (secs2054.py), the seam line
# (seam2054.py) and the fine-text lines (text2054.py) are their own commands.
# usage: bash after2054.sh <arm>        after2054.sh off;  after2054.sh ov64      (one after the other: both score srv)
# Everything lands in $D/read/<arm>/ (sheets and crops in its folder sheet/; T2054_SHEETS=<dir> puts them elsewhere).
# T2054_OUT=<dir>[,<dir>...]: the job's folders, in order (default $D/out/j1 and $D/out/j1-<n>, a re-sent job).
# T2054_STAMP: box, render date (PST) and tree commit, on every pane. T2054_DATA=<dir> replaces $D (a dry run).
# AFTER_PARTS=local: only the reads on blx04's own CPUs (pairs, background stability, crops); AFTER_PARTS=remote: the
# rest (scoring, clip rows, sheet, flicker, judge). Safe to rerun: rows that exist are kept, scored clips are skipped.
set -u
ROOT=/home/smarton/fasth3/tt-metal
T=$(cd "$(dirname "$0")" && pwd)
D=${T2054_DATA:-/home/smarton/fasth3/data/t2054}
PY=$ROOT/python_env/bin/python
CPU=$ROOT/tt-project/harness/bin/fasth3-cpu
SCORE=$ROOT/tt-project/harness/bin/fasth3-score
TTP=$ROOT/tt-project/harness/bin/ttp
PIC=/home/smarton/fasth3/data/t1912/in/home.png
STAMP=${T2054_STAMP:-"task 2054 j1"}
JOB=j1
ARM=${1:-}
PARTS=${AFTER_PARTS:-all}
say() { echo "after2054 ${ARM:--} $(TZ=America/Los_Angeles date '+%H:%M:%S %Z'): $*"; }
label() { case $1 in off) echo "decoder precision off";; ov64) echo "tile overlap 64";; *) echo "$1";; esac; }
[ -n "$ARM" ] && [ $# = 1 ] || { say "usage: after2054.sh <arm: off | ov64>"; exit 2; }
[ "$ARM" != srv ] || { say "srv is the comparison side of every arm, not an arm"; exit 1; }
OUTS=${T2054_OUT:-$(ls -d $D/out/$JOB $D/out/$JOB-* 2>/dev/null | sort -V | paste -sd, -)}
[ -n "$OUTS" ] || { say "no job folder under $D/out"; exit 1; }
R=$D/read/$ARM
SHEET=${T2054_SHEETS:-$R/sheet}
mkdir -p $D/score $R "$SHEET"
rc=0

# 1. the pairs file and the scoring list
$CPU $PY $T/pairs2054.py "$OUTS" srv $ARM $R --picture $PIC --name $ARM > $R/pairs.log 2>&1 || { say "pairs2054.py failed: $(tail -n 1 $R/pairs.log | cut -c1-200)"; exit 1; }
P=$R/pairs-srv-$ARM.tsv
[ -s "$P" ] && [ "$(grep -cv '^#' "$P")" -ge 1 ] && [ -n "$(head -c 1 "$P" | tr -d '\n')" ] || { say "no pairs in $P (clips of srv and $ARM in $OUTS?)"; exit 1; }
say "$(grep -cv '^#' "$P") seed(s) in $P"
LIST=$D/score/list-$ARM.txt; : > $LIST.new
while IFS=$'\t' read -r l r t rest; do
  [ -z "${l:-}" ] && continue; case "$l" in \#*) continue;; esac
  s=${t##*-s}
  echo "$l t2054-$JOB-srv-s$s - $D/score/$JOB-srv-s$s.log" >> $LIST.new
  echo "$r t2054-$JOB-$ARM-s$s - $D/score/$JOB-$ARM-s$s.log" >> $LIST.new
done < "$P"
mv $LIST.new $LIST
todo=0
while read -r c t d log; do grep -qs '^VB {' "$log" || todo=$((todo + 1)); done < $LIST
SP=
if [ $PARTS != local ] && [ $todo -gt 0 ]; then
(
  timeout 15 ssh -o BatchMode=yes -o ConnectTimeout=10 yyz2-c21u08 true; r=$?
  say "yyz2-c21u08 ssh test rc=$r, $todo clip(s) to score"
  if [ $r = 0 ]; then
    $SCORE --device --list $LIST; src=$?; say "score (device backend) exit $src"
    echo "device backend (yyz2-c21u08, through its broker)" > $R/vbench-route.txt
  else
    src=1; echo "yyz2-c21u08 ssh test rc=$r" > $R/vbench-route.txt
  fi
  if [ $src != 0 ]; then
    $SCORE --list $LIST; src=$?; say "score (CPU route) exit $src"
    echo "CPU-scored" >> $R/vbench-route.txt
  fi
  echo $src > $D/score/$JOB-$ARM.rc
) &
SP=$!
elif [ $PARTS != local ]; then
  say "every clip of $LIST is scored already"; echo 0 > $D/score/$JOB-$ARM.rc
fi

# 2. clip rows + sheet, flicker (CPU reads on yyz2-c31u02), background stability and crops (here, fasth3-cpu)
LL="as served  $STAMP"; RL="$(label $ARM)  $STAMP"
if [ $PARTS != local ] && [ ! -s $R/rows-$ARM.jsonl ]; then
  $TTP lock --cpu yyz2-c31u02 -- bash $T/stage-pic2054.sh $ARM "$P" $R "$SHEET" srv $ARM "$LL" "$RL" diff > $R/stage-pic.log 2>&1 \
    || { say "stage-pic failed: $(tail -n 1 $R/stage-pic.log | cut -c1-200)"; rc=2; }
fi
if [ $PARTS != local ] && [ ! -s $R/flk-$ARM.jsonl ]; then
  $TTP lock --cpu yyz2-c31u02 -- bash $T/stage-flk2054.sh $ARM "$P" $R > $R/stage-flk.log 2>&1 \
    || { say "stage-flk failed: $(tail -n 1 $R/stage-flk.log | cut -c1-200)"; rc=2; }
fi
if [ $PARTS != remote ] && [ ! -s $R/bgstab-$ARM.jsonl ]; then
  awk -F'\t' '!/^#/ && NF {print $3, $1, $2}' "$P" > $R/bgpairs-$ARM.txt
  $CPU $PY $ROOT/tt-project/t990/bgstab.py --pairs $R/bgpairs-$ARM.txt --out $R/bgstab-$ARM.jsonl --viz "$SHEET/bg" > $R/bgstab.log 2>&1 \
    || { say "bgstab failed: $(tail -n 1 $R/bgstab.log | cut -c1-200)"; rc=2; }
fi
[ $PARTS = remote ] || { CROP_BG_ROWS=$R/bgstab-$ARM.jsonl $CPU $PY $T/crop2054.py "$P" "$SHEET" "$LL" "$RL" > $R/crops-$ARM.txt 2>&1 || { say "crops failed: $(tail -n 1 $R/crops-$ARM.txt | cut -c1-200)"; rc=2; }; }
chmod -R a+rX "$SHEET" 2>/dev/null
[ $PARTS != local ] || { say "local parts done rc=$rc: $R"; exit $rc; }
[ -z "$SP" ] || wait $SP
[ "$(cat $D/score/$JOB-$ARM.rc 2>/dev/null)" = 0 ] || { say "scoring did not finish: $(cat $D/score/$JOB-$ARM.rc 2>/dev/null)"; rc=3; }

# 3. the pass line; the CPU rescore's list (not run here) and, once its logs are there, the lines read from them
[ -s $R/rows-$ARM.jsonl ] || { say "no rows ($R/rows-$ARM.jsonl): not judged, rc=$rc"; exit ${rc/0/2}; }
$CPU $PY $T/judge2054.py $ARM --data $D --vb-left "$D/score/$JOB-srv-s%s.log" --vb-right "$D/score/$JOB-$ARM-s%s.log" > $R/judge-$ARM.txt 2>&1 \
  || { say "judge failed: $(tail -n 1 $R/judge-$ARM.txt | cut -c1-200)"; rc=2; }
DIMS=$( { grep -o 'VBench [a-z_]* within 0.002' $R/judge-$ARM.txt | cut -d' ' -f2; grep -q 'asks a CPU rescore' $R/judge-$ARM.txt && echo dynamic_degree; } | sort -u | paste -sd, -)
CL=$D/score/list-cpu-$ARM.txt
if [ -n "$DIMS" ]; then
  : > $CL.new
  while read -r c t d log; do
    side=$ARM; case "$t" in *-srv-s*) side=srv;; esac
    echo "$c t2054-cpu-$ARM-$side-s${t##*-s} $DIMS $D/score/cpu-$ARM-$side-s${t##*-s}.log" >> $CL.new
  done < $LIST
  mv $CL.new $CL
  cpu=0; while read -r c t d log; do grep -qs '^VB {' "$log" || cpu=$((cpu + 1)); done < $CL
  if [ $cpu -gt 0 ]; then
    say "CPU rescore due ($DIMS; $cpu clip(s)): $TTP detach t2054-cpuvb-$ARM --idle-ok \"waits on the scoring host\" -- $SCORE --list $CL ; then this command again"
  else
    $CPU $PY $T/judge2054.py $ARM --data $D --vb-left "$D/score/cpu-$ARM-srv-s%s.log" --vb-right "$D/score/cpu-$ARM-$ARM-s%s.log" > $R/judge-$ARM-cpu.txt.new 2> $R/judge-$ARM-cpu.err
    if grep -q '\[cpu\]' $R/judge-$ARM-cpu.txt.new; then mv $R/judge-$ARM-cpu.txt.new $R/judge-$ARM-cpu.txt; say "CPU rescore read: $R/judge-$ARM-cpu.txt"
    else rm -f $R/judge-$ARM-cpu.txt.new; say "the CPU rescore's logs gave no CPU rows: $R/judge-$ARM-cpu.err"; rc=3; fi
  fi
fi
say "done rc=$rc: $R/judge-$ARM.txt $(grep -m 1 '^VERDICT' $R/judge-$ARM.txt | cut -c1-200); sheets and crops $SHEET"
exit $rc
