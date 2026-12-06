#!/bin/bash
# retry_when probe of task 1388 (read-only). Exit 0 once the head test of the landed head is read and the motion
# row (dynamic_degree, served against h3c, seeds 42-51) is complete or decided, or when something needs a look.
ROOT=/home/smarton/fasth3/tt-metal
RC=$ROOT/tt-project/state/runs/5062/c1388landed.rc
OUT=/home/smarton/fasth3/data/t1388/out/q7am/HEADCHECK.txt
G=/home/smarton/fasth3/private/blur-olderos/twopass/vb
WAIT="task 1388 waits: blx04 job 288 (head test of the landed head), then the dynamic_degree scores of served and h3c"
[ -e "$RC" ] || { echo "$WAIT"; exit 1; }
if [ ! -e "$OUT" ]; then
  [ -n "$(find "$RC" -mmin +10 2>/dev/null)" ] && { echo "task 1388: chain ended, head check not written: wake"; exit 0; }
  echo "$WAIT"; exit 1
fi
grep -q '^HEADCHECK pass' "$OUT" || { echo "task 1388: head check on the landed head did not pass: wake"; exit 0; }
grep -q '^note rc 0' "$OUT" || { echo "task 1388: the head-test note was not posted: wake"; exit 0; }
score() { grep -hs '^VB ' "$G"/q7a-ex4fl-10-$1-s$2-raw.dd*.log | grep -o '"dynamic_degree": *[0-9.]*' | tail -1 | grep -o '[0-9.]*$'; }
ks=0 kh=0 ss=0 sh=0
for s in 42 43 44 45 46 47 48 49 50 51; do
  v=$(score sv $s); [ -n "$v" ] && { ks=$((ks+1)); ss=$(awk "BEGIN{print $ss+$v}"); }
  v=$(score h3c $s); [ -n "$v" ] && { kh=$((kh+1)); sh=$(awk "BEGIN{print $sh+$v}"); }
done
[ $((ks+kh)) -ge 20 ] && { echo "task 1388: 20 of 20 motion scores in"; exit 0; }
# a miss is certain once served's sum so far beats h3c's best case by more than 0.10 in the 10-seed mean
awk "BEGIN{exit !(($ss-($sh+10-$kh))/10 > 0.10+1e-9)}" && { echo "task 1388: motion row decided (miss) with $ks+$kh of 20 scores"; exit 0; }
[ -e $ROOT/tt-project/state/runs/5033/vbten1388.rc ] && [ -e $ROOT/tt-project/state/runs/5053/vbh3c1388.rc ] && { echo "task 1388: scoring drivers ended with $ks+$kh of 20 scores"; exit 0; }
echo "$WAIT"; exit 1
