#!/bin/bash
# Project host side, after a stage's jobs: the records, the seconds table with its reconcile line and the gate; when
# the gate of stage a passed, the lean copy of the stage's clips and (once qual1633.sh is ready: file QUAL-READY beside
# it) the picture rows of the rule file. It ends no arm and lands nothing.
# Usage: post1633.sh <stage a|e>
set -uo pipefail
st=$1; H=$(cd "$(dirname "$0")" && pwd); P=/home/smarton/fasth3/tt-metal/tt-project
D=${T1633_ROOT:-/home/smarton/fasth3/data/t1633}; mkdir -p $D/post
post_say() { echo "$(TZ=America/Toronto date '+%H:%M:%S EST') $*"; }
case $st in
  a) B=fl1633a0; A=fl1633a; CASE=mos-n243-f6-t; AN=BAL; G=a ;;
  e) B=fl1633e0; A=fl1633e; CASE=ex4s-n243-f6-e; AN=BAL; G=a ;;
  b) B=fl1633b0; A=fl1633b; CASE=mos-n243-f6-t; AN=BALF; G=b ;;
  f) B=fl1633f0; A=fl1633f; CASE=ex4s-n243-f6-e; AN=BALF; G=b ;;
  *) echo "unknown stage $st"; exit 2 ;;
esac
bash $H/fetch1633.sh $B; bash $H/fetch1633.sh $A
python3 -I $H/sec1633.py $D/out B=$B $AN=$A --ab $D/post/ab-$st.jsonl > $D/post/SEC-$st.txt 2>&1; post_say "sec rc=$?"
python3 -I $H/fasth3_ab.py table $D/post/ab-$st.jsonl --reconcile B $AN "forwards,set-up" > $D/post/RECON-$st.json 2> $D/post/RECON-$st.err
$P/harness/bin/fasth3-reconcile < $D/post/RECON-$st.json > $D/post/RECON-$st.txt 2>&1; post_say "reconcile rc=$?"
python3 -I $H/gate1633.py $D/out $B $A > $D/post/GATE-$st.txt 2>&1
if grep -q '^GATE pass' $D/GATE-$G.txt 2> /dev/null; then
  T1633_CASE=$CASE bash $H/fetch1633.sh $B $B; r1=$?; T1633_CASE=$CASE bash $H/fetch1633.sh $A $A; r2=$?
  post_say "clips of stage $st: rc=$r1 $r2"; echo "rc=$r1 $r2" > $D/CLIPS-$st.done
  if [ -e $H/QUAL-READY ]; then
    T1633_CASE=$CASE bash $H/qual1633.sh $A $B > $D/post/qual-$st.log 2>&1; post_say "qual rc=$?"
  else post_say "picture rows not started: qual1633.sh not ready"; fi
else post_say "gate of stage $G not passed: no clips copied, no picture rows"; fi
echo "$(TZ=America/Toronto date '+%H:%M:%S EST')" > $D/POST-$st.done
post_say "POST_END $st"
