#!/bin/bash
# Post step of one stage, project host side, CPU only: the lean copy of the stage's six timed clips (fetch1633.sh), the
# seconds table (sec1633.py), the reconcile check, the picture rows (qual1633.sh), for stage o the seam profile, and,
# when no line of the picture table ended the arm, VBench through fasth3-score. It judges nothing itself.
# Usage: post1633.sh <o|q|f>      (ttp detach post1633o --cores 4 -- bash tt-project/t1633/post1633.sh o)
# Writes $D/post/{SEC,RECON,SEAM}-*.txt, qual1633.sh's outputs, $D/post/vb-<stage>.* and, last, $D/POST-<stage>.done.
# A rerun skips what is there.
set -uo pipefail
st=$1
P=/home/smarton/fasth3/tt-metal/tt-project; H=$(cd "$(dirname "$0")" && pwd)
D=${T1633_ROOT:-/home/smarton/fasth3/data/t1633}; PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
post_say() { echo "$(TZ=America/Toronto date '+%H:%M:%S EST') $*"; }
mkdir -p $D/post/vb; rc=0
case $st in
  o) bash $H/fetch1633.sh fl1633 fl1633 fl1633o || rc=1
     SEC="B=fl1633 O=fl1633/fl1633o B=fl1633/fl1633b"; A=O; QA=o=fl1633/fl1633o:f6; QB=bo=fl1633/fl1633:f6
     PARTS="decode device,decode joining,decode other" ;;
  q) bash $H/fetch1633.sh fl1633q0 fl1633q0 || rc=1; bash $H/fetch1633.sh fl1633q fl1633q || rc=1
     SEC="B=fl1633q0 Q=fl1633q"; A=Q; QA=q=fl1633q:f6; QB=bq=fl1633q0:f6; PARTS="forwards,set-up" ;;
  f) bash $H/fetch1633.sh fl1633f0 fl1633f0 || rc=1; bash $H/fetch1633.sh fl1633f fl1633f || rc=1
     SEC="B=fl1633f0 F=fl1633f"; A=F; QA=f=fl1633f:f6; QB=bf=fl1633f0:f6; PARTS="forwards,set-up" ;;
  *) echo "stage: o, q or f, not $st"; exit 2 ;;
esac
post_say "$st: fetch rc=$rc"
python3 -I $H/sec1633.py $D/out $SEC --ab $D/post/ab-$st.jsonl > $D/post/SEC-$st.txt 2>&1 || { post_say "FAILED seconds table"; rc=1; }
python3 -I $H/fasth3_ab.py table $D/post/ab-$st.jsonl --reconcile B $A "$PARTS" > $D/post/RECON-$st.json 2> $D/post/RECON-$st.err
$P/harness/bin/fasth3-reconcile < $D/post/RECON-$st.json > $D/post/RECON-$st.txt 2>&1; echo "fasth3-reconcile rc=$?" >> $D/post/RECON-$st.txt
bash $H/qual1633.sh $QA $QB > $D/post/qual-$st.log 2>&1 || { post_say "qual1633.sh rc=$? (FAILED lines: $(grep -c FAILED $D/post/qual-$st.log))"; rc=1; }
a=${QA%%=*}; b=${QB%%=*}; TAB=$D/post/QUAL-$a-vs-$b.txt
post_say "$st: $(grep -a '^ARM ' $TAB 2>/dev/null | tail -n 1 | cut -c1-200)"
if [ $st = o ]; then
  for s in 44 42 43; do
    o=$D/post/SEAM-o-s$s.txt
    [ -s $o ] || { $P/harness/bin/fasth3-cpu $PY -I $H/seam1633.py $D/out/fl1633/frames/fl1633-ex4s-n243-f6-e-s$s.yuv \
      $D/out/fl1633/frames/fl1633o-ex4s-n243-f6-e-s$s.yuv > $o.tmp 2>&1 && mv $o.tmp $o || { post_say "FAILED seam s$s"; rc=1; }; }
  done
fi
if grep -aq "no line of this table ends the arm" $TAB 2>/dev/null; then
  L=$D/post/vb-$st.list; : > $L
  for c in $D/post/$a-vs-$b/clips/*-e-s4[234]-raw.mp4; do
    t=t1633-$(basename $c .mp4); echo "$c $t subject_consistency,background_consistency $D/post/vb/$t.log" >> $L
  done
  $P/harness/bin/fasth3-score --list $L > $D/post/vb-$st.out 2>&1; v=$?
  post_say "$st: fasth3-score rc=$v ($(wc -l < $L) clips)"; [ $v = 0 ] || rc=1
fi
echo "rc=$rc $(TZ=America/Toronto date '+%H:%M:%S EST')" > $D/POST-$st.done
post_say "POST_END $st rc=$rc"
exit $rc
