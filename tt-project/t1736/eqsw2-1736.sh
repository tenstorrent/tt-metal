#!/bin/bash
# eqsw2-1736.sh <arm> ...: the equal-encode pass of the sweep arms again (message id 5185). The first pass (eqsw1736, run
# 6841) ended rc 1 with MISSING on every clip: the sweep chain made its tables on the lane and never fetched the arms' raw
# exports. Per arm: stock raws linked from the sol6 pair folder (same stock clips, already fetched), the arm's three raw
# clips fetched from the lane's pair folder (a few MB each, shared lock), then eq1736.sh <arm>. Resumes.
# Marker lines: EQSW2_FETCH <arm> rc, EQSW2_ARM <arm> rc, EQSW2_END bad.
set -u
P=/home/smarton/fasth3/tt-metal/tt-project; T=$P/t1736; D=/home/smarton/fasth3/data/flash-sol
BOX=yyz2-d35u02; RD=/mnt/raid/smarton/fasth3-d35u02/t1736
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') eqsw2: $*"; }
bad=0
for a in "$@"; do
  pair=fl1736-$a-vs-fl1736-stock; mkdir -p $D/post/$pair/clips
  for s in 42 43 44; do
    f=fl1736-stock-ex4s-n243-fx-e-s$s-raw.mp4
    [ -s $D/post/$pair/clips/$f ] || cp -p $D/post/fl1736-sol6-vs-fl1736-stock/clips/$f $D/post/$pair/clips/$f
  done
  r=1
  for i in 1 2 3 4 5; do
    $P/harness/bin/ttp lock --shared $BOX -- timeout 280 nice -n 19 rsync -aL --partial-dir=.part --rsync-path="nice -n 19 rsync" \
      -e "ssh -o BatchMode=yes -o ConnectTimeout=15" --include="fl1736-$a-ex4s-n243-f?-?-s4[234]-raw.mp4" --exclude='*' \
      $BOX:$RD/data/post/$pair/clips/ $D/post/$pair/clips/ >> $D/post/eqsw2-rawget.out 2>&1 && { r=0; break; }
    sleep 20
  done
  say "EQSW2_FETCH $a rc=$r: $(ls $D/post/$pair/clips/ | grep -c "fl1736-$a-") arm clips"
  bash $T/eq1736.sh $a; r=$?; [ $r -eq 0 ] || bad=1
  say "EQSW2_ARM $a rc=$r"
done
say "EQSW2_END bad=$bad"
exit $bad
