#!/bin/bash
# task #1763, level proof (message 5314): stage and the levelled references (one cpu hold), job f (send1760.sh takes the
# device lock; sent once more if it ends with 7), the reads (post1760.sh), the loudness rows on yyz2-c31u02, the table.
set -u
cd /home/smarton/fasth3/tt-metal || exit 2
export PATH=/home/smarton/fasth3/tt-metal/tt-project/harness/bin:$PATH
R=tt-project/state/runs/6984; P=tt-project/t1760; D=/home/smarton/fasth3/data/voice-cardfile; O=$D/out
ttp lock --cpu yyz2-d30u08 -- $P/tmp/stagelevel1763.sh > $R/t1763stage-f.log 2>&1; src=$?
echo "chain f: stage rc=$src, $(grep -c '^level ' $R/t1763stage-f.log) levelled files $(date -u +%T) UTC"
[ $src = 0 ] && [ "$(grep -c '^level ' $R/t1763stage-f.log)" = 3 ] || { echo 75 > $R/t1763f.rc; echo "stage failed" > $R/t1763fposts.done; exit 75; }
n=0; rc=7
while { [ $rc = 7 ] || [ $rc = 75 ]; } && [ $n -lt 4 ]; do
  [ $rc = 75 ] && sleep 45; n=$((n+1))
  T1760_TASK=1763 $P/send1760.sh f 570 f.txt "card level proof: references at -21.5 LUFS, card file, 6 forwards" > $R/t1763f-$n.log 2>&1; rc=$?
  echo "chain f: send $n rc=$rc $(date -u +%T) UTC"
done
echo $rc > $R/t1763f.rc
q=
for k in mant:man:man-cardt: piert:pier:pier-cardt:pier-cardlim womant:woman:woman-cardt:; do
  IFS=: read -r key pic a b <<< "$k"
  [ -s $O/$a/results.jsonl ] || { echo "chain f: no rows for $a"; continue; }
  [ -n "$b" ] && [ ! -s $O/$b/results.jsonl ] && b=
  $P/post1760.sh $key $pic $a $b > $R/t1763post-$key.log 2>&1 &
  q="$q $!"
done
for p in $q; do wait $p; echo "chain f: read pid $p rc=$?"; done
labs=; for l in man-cardt pier-cardt woman-cardt pier-cardlim; do [ -d $O/$l/wav ] && labs="$labs $l"; done
if [ -n "$labs" ]; then
  timeout 280 ssh -o BatchMode=yes -o ConnectTimeout=12 yyz2-c31u02 "nice -n 19 /mnt/raid/smarton/fasth3-t1735/venv/bin/python -I - /mnt/raid/smarton/fasth3-t1756/clips $labs" < $P/tmp/lufs1763.py > $D/level/level-t.out 2> $D/level/level-t.err
  echo "chain f: lufs rc=$? rows $(grep -c . $D/level/level-t.out)"
  python3 -I $P/tmp/proof1763.py $D > $D/level/proof-t.md 2> $D/level/proof-t.err; echo "chain f: table rc=$?"
fi
echo "f reads done (job rc $rc) $(date -u +%T) UTC" > $R/t1763fposts.done; cat $R/t1763fposts.done
