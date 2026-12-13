#!/bin/bash
# task #1763: after job c (8 forwards, Euler) ends: its two reads (cpu holds) and job d (the card's LCM sampler; device
# hold, so it runs behind the reads or behind another task's job), then job d's three reads. Model-free; markers in the run dir.
set -u
cd /home/smarton/fasth3/tt-metal || exit 2
export PATH=/home/smarton/fasth3/tt-metal/tt-project/harness/bin:$PATH
R=tt-project/state/runs/6975; P=tt-project/t1760
n=0; while [ ! -s $R/t1763c.rc ] && [ $n -lt 240 ]; do sleep 10; n=$((n+1)); done
crc=$(head -1 $R/t1763c.rc 2> /dev/null); echo "chain: job c rc=$crc $(date -u +%T) UTC"
[ -s /home/smarton/fasth3/data/voice-cardfile/out/man-card8/results.jsonl ] || { echo "chain: no rows of job c: stop"; exit 3; }
$P/post1760.sh man8 man man-v1t man-card8 > $R/t1763post-man8.log 2>&1 &
p1=$!
$P/post1760.sh woman8 woman woman-v1t woman-card8 > $R/t1763post-woman8.log 2>&1 &
p2=$!
pd=
if [ "$crc" = 0 ]; then
  sleep 5
  ( $P/tmp/c1763.sh d d.txt "card file, LCM sampler at 8 and 12 forwards" > $R/t1763d.log 2>&1; echo $? > $R/t1763d.rc ) &
  pd=$!
fi
wait $p1; r1=$?; wait $p2; r2=$?
echo "man8 rc=$r1 woman8 rc=$r2 $(date -u +%T) UTC" > $R/t1763cposts.done; cat $R/t1763cposts.done
[ -n "$pd" ] || { echo "chain: job d not sent (job c rc $crc)"; exit 4; }
wait $pd; drc=$(head -1 $R/t1763d.rc 2> /dev/null); echo "chain: job d rc=$drc $(date -u +%T) UTC"
q=
for k in man8l:man woman8l:woman man12l:man; do
  key=${k%%:*}; pic=${k##*:}
  [ -s /home/smarton/fasth3/data/voice-cardfile/out/$pic-card${key#$pic}/results.jsonl ] || { echo "chain: no rows for $key"; continue; }
  $P/post1760.sh $key $pic $pic-v1t $pic-card${key#$pic} > $R/t1763post-$key.log 2>&1 &
  q="$q $!"
done
for p in $q; do wait $p; echo "chain: read pid $p rc=$?"; done
echo "d reads done $(date -u +%T) UTC" > $R/t1763dposts.done; cat $R/t1763dposts.done
