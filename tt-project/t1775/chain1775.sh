#!/bin/bash
# task #1775, card level 3 (message 5339): one hold of yyz2-d30u08 with the stage, the levelled references and job g18
# (sent again while it ends with 7 and a verdict clip is missing), then the reads (post1760.sh, cpu holds), the
# loudness rows on yyz2-c31u02, the table and the FIRST note. No seconds are read.
set -u
cd /home/smarton/fasth3/tt-metal || exit 2
export PATH=/home/smarton/fasth3/tt-metal/tt-project/harness/bin:$PATH
R=${1:?run dir}; P=tt-project/t1760; W=tt-project/t1775; D=/home/smarton/fasth3/data/voice-cardfile; O=$D/out
now() { TZ=America/Los_Angeles date '+%H:%M:%S %Z'; }
END=$(($(date +%s) + 5400)); n=0; rc=75
while [ $(date +%s) -lt $END ] && [ $n -lt 10 ]; do
  n=$((n+1))
  if ttp occupancy yyz2-d30u08 --step test > $R/t1775gate.log 2>&1; then
    ttp lock --timeout 1500 yyz2-d30u08 -- $W/hold1775.sh $R > $R/t1775g-$n.log 2>&1; rc=$?
  else rc=75; fi
  echo "chain g18: send $n rc=$rc $(now)"
  [ $rc = 0 ] && break
  [ $rc = 7 ] && [ -e $O/man-card18/done ] && [ -e $O/woman-card18/done ] && { echo "chain g18: the pier did not fit in the job; not sent again for it"; break; }
  [ $rc = 7 ] || [ $rc = 75 ] || [ $rc = 4 ] || break
  [ $rc = 7 ] || sleep 45
done
echo $rc > $R/t1775g.rc
q=
for k in man18:man:man-card18 woman18:woman:woman-card18 pier18:pier:pier-card18; do
  IFS=: read -r key pic a <<< "$k"
  [ -s $O/$a/results.jsonl ] || { echo "chain g18: no rows for $a"; continue; }
  $P/post1760.sh $key $pic $a > $R/t1775post-$key.log 2>&1 &
  q="$q $!"
done
for p in $q; do wait $p; echo "chain g18: read pid $p rc=$? $(now)"; done
labs=; for l in man-card18 woman-card18 pier-card18; do [ -d $O/$l/wav ] && labs="$labs $l"; done
if [ -n "$labs" ]; then
  for i in 1 2 3; do
    timeout 280 ssh -o BatchMode=yes -o ConnectTimeout=12 yyz2-c31u02 "nice -n 19 /mnt/raid/smarton/fasth3-t1735/venv/bin/python -I - /mnt/raid/smarton/fasth3-t1756/clips $labs" < $P/tmp/lufs1763.py > $D/level/level-18.out 2> $D/level/level-18.err; lr=$?
    [ $lr = 0 ] && break; sleep 20
  done
  echo "chain g18: lufs rc=$lr rows $(grep -c label $D/level/level-18.out) $(now)"
  python3 -I $W/proof1775.py $D $R/t1775first.txt > $D/level/proof-18.md 2> $D/level/proof-18.err; echo "chain g18: table rc=$? $(now)"
  [ -s $R/t1775first.txt ] && ttp note "FIRST: card level 3 $(TZ=America/Los_Angeles date '+%H:%M %Z'): $(cat $R/t1775first.txt)" > $R/t1775first.note 2>&1
fi
echo "g reads done (job rc $rc) $(now)" > $R/t1775posts.done; cat $R/t1775posts.done
