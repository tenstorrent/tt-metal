#!/bin/bash
# t1105: the two reference arm clips of each cell again on the commit that landed on ltx-rt (coordinator update
# 13:45 PST, item 3). One blx04 job a size through chain1105.sh (600 s, preemptable, its one retry), one after the
# other, so one job of this task is in the queue at a time; no CPU step. The clips go to data/t1105/out-landed; the
# raw frames are deleted here (their crc32 is in out-landed/results.jsonl), the sound samples are compared here.
# Launch: ttp detach landed1105 --idle-ok "waits on the blx04 broker" -- bash landed1105.sh <landed commit>
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1105
SHA=${1:?landed commit}
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
for L in r1024 r1344; do
  bash $D/chain1105.sh "$SHA" $L a || true
  rc=$(cat $D/chain1105-$L-a.done 2>/dev/null || echo none)
  echo "$L chain rc=$rc $(now)" >> $D/landed1105.results
  for f in $R/out-landed/*-${L#r}-c*.ok; do
    [ -e "$f" ] || continue
    n=$(basename $f .ok); a=differ
    cmp -s $R/out/$n.aud.npy $R/out-landed/$n.aud.npy && a=same
    echo "$n sound samples: $a" >> $D/landed1105.results
  done
  rm -f $R/out-landed/*.yuv
  ls $D/chain1105-*.safety_stop > /dev/null 2>&1 && { echo "a device fault is recorded: stops $(now)" >> $D/landed1105.results; exit 35; }
done
echo "landed done $(now)" >> $D/landed1105.results
