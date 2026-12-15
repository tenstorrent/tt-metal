#!/bin/bash
# task 1917: plain file copies for R5 and fl243 to yyz2-d35u02 (one stream, nice 19; no hash there before the 23:30 PST start).
set -u
cd /home/smarton/fasth3/tt-metal || exit 2
BOX=yyz2-d35u02; T=/mnt/raid/smarton/fasth3-d35u02/cpu1917; IN=/home/smarton/fasth3/data/t1917/r5-in; W=tt-project/t1917
H=33ae6974c92e0b78273ae954c6773404b1cd92a9c680796698d74b599885d015
N="--rsync-path=nice -n 19 rsync"
ssh -o BatchMode=yes -o ConnectTimeout=12 $BOX "mkdir -p $T/in/fl $T/detach" || exit 3
for f in r5chain1917.sh cpu1917.sh; do timeout 600 ttp copy -- rsync -a "$N" $W/$f $BOX:$T/bin/$f || exit 4; done
echo "scripts staged"
for i in 1 2 3 4 5 6; do
  [ "$(sha256sum < $IN/fl-text-state.pt 2>/dev/null | cut -c1-64)" = $H ] && break
  timeout 900 ttp copy -- rsync -a --partial --inplace yyz2-d26u08:/home/smarton/fasth3-t1917/in/fl/text-state.pt $IN/fl-text-state.pt
done
[ "$(sha256sum < $IN/fl-text-state.pt | cut -c1-64)" = $H ] || { echo "R4's text state did not arrive whole"; exit 5; }
timeout 1500 ttp copy -- rsync -a "$N" $IN/fl-text-state.pt $BOX:$T/in/fl/text-state.pt || exit 6
echo "text state staged"
