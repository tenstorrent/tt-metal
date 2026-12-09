#!/bin/bash
# after1603.sh: waits for chain1603r's end, then (CPU only, through fasth3-cpu, one process at a time) the rows of
# both label pairs, one pair clip and first-pass numbers per shape (pair1603.sh) and stills for the look.
# Writes /home/smarton/fasth3/private/flash/text-rung-shapes/{rows-<15|14>.txt,pair-*.mp4,pair-*.txt,stills/}; last line AFTER1603 DONE.
#   ttp detach after1603 --idle-ok "waits on the blx04 chain, then encodes" -- bash tt-project/t1603/after1603.sh
set -u
T=/home/smarton/fasth3/tt-metal/tt-project; D=$T/t1603; RC=${AFTER1603_RC:-$T/state/runs/6003/chain1603r.rc}
OUT=/home/smarton/fasth3/private/flash/text-rung-shapes; R=/home/smarton/fasth3/data/t1526/out; CPU=$T/harness/bin/fasth3-cpu
mkdir -p $OUT/stills
LS=${AFTER1603_L:-15 14}   # AFTER1603_L=15 with AFTER1603_WAIT=<file>: only the 15 s labels, once that file is there
W=${AFTER1603_WAIT:-$RC}
while [ ! -e $W ] && [ ! -e $RC ]; do sleep 20; done   # the chain's end also ends the wait
echo "wait over ($W) at $(date -u +%H:%M:%S) UTC"
cd $D || exit 2
for L in $LS; do python3 -I rows1603.py flashon-t1603-$L flashoff-t1603-$L > $OUT/rows-$L.txt 2>&1; done
ttp note "task #1603 seconds per clip, on minus off (look pending): $(cat $OUT/rows-*.txt | grep ' on - off' | cut -d'(' -f1 | paste -sd';' - | cut -c1-700)" || true
for L in $LS; do
  for j in $R/flashon-t1603-$L/flashon-t1603-$L-mos-*.json; do
    [ -e "$j" ] || continue
    tok=$(basename $j .json); tok=${tok#flashon-t1603-$L-}
    [ -e $R/flashoff-t1603-$L/flashoff-t1603-$L-$tok.json ] || { echo "$tok: off arm missing, no pair"; continue; }
    bash pair1603.sh flashon-t1603-$L flashoff-t1603-$L $tok $OUT; echo "pair $tok rc $?"
    P=$OUT/pair-$tok.mp4; [ -e $P ] || continue
    n=$(ffprobe -v error -select_streams v:0 -count_packets -show_entries stream=nb_read_packets -of csv=p=0 $P); last=$((n-1))
    $CPU ffmpeg -v error -y -i $P -vf "select='eq(n,0)+eq(n,8)+eq(n,24)+eq(n,120)+eq(n,$last)',scale=1600:-2" -vsync 0 -q:v 3 $OUT/stills/still-$tok-%d.jpg
    $CPU ffmpeg -v error -y -i $P -filter_complex "[0:v]select='eq(n,120)',split[a][b];[a]crop=640:360:(iw/2-640)/2:(ih/2-360)/2[c1];[b]crop=640:360:iw/2+(iw/2-640)/2:(ih/2-360)/2[c2];[c1][c2]hstack" -vsync 0 -frames:v 1 -q:v 2 $OUT/stills/crop-$tok-f120.jpg
    echo "stills $tok rc $?"
  done
done
echo "AFTER1603 DONE"
