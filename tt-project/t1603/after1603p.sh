#!/bin/bash
# after1603p.sh: waits for chain1603p's end (the Update's 10 s 768x1344 seed-44 pair, rung 73728 on / off), then:
# the seconds rows of both arms (rows1603.py, stdlib), and on yyz2-c31u02 from each clip's own mp4 (cpu1603.sh,
# CPU1603_SRC=mp4; no CPU work on blx04) the look rows, the pair clip (OFF left | ON right, each frame-step video
# below), the stills, the 2x crops (CPU1603_CROP2X=1) and the by-eye sheets.
# Writes only /home/smarton/fasth3/private/flash/text-rung-shapes/t1603-mp4/p10/. Last line: AFTER1603P DONE rc=<n>.
#   ttp detach after1603p --idle-ok "waits on the render chain, then on the CPU host" -- bash tt-project/t1603/after1603p.sh
set -u
T=/home/smarton/fasth3/tt-metal/tt-project; D=$T/t1603; RC=${AFTER1603P_RC:-$T/state/runs/6096/chain1603p.rc}
OUT=/home/smarton/fasth3/private/flash/text-rung-shapes/t1603-mp4/p10; R=/home/smarton/fasth3/data/t1526/out
export CPU1603_SRC=mp4 CPU1603_RES=res-p10 CPU1603_DST=$OUT CPU1603_CROP2X=1
mkdir -p $OUT || exit 3
while [ ! -e $RC ]; do sleep 30; done
echo "chain ended ($(cat $RC 2>/dev/null)) at $(date -u +%H:%M:%S) UTC"
cd $D || exit 2
rc=0; on=flashon-t1603-p10; off=flashoff-t1603-p10; tok=mos-z768x1344-n243-f6-t-s44
for L in $on $off; do [ -s $R/$L/$L-$tok.json ] && [ -s $R/$L/$L-$tok.mp4 ] || { echo "$L $tok: no clip on record"; rc=1; }; done
python3 -I rows1603.py $on $off > $OUT/rows-p10.txt 2>&1 || rc=1
[ $rc != 0 ] || bash $D/cpu1603.sh $on $off $tok || rc=1
ttp progress report result --key t1603-look-p10 "10 s 768x1344 seed 44 rung 73728 on/off: $OUT" > /dev/null 2>&1 || true
echo "AFTER1603P DONE rc=$rc"; exit $rc
