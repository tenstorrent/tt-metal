#!/bin/bash
# after1603.sh: waits for chain1603's end, then for each label pair (15, 14) whose clips are there: the seconds rows
# (rows1603.py, stdlib, seconds), the look rows, pairs and by-eye sheets of seeds 42 and 43 on yyz2-c31u02 from each
# clip's own mp4 (cpu1603.sh, CPU1603_SRC=mp4; no CPU work on blx04), then the three-seed means (means1603.py).
# Writes only /home/smarton/fasth3/private/flash/text-rung-shapes/t1603-mp4/ (never task 1584's files).
# Last line: AFTER1603 DONE rc=<n>.
#   ttp detach after1603 --idle-ok "waits on the render chain, then on the CPU host" -- bash tt-project/t1603/after1603.sh
set -u
T=/home/smarton/fasth3/tt-metal/tt-project; D=$T/t1603; RC=${AFTER1603_RC:-$T/state/runs/6055/chain1603.rc}
OUT=/home/smarton/fasth3/private/flash/text-rung-shapes/t1603-mp4; R=/home/smarton/fasth3/data/t1526/out
export CPU1603_SRC=mp4 CPU1603_RES=res-mp4 CPU1603_DST=$OUT
mkdir -p $OUT || exit 3
while [ ! -e $RC ]; do sleep 30; done
echo "chain ended ($(cat $RC 2>/dev/null)) at $(date -u +%H:%M:%S) UTC"
cd $D || exit 2
rc=0
for L in ${AFTER1603_L:-15 14}; do
  on=flashon-t1603-$L; off=flashoff-t1603-$L; toks=
  for j in $R/$on/$on-mos-*.json; do
    [ -e "$j" ] || continue
    tok=$(basename $j .json); tok=${tok#$on-}
    [ -s $R/$on/$on-$tok.mp4 ] && [ -s $R/$off/$off-$tok.json ] && [ -s $R/$off/$off-$tok.mp4 ] || { echo "$L $tok: an arm is missing, left out"; rc=1; continue; }
    toks="$toks $tok"
  done
  [ -n "$toks" ] || { echo "$L: no clip pair on record"; rc=1; continue; }
  python3 -I rows1603.py $on $off > $OUT/rows-$L.txt 2>&1 || rc=1
  bash $D/cpu1603.sh $on $off $toks || rc=1
  ttp progress report result --key t1603-look-$L "look rows of seeds 42 and 43, ${L} s shapes: $OUT (tokens:$toks)" > /dev/null 2>&1 || true
done
python3 -I means1603.py $OUT > $OUT/means.txt 2>&1 || rc=1
echo "AFTER1603 DONE rc=$rc"; exit $rc
