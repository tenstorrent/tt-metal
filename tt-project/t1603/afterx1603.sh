#!/bin/bash
# afterx1603.sh: after lanex1603.sh's fetch (seeds 42 and 43 of the 10 s 1536x672 text pair, rung 73728 on / off):
# the seconds rows of both arms (rows1603.py, stdlib), and on yyz2-c31u02 from each clip's own mp4 (cpu1603.sh,
# CPU1603_SRC=mp4; no CPU work on blx04) the look rows, the pair clips (OFF left | ON right, each frame-step video
# below), the stills, the 2x crops (CPU1603_CROP2X=1) and the by-eye sheets; then the three-seed means with seed 44.
# Writes only /home/smarton/fasth3/private/flash/text-rung-shapes/t1603-mp4/w10/. Last line: AFTER1603X DONE rc=<n>.
set -u
T=/home/smarton/fasth3/tt-metal/tt-project; D=$T/t1603
OUT=/home/smarton/fasth3/private/flash/text-rung-shapes/t1603-mp4/w10; R=/home/smarton/fasth3/data/t1526/out
export CPU1603_SRC=mp4 CPU1603_RES=res-x10 CPU1603_DST=$OUT CPU1603_CROP2X=1
mkdir -p $OUT || exit 3
cd $D || exit 2
rc=0; on=flashon-t1603-x10; off=flashoff-t1603-x10; toks="mos-z1536x672-n243-f6-t-s42 mos-z1536x672-n243-f6-t-s43"
for L in $on $off; do for tok in $toks; do
  [ -s $R/$L/$L-$tok.json ] && [ -s $R/$L/$L-$tok.mp4 ] || { echo "$L $tok: no clip on record"; rc=1; }
done; done
python3 -I rows1603.py $on $off > $OUT/rows-x10.txt 2>&1 || rc=1
[ $rc != 0 ] || bash $D/cpu1603.sh $on $off $toks || rc=1
[ $rc != 0 ] || python3 -I means1603.py $OUT > $OUT/means-w10.txt 2>&1 || rc=1
ttp progress report result --key t1603-look-x10 "10 s 1536x672 seeds 42, 43 rung 73728 on/off: $OUT" > /dev/null 2>&1 || true
echo "AFTER1603X DONE rc=$rc"; exit $rc
