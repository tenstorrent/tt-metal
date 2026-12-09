#!/bin/bash
# after1630.sh (copy of t1603/afterx1603.sh): after lane1630.sh's fetch (scene sc1, text 10 s 1536x672, seeds 42, 43,
# 44, rung 73728 on / off): the seconds rows of both arms (t1603/rows1603.py, stdlib), and on yyz2-c31u02 from each
# clip's own mp4 (t1603/cpu1603.sh, CPU1603_SRC=mp4; no CPU work on blx04) the look rows with bgstab, the pair clips
# (OFF left | ON right, each frame-step video below), the stills, the 2x crops and the by-eye sheets; then the
# three-seed means (means1630.py). Writes only /home/smarton/fasth3/private/flash/text-rung-shapes/t1630-sc1/.
# Last line: AFTER1630 DONE rc=<n>.
set -u
T=/home/smarton/fasth3/tt-metal/tt-project; D=$T/t1630; D3=$T/t1603
OUT=/home/smarton/fasth3/private/flash/text-rung-shapes/t1630-sc1; R=/home/smarton/fasth3/data/t1526/out
export CPU1603_SRC=mp4 CPU1603_RES=res-sc1-1630 CPU1603_DST=$OUT CPU1603_CROP2X=1
mkdir -p $OUT || exit 3
cd $D3 || exit 2
rc=0; on=flashon-t1630-sc1; off=flashoff-t1630-sc1
toks="sc1s-z1536x672-n243-f6-t-s42 sc1s-z1536x672-n243-f6-t-s43 sc1s-z1536x672-n243-f6-t-s44"
for L in $on $off; do for tok in $toks; do
  [ -s $R/$L/$L-$tok.json ] && [ -s $R/$L/$L-$tok.mp4 ] || { echo "$L $tok: no clip on record"; rc=1; }
done; done
python3 -I rows1603.py $on $off > $OUT/rows-sc1.txt 2>&1 || rc=1
[ $rc != 0 ] || bash $D3/cpu1603.sh $on $off $toks || rc=1
[ $rc != 0 ] || python3 -I $D/means1630.py $OUT > $OUT/means-sc1.txt 2>&1 || rc=1
ttp progress report result --key t1630-look-sc1 "sc1 10 s 1536x672 seeds 42, 43, 44 rung 73728 on/off: $OUT" > /dev/null 2>&1 || true
echo "AFTER1630 DONE rc=$rc"; exit $rc
