#!/bin/bash
# smoke1510e.sh <land head>: the exact-head job on the rebased land head, run from a copy of this folder outside the
# worktree (the worktree sits on the code-only branch while the review runs, so tt-project/t1510 is not in it).
# One arm: Flash 15 s first + last on the head with its own table (label flashon15m); one blx04 job, 600 s, preemptable.
# Leaves /home/smarton/fasth3/data/t1510/RESULT5.txt: a `SMOKE1510E PASS|MISMATCH|INCOMPLETE` line, last line `CHAIN1510E DONE`.
#   bash tt-project/t1510/smoke1510e.sh <head>   # makes the copy and the tree copy, prints the launch line
set -eo pipefail
S=$(cd "$(dirname "$0")" && pwd); C=/home/smarton/fasth3/data/t1510/drv-e; H=${1:?land head}
mkdir -p $C
cp -f $S/blx04-submit.sh $S/drive_flash1510.py $S/fasth3_ab.py $S/verdict1510e.py $C/
sed -e "s#/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1510/tt-project/t1510#$C#g" $S/run1510.sh > $C/run1510.sh
sed -e 's/chain1510d/chain1510e/g; s/RESULT4/RESULT5/g; s/CHAIN1510D/CHAIN1510E/g' \
    -e '/^head10 \$HEAD head10l /d' \
    -e 's/^head15 \$HEAD flashon15l \$FP15 .*/head15 $HEAD flashon15m $FP15 Flash 15 s first + last on the rebased land head (expected: the tested head'"'"'s frame hashes)/' \
    -e 's#^T=\$R/RESULT5.txt.tmp#VERDICT=$(python3 $D/verdict1510e.py flashon15m 2>\&1 | tail -1)\n&#' \
    -e 's#echo "CHAIN1510E DONE"; }#echo "$VERDICT"; echo "CHAIN1510E DONE"; }#' $S/chain1510d.sh > $C/chain1510e.sh
chmod +x $C/*.sh
grep -q 'flashon15m' $C/chain1510e.sh && grep -q 'VERDICT=' $C/chain1510e.sh && grep -q 'echo "\$VERDICT"' $C/chain1510e.sh && ! grep -q 'head10l\|1510d\|RESULT4' $C/chain1510e.sh
grep -q "DRIVER=$C/drive_flash1510.py" $C/run1510.sh
bash $S/mktree1510.sh $H
echo "launch: ttp detach chain1510e --idle-ok \"waits on the blx04 broker\" -- bash $C/chain1510e.sh $H $H"
