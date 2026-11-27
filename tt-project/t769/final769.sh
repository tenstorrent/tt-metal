#!/bin/bash
# t769: on_pass_cmd of the last wait (the VBench scoring of the ex1 clips, detached job score769x). Once every clip has
# its scores, judge stage 1 (balanced) and stage 2 (lofi) against base with final769.py and write the task's `done`
# hand-off to $TTP_RESULT. Anything else (scores missing, a dimension lower outside the spread, one clip scored
# differently on two machines): exit 1 without a hand-off, so a model run judges it (NOTES.md "Final wake").
# Usage: final769.sh      CPU only, a few seconds, no ssh; safe to run twice.
T=$(dirname "$(readlink -f "$0")"); P=/home/smarton/fasth3/tt-metal; R=/home/smarton/fasth3/data/t769
W=$P/tt-project/worktrees/t769
head=$(git -C $W rev-parse --short=12 HEAD) || { echo "[t769] no head in $W"; exit 1; }
nice -n 19 $P/python_env/bin/python $T/final769.py $R/vb $R/vb-exa-check $head > $R/final769.json 2> $R/final769.out; rc=$?
tail -n 14 $R/final769.out
[ $rc = 0 ] || { echo "[t769] final769.py rc $rc: no hand-off written, read $R/final769.out"; exit 1; }
[ -n "$TTP_RESULT" ] || { echo "[t769] TTP_RESULT is not set: hand-off left in $R/final769.json"; exit 1; }
cp $R/final769.json "$TTP_RESULT.tmp" && mv "$TTP_RESULT.tmp" "$TTP_RESULT" || exit 1
echo "[t769] final hand-off written to $TTP_RESULT"
$P/tt-project/harness/bin/ttp obligation receipt o93 "#769 done: both stages kept, 10 s clip 18.79 -> 17.40 s e2e; VBench on 5 seeds within the seed spread ($R/vb/vbench_balanced.txt, vbench_lofi.txt); code head 920286a01ad8, landing spec in the hand-off" > /dev/null 2>&1
exit 0
