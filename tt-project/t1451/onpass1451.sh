#!/bin/bash
# Task 1451: once the staging run on exabox has ended: fetch both run folders, then the match against the blx04 twins.
# The daemon runs it as on_pass_cmd (600 s cap); by hand or under ttp detach set ONPASS_BUDGET=<seconds> (default 540).
# Safe to run twice: rsync takes only what is missing and match1451.sh skips the steps whose output exists.
# It writes no hand-off: the task wakes and judges. Exit 0: the clips are here and the match is whole. 1: something is
# left (the fetch was cut, the job kept no clip, or match steps are left); the last lines say what.
export TZ=America/Los_Angeles
R=/home/smarton/fasth3/tt-metal; X=$R/tt-project/exabox/submit.sh; T=$R/tt-project/t1451
P=/home/smarton/fasth3/data/t1451/probe; D=/home/smarton/fasth3/data/exabox
S=$(cat $T/tmp/stage.run 2>/dev/null); C=$(cat $T/tmp/chk.run 2>/dev/null)
B=${ONPASS_BUDGET:-540}; T0=$(date +%s); END=$((T0 + B))
mkdir -p $P
frc=0
{
  date
  timeout 60 $X fetch "$C"; echo "fetch $C rc=$?"
  f=$((END - $(date +%s) - 200)); [ $f -ge 60 ] || f=60
  timeout $f $X fetch "$S"; frc=$?; echo "fetch $S rc=$frc"
  date
} >> $P/fetch.log 2>&1
# the fetch rewrites the tracked job list: commit it, so the root keeps no modified tt-project file
git -C $R diff --quiet -- tt-project/exabox/JOBS.md 2>/dev/null \
  || $R/tt-project/harness/bin/tp-commit "tt-project: t1451 exabox JOBS.md after the fetch of $S" tt-project/exabox/JOBS.md >> $P/fetch.log 2>&1
echo "onpass1451: fetch of $S rc=$frc ($(ls $D/$S/parts 2>/dev/null | grep -c part) pieces, $(ls $D/$S/srv/srv-*.json 2>/dev/null | wc -l) records here)"
tail -n 3 $D/$S/exa-smoke1451.log 2>/dev/null | cut -c1-300
mrc=3
if [ -s $D/$S/parts/parts.sha256 ]; then
  $T/match1451.sh --deadline $((END - 15)); mrc=$?
  head -c 1500 /home/smarton/fasth3/data/t1451/match/match.md 2>/dev/null
fi
echo "onpass1451: fetch rc=$frc match rc=$mrc (0 whole, 75 steps left, 3 no clips, 4 a sum is wrong) after $(( $(date +%s) - T0 )) s"
[ $frc = 0 ] && [ $mrc = 0 ] || exit 1
exit 0
