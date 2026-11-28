#!/bin/bash
# t889: the records after both commits landed on ltx-rt (run once the push landed; each step once, markers after.*).
# Exit 1: the commits are not on ltx-rt yet. 75: fetch failed. Prints the landed commits.
set -o pipefail
P=/home/smarton/fasth3/tt-metal; D=$P/tt-project/t889; B=$P/tt-project/harness/bin
cd $P/tt-project/worktrees/t889 || exit 2
timeout 120 git fetch -q origin ltx-rt || { echo "fetch failed"; exit 75; }
A=$(git log -1 --format=%H -F --grep='Faster pooled-entry bias (TDM-180) (#66705)' 3a8e260ebf2..FETCH_HEAD)
R=$(git log -1 --format=%H -F --grep='row max without the stored-max copy on steps that do not rescale' 3a8e260ebf2..FETCH_HEAD)
[ -n "$A" ] && [ -n "$R" ] || { echo "not on ltx-rt yet: #66705='$A' row-max='$R'"; exit 1; }
echo "landed: #66705 $A, row-max cut $R, ltx-rt tip $(git rev-parse FETCH_HEAD)"
when=$(TZ=America/Los_Angeles date '+%H:%M %Z %m-%d')
do1() { local n=$1; shift; [ -e $D/after.$n ] && return 0; "$@" && touch $D/after.$n || echo "step $n failed"; }
do1 note $B/ttp note "t889 landed on ltx-rt ($when): $A (main's #66705, faster pooled-entry bias) and $R (row max without the stored-max copy) for the sparse ring attention op; output bit-identical, op 13.17 -> 11.73 ms a call (task 871, blx04)"
do1 sulphur $B/ttp note --to sulphur "FYI for your next ltx-rt deploy (no reply needed): two commits landed on ltx-rt for the sparse ring attention op (the H3_SOL_ATTN=1 path only; the dense default path is untouched): $A is main's #66705 (faster pooled-entry bias) and $R takes the row max without the stored-max copy on steps that do not rescale. Output is bit-identical (a 10 s Sol clip's mp4 is byte-identical before and after); the op goes 13.17 -> 11.73 ms a call on blx04 and a 10 s Sol clip 13.14 -> 12.56 s (task 871's measurements). #66705 changes host C++ (sparse_ring_sdpa_program_factory.cpp), so the deploy needs a rebuild; no new switch or setting. [Authored by AI]"
do1 gap $B/fasth3-gap-row pooled-cut 0.58 $R 871
do1 superseded $B/ttp task FastH3 superseded 840 $R
bash $D/report889.sh > $D/report889.out 2>&1; tail -12 $D/report889.out
ls $D/after.* 2>/dev/null | tr '\n' ' '; echo
