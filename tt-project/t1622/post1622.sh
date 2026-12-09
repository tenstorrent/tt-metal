#!/bin/bash
# Task 1622: the post steps beside the render chain (lane1622.sh, detached job lane1622b). For each cell, wait until
# the chain has fetched it or has ended, then run qual1622.sh on it (CPU only, through fasth3-cpu inside that script).
# At the end the raw exports of the measured cells go to fasth3-score (never on blx04; no route: logged, exit code kept).
# Launch (from the post folder, so --results sees the markers):
#   cd /home/smarton/fasth3/data/t1622/post && ttp detach post1622 --idle-ok "waits on the render chain lane1622b" \
#     --results '*.qual' -- bash /home/smarton/fasth3/tt-metal/tt-project/t1622/post1622.sh <rc file of the render chain>
set -u
T=/home/smarton/fasth3/tt-metal/tt-project
D=$T/t1622
R=/home/smarton/fasth3/data/t1622/out
P=/home/smarton/fasth3/data/t1622/post
PRIV=/home/smarton/fasth3/private/flash/firstlast-rung-shapes
RC=${1:?rc file of the render chain}
WALL=${POST1622_WALL:-21600}
say() { echo "post1622 $(TZ=America/Toronto date +%H:%M:%S) EST: $*"; }
mkdir -p $P
miss=0
for CELL in fl10-1536x672 fl10-768x1344 fl15-1536x672 fl15-768x1344; do
    while [ ! -e $R/$CELL.fetched ] && [ ! -e "$RC" ] && [ $SECONDS -lt $WALL ]; do sleep 60; done
    if [ ! -e $R/$CELL.fetched ]; then say "$CELL: not fetched (render chain: $(cat "$RC" 2>/dev/null || echo still running))"; miss=$((miss + 1)); continue; fi
    if [ -e $P/$CELL.qual ]; then say "$CELL: measured before"; continue; fi
    say "$CELL: measures start, host load $(cut -d' ' -f1 /proc/loadavg)"
    bash $D/qual1622.sh $CELL > $P/$CELL.qual.log 2>&1; rc=$?
    say "$CELL: qual1622.sh rc $rc (log $P/$CELL.qual.log)"
    if [ $rc = 0 ]; then touch $P/$CELL.qual; else miss=$((miss + 1)); fi
done
# VBench of rule A10 on the raw exports (one encode for every clip), both arms of each measured cell
LIST=$P/vb1622.list; : > $LIST; mkdir -p $P/vb
for CELL in fl10-1536x672 fl10-768x1344 fl15-1536x672 fl15-768x1344; do
    [ -e $P/$CELL.qual ] || continue
    for ARM in on off; do
        f=$(ls $PRIV/flash$ARM-t1622-$CELL-*-raw.mp4 2>/dev/null | head -1)
        [ -n "$f" ] && echo "$f t1622-$CELL-$ARM subject_consistency,background_consistency,imaging_quality $P/vb/$CELL-$ARM.log" >> $LIST
    done
done
if [ -s $LIST ]; then
    $T/harness/bin/fasth3-score --list $LIST > $P/vb1622.log 2>&1; vrc=$?
    say "scoring of $(wc -l < $LIST) clips: fasth3-score rc $vrc (log $P/vb1622.log)"
else
    say "scoring: no measured cell, nothing sent"
fi
say "end: $miss of 4 cells without a table"
echo "POST1622 DONE rc=$([ $miss = 0 ] && echo 0 || echo 1)"
