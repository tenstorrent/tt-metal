#!/bin/bash
# t790 wake probe (read-only): prints how many clips are scored, then exits 0 once both exabox scoring runs of run 3156
# (score790x: 14 clips, score790y: eros4_f158_s0) have ended, whatever the outcome, 1 while one still runs. The blx04
# list of run 3111 (score790) is not waited for: it stands behind other tasks for a place and only repeats these clips.
P=/home/smarton/fasth3/tt-metal/tt-project; V=/home/smarton/fasth3/data/t790/vb
echo "t790: scoring: $(grep -ls '^VB ' $V/*.log $V/*.exa.out 2>/dev/null | wc -l) of 25 clips scored; waits on exabox runs score790x and score790y"
$P/harness/bin/ttp detach --check $P/state/runs/3156/score790x.rc > /dev/null || exit 1
exec $P/harness/bin/ttp detach --check $P/state/runs/3156/score790y.rc
