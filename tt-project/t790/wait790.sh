#!/bin/bash
# t790 wake probe (read-only): prints where the device chain 'rest' and the scoring driver stand, then exits as
# `ttp detach --check` of the scoring driver does: 0 once score790 (run 3111) has ended, whatever the outcome (it ends
# after the device chain has ended and the last clips are scored), 1 while it runs.
P=/home/smarton/fasth3/tt-metal/tt-project; S=/home/smarton/fasth3/data/t790/chain
echo "t790: chain: $(tail -1 $S/rest.results 2>/dev/null | cut -c1-120) | scoring: $(grep -ls '^VB ' /home/smarton/fasth3/data/t790/vb/*.log 2>/dev/null | wc -l) clips scored"
exec $P/harness/bin/ttp detach --check $P/state/runs/3111/score790.rc
