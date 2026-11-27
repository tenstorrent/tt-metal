#!/bin/bash
# t828 wait probe (read-only, model-free): exit 0 when chain828 ended, when all 16 cells are in from final sources
# (none missing, HyperFlow 10 s from this task's own job), or at 11:15 PST 11-27; exit 1 while none of these holds.
P=/home/smarton/fasth3/tt-metal/tt-project
$P/harness/bin/ttp detach --check $P/state/runs/3132/chain828.rc; rc=$?
[ $rc = 1 ] || exit $rc
out=$(/home/smarton/fasth3/tt-metal/python_env/bin/python -I $P/t828/cells828.py) || { echo "t828: cells828.py did not run"; exit 2; }
left=$(echo "$out" | awk '$2 == "None" || ($1 ~ /^hyperflow_f243/ && $2 != "t828")' | wc -l)
if [ "$left" = 0 ]; then echo "t828: all 16 cells are in from final sources"; exit 0; fi
if [ "$(date +%s)" -ge 1795806900 ]; then echo "t828: 11:15 PST reached, $left of 16 cells not final"; exit 0; fi
echo "t828: waiting on chain828 (blx04 broker jobs): $left of 16 cells not final"; exit 1
