#!/bin/bash
# Task 1749 wait probe (read only): 0 once the chain's four table steps are settled, the chain ended or died,
# or the clock is past 03:40 PST 12-13 (the table is due 04:00 PST); else 1 with one fixed line.
D=/home/smarton/fasth3/data/t1749
RC=/home/smarton/fasth3/tt-metal/tt-project/state/runs/6887/t1749chain.rc
[ -e "$RC" ] && { echo "t1749: chain process ended"; exit 0; }
grep -qs '^CHAIN END' "$D/chain.log" && { echo "t1749: chain ended"; exit 0; }
[ "$(date +%s)" -ge 1797162000 ] && { echo "t1749: 03:40 PST reached"; exit 0; }
for s in lx:tip:both lx:srv:both eros:tip:both eros:srv:both; do
  grep -qsx "$s" "$D/chain.state" || grep -qs "$s: FAILED" "$D/chain.log" || { echo "t1749: waiting for the table steps of the chain on yyz2-d30u08"; exit 1; }
done
echo "t1749: the four table steps are settled"; exit 0
