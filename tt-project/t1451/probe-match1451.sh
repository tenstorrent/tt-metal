#!/bin/bash
# Task 1451: the wait stage after onpass1451.sh (fetch, then match). Read-only, seconds.
# Exit 0 once the comparison table of the fetched exabox clips exists, 1 while it does not.
M=/home/smarton/fasth3/data/t1451/match/match.md
if [ -s "$M" ]; then echo "probe-match1451: $M is there"; exit 0; fi
echo "probe-match1451: waiting on $M"
exit 1
