#!/bin/bash
# fl15 CPU motion row complete (pass or under its bar)
R=/home/smarton/fasth3/tt-metal
o=$(python3 $R/tt-project/t1971/cpurows1971.py fl15 2>&1 | grep -E "motion_smoothness.*(pass|fail|below|MISS|under)" | grep -v 'not complete')
echo "fl15 motion: ${o:-not yet}" | cut -c1-200
[ -n "$o" ] && exit 0
exit 1
