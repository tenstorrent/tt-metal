#!/bin/bash
# probe1756.sh <man|all> <run dir>: read-only wait probe of task 1756. `man`: exit 0 once the man's table is printed
# (or the after step has ended); `all`: exit 0 once after1756.sh has ended. Else one fixed line and exit 1.
D=/home/smarton/fasth3/data/voice-cardfile; R=${2:?run dir}
[ -e $R/t1756after.rc ] && exit 0
case "$1" in
  man) grep -q 'table man rc' $D/after.log 2>/dev/null && exit 0; echo "task 1756: waits for the man's rows (post step on the lane host)";;
  all) grep -q 'AFTER END' $D/after.log 2>/dev/null && exit 0; echo "task 1756: waits for the clips and the VBench rows";;
  *) echo "probe1756: man or all"; exit 2;;
esac
exit 1
