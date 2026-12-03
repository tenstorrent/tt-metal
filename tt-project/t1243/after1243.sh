#!/bin/bash
# after1243.sh: waits for all1243.done (the blx04 jobs of task #1243 ended), then runs the CPU-only post step once.
# Touches no device. Its log: post1243.log beside this file. Ends 0 when the table was written.
D=$(cd "$(dirname "$0")" && pwd)
n=0
until [ -e $D/all1243.done ]; do
  n=$((n + 1)); [ $n -le 960 ] || { echo "after1243: no all1243.done after 8 h"; exit 3; }
  sleep 30
done
echo "after1243: $(cat $D/all1243.done)"
/home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-cpu bash $D/post1243.sh > $D/post1243.log 2>&1; rc=$?
tail -12 $D/post1243.log | cut -c1-600
exit $rc
