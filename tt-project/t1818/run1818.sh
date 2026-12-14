#!/bin/bash
# t1818: the device part, detached: send1818.sh chain (two jobs under the box lock, arm w then arm e, each sent only
# while it can end by 20:40 PST). The read is local (read1818.py, from the rows and look frames the jobs bring back).
# Use: ttp detach run1818 --idle-ok "waits on the box lock" -- bash tt-project/t1818/run1818.sh
# Exit 0: both arms' jobs ended with 0. 9: an arm was not sent (HELD note posted). 5: a job did not end with 0.
# Else: the chain's code.
set -u
R=/home/smarton/fasth3/tt-metal; C=$R/tt-project/t1818
J=/home/smarton/fasth3/data/ref-cells-base/jobs
bash $C/send1818.sh chain; crc=$?
echo "run1818: chain rc $crc at $(TZ=America/Los_Angeles date +%H:%M:%S) PST"
[ $crc = 0 ] || exit $crc
bad=0
for a in w e; do
  res=$(ls $J/t1818-$a-2.res $J/t1818-$a-1.res 2> /dev/null | head -n 1)
  [ -n "$res" ] || { echo "run1818: no job ran for arm $a"; bad=1; continue; }
  read -r jrc secs load < "$res"
  [ "$jrc" = 0 ] || { echo "run1818: arm $a ended with rc $jrc ($res)"; bad=1; continue; }
  echo "run1818: arm $a done, $secs s"
done
[ $bad = 0 ] || exit 5
exit 0
