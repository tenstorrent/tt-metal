#!/bin/bash
# t1810: the device part, detached: send1810.sh chain (one job under the box lock, sent only while it can end by
# 19:10 PST). The read is local (read1810.py, from the rows and look frames the job brings back): nothing of ours
# runs on the box after the job.
# Use: ttp detach run1810 --idle-ok "waits on the box lock" -- bash run1810.sh
# Exit 0: the job ended with 0. 9: no job sent (HELD note posted). 5: the job did not end with 0. Else: the chain's code.
set -u
R=/home/smarton/fasth3/tt-metal; C=$R/tt-project/t1810
J=/home/smarton/fasth3/data/ref-cells-base/jobs
bash $C/send1810.sh chain; crc=$?
echo "run1810: chain rc $crc at $(TZ=America/Los_Angeles date +%H:%M:%S) PST"
[ $crc = 0 ] || exit $crc
res=$(ls $J/t1810-2.res $J/t1810-1.res 2> /dev/null | head -n 1)
[ -n "$res" ] || { echo "run1810: no job ran"; exit 6; }
read -r jrc secs load < "$res"
[ "$jrc" = 0 ] || { echo "run1810: the job ended with rc $jrc ($res)"; exit 5; }
echo "run1810: job done, $secs s"
exit 0
