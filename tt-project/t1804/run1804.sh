#!/bin/bash
# t1804: the whole run, detached: the device chain (send1804.sh chain noanc: one job under the box lock, sent only
# while it can end by 19:15 PST), then the reader on the box's CPUs under the shared CPU lock.
# Use: ttp detach run1804 --idle-ok "waits on the box lock" -- bash run1804.sh
# Exit 0: job done and read. 9: no job sent (HELD note posted). 5: the job did not end with 0. Else: the reader's code.
set -u
R=/home/smarton/fasth3/tt-metal; C=$R/tt-project/t1804; TTP=$R/tt-project/harness/bin/ttp
J=/home/smarton/fasth3/data/ref-cells-base/jobs
bash $C/send1804.sh chain noanc; crc=$?
echo "run1804: chain rc $crc at $(TZ=America/Los_Angeles date +%H:%M:%S) PST"
[ $crc = 0 ] || exit $crc
res=$(ls $J/t1804-2.res $J/t1804-1.res 2> /dev/null | head -n 1)
[ -n "$res" ] || { echo "run1804: no job ran; nothing to read"; exit 6; }
read -r jrc secs load < "$res"
[ "$jrc" = 0 ] || { echo "run1804: the job ended with rc $jrc ($res); not read"; exit 5; }
for try in 1 2 3 4 5 6; do
  $TTP lock --cpu --timeout 600 yyz2-d30u08 -- bash $C/read1804.sh; rc=$?
  [ $rc = 75 ] || break
  echo "run1804: try $try, the box lock is busy"; sleep 60 & wait $!
done
echo "run1804: reader rc $rc at $(TZ=America/Los_Angeles date +%H:%M:%S) PST"
exit $rc
