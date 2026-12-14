#!/bin/bash
# t1802: wait for the device chain (send1802.sh chain) to end, then run the reader on the box's CPUs under the shared
# CPU lock. CPU only. Use: ttp detach read1802 --idle-ok "waits on the box job" -- bash after1802.sh <chain rc file>
set -u
R=/home/smarton/fasth3/tt-metal; C=$R/tt-project/t1802; TTP=$R/tt-project/harness/bin/ttp
RCF=${1:?the rc file of the chain}
t0=$(date +%s)
while [ ! -s "$RCF" ]; do
  [ $(($(date +%s) - t0)) -lt 2700 ] || { echo "after1802: the chain did not end in 45 min"; exit 6; }
  sleep 20 & wait $!
done
echo "after1802: chain rc $(head -c 40 "$RCF") at $(TZ=America/Los_Angeles date +%H:%M:%S) PST"
ls /home/smarton/fasth3/data/ref-cells-base/jobs/t1802-1.res > /dev/null 2>&1 || { echo "after1802: no job ran; nothing to read"; exit 6; }
for try in 1 2 3 4 5 6; do
  $TTP lock --cpu --timeout 600 yyz2-d30u08 -- bash $C/read1802.sh; rc=$?
  [ $rc = 75 ] || break
  echo "after1802: try $try, the box lock is busy"; sleep 60 & wait $!
done
echo "after1802: reader rc $rc at $(TZ=America/Los_Angeles date +%H:%M:%S) PST"
exit $rc
