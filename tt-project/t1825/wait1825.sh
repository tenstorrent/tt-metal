#!/bin/bash
# wait1825.sh: the probe of task 1825's wait (read-only, under a minute). Exit 0: the job fold1825 on yyz2-d35u02 has
# ended, whatever the outcome, or it is past 00:50 PST 12-14 and its render (pid 1423027) is still stopped (state T:
# the coordinator's SIGCONT did not come, so the wake sends it, by the update of 23:58 PST 12-13). 1: not yet.
# 255: ssh to the host fails.
cd /home/smarton/fasth3/tt-metal || exit 2
H=yyz2-d35u02; P=1423027; T0=1797238200  # 00:50 PST 12-14
timeout 50 tt-project/harness/bin/ttp detach --check --host $H --mirror /home/smarton/fasth3/tt-metal/tt-project/state/runs/7172 \
  /mnt/raid/smarton/fasth3-t1825fold/detach/fold1825 > /dev/null 2>&1
rc=$?
case $rc in
  0|4) echo "fold1825 on $H has ended (detach check rc $rc)"; exit 0 ;;
  255) echo "waiting: ssh to $H fails"; exit 255 ;;
esac
if [ "$(date +%s)" -ge $T0 ]; then
  s=$(timeout 30 ssh -o BatchMode=yes -o ConnectTimeout=12 $H "cut -d' ' -f3 /proc/$P/stat" 2> /dev/null)
  [ "$s" = T ] && { echo "past 00:50 PST and pid $P on $H is still stopped: the wake sends SIGCONT"; exit 0; }
fi
echo "waiting: fold1825 on $H still runs"; exit 1
