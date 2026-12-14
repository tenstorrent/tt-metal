#!/bin/bash
# wait1825.sh: the probe of task 1825's wait (read-only, under a minute). Exit 0: the job fold1825 on yyz2-d35u02 has
# ended, whatever the outcome. 1: not yet (its render, pid 1423027, runs or is paused: the coordinator stopped it at
# 23:54:45 PST 12-13 for the serving project's stream timing and resumes it itself at that project's done note; by the
# update of 00:10 PST 12-14 this task never sends SIGCONT, also not after 00:50 PST). 255: ssh to the host fails.
cd /home/smarton/fasth3/tt-metal || exit 2
H=yyz2-d35u02
timeout 50 tt-project/harness/bin/ttp detach --check --host $H --mirror /home/smarton/fasth3/tt-metal/tt-project/state/runs/7172 \
  /mnt/raid/smarton/fasth3-t1825fold/detach/fold1825 > /dev/null 2>&1
rc=$?
case $rc in
  0|4) echo "fold1825 on $H has ended (detach check rc $rc)"; exit 0 ;;
  255) echo "waiting: ssh to $H fails"; exit 255 ;;
esac
echo "waiting: fold1825 on $H has not ended (running or paused)"; exit 1
