#!/bin/bash
# run1847.sh <name> (task 1847): the broker job's body on yyz2-c21u08. One job: text seed 42 without and with the
# two-thirds keys, first + last seed 42 without and with them. The true exit code goes to jobs/<name>.rc; the broker
# sees 0 for the job script's own stop codes (7 stopped on time, 75 and 76 nothing opened): it resets the mesh otherwise.
set -u
T=/mnt/raid/smarton/fasth3-$(hostname -s | sed "s/.*-//"); Q=$T/t1847  # the lane folder of the box the job runs on
name=${1:?job name}
E=served-sol5d1-33060df8d39f-a29b7b89691c
TX=st1s-n243-f4-t-s42-d3; FL=ex4s-n243-f4-e-s42-d3
PLAN=w$TX,$TX,w$TX-r,$TX-r,w$FL,$FL,$FL-r
mkdir -p $Q/jobs
CH=
trap '[ -z "$CH" ] || kill -TERM $CH 2> /dev/null' TERM INT HUP
clk() { cat /sys/class/tenstorrent/*/tt_aiclk 2> /dev/null | sort -n | uniq -c | awk '{printf "%s chips at %s MHz; ", $1, $2}'; }
body() {
  local rc
  [ -e $T/READY ] && [ ! -e $T/HOLD ] && [ ! -e $T/NOT-USABLE ] || { echo "T1847 not started: the lane is closed"; return 75; }
  local m; m=$(cat $Q/loadmax 2>/dev/null || echo 48)  # the hash check has no seconds row: the sender may raise the limit
  awk -v m="$m" '{exit !($1 < m)}' /proc/loadavg || { echo "T1847 not started: host load $(cut -d' ' -f1 /proc/loadavg) is $m or more"; return 75; }
  echo "T1847 start $(date +%s) load $(cut -d' ' -f1 /proc/loadavg) clock: $(clk)"
  $Q/job1847.sh flash t1847$name 560 t1847b-served $PLAN $E.env flash &
  CH=$!
  while :; do wait $CH; rc=$?; kill -0 $CH 2> /dev/null || break; done
  CH=
  echo "T1847 end rc=$rc $(date +%s) load $(cut -d' ' -f1 /proc/loadavg) clock: $(clk)"
  return $rc
}
body > $Q/jobs/$name.log 2>&1; rc=$?
echo $rc > $Q/jobs/$name.rc
tail -5 $Q/jobs/$name.log
case $rc in 2|3|4|7|75|76) exit 0 ;; esac  # codes of a job that opened no chip, or stopped on time
# 6 with ROWS-FAILED: the run closed its chips cleanly and the job script's own rows check said no (job 010: the
# guarded first + last clip ran full size, as it must); 6 without that file is a failed run and stays 6.
[ "$rc" = 6 ] && [ -f $Q/out/t1847b-served/ROWS-FAILED ] && exit 0
exit $rc
