#!/bin/bash
# run1844.sh <name>: the one broker job of task 1844 on yyz2-c21u08 (tt-device-mcp run-bg -t 600 --preemptable).
# One process of the Flash 4-step dense 10 s 1344x768 clip on tree 79d8c58b378a with the set-up timers of
# patch1844.py: text seeds 42, 44, 45 behind a warm-up clip, text seed 46 with a sync after each device part,
# first + last seed 42 behind a warm-up clip, first + last seed 46 with the syncs.
# Writes jobs/<name>.log and jobs/<name>.rc: 0 done, 7 stopped on time (send it again under the next name: finished
# clips are skipped), 6 failed, 75 / 76 not started (lane closed, host load, chips held, soak live).
# A SIGTERM from the broker reaches job1844.sh, which stops its driver at the next clip end and exits 7.
set -u
T=/mnt/raid/smarton/fasth3-c21u08; Q=$T/t1844
name=${1:?job name}
E=served-sol5d1-79d8c58b378a-a29b7b89691c
TX=st1s-n243-f4-t; FL=ex4s-n243-f4-e
PLAN=w$TX-s42-d3,$TX-s42-d3,$TX-s44-d3,$TX-s45-d3,$TX-s46-d3,w$FL-s42-d3,$FL-s42-d3,$FL-s46-d3
mkdir -p $Q/jobs
CH=
trap '[ -z "$CH" ] || kill -TERM $CH 2> /dev/null' TERM INT HUP
clk() { cat /sys/class/tenstorrent/*/tt_aiclk 2> /dev/null | sort -n | uniq -c | awk '{printf "%s chips at %s MHz; ", $1, $2}'; }
body() {
  local rc
  [ -e $T/READY ] && [ ! -e $T/HOLD ] || { echo "T1844 not started: the lane is closed"; return 75; }
  awk '{exit !($1 < 48)}' /proc/loadavg || { echo "T1844 not started: host load $(cut -d' ' -f1 /proc/loadavg) is 48 or more"; return 75; }
  echo "T1844 start $(date +%s) load $(cut -d' ' -f1 /proc/loadavg) clock: $(clk)"
  $Q/job1844.sh flash t1844$name 420 t1844a-served $PLAN $E.env flash &
  CH=$!
  while :; do wait $CH; rc=$?; kill -0 $CH 2> /dev/null || break; done
  CH=
  echo "T1844 end rc=$rc $(date +%s) load $(cut -d' ' -f1 /proc/loadavg) clock: $(clk)"
  return $rc
}
body > $Q/jobs/$name.log 2>&1; rc=$?
echo $rc > $Q/jobs/$name.rc
tail -5 $Q/jobs/$name.log
exit $rc
