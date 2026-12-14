#!/bin/bash
# run1851.sh <name> [plan]: the command of task 1851's one broker job (run by templates/broker-box/job.sh).
# Arms in one process: served, to_qkv (6,6,16), to_out (8,8,8), to_qkv (4,6,20) as the mechanism check, served again.
# Each arm: an unmeasured first clip, then seeds 42 and 44 of the Flash 4-step dense text clip (10 s 1344x768).
# A second send (the first stopped on time) takes a plan that starts with a fresh served arm (xs3,...).
# Exit: 0 done, 7 stopped on time, 75 nothing opened; the inner code is in jobs/<name>.rc.
set -u
Q=$(cd "$(dirname "$0")" && pwd); T=${Q%/t1851}; name=${1:?name}
E=served-sol5d1-721c4cfd08d2-a29b7b89691c
TX=st1s-n243-f4-t; C=w$TX-s42-d3,$TX-s42-d3,$TX-s44-d3
PLAN=${2:-xs,$C,xq6,$C,xo8,$C,xq4,$C,xs2,$C}
mkdir -p $Q/jobs; CH=
trap '[ -z "$CH" ] || kill -TERM $CH 2> /dev/null' TERM INT HUP
clk() { cat /sys/class/tenstorrent/*/tt_aiclk 2> /dev/null | sort -n | uniq -c | awk '{printf "%s chips at %s MHz; ", $1, $2}'; }
ld() { cut -d' ' -f1-3 /proc/loadavg; }
body() {
  [ -e $T/READY ] && [ ! -e $T/HOLD ] || { echo "T1851 lane not READY or on HOLD: nothing opened"; return 75; }
  awk '{exit !($1 < 48)}' /proc/loadavg || { echo "T1851 host load $(ld) is 48 or more: nothing opened"; return 75; }
  echo "T1851 start $(date +%s) load $(ld) clock: $(clk)"
  bash $Q/job1851.sh flash t1851$name 540 t1851a-served $PLAN $E.env flash &
  CH=$!; while :; do wait $CH; rc=$?; kill -0 $CH 2> /dev/null || break; done
  echo "T1851 end $(date +%s) rc $rc load $(ld) clock: $(clk)"
  return $rc
}
body > $Q/jobs/$name.log 2>&1; rc=$?; echo $rc > $Q/jobs/$name.rc; tail -n 5 $Q/jobs/$name.log | cut -c1-300
case $rc in
  0 | 7 | 75) exit $rc ;;
  76) echo "T1851 inner rc 76 (soak live): nothing opened"; exit 75 ;;
  2 | 3 | 4) echo "T1851 inner rc $rc (pre-flight): nothing opened"; exit 75 ;;
  6) grep -aq 'ROWS FAILED' $Q/jobs/$name.log && { echo "T1851 inner rc 6: the rows check failed after the clips, no device fault"; exit 0; }
     # job 027: the driver failed at pytest collection (11 s, no device opened) and the broker command still ended 6
     grep -aqE 'error during collection|collected 0 items' $Q/jobs/$name.log && { echo "T1851 inner rc 6: the driver failed at collection, no device opened"; exit 0; }
     exit 6 ;;
  *) exit $rc ;;
esac
