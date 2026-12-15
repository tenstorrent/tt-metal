#!/bin/bash
# tt-project/t1917/sendr4.sh <rc file of the j2 sender>: device job r4a of task 1917 (R4's device side: plain LightX2V
# first + last, 107 frames, fl2v v1.3, video shift 6 as served, free-running) on yyz2-d30u08, behind j2a and j2b, sent with
# the broker kit (send.sh run: device-lint, occupancy, -t 600 --preemptable) only after two broker reads 40 s apart show
# no job of task 1916 running or waiting (the spec: the fix task's jobs go first). Run under `ttp detach --step none`.
set -u
J2RC=${1:?rc file of the j2 sender}
BOX=yyz2-d30u08; Q=/mnt/raid/smarton/fasth3-d30u08/t1917
K=/home/smarton/fasth3/tt-metal/tt-project/harness/templates/broker-box
END=$(( $(date +%s) + ${WAIT_S:-6000} ))
now() { TZ=America/Los_Angeles date '+%H:%M:%S PST'; }
clear_read() {  # 0: the broker answered and lists no job of task 1916; 1: it lists one; 2: no answer
  local o; o=$(timeout 25 ssh -o BatchMode=yes -o ConnectTimeout=12 $BOX "tt-device-mcp status" 2> /dev/null) || return 2
  [ -n "$o" ] || return 2
  o=${o%%RECENT*}   # only the RUNNING and QUEUED parts: a finished job in RECENT kept this at 1 for 20 min (run 7547)
  case $o in */t1916/*) return 1 ;; esac
  return 0
}
send() {  # send <tag> <what> <command...>
  local tag=$1 what=$2; shift 2
  [ -e $K/../../../t1917/broker/$tag.rec ] && { echo "sendr4: $tag already has its record; not sent again"; return 0; }
  while :; do
    if clear_read; then sleep 40; clear_read && break; fi
    [ "$(date +%s)" -lt $END ] || { echo "sendr4: $(now) task 1916's jobs still run or wait; $tag not sent"; return 75; }
    sleep 50
  done
  echo "sendr4: $(now) two reads 40 s apart list no job of task 1916: sending $tag"
  $K/send.sh run $BOX 1917 $tag 570 "$what" -- "$@"; local c=$?
  echo "sendr4: $(now) $tag ended, code $c"; return $c
}
while [ ! -e "$J2RC" ]; do   # one job of mine at a time: r4a goes after the j2 sender has ended
  [ "$(date +%s)" -lt $END ] || { echo "sendr4: $(now) the j2 sender has not ended; r4a not sent"; exit 75; }
  sleep 30
done
echo "sendr4: $(now) the j2 sender ended with code $(cat "$J2RC")"
send r4a "task 1917 fl107 fl2v free, video shift 6" env T1917_FL_PROMPT=$Q/in/fl/ex4-prompt.txt T1917_FL_FIRST=$Q/in/fl/first.png \
  T1917_FL_LAST=$Q/in/fl/last.png bash $Q/bin/job1917.sh fl2v=free fl 107 6.0; a=$?
echo "sendr4: done, r4a $a"; exit $a
