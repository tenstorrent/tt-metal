#!/bin/bash
# tt-project/t1917/sendj2.sh: device jobs j2a and j2b of task 1917 on yyz2-d30u08, one behind the other, each sent with
# the broker kit (send.sh run: device-lint, occupancy, -t 600 --preemptable) only after two broker reads 40 s apart show
# no job of task 1916 running or waiting (the spec: the fix task's jobs go first). Run under `ttp detach --step none`.
set -u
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
  [ -e $K/../../../t1917/broker/$tag.rec ] && { echo "sendj2: $tag already has its record; not sent again"; return 0; }
  while :; do
    if clear_read; then sleep 40; clear_read && break; fi
    [ "$(date +%s)" -lt $END ] || { echo "sendj2: $(now) task 1916's jobs still run or wait; $tag not sent"; return 75; }
    sleep 50
  done
  echo "sendj2: $(now) two reads 40 s apart list no job of task 1916: sending $tag"
  $K/send.sh run $BOX 1917 $tag 570 "$what" -- "$@"; local c=$?
  echo "sendj2: $(now) $tag ended, code $c"; return $c
}
send j2a "task 1917 lxr-fl ref2v capture-first free, fed, CPU embeddings fed" bash $Q/bin/job1917.sh ref2v=first,fed,fede a44 243; a=$?
send j2b "task 1917 lxr-fl ref2v speed defaults off, fed" bash $Q/bin/job1917.sh ref2v-off=fed a44 243; b=$?
echo "sendj2: done, j2a $a j2b $b"; [ $a = 0 ] && [ $b = 0 ]
