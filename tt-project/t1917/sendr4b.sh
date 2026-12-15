#!/bin/bash
# tt-project/t1917/sendr4b.sh: R4's fed-in row by itself (run 7581: the wait follows running jobs).
# It waits for row watcher r4 (t1917-fw2-r4, run 7574) to end with 0: then the authors' four fp32 forward files of plain
# LightX2V first + last (107 frames, seed 42) are on yyz2-d30u08 in $Q/in/r4cmp. It then sends device job r4b (the device
# fed the fp32 input at each forward; fl2v v1.3, video shift 6 as served) with the broker kit (send.sh run: device-lint,
# occupancy, -t 600 --preemptable), only after two broker reads 40 s apart list no job of task 1916, compares on the
# CPU at nice 19 and posts the row to the coordinator and to ltx-rt-mac.
# Run detached: ttp detach t1917-r4b --step none --idle-ok "waits on the CPU run and the yyz2-d30u08 broker" -- bash tt-project/t1917/sendr4b.sh
# Codes: 0 row posted; 4 the forward files are not there; 5 watcher r4 ended with an error; 6 the device job failed;
# 7 the compare gave no row; 75 the wait is over (watcher r4 not ended, or task 1916's jobs kept the broker).
set -u
cd /home/smarton/fasth3/tt-metal || exit 2
RC=${RC:-tt-project/state/runs/7574/t1917-fw2-r4.rc}
BOX=yyz2-d30u08; Q=/mnt/raid/smarton/fasth3-d30u08/t1917; PY=/mnt/raid/smarton/fasth3-d30u08/venv/bin/python
K=/home/smarton/fasth3/tt-metal/tt-project/harness/templates/broker-box
P=/home/smarton/fasth3/private/t1917
END=$(( $(date +%s) + ${WAIT_S:-28800} ))
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
S() { timeout 900 ssh -o BatchMode=yes -o ConnectTimeout=12 $BOX "$@"; }
try() {  # try N SLEEP command...: the command up to N times
  local n=$1 sl=$2 i; shift 2
  for i in $(seq $n); do "$@" && return 0; [ $i -lt $n ] && sleep $sl; done; return 1
}
while [ ! -e $RC ]; do
  [ "$(date +%s)" -lt $END ] || { echo "sendr4b: $(now) watcher r4 has not ended; r4b not sent"; exit 75; }
  sleep 60
done
c=$(tr -dc 0-9 < $RC)
[ "$c" = 0 ] || { echo "sendr4b: $(now) watcher r4 ended with $c: no fed-in job"; exit 5; }
echo "sendr4b: $(now) watcher r4 ended with 0"
files() { S "cd $Q/in && { [ -e cpu-fl107 ] || ln -s r4cmp cpu-fl107; } && for k in 0 1 2 3; do [ -s cpu-fl107/forward0\$k.pt ] || exit 1; done"; }
try 5 120 files || { echo "sendr4b: $(now) the four fp32 forward files are not in $Q/in/cpu-fl107 on $BOX"; exit 4; }
clear_read() {  # 0: the broker answered and lists no job of task 1916; 1: it lists one; 2: no answer
  local o; o=$(timeout 25 ssh -o BatchMode=yes -o ConnectTimeout=12 $BOX "tt-device-mcp status" 2> /dev/null) || return 2
  [ -n "$o" ] || return 2
  o=${o%%RECENT*}   # only the RUNNING and QUEUED parts
  case $o in */t1916/*) return 1 ;; esac
  return 0
}
E2=$(( $(date +%s) + ${SEND_WAIT_S:-7200} ))
if [ -e tt-project/t1917/broker/r4b.rec ]; then
  echo "sendr4b: r4b already has its record; not sent again"
else
  while :; do
    if clear_read; then sleep 40; clear_read && break; fi
    [ "$(date +%s)" -lt $E2 ] || { echo "sendr4b: $(now) task 1916's jobs still run or wait; r4b not sent"; exit 75; }
    sleep 50
  done
  echo "sendr4b: $(now) two reads 40 s apart list no job of task 1916: sending r4b"
  $K/send.sh run $BOX 1917 r4b 570 "task 1917 fl107 fl2v fed the fp32 input, video shift 6" -- env T1917_FL_PROMPT=$Q/in/fl/ex4-prompt.txt \
    T1917_FL_FIRST=$Q/in/fl/first.png T1917_FL_LAST=$Q/in/fl/last.png bash $Q/bin/job1917.sh fl2v=fed fl 107 6.0; c=$?
  echo "sendr4b: $(now) r4b ended, code $c"
  if [ $c != 0 ]; then
    ttp note "ROWS per-forward read, hosts: $(now) R4's fed-in device job (r4b, $BOX) ended with code $c: no fed-in row yet. The next run of task 1917 reads its log and sends it again." > /dev/null 2>&1
    exit 6
  fi
fi
cell() { grep -m1 "device $1 model output of forward" $2 2> /dev/null | grep -o '[-0-9.]*/[0-9.]*' | head -1; }
V=; A=; F=
for k in 0 1 2 3; do
  n=$((k + 1)); O=$P/r4b-forward$n.txt
  cmp() { S "cd $Q && nice -n 19 taskset -c 60-63 env OMP_NUM_THREADS=4 $PY -I bin/cmpfw1917.py --ref in/r4cmp --dev out/r4b/fed-fl2v.pt --cond-rows dev --k $k" > $O 2> $O.err && grep -q '^NOTE ' $O; }
  try 4 120 cmp
  V="$V $(cell video $O)"; A="$A $(cell sound $O)"; F="$F $(cell video $P/fw-r4-forward$n.txt)"
done
V=$(echo $V); A=$(echo $A); F=$(echo $F)
if [ "$(echo $V | wc -w)" != 4 ]; then
  ttp note "ROWS per-forward read, hosts: $(now) R4's fed-in device job (r4b) ran, but the compare on $BOX gave ${V:-no} cells of 4; files $P/r4b-forward1.txt to 4 (.err beside them). The next run of task 1917 reads the row." > /dev/null 2>&1
  echo "sendr4b: $(now) the compare gave no full row: '$V'"; exit 7
fi
T="ROWS per-forward read R4 fed-in: plain LightX2V first + last, 107 frames, seed 42, fl2v v1.3 on both sides, video shift 6 as served. The device ($BOX, job r4b) fed the authors' fp32 input at each forward; its model output against the fp32 run, PCC/rel RMS over the clip, forward 1-4: video $V"
[ "$(echo $A | wc -w)" = 4 ] && T="$T; sound $A"
T="$T."
[ "$(echo $F | wc -w)" = 4 ] && T="$T Free-running (job r4a): video $F."
T="$T The same read of lxr-fl (job j2a): fed in 0.8459 0.9978 0.9994 0.9997; free-running 0.8459/0.557 0.8690/0.512 0.8769/0.496 0.8774/0.495."
[ ${#T} -le 870 ] || T=$(echo "$T" | cut -c1-860)
echo "$T" > $P/note-r4b.txt
ttp note "$T" > /dev/null 2>&1
ttp note --reply e507442db34a726d "$T [Authored by AI]" > $P/note-r4b.id 2>&1
ttp obligation progress o942 "R4 fed-in row posted $(now): video $V; files $P/r4b-forward1.txt to 4" > /dev/null 2>&1
echo "sendr4b: $(now) the fed-in row is posted (${#T} characters)"
exit 0
