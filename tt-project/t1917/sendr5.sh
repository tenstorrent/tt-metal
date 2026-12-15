#!/bin/bash
# tt-project/t1917/sendr5.sh STAGE: the device side of R5 (ErosMax stream recipe) and of fl243, run 7596. Every device
# job goes through the broker of yyz2-d30u08 with the broker kit (send.sh run: device-lint, occupancy, -t 600
# --preemptable), only after two broker reads 40 s apart list no job of task 1916. Driver drive1917e.py, job job1917e.sh.
#   a  job r5a: the served ErosMax file (v1t) with the stream recipe, free-running (the device's own clip; it also
#      fills the kernel cache for the 896x512 shapes). Its rows go to $P/r5a-rows.txt.
#   b  waits for the authors' fp32 forward-1 file of R5 on yyz2-d30u08 ($L/fp32.ok, written by r5start1917.sh), pulls the
#      run's embeds.pt, sends job r5b (v1t, fed the fp32 input and prompt embeddings; it ends by itself after forward
#      1), compares on the CPU at nice 19 and posts the row to the coordinator and to ltx-rt-mac.
#   c  waits for fl243's fp32 forward-1 file ($L/fl243.ok), sends job r6a (plain LightX2V first + last at 243 frames:
#      one process fed the fp32 input, forward 1; one free-running), compares forward 1 and posts the row.
# Run detached: ttp detach t1917-r5<stage> --step none --idle-ok "waits on the CPU run and the yyz2-d30u08 broker" -- bash tt-project/t1917/sendr5.sh <stage>
# Codes: 0 done; 4 a file is not there; 6 the device job failed; 7 the compare gave no row; 75 the wait is over.
set -u
cd /home/smarton/fasth3/tt-metal || exit 2
ST=${1:?stage a, b or c}
BOX=yyz2-d30u08; Q=/mnt/raid/smarton/fasth3-d30u08/t1917; PY=/mnt/raid/smarton/fasth3-d30u08/venv/bin/python
CB=yyz2-d35u02; T5=/mnt/raid/smarton/fasth3-d35u02/cpu1917
K=/home/smarton/fasth3/tt-metal/tt-project/harness/templates/broker-box
P=/home/smarton/fasth3/private/t1917; L=/home/smarton/fasth3/data/t1917/r5
END=$(( $(date +%s) + ${WAIT_S:-36000} ))
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
S() { timeout 900 ssh -o BatchMode=yes -o ConnectTimeout=12 $BOX "$@"; }
try() { local n=$1 sl=$2 i; shift 2; for i in $(seq $n); do "$@" && return 0; [ $i -lt $n ] && sleep $sl; done; return 1; }
hosts() { ttp note "ROWS per-forward read, hosts: $(now) $1" > /dev/null 2>&1; echo "sendr5 $ST: $(now) $1"; }
clear_read() {  # 0: the broker answered and lists no job of task 1916; 1: it lists one; 2: no answer
  local o; o=$(timeout 25 ssh -o BatchMode=yes -o ConnectTimeout=12 $BOX "tt-device-mcp status" 2> /dev/null) || return 2
  [ -n "$o" ] || return 2
  o=${o%%RECENT*}   # only the RUNNING and QUEUED parts
  case $o in */t1916/*) return 1 ;; esac
  return 0
}
send() {  # send TAG WHAT command...: 0 the job ran (or has its record), 6 it failed, 75 task 1916's jobs kept the broker
  local tag=$1 what=$2 c e2=$(( $(date +%s) + ${SEND_WAIT_S:-7200} )); shift 2
  if [ -e tt-project/t1917/broker/$tag.rec ]; then echo "sendr5 $ST: $tag already has its record; not sent again"; return 0; fi
  while :; do
    if clear_read; then sleep 40; clear_read && break; fi
    [ "$(date +%s)" -lt $e2 ] || { echo "sendr5 $ST: $(now) task 1916's jobs still run or wait; $tag not sent"; return 75; }
    sleep 50
  done
  echo "sendr5 $ST: $(now) two reads 40 s apart list no job of task 1916: sending $tag"
  $K/send.sh run $BOX 1917 $tag 570 "$what" -- "$@"; c=$?
  echo "sendr5 $ST: $(now) $tag ended, code $c"
  S "grep -a -h -E 'T1917 (ROW|FAILED|PASS)|^=== arm|^job1917e' $Q/out/$tag/job.log 2> /dev/null | sed 's/^.*T1917 /T1917 /' | cut -c1-900" > $P/$tag-rows.txt 2> /dev/null
  [ $c = 0 ] && return 0
  hosts "device job $tag on $BOX ended with code $c: no row from it yet (rows so far in $P/$tag-rows.txt). The next run of task 1917 reads its log and sends it again."
  return 6
}
waitfor() {  # waitfor FILE WHAT
  while [ ! -e $1 ]; do
    [ "$(date +%s)" -lt $END ] || { echo "sendr5 $ST: $(now) $2 is not here; nothing sent"; exit 75; }
    sleep 120
  done
  echo "sendr5 $ST: $(now) $2 is here"
}
cmpf() {  # cmpf OUT-FILE cmpfw1917 arguments...: one compare on the box's CPUs 60-63 at nice 19
  local o=$1; shift
  S "cd $Q && nice -n 19 taskset -c 60-63 env OMP_NUM_THREADS=4 $PY -I bin/cmpfw1917.py $*" > $o 2> $o.err && grep -q '^NOTE ' $o
}
cell() { grep -m1 "device $1 model output of forward" $2 2> /dev/null | grep -o '[-0-9.]*/[0-9.]*' | head -1; }
post() {  # post NAME TEXT
  local t=${2:0:870}
  echo "$t" > $P/note-$1.txt
  ttp note "$t" > /dev/null 2>&1
  ttp note --reply e507442db34a726d "$t [Authored by AI]" > $P/note-$1.id 2>&1
  ttp obligation progress o942 "$1 row posted $(now): $P/note-$1.txt" > /dev/null 2>&1
  echo "sendr5 $ST: $(now) row $1 is posted (${#t} characters)"
}
EROS="env T1917_MODEL=v1t T1917_FL_PROMPT=$Q/in/eros/prompt.txt T1917_FL_FIRST=$Q/in/eros/first.png T1917_FL_LAST=$Q/in/eros/last.png bash $Q/bin/job1917e.sh"
case $ST in
  a)
    send r5a "task 1917 ErosMax stream recipe (v1t), free-running" $EROS v1t=free eros 243 12.0 || exit $?
    echo "sendr5 a: rows in $P/r5a-rows.txt"; exit 0 ;;
  b)
    waitfor $L/fp32.ok "the fp32 forward-1 file of R5"
    pull() {
      mkdir -p $L/fp32
      timeout 600 ttp copy -- rsync -a "--rsync-path=nice -n 19 rsync" $CB:$T5/ref-eros-fl-s42-fp32/embeds.pt $L/fp32/embeds.pt > /dev/null 2>&1 || return 1
      local h; h=$(timeout 120 ssh -o BatchMode=yes -o ConnectTimeout=12 $CB "nice -n 19 sha256sum < $T5/ref-eros-fl-s42-fp32/embeds.pt" < /dev/null | cut -c1-64)
      [ -n "$h" ] && [ "$h" = "$(sha256sum < $L/fp32/embeds.pt | cut -c1-64)" ] || return 1
      timeout 600 ttp copy -- rsync -a $L/fp32/embeds.pt $BOX:$Q/in/cpu-eros243/embeds.pt > /dev/null 2>&1 || return 1
      [ "$(S "nice -n 19 sha256sum < $Q/in/cpu-eros243/embeds.pt" < /dev/null | cut -c1-64)" = "$h" ]
    }
    try 5 120 pull || { hosts "R5's embeds.pt did not reach $BOX from $CB in 5 tries: its fed-in device job is not sent. The next run of task 1917 pulls it."; exit 4; }
    send r5b "task 1917 ErosMax stream recipe (v1t), forward 1 fed the fp32 input and embeddings" $EROS v1t=fede eros 243 12.0 || exit $?
    O=$P/r5b-forward1.txt; H=; S "[ -s $Q/in/cpu-eros243-bf16/forward00.pt ]" < /dev/null && H="--half in/cpu-eros243-bf16"
    try 4 120 cmpf $O --ref in/cpu-eros243 $H --dev out/r5b/fede-v1t.pt --rows-per-frame 448 --cond-rows dev --k 0
    N=$(grep -m 1 '^NOTE ' $O 2> /dev/null | cut -c6-)
    [ -n "$N" ] || { hosts "R5's fed-in device job (r5b) ran, but the compare on $BOX gave no row; files $O (.err beside it). The next run of task 1917 reads the row."; exit 7; }
    post r5b "ROWS per-forward read R5 device: ErosMax stream recipe, forward 1 of the small pass (896x512 of a 1344x768 request, 243 frames, seed 42, sigma 1.0). The device ($BOX, job r5b: the served v1t file with serving's load keys) was fed the authors' fp32 input and prompt embeddings; PCC/rel RMS over the clip: $N"
    exit 0 ;;
  c)
    waitfor $L/fl243.ok "the fp32 forward-1 file of fl243"
    S "[ -s $Q/in/cpu-fl243/forward00.pt ]" < /dev/null || { hosts "fl243's forward-1 file is not in $Q/in/cpu-fl243 on $BOX: its device job is not sent."; exit 4; }
    send r6a "task 1917 fl243 fl2v: forward 1 fed the fp32 input, then free-running, video shift 6" env T1917_FL_PROMPT=$Q/in/fl/ex4-prompt.txt \
      T1917_FL_FIRST=$Q/in/eros/first.png T1917_FL_LAST=$Q/in/eros/last.png bash $Q/bin/job1917e.sh fl2v=fed+fl2v-free=free fl 243 6.0 || exit $?
    try 4 120 cmpf $P/r6a-fed-forward1.txt --ref in/cpu-fl243 --dev out/r6a/fed-fl2v.pt --cond-rows dev --k 0
    try 2 120 cmpf $P/r6a-free-forward1.txt --ref in/cpu-fl243 --dev out/r6a/free-fl2v-free.pt --cond-rows dev --k 0
    V=$(cell video $P/r6a-fed-forward1.txt); A=$(cell sound $P/r6a-fed-forward1.txt); F=$(cell video $P/r6a-free-forward1.txt)
    [ -n "$V$F" ] || { hosts "fl243's device job (r6a) ran, but the compare on $BOX gave no row; files $P/r6a-fed-forward1.txt and $P/r6a-free-forward1.txt (.err beside them). The next run of task 1917 reads the row."; exit 7; }
    post r6a "ROWS per-forward read fl243: plain LightX2V first + last at 243 frames (1344x768, seed 42, fl2v v1.3 on both sides, video shift 6 as served), forward 1 only (the authors' fp32 run made this one forward). The device ($BOX, job r6a) against the fp32 run, PCC/rel RMS over the clip: fed the fp32 input video ${V:-no cell}${A:+, sound $A}; free-running video ${F:-no cell}. The same read at 107 frames (R4): free-running forward 1 0.9954. lxr-fl forward 1: 0.8459/0.557."
    exit 0 ;;
  *) echo "sendr5: stage $ST is not a, b or c"; exit 2 ;;
esac
