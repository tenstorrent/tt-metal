#!/bin/bash
# t1802 sender: one device job on yyz2-d30u08 (LightX2V, reference sheet + one anchored picture: 8 forwards, and a
# last-picture-only arm with its plain twin), a direct run under the box lock (from tt-project/t1789/send1789.sh). No
# reset, no sudo, nothing outside our folder on the box; the tip's tree is already staged there (task 1786). The job
# runs detached on the box. A job that ends with 7 (its budget ran out at a clip boundary) is sent once more and goes
# on from its `done` files.
# Use: send1802.sh chain "<arms>"       (arms: st8 last4 lasttw; st4 only if task 1789's clips cannot be reused)
#      send1802.sh _job "<arms>" <n>    (the part that runs while the lock is held)
set -u
R=/home/smarton/fasth3/tt-metal; P=$R/tt-project; C=$P/t1802; TTP=$P/harness/bin/ttp
BOX=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1802; W=$T/tree-b5fe2096ada7
D=/home/smarton/fasth3/data/ref-cells-base; IN=$D/in-novel; J=$D/jobs; OUT=$D/out/fwd-lx
BUDGET=570
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
say() { echo "[send1802] $(TZ=America/Los_Angeles date '+%F %H:%M:%S PST') $*"; }

job() {
  ARMS=$1; JT=t1802-$2
  date +%s > $J/$JT.held
  [ "$($SSH $BOX hostname -s 2> /dev/null)" = bh-glx-803-d30u08 ] || { say "the box did not answer"; exit 75; }
  $SSH $BOX test -e $W/COMMIT || { say "the tip's tree is not on the box"; exit 3; }
  $SSH $BOX "mkdir -p $Q/in $Q/out $T/jobs" || exit 75
  rsync -a --timeout=120 -e "$SSH" $IN/ $BOX:$Q/in/ && rsync -a --timeout=60 -e "$SSH" $C/drive1802.py $C/job1802.sh $(ls $C/read1802.py 2> /dev/null) $BOX:$Q/ ||
    { say "copy of inputs or scripts failed"; exit 3; }
  $SSH $BOX "cd $Q/in && sha256sum first.png last.png prompt.txt sheet.png > $Q/in.sha256 && (cd $T/t1789/in && sha256sum first.png last.png prompt.txt sheet.png) > $Q/in1789.sha256; cmp -s $Q/in.sha256 $Q/in1789.sha256 && echo INPUTS-EQUAL-TO-T1789 || echo INPUTS-DIFFER" > $J/$JT.inputs 2>&1
  say "inputs against task 1789's on the box: $(cat $J/$JT.inputs)"
  $SSH $BOX ": > $T/jobs/job-$JT.rc; setsid nohup bash -c 'bash $Q/job1802.sh \"$ARMS\" $BUDGET > $T/jobs/job-$JT.log 2>&1; echo \$? > $T/jobs/job-$JT.rc' < /dev/null > /dev/null 2>&1 &"
  say "job $JT started on the box"
  rc=""; t1=$(date +%s)
  while [ $(($(date +%s) - t1)) -lt $((BUDGET + 120)) ]; do
    sleep 15 & wait $!
    rc=$($SSH $BOX cat $T/jobs/job-$JT.rc 2> /dev/null) && [ -n "$rc" ] && break
    rc=""
  done
  if [ -z "$rc" ]; then  # no exit code in time: stay in the lock until our job's own lock on the box is free
    for i in $(seq 1 30); do $SSH $BOX "flock -n $T/job.lock true" && break; sleep 15 & wait $!; done
    rc=$($SSH $BOX cat $T/jobs/job-$JT.rc 2> /dev/null)
  fi
  rsync -a --timeout=120 -e "$SSH" $BOX:$T/jobs/job-$JT.log $J/$JT.log
  rsync -a -z --timeout=300 --exclude frames.yuv -e "$SSH" $BOX:$Q/out/ $OUT/
  secs=$(grep -o -E "job1802 [a-z0-9]+ rc [0-9]+ after [0-9]+ s" $J/$JT.log 2> /dev/null | tail -n 1 | awk '{print $6}')
  load=$(grep -o -E "after [0-9]+ s load [0-9.]+" $J/$JT.log 2> /dev/null | tail -n 1 | awk '{print $5}')
  echo "${rc:-none} ${secs:-0} ${load:-?}" > $J/$JT.res
  say "job $JT over: rc ${rc:-none}, ${secs:-?} s, box load1 ${load:-?}"
  exit 0
}

chain() {
  ARMS=$1; mkdir -p $J $OUT
  for A in $ARMS; do case $A in st4 | st8 | last4 | lasttw) ;; *) say "arm st4|st8|last4|lasttw"; exit 2 ;; esac; done
  for n in 1 2; do
    JT=t1802-$n; rc=75; w0=$(date +%s)
    [ ! -e $J/$JT.res ] || mv $J/$JT.res $J/$JT.res.old
    for try in $(seq 1 40); do
      timeout 40 $TTP occupancy $BOX --step test > $J/$JT.occ 2>&1; rc=$?; [ $rc = 1 ] && rc=75
      if [ $rc = 0 ]; then
        say "lock queue before the submit of $JT: $($TTP lock --probe --json $BOX 2>&1 | cut -c1-300)"
        $TTP lock --timeout 900 $BOX -- bash $C/send1802.sh _job "$ARMS" $n; rc=$?
      fi
      [ $rc = 75 ] || break
      waited=$((($(date +%s) - w0) / 60))
      say "$JT try $try: the box is busy (rc 75), $waited min so far"
      if [ $waited -ge 20 ] && [ ! -e $C/WAIT.noted ]; then
        holder=$($TTP lock --probe --json $BOX 2>&1 | tr -d '\n' | cut -c1-160)
        $TTP note "WAIT lightx2v refs forwards: $waited minutes behind $holder" > /dev/null 2>&1; date > $C/WAIT.noted
      fi
      if [ "$(TZ=America/Los_Angeles date +%H%M)" -ge 1915 ] && [ ! -e $C/LATE.noted ]; then
        $TTP note "LATE lightx2v refs forwards: task 1802's job is not in by 19:15 PST; the box lock is still busy" > /dev/null 2>&1; date > $C/LATE.noted
      fi
      sleep 120 & wait $!
    done
    [ -e $J/$JT.res ] || { say "END: no job ran (rc $rc)"; exit $([ $rc = 75 ] && echo 75 || echo 6); }
    read -r jrc secs load < $J/$JT.res
    [ "${secs:-0}" -gt 0 ] 2> /dev/null && $P/harness/bin/fasth3-box-hours add $BOX 1802 $secs \
      "LightX2V reference sheet + one anchored picture: 8 forwards, last picture only and its plain twin, seeds 42-44, tip tree, direct run $JT under the box lock, rc $jrc, box load1 $load" > /dev/null 2>&1
    grep -E "T1802 (ROW|loaded|stops|FAILED)|job1802 [a-z0-9]+ rc|job1802 [a-z0-9]+:" $J/$JT.log | cut -c1-700
    say "send $n: job rc $jrc"
    [ "$jrc" = 7 ] || break
  done
  [ "$jrc" = 0 ] || say "the job ended with rc $jrc"
  say "END chain over"
  exit 0
}

case ${1:-} in
chain) chain "$2" ;;
_job) job "$2" "$3" ;;
*) echo "use: send1802.sh chain \"<arms>\""; exit 2 ;;
esac
