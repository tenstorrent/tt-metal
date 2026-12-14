#!/bin/bash
# t1810 sender: one device job on yyz2-d30u08 (LightX2V, reference sheet + anchored start picture at two brightness
# levels, 4 forwards, seeds 42-44), a direct run under the box lock (from tt-project/t1804/send1804.sh). No reset, no
# sudo, nothing outside our folder on the box; the tip's tree is already staged there (task 1786). The job runs
# detached on the box. A job that ends with 7 (its budget ran out at a clip boundary) is sent once more and goes on
# from its `done` files.
# The box goes to another project's 12 h run after about 19:30 PST: a job is sent only while it can end by 19:10 PST;
# else one HELD note and nothing sent. The lock is taken in arrival order; while another job waits at it, ours stays out.
# Use: send1810.sh chain
#      send1810.sh _job <n>    (the part that runs while the lock is held)
set -u
R=/home/smarton/fasth3/tt-metal; P=$R/tt-project; C=$P/t1810; TTP=$P/harness/bin/ttp
BOX=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1810; W=$T/tree-b5fe2096ada7
D=/home/smarton/fasth3/data/ref-cells-base; IN=$D/in-novel; J=$D/jobs; OUT=$D/out/twolevel-lx
BUDGET=420
END_BY=1797217800 # 2026-12-13 19:10:00 PST: the job must have ended by then
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
say() { echo "[send1810] $(TZ=America/Los_Angeles date '+%F %H:%M:%S PST') $*"; }
intime() { [ $(($(date +%s) + BUDGET + ${1:-45})) -le $END_BY ]; }
held() {
  say "HELD: $1"
  [ -e $C/HELD.noted ] || $TTP note "HELD lightx2v two-level: $1" > /dev/null 2>&1
  date > $C/HELD.noted
}

job() {
  JT=t1810-$1
  date +%s > $J/$JT.held
  intime 20 || { say "too late inside the lock: a $BUDGET s job would not end by 19:10 PST"; exit 9; }
  [ "$($SSH $BOX hostname -s 2> /dev/null)" = bh-glx-803-d30u08 ] || { say "the box did not answer"; exit 75; }
  $SSH $BOX test -e $W/COMMIT || { say "the tip's tree is not on the box"; exit 3; }
  $SSH $BOX "mkdir -p $Q/in $Q/out $T/jobs" || exit 75
  rsync -a --timeout=120 -e "$SSH" $IN/ $BOX:$Q/in/ && rsync -a --timeout=60 -e "$SSH" $C/drive1810.py $C/job1810.sh $BOX:$Q/ ||
    { say "copy of inputs or scripts failed"; exit 3; }
  $SSH $BOX "cd $Q/in && sha256sum first.png last.png prompt.txt sheet.png > $Q/in.sha256 && (cd $T/t1789/in && sha256sum first.png last.png prompt.txt sheet.png) > $Q/in1789.sha256; cmp -s $Q/in.sha256 $Q/in1789.sha256 && echo INPUTS-EQUAL-TO-T1789 || echo INPUTS-DIFFER" > $J/$JT.inputs 2>&1
  say "inputs against task 1789's on the box: $(cat $J/$JT.inputs)"
  grep -q INPUTS-EQUAL-TO-T1789 $J/$JT.inputs || { say "the inputs are not task 1789's: nothing started"; exit 3; }
  $SSH $BOX ": > $T/jobs/job-$JT.rc; setsid nohup bash -c 'bash $Q/job1810.sh $BUDGET > $T/jobs/job-$JT.log 2>&1; echo \$? > $T/jobs/job-$JT.rc' < /dev/null > /dev/null 2>&1 &"
  say "job $JT started on the box"
  [ -e $C/FIRST.noted ] || $TTP note "FIRST lightx2v two-level: job $JT sent to yyz2-d30u08 at $(TZ=America/Los_Angeles date +%H:%M) PST (sheet + start picture as it is and dimmed to level 88, seeds 42-44, at most $BUDGET s); rows by about $(TZ=America/Los_Angeles date -d "+$((BUDGET / 60 + 12)) min" +%H:%M) PST" > /dev/null 2>&1
  date > $C/FIRST.noted
  rc=""; t1=$(date +%s)
  while [ $(($(date +%s) - t1)) -lt $((BUDGET + 120)) ]; do
    sleep 15 & wait $!
    rc=$($SSH $BOX cat $T/jobs/job-$JT.rc 2> /dev/null) && [ -n "$rc" ] && break
    rc=""
  done
  if [ -z "$rc" ]; then # no exit code in time: stay in the lock until our job's own lock on the box is free
    for i in $(seq 1 30); do $SSH $BOX "flock -n $T/job.lock true" && break; sleep 15 & wait $!; done
    rc=$($SSH $BOX cat $T/jobs/job-$JT.rc 2> /dev/null)
  fi
  rsync -a --timeout=120 -e "$SSH" $BOX:$T/jobs/job-$JT.log $J/$JT.log
  rsync -a -z --timeout=300 --exclude frames.yuv -e "$SSH" $BOX:$Q/out/ $OUT/
  secs=$(grep -o -E "job1810 run rc [0-9]+ after [0-9]+ s" $J/$JT.log 2> /dev/null | tail -n 1 | awk '{print $6}')
  load=$(grep -o -E "after [0-9]+ s load [0-9.]+" $J/$JT.log 2> /dev/null | tail -n 1 | awk '{print $5}')
  echo "${rc:-none} ${secs:-0} ${load:-?}" > $J/$JT.res
  say "job $JT over: rc ${rc:-none}, ${secs:-?} s, box load1 ${load:-?}"
  exit 0
}

chain() {
  mkdir -p $J $OUT
  for n in 1 2; do
    JT=t1810-$n; rc=75; w0=$(date +%s)
    [ ! -e $J/$JT.res ] || mv $J/$JT.res $J/$JT.res.old
    for try in $(seq 1 120); do
      if ! intime 45; then
        held "the box lock did not come free in time for a $BUDGET s job to end by 19:10 PST (last: $($TTP lock --probe --json $BOX 2>&1 | tr -d '\n' | cut -c1-200)); nothing sent; needed: another box, about 4 box-minutes"
        say "END: no job sent"; exit 9
      fi
      timeout 40 $TTP occupancy $BOX --step test > $J/$JT.occ 2>&1; rc=$?; [ $rc = 1 ] && rc=75
      if [ $rc = 0 ]; then
        probe=$($TTP lock --probe --json $BOX 2>&1 | tr -d '\n')
        waiting=$(echo "$probe" | python3 -c 'import json,sys; print(int(json.load(sys.stdin).get("waiting") or 0))' 2> /dev/null || echo 0)
        if [ "$waiting" -gt 0 ]; then # another job waits at the lock: it goes first, ours stays out
          say "$JT try $try: $waiting waiting at the lock, ours stays out: $(echo "$probe" | cut -c1-260)"
          rc=75
        else
          say "lock queue before the submit of $JT: $(echo "$probe" | cut -c1-300)"
          # 330 s: a shared holder's 280 s piece ends inside it; a queued exclusive waiter is not jumped by shared ones
          $TTP lock --timeout 330 $BOX -- bash $C/send1810.sh _job $n; rc=$?
        fi
      fi
      [ $rc = 75 ] || break
      waited=$((($(date +%s) - w0) / 60))
      say "$JT try $try: the box is busy (rc 75), $waited min so far"
      if [ $waited -ge 15 ] && [ ! -e $C/WAIT.noted ]; then
        holder=$($TTP lock --probe --json $BOX 2>&1 | tr -d '\n' | cut -c1-160)
        $TTP note "WAIT lightx2v two-level: $waited minutes behind $holder" > /dev/null 2>&1; date > $C/WAIT.noted
      fi
      sleep 60 & wait $!
    done
    if [ $rc = 9 ]; then
      held "the lock came too late for a $BUDGET s job to end by 19:10 PST; nothing sent; needed: another box, about 4 box-minutes"
      say "END: no job sent"; exit 9
    fi
    [ -e $J/$JT.res ] || { say "END: no job ran (rc $rc)"; exit $([ $rc = 75 ] && echo 75 || echo 6); }
    read -r jrc secs load < $J/$JT.res
    [ "${secs:-0}" -gt 0 ] 2> /dev/null && $P/harness/bin/fasth3-box-hours add $BOX 1810 $secs \
      "LightX2V reference sheet + anchored start picture at two brightness levels, 4 forwards, seeds 42-44, tip tree, direct run $JT under the box lock, rc $jrc, box load1 $load" > /dev/null 2>&1
    grep -E "T1810 (ROW|LEVEL|loaded|stops|FAILED)|job1810 run rc|job1810: " $J/$JT.log | cut -c1-700
    say "send $n: job rc $jrc"
    [ "$jrc" = 7 ] || break
  done
  [ "$jrc" = 0 ] || say "the job ended with rc $jrc"
  say "END chain over"
  exit 0
}

case ${1:-} in
chain) chain ;;
_job) job "$2" ;;
*) echo "use: send1810.sh chain"; exit 2 ;;
esac
