#!/bin/bash
# t1842 sender (from tt-project/t1809/send1809.sh): one device job of HyperFlow H3 Flash arms on yyz2-d30u08, a direct
# run under the box lock (the box has no broker; if one answers there, nothing is sent: exit 9). No reset, no sudo,
# nothing outside our folders on the box; tree, build and weights are staged there. The job runs detached on the box,
# at most 570 s.
# Use: send1842.sh send <job name> <tree folder name> <arm> [<arm> ...]
#      send1842.sh _job <job name> <tree folder name> <arm> ...   (the part that runs while the lock is held)
set -u
R=/home/smarton/fasth3/tt-metal; P=$R/tt-project; C=$P/t1842; TTP=$P/harness/bin/ttp
BOX=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1842
D=/home/smarton/fasth3/data/flash-ref-overhead; J=$D/jobs
BUDGET=570
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
say() { echo "[send1842] $(TZ=America/Los_Angeles date '+%F %H:%M:%S PST') $*"; }

job() {
  JT=$1; TREE=$2; shift 2
  [ "$($SSH $BOX hostname -s 2> /dev/null)" = bh-glx-803-d30u08 ] || { say "the box did not answer"; exit 75; }
  $SSH $BOX "command -v tt-device-mcp" > /dev/null 2>&1 && { say "a broker answers on the box: submit through it"; exit 9; }
  $SSH $BOX "test -e $T/$TREE/COMMIT && mkdir -p $Q/bin $Q/out $Q/jobs" || { say "tree $TREE is not on the box"; exit 3; }
  rsync -a --timeout=60 -e "$SSH" $C/drive1842.py $C/job1842.sh $BOX:$Q/bin/ || { say "copy of the scripts failed"; exit 3; }
  $SSH $BOX "rm -f $Q/jobs/$JT.rc; setsid nohup bash -c 'T1809_JOB=$JT ${T1809_FORWARDS:+T1809_FORWARDS=$T1809_FORWARDS} bash $Q/bin/job1842.sh $TREE $BUDGET $* > $Q/jobs/$JT.log 2>&1; echo \$? > $Q/jobs/$JT.rc' < /dev/null > /dev/null 2>&1 &"
  say "job $JT started on the box: tree $TREE arms $*"
  rc=""; t1=$(date +%s)
  while [ $(($(date +%s) - t1)) -lt $((BUDGET + 120)) ]; do
    sleep 15 & wait $!
    rc=$($SSH $BOX cat $Q/jobs/$JT.rc 2> /dev/null) && [ -n "$rc" ] && break
    rc=""
  done
  if [ -z "$rc" ]; then  # no exit code in time: stay in the lock until our job's own lock on the box is free
    for i in $(seq 1 30); do $SSH $BOX "flock -n $T/job.lock true" && break; sleep 15 & wait $!; done
    rc=$($SSH $BOX cat $Q/jobs/$JT.rc 2> /dev/null)
  fi
  rsync -a --timeout=120 -e "$SSH" $BOX:$Q/jobs/$JT.log $J/$JT.log
  [ "$rc" = 75 ] && { say "job $JT: the box was not free ($(tail -n 1 $J/$JT.log | cut -c1-200))"; exit 75; }
  rsync -a -z --timeout=300 --exclude frames.yuv -e "$SSH" $BOX:$Q/out/ $D/out/
  secs=$(grep -o -E "job1842 [a-z0-9]+ rc [0-9]+ after [0-9]+ s" $J/$JT.log 2> /dev/null | tail -n 1 | awk '{print $6}')
  load=$(grep -o -E "after [0-9]+ s load [0-9.]+" $J/$JT.log 2> /dev/null | tail -n 1 | awk '{print $5}')
  echo "${rc:-none} ${secs:-0} ${load:-?}" > $J/$JT.res
  say "job $JT over: rc ${rc:-none}, ${secs:-?} s, box load1 ${load:-?}"
  exit 0
}

send() {
  JT=$1; TREE=$2; shift 2
  mkdir -p $J $D/out
  [ -e $J/$JT.res ] && { say "$JT was sent before: $(cat $J/$JT.res)"; exit 0; }
  rc=75
  for try in 1 2 3 4 5 6 7 8; do
    timeout 40 $TTP occupancy $BOX --step test > $J/$JT.occ 2>&1; rc=$?; [ $rc = 1 ] && rc=75
    if [ $rc = 0 ]; then
      say "lock queue before the submit of $JT: $($TTP lock --probe --json $BOX 2>&1 | cut -c1-300)"
      $TTP lock --timeout 900 $BOX -- bash $C/send1842.sh _job $JT $TREE "$@"; rc=$?
    fi
    [ $rc = 75 ] || break
    say "$JT try $try: the box is busy (rc 75)"
    sleep 60 & wait $!
  done
  [ -e $J/$JT.res ] || { say "END $JT: no job ran (rc $rc)"; exit $([ $rc = 75 ] && echo 75 || echo 6); }
  read -r jrc secs load < $J/$JT.res
  [ "${secs:-0}" -gt 0 ] 2> /dev/null && $P/harness/bin/fasth3-box-hours add $BOX 1842 $secs \
    "Flash reference pieces, arms $* on $TREE, 2 warm clips + seeds 42-44 an arm, direct run $JT under the box lock, rc $jrc, box load1 $load" > /dev/null 2>&1
  grep -E "T1809 (loaded|stops|FAILED)|job1842 [a-z0-9]+ rc" $J/$JT.log | cut -c1-400
  say "END $JT: job rc $jrc"
  exit 0
}

case ${1:-} in
send) shift; send "$@" ;;
_job) shift; job "$@" ;;
*) echo "use: send1842.sh send <job name> <tree folder name> <arm> [<arm> ...]"; exit 2 ;;
esac
