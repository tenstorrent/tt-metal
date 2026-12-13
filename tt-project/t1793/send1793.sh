#!/bin/bash
# t1793 sender: device jobs of HyperFlow H3 Flash with a reference on yyz2-d30u08, one cell per job (the cell with its
# reference, then its plain first + last twin from the same start noise), each a direct run under the box lock (from
# tt-project/t1789/send1789.sh). No reset, no sudo, nothing outside our folders on the box; tree, build and weights
# are staged there. Each job runs detached on the box, at most 570 s. A job that ends with 7 (stopped at a clip
# boundary or in the leaf writer) is sent again and goes on from what is on disk.
# Nothing is sent before 17:00 PST or after 19:20 PST of 12-13 (the window Quad was told).
# Use: send1793.sh chain <cell> [<cell> ...]   (cell: voice | pics)
#      send1793.sh _job <cell> <n>             (the part that runs while the lock is held)
set -u
R=/home/smarton/fasth3/tt-metal; P=$R/tt-project; C=$P/t1793; TTP=$P/harness/bin/ttp
BOX=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08; Q=/mnt/raid/smarton/fasth3-t1793; W=$T/tree-b5fe2096ada7
D=/home/smarton/fasth3/data/flash-ref-weights; J=$D/jobs
BUDGET=570
OPEN=${T1793_OPEN:-1797210000}   # 17:00 PST 12-13
CLOSE=${T1793_CLOSE:-1797218400} # 19:20 PST 12-13
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
say() { echo "[send1793] $(TZ=America/Los_Angeles date '+%F %H:%M:%S PST') $*"; }
what_of() {
  case $1 in
  voice) echo "Flash voice reference + first + last" ;;
  pics) echo "Flash sheet (character in neither picture) + first + last" ;;
  esac
}
sends_of() { case $1 in voice) echo "1 2 3 4 5 6" ;; *) echo "1 2 3" ;; esac; }

job() {
  TAG=$1; JT=t1793-$TAG-$2
  date +%s > $J/$JT.held
  [ "$($SSH $BOX hostname -s 2> /dev/null)" = bh-glx-803-d30u08 ] || { say "the box did not answer"; exit 75; }
  $SSH $BOX "test -e $W/COMMIT && test -e $Q/in/$TAG/prompt.txt" || { say "tree or inputs are not on the box"; exit 3; }
  $SSH $BOX "mkdir -p $Q/bin $Q/out/$TAG $Q/jobs" || exit 75
  rsync -a --timeout=60 -e "$SSH" $C/drive1793.py $C/job1793.sh $BOX:$Q/bin/ || { say "copy of the scripts failed"; exit 3; }
  $SSH $BOX "rm -f $Q/jobs/job-$JT.rc; setsid nohup bash -c 'bash $Q/bin/job1793.sh $TAG $BUDGET > $Q/jobs/job-$JT.log 2>&1; echo \$? > $Q/jobs/job-$JT.rc' < /dev/null > /dev/null 2>&1 &"
  say "job $JT started on the box"
  rc=""; t1=$(date +%s)
  while [ $(($(date +%s) - t1)) -lt $((BUDGET + 120)) ]; do
    sleep 15 & wait $!
    rc=$($SSH $BOX cat $Q/jobs/job-$JT.rc 2> /dev/null) && [ -n "$rc" ] && break
    rc=""
  done
  if [ -z "$rc" ]; then  # no exit code in time: stay in the lock until our job's own lock on the box is free
    for i in $(seq 1 30); do $SSH $BOX "flock -n $T/job.lock true" && break; sleep 15 & wait $!; done
    rc=$($SSH $BOX cat $Q/jobs/job-$JT.rc 2> /dev/null)
  fi
  rsync -a --timeout=120 -e "$SSH" $BOX:$Q/jobs/job-$JT.log $J/$JT.log
  rsync -a -z --timeout=300 --exclude frames.yuv -e "$SSH" $BOX:$Q/out/$TAG/ $D/out/$TAG/
  secs=$(grep -o -E "job1793 $TAG (ref|fl) rc [0-9]+ after [0-9]+ s" $J/$JT.log 2> /dev/null | tail -n 1 | awk '{print $7}')
  load=$(grep -o -E "after [0-9]+ s load [0-9.]+" $J/$JT.log 2> /dev/null | tail -n 1 | awk '{print $5}')
  echo "${rc:-none} ${secs:-0} ${load:-?}" > $J/$JT.res
  $TTP progress report result --key $JT "job $JT rc ${rc:-none}, ${secs:-0} s on the box" > /dev/null 2>&1
  say "job $JT over: rc ${rc:-none}, ${secs:-?} s, box load1 ${load:-?}"
  exit 0
}

chain() {
  mkdir -p $J
  now=$(date +%s)
  if [ $now -lt $OPEN ]; then
    say "waits $((OPEN - now)) s for the window Quad was told (17:00 PST)"
    while [ $(date +%s) -lt $OPEN ]; do sleep 60 & wait $!; done
  fi
  for TAG in "$@"; do
    case $TAG in voice | pics) ;; *) say "cell voice|pics"; exit 2 ;; esac
    mkdir -p $D/out/$TAG
    okref=0; { [ -e $D/out/$TAG/ref/done ] || [ -e $D/out/$TAG/ref/failed ]; } && okref=1
    okfl=0; { [ -e $D/out/$TAG/fl/done ] || [ -e $D/out/$TAG/fl/failed ]; } && okfl=1
    if [ $okref = 1 ] && [ $okfl = 1 ]; then say "TAG $TAG: both modes ended already"; continue; fi
    jrc=none
    for n in $(sends_of $TAG); do
      JT=t1793-$TAG-$n; rc=75; w0=$(date +%s)
      [ -e $J/$JT.res ] && { read -r jrc secs load < $J/$JT.res; say "$JT was sent before (rc $jrc)"; [ "$jrc" = 7 ] && continue; break; }
      rm -f $J/$JT.held
      for try in 1 2 3 4 5 6 7 8 9 10 11 12; do
        [ $(date +%s) -lt $CLOSE ] || { say "END window over (19:20 PST) before $JT: nothing more is sent"; exit 8; }
        timeout 40 $TTP occupancy $BOX --step test > $J/$JT.occ 2>&1; rc=$?; [ $rc = 1 ] && rc=75
        if [ $rc = 0 ]; then
          say "lock queue before the submit of $JT: $($TTP lock --probe --json $BOX 2>&1 | cut -c1-300)"
          $TTP lock --timeout 900 $BOX -- bash $C/send1793.sh _job $TAG $n; rc=$?
        fi
        [ $rc = 75 ] || break
        waited=$((($(date +%s) - w0) / 60))
        say "$JT try $try: the box is busy (rc 75), $waited min so far"
        if [ $waited -ge 20 ] && [ ! -e $J/WAIT.noted ]; then
          holder=$($TTP lock --probe --json $BOX 2>&1 | tr -d '\n' | cut -c1-160)
          $TTP note "WAIT flash ref weights: $waited minutes behind $holder" > /dev/null 2>&1; date > $J/WAIT.noted
        fi
        sleep 120 & wait $!
      done
      [ -e $J/$JT.res ] || { say "END $TAG: no job ran (rc $rc)"; exit $([ $rc = 75 ] && echo 75 || echo 6); }
      read -r jrc secs load < $J/$JT.res
      [ "${secs:-0}" -gt 0 ] 2> /dev/null && $P/harness/bin/fasth3-box-hours add $BOX 1793 $secs \
        "$(what_of $TAG), cell and its plain twin, seeds 42-44, tip tree, direct run $JT under the box lock, rc $jrc, box load1 $load" > /dev/null 2>&1
      grep -E "T1793 (ROW|loaded|stops|FAILED|leaf)|job1793 $TAG (ref|fl) rc" $J/$JT.log | cut -c1-600
      say "TAG $TAG send $n: job rc $jrc"
      case $jrc in
      7) ;;
      0 | 6) break ;;
      *) say "END chain stopped: job $JT ended with rc $jrc (box, device or a hung job): nothing more is sent"; exit 6 ;;
      esac
    done
    [ "$jrc" = 0 ] || say "cell $TAG ended with job rc $jrc"
  done
  say "END chain over"
  exit 0
}

case ${1:-} in
chain) shift; chain "$@" ;;
_job) job "$2" "$3" ;;
*) echo "use: send1793.sh chain <cell> [<cell> ...]"; exit 2 ;;
esac
