#!/bin/bash
# t1789 sender: one device job per tag on yyz2-d30u08 (the sheet cell and its plain twin from the same start noise), a
# direct run under the box lock (from tt-project/t1786/send1786.sh). No reset, no sudo, nothing outside our folder on
# the box; the tip's tree is already staged there (task 1786). Each job runs detached on the box. A job that ends with
# 7 (its budget ran out at a clip boundary) is sent once more and goes on from its `done` files.
# Use: send1789.sh chain <tag> [<tag> ...]   (tag: em-fl | lx-fl | hf-fl | lx-st)
#      send1789.sh _job <tag> <n>            (the part that runs while the lock is held)
set -u
R=/home/smarton/fasth3/tt-metal; P=$R/tt-project; C=$P/t1789; TTP=$P/harness/bin/ttp
BOX=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1789; W=$T/tree-b5fe2096ada7
IN=/home/smarton/fasth3/data/ref-cells-erosmax/in-novel
BUDGET=570
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
say() { echo "[send1789] $(TZ=America/Los_Angeles date '+%F %H:%M:%S PST') $*"; }
dir_of() { case $1 in em-*) echo /home/smarton/fasth3/data/ref-cells-erosmax ;; *) echo /home/smarton/fasth3/data/ref-cells-base ;; esac; }
what_of() {
  case $1 in
  em-fl) echo "ErosMax sheet (character in neither picture) + first + last" ;;
  lx-fl) echo "LightX2V sheet (character in neither picture) + first + last" ;;
  hf-fl) echo "HyperFlow sheet (character in neither picture) + first + last" ;;
  lx-st) echo "LightX2V sheet + start picture only" ;;
  esac
}

job() {
  TAG=$1; JT=t1789-$TAG-$2; D=$(dir_of $TAG); J=$D/jobs
  date +%s > $J/$JT.held
  [ "$($SSH $BOX hostname -s 2> /dev/null)" = bh-glx-803-d30u08 ] || { say "the box did not answer"; exit 75; }
  $SSH $BOX test -e $W/COMMIT || { say "the tip's tree is not on the box"; exit 3; }
  $SSH $BOX "mkdir -p $Q/in $Q/out/$TAG $T/jobs" || exit 75
  rsync -a --timeout=120 -e "$SSH" $IN/ $BOX:$Q/in/ && rsync -a --timeout=60 -e "$SSH" $C/drive1789.py $C/job1789.sh $(ls $C/read1789.py 2> /dev/null) $BOX:$Q/ ||
    { say "copy of inputs or scripts failed"; exit 3; }
  $SSH $BOX "rm -f $T/jobs/job-$JT.rc; setsid nohup bash -c 'bash $Q/job1789.sh $TAG $BUDGET > $T/jobs/job-$JT.log 2>&1; echo \$? > $T/jobs/job-$JT.rc' < /dev/null > /dev/null 2>&1 &"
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
  rsync -a -z --timeout=300 --exclude frames.yuv -e "$SSH" $BOX:$Q/out/$TAG/ $D/out/novel-$TAG/
  secs=$(grep -o -E "job1789 $TAG (ref|fl) rc [0-9]+ after [0-9]+ s" $J/$JT.log 2> /dev/null | tail -n 1 | awk '{print $7}')
  load=$(grep -o -E "after [0-9]+ s load [0-9.]+" $J/$JT.log 2> /dev/null | tail -n 1 | awk '{print $5}')
  echo "${rc:-none} ${secs:-0} ${load:-?}" > $J/$JT.res
  say "job $JT over: rc ${rc:-none}, ${secs:-?} s, box load1 ${load:-?}"
  exit 0
}

chain() {
  for TAG in "$@"; do
    case $TAG in em-fl | lx-fl | hf-fl | lx-st) ;; *) say "tag em-fl|lx-fl|hf-fl|lx-st"; exit 2 ;; esac
    D=$(dir_of $TAG); J=$D/jobs; mkdir -p $J $D/out/novel-$TAG
    if [ -e $D/out/novel-$TAG/ref/done ] && [ -e $D/out/novel-$TAG/fl/done ]; then say "TAG $TAG: both modes done already"; continue; fi
    for n in 1 2; do
      JT=t1789-$TAG-$n; rc=75; rm -f $J/$JT.res $J/$JT.held; w0=$(date +%s)
      for try in 1 2 3 4 5 6 7 8 9 10 11 12; do
        timeout 40 $TTP occupancy $BOX --step test > $J/$JT.occ 2>&1; rc=$?; [ $rc = 1 ] && rc=75
        if [ $rc = 0 ]; then
          say "lock queue before the submit of $JT: $($TTP lock --probe --json $BOX 2>&1 | cut -c1-300)"
          $TTP lock --timeout 900 $BOX -- bash $C/send1789.sh _job $TAG $n; rc=$?
        fi
        [ $rc = 75 ] || break
        waited=$((($(date +%s) - w0) / 60))
        say "$JT try $try: the box is busy (rc 75), $waited min so far"
        if [ $waited -ge 20 ] && [ ! -e $C/WAIT.noted ]; then
          holder=$($TTP lock --probe --json $BOX 2>&1 | tr -d '\n' | cut -c1-160)
          $TTP note "WAIT sheet novel: $waited minutes behind $holder" > /dev/null 2>&1; date > $C/WAIT.noted
        fi
        sleep 120 & wait $!
      done
      [ -e $J/$JT.res ] || { say "END $TAG: no job ran (rc $rc)"; exit $([ $rc = 75 ] && echo 75 || echo 6); }
      read -r jrc secs load < $J/$JT.res
      [ "${secs:-0}" -gt 0 ] 2> /dev/null && $P/harness/bin/fasth3-box-hours add $BOX 1789 $secs \
        "$(what_of $TAG), cell and its plain twin, seeds 42-44, tip tree, direct run $JT under the box lock, rc $jrc, box load1 $load" > /dev/null 2>&1
      grep -E "T1789 (ROW|loaded|stops|FAILED)|job1789 $TAG (ref|fl) rc" $J/$JT.log | cut -c1-600
      say "TAG $TAG send $n: job rc $jrc"
      [ "$jrc" = 7 ] || break
    done
    [ "$jrc" = 0 ] || say "tag $TAG ended with job rc $jrc"
  done
  say "END chain over"
  exit 0
}

case ${1:-} in
chain) shift; chain "$@" ;;
_job) job "$2" "$3" ;;
*) echo "use: send1789.sh chain <tag> [<tag> ...]"; exit 2 ;;
esac
