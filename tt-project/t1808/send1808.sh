#!/bin/bash
# t1808 sender: device jobs of HyperFlow H3 Flash on yyz2-d30u08, one set per job (job1808.sh), each a direct run
# under the box lock (from tt-project/t1793/send1793.sh). No reset, no sudo, nothing outside our folders on the box;
# tree, build and weights are staged there. Each job runs detached on the box, at most 570 s. A job that ends with 7
# (stopped at a clip boundary) is sent again and goes on from what is on disk.
# Nothing is sent after 19:00 PST of 12-13, so that no job of ours runs on the box after 19:10 PST.
# Use: send1808.sh chain <set> [<set> ...]   (set: vref | vfl | sheet)
#      send1808.sh _job <set> <n>            (the part that runs while the lock is held)
set -u
R=/home/smarton/fasth3/tt-metal; P=$R/tt-project; C=$P/t1808; TTP=$P/harness/bin/ttp
BOX=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08; Q=/mnt/raid/smarton/fasth3-t1793; W=$T/tree-b5fe2096ada7
D=/home/smarton/fasth3/data/flash-voice-arms; J=$D/jobs
BUDGET=570
CLOSE=${T1808_CLOSE:-1797217200} # 19:00 PST 12-13
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
say() { echo "[send1808] $(TZ=America/Los_Angeles date '+%F %H:%M:%S PST') $*"; }
what_of() {
  case $1 in
  vref) echo "Flash with a voice: the voice alone and the voice + a start picture only" ;;
  vpic) echo "Flash with a voice + one plain picture reference, no start or last picture" ;;
  vfl) echo "Flash plain twins: the prompt only and the prompt + a start picture" ;;
  sheet) echo "Flash marked sheet (blue-coated cat) + first + last" ;;
  esac
}

job() {
  SET=$1; JT=t1808-$SET-$2
  date +%s > $J/$JT.held
  [ "$($SSH $BOX hostname -s 2> /dev/null)" = bh-glx-803-d30u08 ] || { say "the box did not answer"; exit 75; }
  $SSH $BOX "test -e $W/COMMIT && test -e $Q/in/voice/prompt.txt" || { say "tree or inputs are not on the box"; exit 3; }
  $SSH $BOX "mkdir -p $Q/bin $Q/out/t1808/$SET $Q/jobs $Q/in/t1808" || exit 75
  rsync -a --timeout=60 -e "$SSH" $C/drive1808.py $C/job1808.sh $BOX:$Q/bin/ || { say "copy of the scripts failed"; exit 3; }
  if [ $SET = sheet ]; then
    rsync -a --timeout=60 -e "$SSH" $D/in/sheet-marked.png $BOX:$Q/in/t1808/sheet.png || { say "copy of the sheet failed"; exit 3; }
  fi
  $SSH $BOX "mv -f $Q/jobs/job-$JT.rc $Q/jobs/job-$JT.rc.old 2> /dev/null; setsid nohup bash -c 'bash $Q/bin/job1808.sh $SET $BUDGET > $Q/jobs/job-$JT.log 2>&1; echo \$? > $Q/jobs/job-$JT.rc' < /dev/null > /dev/null 2>&1 &"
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
  rsync -a -z --timeout=300 --exclude frames.yuv -e "$SSH" $BOX:$Q/out/t1808/$SET/ $D/out/$SET/
  secs=$(grep -o -E "job1808 $SET rc [0-9]+ after [0-9]+ s" $J/$JT.log 2> /dev/null | tail -n 1 | awk '{print $6}')
  load=$(grep -o -E "after [0-9]+ s load [0-9.]+" $J/$JT.log 2> /dev/null | tail -n 1 | awk '{print $5}')
  echo "${rc:-none} ${secs:-0} ${load:-?}" > $J/$JT.res
  $TTP progress report result --key $JT "job $JT rc ${rc:-none}, ${secs:-0} s on the box" > /dev/null 2>&1
  say "job $JT over: rc ${rc:-none}, ${secs:-?} s, box load1 ${load:-?}"
  exit 0
}

chain() {
  mkdir -p $J
  for SET in "$@"; do
    case $SET in vref | vpic | vfl | sheet) ;; *) say "set vref|vfl|sheet"; exit 2 ;; esac
    mkdir -p $D/out/$SET
    { [ -e $D/out/$SET/done ] || [ -e $D/out/$SET/failed ]; } && { say "SET $SET ended already"; continue; }
    [ $SET != sheet ] || [ -s $D/in/sheet-marked.png ] || { say "END no marked sheet at $D/in/sheet-marked.png"; exit 3; }
    jrc=none
    for n in 1 2 3; do
      JT=t1808-$SET-$n; rc=75; w0=$(date +%s)
      [ -e $J/$JT.res ] && { read -r jrc secs load < $J/$JT.res; say "$JT was sent before (rc $jrc)"; [ "$jrc" = 7 ] && continue; break; }
      for try in 1 2 3 4 5 6 7 8 9 10 11 12; do
        [ $(date +%s) -lt $CLOSE ] || { say "END window over (19:00 PST) before $JT: nothing more is sent"; exit 8; }
        timeout 40 $TTP occupancy $BOX --step test > $J/$JT.occ 2>&1; rc=$?; [ $rc = 1 ] && rc=75
        if [ $rc = 0 ]; then
          say "lock queue before the submit of $JT: $($TTP lock --probe --json $BOX 2>&1 | cut -c1-300)"
          $TTP lock --timeout 900 $BOX -- bash $C/send1808.sh _job $SET $n; rc=$?
        fi
        [ $rc = 75 ] || break
        waited=$((($(date +%s) - w0) / 60))
        say "$JT try $try: the box is busy (rc 75), $waited min so far"
        if [ $waited -ge 20 ] && [ ! -e $J/WAIT.noted ]; then
          holder=$($TTP lock --probe --json $BOX 2>&1 | tr -d '\n' | cut -c1-160)
          $TTP note "WAIT flash voice arms: $waited minutes behind $holder" > /dev/null 2>&1; date > $J/WAIT.noted
        fi
        sleep 120 & wait $!
      done
      [ -e $J/$JT.res ] || { say "END $SET: no job ran (rc $rc)"; exit $([ $rc = 75 ] && echo 75 || echo 6); }
      read -r jrc secs load < $J/$JT.res
      [ "${secs:-0}" -gt 0 ] 2> /dev/null && $P/harness/bin/fasth3-box-hours add $BOX 1808 $secs \
        "$(what_of $SET), seeds 42-44, tip tree, direct run $JT under the box lock, rc $jrc, box load1 $load" > /dev/null 2>&1
      grep -E "T1808 (ROW|loaded|stops|FAILED|leaf)|job1808 $SET rc" $J/$JT.log | cut -c1-600
      say "SET $SET send $n: job rc $jrc"
      case $jrc in
      7) ;;
      0 | 6) break ;;
      *) say "END chain stopped: job $JT ended with rc $jrc (box, device or a hung job): nothing more is sent"; exit 6 ;;
      esac
    done
    [ "$jrc" = 0 ] || say "set $SET ended with job rc $jrc"
  done
  say "END chain over"
  exit 0
}

case ${1:-} in
chain) shift; chain "$@" ;;
_job) job "$2" "$3" ;;
*) echo "use: send1808.sh chain <set> [<set> ...]"; exit 2 ;;
esac
