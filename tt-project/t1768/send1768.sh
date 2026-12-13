#!/bin/bash
# t1768 sender: the ONE confirming job (HyperFlow reference-to-video, the serving project's sheet case, tip tree) on
# yyz2-d30u08, a direct run under the lane lock. It enters the box's line only after the device chains of tasks 1771,
# 1773 and 1762 have ended (the coordinator's 09:47 PST update of 12-13). No reset, no sudo, nothing outside our lane
# folder; the tree is staged inside the lock with --link-dest; the job runs detached on the box; no resend.
# Use: send1768.sh chain | send1768.sh _job (the part that runs while the lock is held)
set -u
R=/home/smarton/fasth3/tt-metal; P=$R/tt-project; C=$P/t1768; TTP=$P/harness/bin/ttp
BOX=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1768; BASE=$T/tree-3dba04a274bc; W=$T/tree-cbe00d7cae34
D=/home/smarton/fasth3/data/hf-ref2v-dark; S=$D/stage/tree-cbe00d7cae34; J=$D/jobs
SHA=cbe00d7cae34e7310c76cb84d95edc7032ce46a7
TAG=hf1768-tip; BUDGET=570; SEEDS=44,42,43
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
AHEAD="$P/state/runs/6995/chain1771.rc $P/state/runs/7004/t1773chain.rc $P/state/runs/7002/tail1762.rc"
say() { echo "[send1768] $(TZ=America/Los_Angeles date '+%F %H:%M:%S PST') $*"; }

job() {
  date +%s > $J/$TAG.held
  [ "$($SSH $BOX hostname -s 2> /dev/null)" = bh-glx-803-d30u08 ] || { say "the box did not answer"; exit 75; }
  if ! $SSH $BOX test -e $W/COMMIT; then
    TS=$($SSH $BOX stat -c %Y $BASE/pytest.ini) && [ -n "$TS" ] || { say "no base tree time"; exit 5; }
    find $S -exec touch -h -d @$TS {} +
    nice -n 19 rsync -a -z --partial --timeout=120 -c --link-dest=$BASE --rsync-path="nice -n 19 ionice -c3 rsync" \
      -e "$SSH" $S/ $BOX:$W/ || { say "tree rsync failed"; exit 5; }
    $SSH $BOX "echo $SHA > $W/COMMIT; echo a29b7b89691c > $W/BUILD" || { say "COMMIT not written"; exit 5; }
    say "tree staged: $($SSH $BOX "du -s --apparent-size $W | cut -f1; find $W -type f -links 1 | wc -l" | tr '\n' ' ')(KiB, files not linked)"
  fi
  $SSH $BOX "mkdir -p $Q/in $Q/out/tip $T/jobs" || { say "mkdir failed"; exit 5; }
  rsync -a --timeout=60 -e "$SSH" $D/in/sheet.jpg $D/in/first.jpg $D/in/prompt_h3.txt $BOX:$Q/in/ &&
    rsync -a --timeout=60 -e "$SSH" $C/drive1768.py $C/job1768.sh $BOX:$Q/ || { say "input copy failed"; exit 5; }
  trap 'say "TERM: asking the job to stop"; $SSH $BOX touch $Q/out/tip/stop' TERM INT
  say "start $TAG (budget $BUDGET s, seeds $SEEDS)"
  $SSH $BOX "rm -f $T/jobs/job-$TAG.rc; setsid nohup bash -c 'bash $Q/job1768.sh $TAG $BUDGET tip served $SEEDS > $T/jobs/job-$TAG.log 2>&1; echo \$? > $T/jobs/job-$TAG.rc' < /dev/null > /dev/null 2>&1 &"
  rc=""; t1=$(date +%s)
  while [ $(($(date +%s) - t1)) -lt $((BUDGET + 120)) ]; do
    sleep 20 & wait $!
    rc=$($SSH $BOX cat $T/jobs/job-$TAG.rc 2> /dev/null) && [ -n "$rc" ] && break
    rc=""
  done
  if [ -z "$rc" ]; then  # no exit code in time: stay in the lock until our job's own lock on the box is free
    for i in $(seq 1 30); do $SSH $BOX "flock -n $T/job.lock true" && break; sleep 15 & wait $!; done
    rc=$($SSH $BOX cat $T/jobs/job-$TAG.rc 2> /dev/null)
  fi
  rsync -a --timeout=120 -e "$SSH" $BOX:$T/jobs/job-$TAG.log $J/$TAG.log
  rsync -a -z --timeout=300 --exclude frames.yuv --exclude '*.png' -e "$SSH" $BOX:$Q/out/tip/ $D/out/tip/
  secs=$(grep -o -E "job1768 $TAG rc [0-9]+ after [0-9]+ s" $J/$TAG.log 2> /dev/null | tail -n 1 | awk '{print $6}')
  load=$(grep -o -E "after [0-9]+ s load [0-9.]+" $J/$TAG.log 2> /dev/null | tail -n 1 | awk '{print $5}')
  echo "${rc:-none} ${secs:-0} ${load:-?}" > $J/$TAG.res
  say "job over: rc ${rc:-none}, ${secs:-?} s, box load1 ${load:-?}"
  exit 0
}

chain() {
  mkdir -p $J $D/out/tip $D/stage
  if [ ! -e $S.ok ]; then
    rm -rf $S; mkdir -p $S
    nice -n 19 git -C $R archive $SHA models tests tt_py_test_utils_common conftest.py pytest.ini | nice -n 19 tar -x -C $S &&
      touch $S.ok || { say "git archive failed"; exit 3; }
  fi
  t0=$(date +%s); last=""
  while :; do
    left=""
    for f in $AHEAD; do
      $TTP detach --check $f > /dev/null 2>&1; c=$?
      [ $c = 0 ] || [ $c = 4 ] || left="$left $(basename $f .rc)"
    done
    [ -z "$left" ] && break
    [ "$left" = "$last" ] || say "behind:$left"
    last=$left
    [ $(($(date +%s) - t0)) -gt 9000 ] && { say "the jobs ahead did not end in 150 min:$left"; exit 75; }
    sleep 120
  done
  say "the chains of tasks 1771, 1773 and 1762 have ended"
  rc=75; rm -f $J/$TAG.res $J/$TAG.held
  for try in 1 2 3 4 5 6 7 8 9 10; do
    timeout 40 $TTP occupancy $BOX --step test > $J/$TAG.occ 2>&1; rc=$?; [ $rc = 1 ] && rc=75
    if [ $rc = 0 ]; then
      w0=$(date +%s)
      $TTP lock --timeout 600 $BOX -- bash $C/send1768.sh _job; rc=$?
    fi
    [ $rc = 75 ] || break
    say "try $try: the box is busy (rc 75)"
    sleep 120
  done
  [ -e $J/$TAG.res ] || { say "END no job ran (rc $rc)"; exit $([ $rc = 75 ] && echo 75 || echo 6); }
  read -r jrc secs load < $J/$TAG.res
  [ "${secs:-0}" -gt 0 ] 2> /dev/null && $P/harness/bin/fasth3-box-hours add $BOX 1768 $secs \
    "HyperFlow reference-to-video confirming row on the tip tree (the serving project's sheet case), direct run $TAG under the lane lock, rc $jrc, box load1 $load" > /dev/null 2>&1
  w=$((($(cat $J/$TAG.held) - w0) / 60))
  [ $w -ge 5 ] && $P/harness/bin/fasth3-box-hours add --wait $BOX 1768 $w "the lane lock was held by other jobs before $TAG" > /dev/null 2>&1
  grep -E "T1768 (ROW|loaded|stops)|job1768 $TAG rc" $J/$TAG.log | cut -c1-500
  : > $D/out/tip/read.jsonl
  for s in 44 42 43; do
    [ -e $D/out/tip/s$s/d2.npz ] && $P/harness/bin/fasth3-cpu $R/python_env/bin/python $C/read1768.py $D/out/tip/s$s/d2.npz \
      $D/in/first.jpg "tip seed $s" 2>&1 | grep "T1768 READ" | tee -a $D/out/tip/read.jsonl
  done
  if [ -s $D/out/tip/read.jsonl ]; then say "END rows read (job rc $jrc)"; exit 0; fi
  say "END no row (job rc $jrc)"; exit 6
}

case ${1:-} in
chain) chain ;;
_job) job ;;
*) echo "use: send1768.sh chain"; exit 2 ;;
esac
