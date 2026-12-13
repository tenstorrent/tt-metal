#!/bin/bash
# t1786 sender: one device job per cell (ErosMax first + last with a reference, and its plain twin) on yyz2-d30u08, a
# direct run under the lane lock (from tt-project/t1768/send1768.sh). No reset, no sudo, nothing outside our lane
# folder; the tip's Python tree is staged inside the lock with --link-dest; each job runs detached on the box. A job
# that ends with 7 (its budget ran out at a clip boundary) is sent once more and goes on from its `done` files.
# Use: send1786.sh chain <cell> [<cell>]   (cell: pictures | video)
#      send1786.sh _job <cell> <n>         (the part that runs while the lock is held)
set -u
R=/home/smarton/fasth3/tt-metal; P=$R/tt-project; C=$P/t1786; TTP=$P/harness/bin/ttp
BOX=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1786; W=$T/tree-b5fe2096ada7
D=/home/smarton/fasth3/data/ref-cells-erosmax; S=$D/stage/tree-b5fe2096ada7; J=$D/jobs
SHA=b5fe2096ada7; BUDGET=570
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
say() { echo "[send1786] $(TZ=America/Los_Angeles date '+%F %H:%M:%S PST') $*"; }

job() {
  CELL=$1; TAG=t1786-$CELL-$2
  date +%s > $J/$TAG.held
  [ "$($SSH $BOX hostname -s 2> /dev/null)" = bh-glx-803-d30u08 ] || { say "the box did not answer"; exit 75; }
  if ! $SSH $BOX test -e $W/COMMIT; then
    BASE=$T/tree-3ed8f129018b; $SSH $BOX test -e $BASE/COMMIT || BASE=$T/tree-3dba04a274bc
    TS=$($SSH $BOX stat -c %Y $BASE/pytest.ini) || { say "no base tree"; exit 3; }
    find $S -exec touch -h -d @$TS {} +
    nice -n 19 rsync -a -z --partial --timeout=120 -c --link-dest=$BASE --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH" $S/ $BOX:$W/ ||
      { say "tree staging failed"; exit 3; }
    $SSH $BOX "echo $(git -C $R rev-parse $SHA) > $W/COMMIT; echo a29b7b89691c > $W/BUILD"
    say "tree $SHA staged on the box (link-dest $(basename $BASE))"
  fi
  $SSH $BOX "mkdir -p $Q/in/vref $Q/out/$CELL $T/jobs" || exit 75
  rsync -a --timeout=120 -e "$SSH" $D/in/ $BOX:$Q/in/ && rsync -a --timeout=60 -e "$SSH" $C/drive1786.py $C/job1786.sh $(ls $C/read1786.py 2> /dev/null) $BOX:$Q/ ||
    { say "copy of inputs or scripts failed"; exit 3; }
  $SSH $BOX "rm -f $T/jobs/job-$TAG.rc; setsid nohup bash -c 'bash $Q/job1786.sh $CELL $BUDGET > $T/jobs/job-$TAG.log 2>&1; echo \$? > $T/jobs/job-$TAG.rc' < /dev/null > /dev/null 2>&1 &"
  say "job $TAG started on the box"
  rc=""; t1=$(date +%s)
  while [ $(($(date +%s) - t1)) -lt $((BUDGET + 120)) ]; do
    sleep 15 & wait $!
    rc=$($SSH $BOX cat $T/jobs/job-$TAG.rc 2> /dev/null) && [ -n "$rc" ] && break
    rc=""
  done
  if [ -z "$rc" ]; then  # no exit code in time: stay in the lock until our job's own lock on the box is free
    for i in $(seq 1 30); do $SSH $BOX "flock -n $T/job.lock true" && break; sleep 15 & wait $!; done
    rc=$($SSH $BOX cat $T/jobs/job-$TAG.rc 2> /dev/null)
  fi
  rsync -a --timeout=120 -e "$SSH" $BOX:$T/jobs/job-$TAG.log $J/$TAG.log
  rsync -a -z --timeout=300 --exclude frames.yuv -e "$SSH" $BOX:$Q/out/$CELL/ $D/out/$CELL/
  secs=$(grep -o -E "job1786 $CELL (ref|fl) rc [0-9]+ after [0-9]+ s" $J/$TAG.log 2> /dev/null | tail -n 1 | awk '{print $7}')
  load=$(grep -o -E "after [0-9]+ s load [0-9.]+" $J/$TAG.log 2> /dev/null | tail -n 1 | awk '{print $5}')
  echo "${rc:-none} ${secs:-0} ${load:-?}" > $J/$TAG.res
  say "job $TAG over: rc ${rc:-none}, ${secs:-?} s, box load1 ${load:-?}"
  exit 0
}

chain() {
  mkdir -p $J $D/out $D/stage
  if [ ! -e $S.ok ]; then
    rm -rf $S; mkdir -p $S
    nice -n 19 git -C $R archive $SHA models tests tt_py_test_utils_common conftest.py pytest.ini | nice -n 19 tar -x -C $S &&
      touch $S.ok || { say "git archive failed"; exit 3; }
  fi
  for CELL in "$@"; do
    case $CELL in pictures | video) ;; *) say "cell pictures|video"; exit 2 ;; esac
    mkdir -p $D/out/$CELL
    for n in 1 2; do
      TAG=t1786-$CELL-$n; rc=75; rm -f $J/$TAG.res $J/$TAG.held
      for try in 1 2 3 4 5 6 7 8 9 10 11 12; do
        timeout 40 $TTP occupancy $BOX --step test > $J/$TAG.occ 2>&1; rc=$?; [ $rc = 1 ] && rc=75
        if [ $rc = 0 ]; then
          say "lock queue before the submit of $TAG: $($TTP lock --probe --json $BOX 2>&1 | cut -c1-300)"
          $TTP lock --timeout 900 $BOX -- bash $C/send1786.sh _job $CELL $n; rc=$?
        fi
        [ $rc = 75 ] || break
        say "$TAG try $try: the box is busy (rc 75)"
        sleep 120 & wait $!
      done
      [ -e $J/$TAG.res ] || { say "END $CELL: no job ran (rc $rc)"; exit $([ $rc = 75 ] && echo 75 || echo 6); }
      read -r jrc secs load < $J/$TAG.res
      [ "${secs:-0}" -gt 0 ] 2> /dev/null && $P/harness/bin/fasth3-box-hours add $BOX 1786 $secs \
        "ErosMax first + last with a reference, cell $CELL and its plain twin, tip tree, direct run $TAG under the lane lock, rc $jrc, box load1 $load" > /dev/null 2>&1
      grep -E "T1786 (ROW|loaded|stops|FAILED)|job1786 $CELL (ref|fl) rc" $J/$TAG.log | cut -c1-600
      say "CELL $CELL send $n: job rc $jrc"
      [ "$jrc" = 7 ] || break
    done
    [ "$jrc" = 0 ] || say "cell $CELL ended with job rc $jrc"
  done
  say "END chain over"
  exit 0
}

case ${1:-} in
chain) shift; chain "$@" ;;
_job) job "$2" "$3" ;;
*) echo "use: send1786.sh chain <cell> [<cell>]"; exit 2 ;;
esac
