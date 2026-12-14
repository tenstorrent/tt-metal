#!/bin/bash
# t1862 sender of the check before the landing (from send1862.sh): the kit is drive1862.py, job1862.sh and brk1862.sh
# beside this file, and drive1842.py from tt-project/t1842, which drive1862.py loads. One device job on yyz2-d30u08 through its broker (run-bg, -t 600, preemptable).
# yyz2-d30u08 reason: the coordinator's order names the box; the clips to compare byte for byte were made there, and the tree, build,
# Flash weights and kit sit only there; rows of yyz2-c21u08 after 22:16 PST 12-13 are suspect (order 5668).
# Use: sendmx1862.sh send <job name> <tree folder name> [ref] [plain]
set -u
SELF=$(readlink -f "$0")
R=/home/smarton/fasth3/tt-metal; P=$R/tt-project; C=$P/t1842; K=$(dirname "$SELF"); TTP=$P/harness/bin/ttp
BOX=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1842
D=/home/smarton/fasth3/data/flash-ref-overhead; J=$D/jobs
BUDGET=570
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
say() { echo "[sendmx1862] $(TZ=America/Los_Angeles date '+%F %H:%M:%S PST') $*"; }

job() {
  JT=$1; TREE=$2; shift 2
  [ "$($SSH $BOX hostname -s 2> /dev/null)" = bh-glx-803-d30u08 ] || { say "the box did not answer"; exit 75; }
  $SSH $BOX "test -e $T/$TREE/COMMIT && mkdir -p $Q/bin $Q/out $Q/jobs $Q/cwd && echo TT_METAL_HOME=$T/build-a29b7b89691c > $Q/job.env" || { say "tree $TREE is not on the box"; exit 3; }
  rsync -a --timeout=60 -e "$SSH" $C/drive1842.py $K/drive1862.py $K/job1862.sh $K/brk1862.sh $BOX:$Q/bin/ || { say "copy of the scripts failed"; exit 3; }
  # The broker resets the mesh and holds the box after a job that does not end 0: a stop on time (7) or a box that
  # opened nothing (75) ends 0 there, and the true code is in the rc file brk1862.sh writes.
  CMD="c=0; bash $Q/bin/brk1862.sh $JT $TREE $BUDGET $* || c=\$?; case \$c in 7|75) exit 0 ;; esac; exit \$c"
  $P/harness/templates/device-lint.sh $BOX --timeout 600 1862 "$CMD" > $J/$JT.lint 2>&1; lrc=$?
  [ $lrc = 0 ] || { say "device-lint refused the job (rc $lrc): $(tail -n 1 $J/$JT.lint | cut -c1-300)"; exit $([ $lrc = 75 ] && echo 75 || echo 3); }
  $SSH $BOX "rm -f $Q/jobs/$JT.rc; cd $Q/cwd && tt-device-mcp run-bg -w $Q/cwd -e $Q/job.env -t 600 --preemptable '$CMD'" > $J/$JT.submit 2>&1
  ID=$(grep -o -E "Job [0-9]+" $J/$JT.submit | head -n 1 | awk '{print $2}')
  [ -n "$ID" ] || { say "the broker took no job: $(tail -n 2 $J/$JT.submit | cut -c1-300)"; exit 75; }
  say "job $JT is broker job $ID on the box: tree $TREE parts ${*:-ref plain}"
  rc=""; t1=$(date +%s)
  while [ $(($(date +%s) - t1)) -lt 3000 ]; do  # the wait in the broker's queue counts too
    sleep 15 & wait $!
    rc=$($SSH $BOX cat $Q/jobs/$JT.rc 2> /dev/null) && [ -n "$rc" ] && break
    rc=""
    $SSH $BOX "timeout 15 tt-device-mcp status -j $ID" 2> /dev/null | grep -q -i -E "^Status: *(completed|failed|killed|cancel|timeout|preempt)" && break
  done
  [ -n "$rc" ] || rc=$($SSH $BOX cat $Q/jobs/$JT.rc 2> /dev/null)
  rsync -a --timeout=120 -e "$SSH" $BOX:$Q/jobs/$JT.log $J/$JT.log
  [ "$rc" = 75 ] && { say "job $JT: the box was not free ($(tail -n 1 $J/$JT.log | cut -c1-200))"; exit 75; }
  rsync -a -z --timeout=300 --exclude frames.yuv -e "$SSH" $BOX:$Q/out/ $D/out/
  secs=$(grep -o -E "job1862 [a-z0-9]+ rc [0-9]+ after [0-9]+ s" $J/$JT.log 2> /dev/null | tail -n 1 | awk '{print $6}')
  load=$(grep -o -E "after [0-9]+ s load [0-9.]+" $J/$JT.log 2> /dev/null | tail -n 1 | awk '{print $5}')
  echo "${rc:-none} ${secs:-0} ${load:-?} $ID" > $J/$JT.res
  say "job $JT (broker job $ID) over: rc ${rc:-none}, ${secs:-?} s, box load1 ${load:-?}"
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
      bash $SELF _job $JT $TREE "$@"; rc=$?
    fi
    [ $rc = 75 ] || break
    say "$JT try $try: the box is busy (rc 75)"
    sleep 60 & wait $!
  done
  [ -e $J/$JT.res ] || { say "END $JT: no job ran (rc $rc)"; exit $([ $rc = 75 ] && echo 75 || echo 6); }
  read -r jrc secs load < $J/$JT.res
  [ "${secs:-0}" -gt 0 ] 2> /dev/null && $P/harness/bin/fasth3-box-hours add $BOX 1862 $secs \
    "Flash check before the landing of cfce12888e58 on $TREE: sheet 4, sheet 6 and voice 4 forwards in one process (3 rounds), plain 4 forwards in a second, broker job $JT, rc $jrc, box load1 $load" > /dev/null 2>&1
  grep -E "T1809 (stops|FAILED)|job1862 [a-z0-9]+ rc|^mx-" $J/$JT.log | cut -c1-400
  say "END $JT: job rc $jrc"
  exit 0
}

case ${1:-} in
send) shift; send "$@" ;;
_job) shift; job "$@" ;;
*) echo "use: sendmx1862.sh send <job name> <tree folder name> [ref] [plain]"; exit 2 ;;
esac
