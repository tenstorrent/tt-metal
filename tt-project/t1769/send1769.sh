#!/bin/bash
# Task 1769: the one luma-stage job on yyz2-d30u08. Made from t1741/chain1741.sh: one send, no retry loop.
#   send1769.sh send <tag>   `ttp occupancy`, then under `ttp lock yyz2-d30u08`: the small files staged (lane rule 4:
#                            no copy beside another device job), the ledger entry, the job (body 570 s), the pull of
#                            the records and of frames 0, 8, 24, 120 of each stage (about 50 MB), a box-hours row.
#   send1769.sh pull         the pull alone.
# Exit: the job's (0 all rows, 7 stopped on time, 6 failed, 4 chips, 3 input or staging), 5 the tree or build on the
# box is gone, 75 the box or its lock is busy.
set -u
P=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/luma-stages
BOX=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08; LABEL=em-a1769
PLAN=ex4s-10-f8r3-2p-s44-w,ex4s-10-f8r3-2p-s44,ex4s-10-f8r3-2p-s42
MODE=${1:-}; TAG=${2:-}
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"; TTP=$P/harness/bin/ttp
O=$D/out/$LABEL; C=$D/chain; R=$T/t1769/out/$LABEL
say() { echo "[send1769] $(TZ=America/Los_Angeles date '+%F %H:%M:%S PST') $*"; }
pull() {
  nice -n 19 timeout 240 rsync -a --timeout=60 --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH" \
    --include='*.jsonl' --include='*.json' --include='run.log' --include='done' --include='stopped' \
    --include='frames/' --include='frames/*.f4.npy' --include='frames/picture.a_rows.f16.npy' \
    --exclude='*' $BOX:$R/ $O/; echo "send1769 pull rc=$?"
}
mkdir -p $O $C
case $MODE in
pull) pull; exit 0 ;;
_job)
  [ -n "$TAG" ] || exit 2
  echo "send1769 lock held at $(date +%s)"
  $SSH $BOX "test -s $T/tree-3dba04a274bc/COMMIT && test -d $T/build-a29b7b89691c" || { echo "send1769: the tree or build on the box is gone"; exit 5; }
  $P/t1769/stage1769.sh stage || { echo "send1769: staging failed"; exit 3; }
  $TTP machines change add $BOX "task 1769 (luma stages): own files inside FastH3's lane folder $T: in/t1769 (driver copy, start picture), bin/job1769.sh, tasks/t1769.env, t1769 (rows and frames of the one job), jobs/$TAG; files only, no service or setting changed" \
    --undo "$P/t1769/stage1769.sh unstage $TAG" --expires 24h || echo "send1769: ledger entry not written"
  $SSH -o ServerAliveInterval=30 $BOX $T/bin/job1769.sh run "$TAG" 570 $LABEL $PLAN t1769.env; rc=$?
  if [ $rc = 255 ]; then for _ in $(seq 42); do sleep 15; $SSH $BOX "flock -n $T/job.lock true" && break; done; fi
  pull
  exit $rc ;;
send)
  [ -n "$TAG" ] || exit 2
  timeout 40 $TTP occupancy $BOX --step test > $C/$TAG.occ 2>&1; rc=$?
  [ $rc = 0 ] || { say "$TAG: occupancy check rc=$rc: $(tail -n 1 $C/$TAG.occ | cut -c1-200)"; exit 75; }
  t0=$(date +%s)
  $TTP lock --timeout 600 $BOX -- $P/t1769/send1769.sh _job $TAG > $C/$TAG.log 2>&1; rc=$?
  t1=$(date +%s)
  secs=$(grep -ao "end $TAG after [0-9]* s" $C/$TAG.log | tail -n 1 | grep -o '[0-9]* s$' | tr -dc 0-9)
  ld=$(grep -ao "end $TAG after [0-9]* s, rc [0-9]*, load [0-9.]*" $C/$TAG.log | tail -n 1 | grep -o '[0-9.]*$')
  say "$TAG rc=$rc, job ${secs:-?} s, $((t1 - t0)) s with the wait for the lock, the staging and the pull, box load ${ld:-?}: $(grep -a 'job1769 ' $C/$TAG.log | tail -n 1 | cut -c1-220)"
  grep -a 'job1769 .*start \|A1769 kept\|A1769 loaded\|A1769 stage\|A1769 stopped\|send1769' $C/$TAG.log | cut -c1-200 | tail -n 20
  [ -n "$secs" ] && $P/harness/bin/fasth3-box-hours add $BOX 1769 $secs "ErosMax luma stage read $LABEL, direct run $TAG under the lane lock, rc $rc, box load1 ${ld:-?}" > /dev/null 2>&1
  say "SEND_END rc=$rc"
  exit $rc ;;
*) echo "usage: send1769.sh send <tag> | pull"; exit 2 ;;
esac
