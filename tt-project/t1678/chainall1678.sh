#!/bin/bash
# chainall1678.sh [pull|all]: task 1678, step 4 as one detached chain on the project host (`ttp detach ... --idle-ok`).
#   pull: job A's device samples (E, B00..B49, R*, layout files, meta.json; no F*, no inputs.pt: about 3.4 GB an arm)
#         from yyz2-d30u08 to $F/<arm>/blocks here, in holds of the lane lock of at most 4 min. Touches no other box.
#   all:  pull (skipped when kept), then on yyz2-c31u02, and only once its lock is no longer paused:
#         chainref1678.sh (stages and starts the authors' fp32 forward 1 with a save per block), the device samples to
#         $T/dev/<arm>, the wait for the reference (probe-ref1678.sh, one read every 3 min), cmpblk1678.py there at
#         nice 19 and 4 threads, and the table fetched to $D/blk/. When the forward has ended (done or failed, or it
#         could not be started) it removes FastH3's hold file $HOLD, which keeps task 1495's render loop off that host
#         (coordinator's update of 21:45 EST 12-09: our forward first, then task 1495's render), and notes it.
# Every ssh or rsync to yyz2-c31u02 runs under `ttp lock --shared yyz2-c31u02`, to yyz2-d30u08 under its lane lock.
# Markers in $D/chainall make a second start resume. Last line: `CHAINALL1678 done rc=<n>` (0: what the mode asked
# is kept). It signals nothing but its own children, resets nothing and opens no device.
P=/home/smarton/fasth3/tt-metal/tt-project; H=$P/t1678; TTP=$P/harness/bin/ttp
DB=yyz2-d30u08; DT=/mnt/raid/smarton/fasth3-d30u08/out/t1678
A=yyz2-c31u02; BOX=bh-glx-803-c31u02; T=/mnt/raid/smarton/fasth3-t1678
D=/home/smarton/fasth3/data/t1678; F=$D/jobA; M=$D/chainall
SSHO="-o BatchMode=yes -o ConnectTimeout=20"
MODE=${1:-all}; ARMS=${ARMS:-arm-S arm-O}
mkdir -p $M $D/blk
say() { echo "[chainall1678 $(TZ=America/Toronto date '+%m-%d %H:%M EST')] $*"; }
rep() { $TTP progress report result --key "chainall1678-$1" "$2" > /dev/null 2>&1 || true; }
fin() { echo "CHAINALL1678 done rc=$1"; exit $1; }
lk() { timeout 290 $TTP lock --shared $A -- timeout 280 "$@"; }
HOLD=/home/smarton/fasth3/data/t1495/hold-yyz2-c31u02
release() {  # release <why>: our forward no longer runs on $A, so task 1495's render may take the host
  [ -e $M/hold-removed.ok ] && return 0
  rm -f $HOLD; [ -e $HOLD ] && { say "FAILED to remove $HOLD"; return 1; }
  touch $M/hold-removed.ok; say "hold removed: $HOLD ($1)"
  $TTP note "task 1678: the CPU forward on $A has ended ($1); FastH3's hold file $HOLD is removed, task 1495's render may start there" > /dev/null 2>&1 \
    || rep hold "hold file $HOLD removed ($1)"
}
INC=(--include=E.npy --include='B[0-9][0-9].npy' --include='R[0-9][0-9].npy' --include='layout-*.npy' --include=meta.json '--exclude=*')

copy() {  # copy <label> <marker> <command...>: rsync in holds of under 5 min until it ends with 0
  local what=$1 mark=$2 i=0 bad=0 rc; shift 2
  [ -e $mark ] && return 0
  while [ $i -lt 90 ]; do
    i=$((i + 1)); "$@" >> $M/rsync.log 2>&1 < /dev/null; rc=$?
    case $rc in
      0) touch $mark; say "$what: kept (round $i)"; return 0 ;;
      124|137|30) bad=0 ;;                       # the hold's time ran out: --partial keeps what came
      75) bad=0; sleep 60 ;;                     # the lock is busy or paused
      *) bad=$((bad + 1)); say "$what: rsync rc=$rc (try $bad of 6): $(tail -n 1 $M/rsync.log | cut -c1-160)"
         [ $bad -ge 6 ] && return 1; sleep 30 ;;
    esac
  done
  say "$what: not complete after 90 rounds"; return 1
}

# 1. pull: one local lock, so a `pull` and an `all` chain never write the same files at once
exec 8> $M/pull.lock; flock 8
for arm in $ARMS; do
  mkdir -p $F/$arm/blocks
  copy "pull $arm" $M/pull-$arm.ok $TTP lock --timeout 3000 $DB -- timeout 240 nice -n 19 rsync -a --partial --timeout=120 \
    "${INC[@]}" --rsync-path="nice -n 19 ionice -c3 rsync" -e "ssh $SSHO" $DB:$DT/$arm/blocks/ $F/$arm/blocks/ \
    || { say "FAILED: pull of $arm from $DB"; [ $arm = arm-S ] && fin 1; }
done
flock -u 8
say "pull: $(for arm in $ARMS; do echo "$arm $(ls $F/$arm/blocks | wc -l) files $(du -s --block-size=1M $F/$arm/blocks | cut -f1) MB;"; done | tr '\n' ' ')"
rep pull "device samples of job A on the project host: $(ls $M | grep -c '^pull-.*ok$') arm(s)"
[ "$MODE" = pull ] && fin 0

# 2. yyz2-c31u02: nothing before its pause is lifted (Quad's back note, passed on by the coordinator)
n=0
while $TTP lock --probe $A 2>&1 | grep -q paused; do
  [ $n = 0 ] && say "$A is paused: waiting, one read every 3 min"
  n=$((n + 1)); [ $n -gt 400 ] && { say "FAILED: $A still paused after 20 h"; fin 1; }; sleep 180
done
if [ ! -e $M/ref-started.ok ]; then
  WINDOW_WAIT=0 bash $H/chainref1678.sh >> $M/chainref.log 2>&1 < /dev/null
  last=$(grep -a '^CHAINREF1678' $M/chainref.log | tail -n 1)
  case $last in "CHAINREF1678 started"*) touch $M/ref-started.ok; say "$last"; rep ref-start "$last" ;;
    *) say "FAILED: reference not started: ${last:-$(tail -n 1 $M/chainref.log | cut -c1-200)}"
       st=$(bash $H/probe-ref1678.sh 2> /dev/null); case $st in "REF1678 not done"*) say "the box does not say that no job of ours runs: the hold stays" ;;
         *) release "it could not be started" ;; esac; fin 1 ;; esac
fi

# 3. the device samples to the box of the compare
HAVE=""
for arm in $ARMS; do
  [ -e $M/pull-$arm.ok ] || continue
  lk ssh $SSHO $A "[ \"\$(hostname -s)\" = $BOX ] && mkdir -p $T/dev/$arm" < /dev/null \
    && copy "push $arm" $M/push-$arm.ok lk nice -n 19 rsync -a --partial --timeout=120 -e "ssh $SSHO" \
      --rsync-path="nice -n 19 ionice -c3 rsync" $F/$arm/blocks/ $A:$T/dev/$arm/ \
    && HAVE="$HAVE $arm"
done
rep push "device samples on $A:$HAVE"
NOPUSH=0; case $HAVE in *arm-S*) ;; *) say "FAILED: arm-S's samples did not reach $A (the wait for the forward goes on, for the hold)"; NOPUSH=1 ;; esac

# 4. the reference: wait for ref/DONE
n=0
while :; do
  out=$(bash $H/probe-ref1678.sh 2> /dev/null); rc=$?
  [ $rc = 0 ] && break
  n=$((n + 1)); [ $n -gt 400 ] && { say "FAILED: the reference is not done after 20 h (the hold stays: it may still run)"; fin 1; }; sleep 180
done
say "$out"; rep ref "$out"
release "${out%%:*}"
[ $NOPUSH = 1 ] && fin 1
case $out in "REF1678 done"*) ;; *) say "FAILED: the reference ended without ref/DONE"; fin 1 ;; esac

# 5. the compare on the box (started detached there, so a lost ssh does not end it), then the table
DEVS=""; for arm in $HAVE; do DEVS="$DEVS --dev ${arm#arm-}=$T/dev/$arm"; done
if [ ! -e $M/cmp.ok ]; then
  lk ssh $SSHO $A "[ \"\$(hostname -s)\" = $BOX ] || exit 9; cd $T || exit 8; rm -f blk1678.rc
    for PY in lnk/venv/bin/python /mnt/raid/smarton/fasth3-t1659/cpubf16/venv/bin/python python3; do \$PY -I -B -c 'import numpy' 2> /dev/null && break; done
    OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 setsid nohup nice -n 19 bash -c \
      \"\$PY -I -B bin/cmpblk1678.py --ref $T/ref $DEVS --out $T/blk1678.json > blk1678.txt 2>&1; echo \\\$? > blk1678.rc\" \
      > /dev/null 2>&1 < /dev/null &" < /dev/null || { say "FAILED: the compare could not be started on $A"; fin 1; }
  n=0; crc=""
  while [ $n -lt 80 ]; do
    sleep 45; n=$((n + 1))
    crc=$(lk ssh $SSHO $A "cat $T/blk1678.rc 2> /dev/null" < /dev/null 2> /dev/null)
    [ -n "$crc" ] && break
  done
  say "compare on $A: rc=${crc:-none after 60 min}"; rep cmp "per-block compare rc=${crc:-none}"
  i=0; while [ $i -lt 5 ]; do
    lk rsync -a -e "ssh $SSHO" $A:$T/blk1678.json $A:$T/blk1678.txt $D/blk/ >> $M/rsync.log 2>&1 < /dev/null && break
    i=$((i + 1)); sleep 30
  done
  [ "$crc" = 0 ] && [ -s $D/blk/blk1678.json ] && touch $M/cmp.ok
fi
[ -s $D/blk/blk1678.txt ] && cat $D/blk/blk1678.txt
[ -e $M/cmp.ok ] || { say "FAILED: no table from the compare"; fin 1; }
say "table: $D/blk/blk1678.json and blk1678.txt"
fin 0
