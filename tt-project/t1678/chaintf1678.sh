#!/bin/bash
# chaintf1678.sh: task 1678's "same input" check, run from the project host as a detached chain (no device job):
#   1. the device's whole tensors F36 and F24 of arm S (job A's files on yyz2-d30u08) are copied to yyz2-c31u02;
#   2. jobtf1678.sh there: the authors' code (CPU, fp32) goes on from them (blocks 37-49, then 25-36), behind the
#      gate that keeps one FastH3 render on that host; cmptf1678.py writes the table;
#   3. the table comes back to /home/smarton/fasth3/data/t1678/blk/tf1678.txt.
# Copies run in holds of under 5 minutes; nothing here builds, renders or scores on the project host.
P=/home/smarton/fasth3/tt-metal/tt-project; H=$P/t1678; TTP=$P/harness/bin/ttp
DB=yyz2-d30u08; DT=/mnt/raid/smarton/fasth3-d30u08/out/t1678
A=yyz2-c31u02; BOX=bh-glx-803-c31u02; T=/mnt/raid/smarton/fasth3-t1678
D=/home/smarton/fasth3/data/t1678; G=$D/devF/arm-S; M=$D/chaintf
SSHO="-o BatchMode=yes -o ConnectTimeout=20"
WAIT_MAX=${WAIT_MAX:-1500}   # s the job may wait behind another render before this chain gives the turn up
CAP=${CAP:-14400}
mkdir -p $G $M $D/blk
say() { echo "[chaintf1678 $(TZ=America/Toronto date '+%m-%d %H:%M EST')] $*"; }
lk() { timeout 290 $TTP lock --shared $A -- timeout 280 "$@"; }
exec 8> $M/chain.lock
flock -n 8 || { say "another chaintf1678 runs: this one leaves"; exit 0; }
copy() {  # copy <label> <marker> <command...>: in holds of under 5 minutes until it ends with 0
  local what=$1 mark=$2 i=0 bad=0 rc; shift 2
  [ -e $mark ] && return 0
  while [ $i -lt 90 ]; do
    i=$((i + 1)); "$@" >> $M/rsync.log 2>&1 < /dev/null; rc=$?
    case $rc in
      0) touch $mark; say "$what: kept (round $i)"; return 0 ;;
      124|137|30) bad=0 ;;
      75) bad=0; sleep 60 ;;
      *) bad=$((bad + 1)); say "$what: rc $rc (try $bad of 6)"; [ $bad -ge 6 ] && return 1; sleep 30 ;;
    esac
  done
  return 1
}
fetch() {  # the table and the log's tail, as far as they are there
  lk rsync -a --timeout=60 --ignore-missing-args -e "ssh $SSHO" $A:$T/tf1678.txt $A:$T/tf1678.json $A:$T/jobtf.log $D/blk/ \
    >> $M/rsync.log 2>&1 < /dev/null
  for k in 36 24; do
    lk rsync -a --timeout=60 --ignore-missing-args -e "ssh $SSHO" $A:$T/tf$k/meta.json $D/blk/tf$k-meta.json >> $M/rsync.log 2>&1 < /dev/null
    lk rsync -a --timeout=60 --ignore-missing-args -e "ssh $SSHO" $A:$T/tf$k/mktf.json $D/blk/tf$k-mktf.json >> $M/rsync.log 2>&1 < /dev/null
  done
}

say "start: the device's F36 and F24 of arm S from $DB to $A, then the authors' code from them"
copy "pull F36 F24" $M/pull.ok $TTP lock --shared --timeout 3000 $DB -- timeout 240 nice -n 19 rsync -a --partial --timeout=120 \
  --include=F36.npy --include=F24.npy '--exclude=*' --rsync-path="nice -n 19 ionice -c3 rsync" -e "ssh $SSHO" \
  $DB:$DT/arm-S/blocks/ $G/ || { say "STOP: the pull from $DB failed (see $M/rsync.log)"; exit 1; }
for k in 36 24; do
  [ "$(stat -c %s $G/F$k.npy 2> /dev/null)" = 971636864 ] || { say "STOP: $G/F$k.npy is not 971636864 bytes"; exit 1; }
done
lk ssh $SSHO $A "[ \"\$(hostname -s)\" = $BOX ] && mkdir -p $T/devF/arm-S" < /dev/null || { say "STOP: $A is not reached"; exit 1; }
copy "push F36 F24" $M/push.ok lk nice -n 19 rsync -a --partial --timeout=120 -e "ssh $SSHO" \
  --rsync-path="nice -n 19 ionice -c3 rsync" $G/F36.npy $G/F24.npy $A:$T/devF/arm-S/ || { say "STOP: the push to $A failed"; exit 1; }
rm -f $M/scripts.ok
copy "push scripts" $M/scripts.ok lk rsync -a --timeout=60 -e "ssh $SSHO" $H/ref1678.py $H/mktf1678.py $H/cmptf1678.py \
  $H/cmpblk1678.py $H/jobtf1678.sh $H/starttf1678.sh $A:$T/bin/ || { say "STOP: the scripts did not reach $A"; exit 1; }
lk ssh $SSHO $A bash $T/bin/starttf1678.sh start < /dev/null || { say "STOP: jobtf1678.sh did not start"; exit 1; }
say "jobtf1678.sh started on $A"
$TTP note "t1678: same-input check started on yyz2-c31u02 (the authors' code goes on from the device's F36, then F24; CPU only, behind the one-render gate)" > /dev/null 2>&1

t0=$(date +%s); got36=0; asked=0; rc=""; miss=0
while :; do
  sleep 90
  now=$(date +%s)
  if out=$(lk ssh $SSHO $A bash $T/bin/starttf1678.sh poll < /dev/null 2> /dev/null) && [ -n "$out" ]; then
    miss=0; echo "$(TZ=America/Toronto date '+%m-%d %H:%M EST') $out" > $M/last-poll.txt
    rc=${out#rc=}; rc=${rc%% *}
    [ -n "$rc" ] && break
    case $out in *tf36-done*) [ $got36 = 0 ] && { fetch; got36=1; say "tf36 is done: its table is in $D/blk/tf1678.txt"; } ;; esac
    case $out in *state=waiting-render*)
      if [ $asked = 0 ] && [ $((now - t0)) -gt $WAIT_MAX ]; then
        say "the job has waited $((now - t0)) s behind another render: the turn is given up (stop file)"
        lk ssh $SSHO $A bash $T/bin/starttf1678.sh stop < /dev/null > /dev/null 2>&1 && asked=1
      fi ;;
    esac
  else
    miss=$((miss + 1))
  fi
  if [ $((now - t0)) -gt $CAP ]; then
    say "STOP: no end after $CAP s (last: $(cat $M/last-poll.txt 2> /dev/null))"
    lk ssh $SSHO $A bash $T/bin/starttf1678.sh stop < /dev/null > /dev/null 2>&1
    fetch; exit 1
  fi
done
fetch
say "jobtf1678.sh ended with $rc: $(cat $M/last-poll.txt 2> /dev/null | cut -c1-200)"
$TTP note "t1678: same-input check on yyz2-c31u02 ended with rc $rc; table: $D/blk/tf1678.txt" > /dev/null 2>&1
exit $rc
