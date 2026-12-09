#!/bin/bash
# One stage of lane jobs on the lane's box (T1653_BOX, default below), sent again while a job stops on time,
# then the fetch of its records to /home/smarton/fasth3/data/t1653/out/<label>.
#   chain1653.sh <stage> <most jobs> <label> <budget s> <plan> <env file under tasks/ on the box, or ->
# Each job is one direct run of bin/job1653.sh on the box under `ttp lock <box>`: the chain takes the lock, no worker
# is held. Exit of a job: 0 done, 7 stopped on time (sent again: the driver skips the clips that exist), 75 busy
# (again in 5 min), 255 ssh lost (waits for the box's job lock, then sent again). Last line: CHAIN_END.
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; BOX=${T1653_BOX:-yyz2-d30u08}; T=/mnt/raid/smarton/fasth3-${BOX#yyz2-}
H=$(cd "$(dirname "$0")" && pwd)
D=/home/smarton/fasth3/data/t1653
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
chain_say() { echo "$(TZ=America/Toronto date '+%H:%M:%S EST') $*"; }
if [ "${1:-}" = _job ]; then  # _job <tag> <budget> <label> <plan> <env file or ->: runs under the lock
  shift; more=$5; [ "$more" = - ] && more=
  $SSH -o ServerAliveInterval=30 $BOX $T/bin/job1653.sh flash $1 $2 $3 $4 $more; r=$?
  if [ $r = 255 ]; then
    for _ in $(seq 42); do sleep 15; $SSH $BOX "flock -n $T/job.lock true" && break; done
  fi
  echo "PROC label $3 rc=$r"
  exit $r
fi
[ $# = 6 ] || { echo "usage: chain1653.sh <stage> <most jobs> <label> <budget s> <plan> <env file or ->"; exit 2; }
st=$1 most=$2 label=$3 budget=$4 plan=$5 envf=$6
mkdir -p $D/chain $D/out/$label
job() {  # job <tag>: 0 done, 7 stopped on time, 255 ssh lost, else failed
  local tag=$1 rc n=0
  while :; do
    $P/harness/bin/ttp occupancy $BOX --step test > $D/chain/$tag.occ 2>&1; rc=$?
    [ $rc = 0 ] || [ $rc = 75 ] || { chain_say "$tag: occupancy check rc=$rc: $(tail -n 1 $D/chain/$tag.occ | cut -c1-200)"; return 90; }
    if [ $rc = 0 ]; then
      $P/harness/bin/ttp lock $BOX -- $H/chain1653.sh _job $tag $budget $label $plan $envf > $D/chain/$tag.log 2>&1; rc=$?
    fi
    [ $rc = 75 ] || break
    n=$((n + 1)); [ $n -ge 24 ] && break
    chain_say "$tag: the box or its lock is busy (75), try $n; again in 5 min"; sleep 300
  done
  chain_say "$tag rc=$rc: $(grep -a . $D/chain/$tag.log | tail -n 1 | cut -c1-220)"
  $P/harness/bin/ttp progress report result --key "t1653-$tag" "$BOX job $tag rc=$rc: $(grep -a . $D/chain/$tag.log | tail -n 1 | cut -c1-160)" > /dev/null 2>&1 || true
  return $rc
}
i=0; rc=1
while :; do
  $SSH $BOX "test -e $T/out/$label/done" && { chain_say "$st: every clip exists"; rc=0; break; }
  [ $i -ge $most ] && { chain_say "CHAIN_FAIL $st: $most jobs sent, clips still missing"; rc=1; break; }
  i=$((i + 1)); job $st$i-$(date +%H%M%S); r=$?
  { [ $r = 0 ] || [ $r = 7 ] || [ $r = 255 ]; } && continue
  chain_say "CHAIN_FAIL $st: job $i ended rc=$r"; rc=$r; break
done
for f in results.jsonl; do
  scp -q -o BatchMode=yes -o ConnectTimeout=15 $BOX:$T/out/$label/$f $D/out/$label/$f || chain_say "$st: no $f"
done
echo "rc=$rc $(TZ=America/Toronto date '+%H:%M:%S EST')" > $D/STAGE-$st.done
chain_say "stage $st: rc=$rc"
chain_say "CHAIN_END"
