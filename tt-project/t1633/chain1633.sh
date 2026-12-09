#!/bin/bash
# Chain driver, project host side: one direct device run per stage on the lane box ($BOX), each under `ttp lock $BOX`
# (the lock is free for others between jobs), then post1633.sh for the stage, started beside the next stage's job so
# a slow copy never holds the next job back. It judges nothing.
#   o: one process, base block, H3_VAE_TILE_OVERLAP=32 block, base block again (plan tokens ov32, ov64 of drive_flash1633.py)
#   q: two processes in one job: base, then MINIMAX_H3_QKV_MM_FIDELITY=LoFi (tasks/t1633-q.env)
#   f: two processes in one job: base, then MINIMAX_H3_FF_UP_MM_FIDELITY=LoFi (tasks/t1633-f.env)
#   r: stage o's blocks again on another lane, for the seconds when the first take saw a loaded host
# Usage: ttp detach chain1633 --idle-ok "waits on the lane box's jobs" -- tt-project/t1633/chain1633.sh o [q] [f]
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; BOX=${T1633_BOX:-yyz2-c21u08}; T=/mnt/raid/smarton/fasth3-${BOX#yyz2-}
H=$(cd "$(dirname "$0")" && pwd)
D=/home/smarton/fasth3/data/t1633
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
C4=wex4s-n243-f6-e-s44,ex4s-n243-f6-e-s44,ex4s-n243-f6-e-s42,ex4s-n243-f6-e-s43
chain_say() { echo "$(TZ=America/Toronto date '+%H:%M:%S EST') $*"; }

if [ "${1:-}" = _job ]; then
  # inside the lock: _job <tag> then one or two processes, each <budget s> <label> <plan> <env file or ->. After a lost
  # ssh the lock is kept until the job has ended on the box (it ends by itself inside its budget).
  shift; tag=$1; shift; rc=0; n=0
  # a stage moved to another lane (the file $D/BOX-<stage letter> names its box) is not sent from a chain on this one
  mv=$(cat $D/BOX-${tag:0:1} 2> /dev/null || echo $BOX)
  [ "$mv" = "$BOX" ] || { echo "job $tag: its stage runs on $mv, not on $BOX: nothing sent"; exit 91; }
  while [ $# -ge 4 ]; do
    n=$((n + 1)); more=$4; [ "$more" = - ] && more=
    $SSH -o ServerAliveInterval=30 $BOX $T/bin/job1633.sh flash $tag-$n $1 $2 $3 $more; r=$?
    if [ $r = 255 ]; then
      for _ in $(seq 42); do sleep 15; $SSH $BOX "flock -n $T/job.lock true" && break; done
    fi
    echo "PROC $n label $2 rc=$r"
    if [ $r = 7 ]; then rc=7; elif [ $r != 0 ]; then rc=$r; break; fi
    shift 4
  done
  exit $rc
fi
mkdir -p $D/chain $D/out

job() {  # job <tag> <processes...>: 0 done, 7 stopped on time, 255 ssh lost, else failed
  local tag=$1 rc n=0; shift
  while :; do
    $P/harness/bin/ttp occupancy $BOX --step test > $D/chain/$tag.occ 2>&1; rc=$?
    [ $rc = 0 ] || [ $rc = 75 ] || { chain_say "$tag: occupancy check rc=$rc: $(tail -n 1 $D/chain/$tag.occ | cut -c1-200)"; return 90; }
    if [ $rc = 0 ]; then
      $P/harness/bin/ttp lock $BOX -- $H/chain1633.sh _job $tag "$@" > $D/chain/$tag.log 2>&1; rc=$?
    fi
    [ $rc = 75 ] || break
    n=$((n + 1)); [ $n -ge 24 ] && break
    chain_say "$tag: the box or its lock is busy (75), try $n; again in 5 min"; sleep 300
  done
  chain_say "$tag rc=$rc: $(grep -a . $D/chain/$tag.log | tail -n 1 | cut -c1-220)"
  $P/harness/bin/ttp progress report result --key "${BOX#yyz2-}-$tag" "$BOX job $tag rc=$rc: $(grep -a . $D/chain/$tag.log | tail -n 1 | cut -c1-160)" > /dev/null 2>&1 || true
  return $rc
}

send_stage_jobs() {  # send_stage_jobs <stage> <most jobs> <labels, comma separated> <processes...>: sends the job again while it stops on time
  local st=$1 most=$2 labels=$3 i=0 rc l all; shift 3
  while :; do
    all=1; for l in ${labels//,/ }; do $SSH $BOX "test -e $T/out/$l/done" || all=0; done
    [ $all = 1 ] && { chain_say "$st: every clip exists"; return 0; }
    [ $i -ge $most ] && { chain_say "CHAIN_FAIL $st: $most jobs sent, clips still missing"; return 1; }
    i=$((i + 1)); job $st$i-$(date +%H%M%S) "$@"; rc=$?
    { [ $rc = 0 ] || [ $rc = 7 ] || [ $rc = 255 ]; } && continue
    chain_say "CHAIN_FAIL $st: job $i ended rc=$rc"; return 1
  done
}

post() {  # post <stage>: the lean copy, the seconds table and the picture rows (post1633.sh), beside the next stage's job
  nohup bash $H/post1633.sh $1 > $D/chain/post-$1.log 2>&1 &
}

for st in "${@:-o}"; do
  case $st in
    o) send_stage_jobs o 3 fl1633 570 fl1633 $C4,ov32,$C4,ov64,$C4 -; rc=$?; [ $rc = 0 ] && post o ;;
    q) send_stage_jobs q 3 fl1633q0,fl1633q 230 fl1633q0 $C4 - 340 fl1633q $C4 t1633-q.env; rc=$?; [ $rc = 0 ] && post q ;;
    f) send_stage_jobs f 3 fl1633f0,fl1633f 230 fl1633f0 $C4 - 340 fl1633f $C4 t1633-f.env; rc=$?; [ $rc = 0 ] && post f ;;
    # r: arm O's seconds taken again on a box with a load of 16 or less (the first job saw 36-46): same blocks, no post step;
    #    only the records are fetched (the picture rows of job o1 stand)
    r) send_stage_jobs r 2 fl1633r 570 fl1633r $C4,ov32,$C4,ov64,$C4 -; rc=$? ;;
    *) chain_say "unknown stage $st"; exit 2 ;;
  esac
  echo "rc=$rc $(TZ=America/Toronto date '+%H:%M:%S EST')" > $D/STAGE-$st.done
  chain_say "stage $st: rc=$rc"
done
wait    # the post steps
chain_say "CHAIN_END"
