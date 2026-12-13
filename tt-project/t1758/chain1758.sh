#!/bin/bash
# task 1758, project-host side: after the staging, device run 1 (job A: four clips, one process, first use), device run 2
# (job B: four clips, a new process, warm caches), then the CPU backend, two clips a command. Each send holds the box lock
# only while it runs (device: plain lock; CPU: its CPU share, which a device job of anyone excludes). A send that stops
# on time (rc 7) is sent again and goes on with the clips left; state in chain/ so a restart adopts what is done.
set -uo pipefail
cd /home/smarton/fasth3/tt-metal || exit 2
K=tt-project/t1758; C=$K/chain; M=/mnt/raid/smarton/fasth3-c21u08/t1758; O=/home/smarton/fasth3/data/scorer-wide
STAGE_RC=${1:?path of the rc file of the staging step}
mkdir -p $C $O/out
TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp; [ -x $TTP ] || TTP=ttp
rsh() { ssh -n -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 -o ServerAliveCountMax=4 yyz2-c21u08 "$@"; }
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') $*" | tee -a $C/chain.log; }
pull() { rsync -a --timeout=60 -e "ssh -o BatchMode=yes -o ConnectTimeout=20" yyz2-c21u08:$M/out/ $O/out/ > /dev/null 2>&1; }
run() { # <name> <lock options> <remote command>; rc 75 (the lock or the box busy) is waited out, not counted as a send
  local n=$1 lk=$2 cmd=$3 k=1 b=0 r t0 t1 s
  [ -e $C/$n.done ] && { say "$n: done before"; return 0; }
  while [ $k -le 4 ]; do
    [ -e $C/$n-$k.log ] && { k=$((k + 1)); continue; }
    if ! $TTP occupancy yyz2-c21u08 --step test > $C/$n-$k.occ 2>&1; then
      b=$((b + 1)); say "$n: occupancy says the box is held (wait $b of 12)"; [ $b -lt 12 ] || return 75; sleep 120; continue
    fi
    $TTP lock --probe --json yyz2-c21u08 > $C/$n-$k.queue 2>&1
    t0=$(date +%s); say "$n send $k (lock queue before: $(tr -d '\n' < $C/$n-$k.queue | cut -c1-200))"
    [ -e $C/first.noted ] || { touch $C/first.noted; [ -z "$FIRST" ] || $TTP note "$FIRST" > /dev/null 2>&1; }
    $TTP lock $lk --timeout 1500 yyz2-c21u08 -- ssh -n -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 \
      -o ServerAliveCountMax=4 yyz2-c21u08 "$cmd" > $C/$n-$k.log 2>&1; r=$?
    t1=$(date +%s); say "$n send $k ended rc $r after $((t1 - t0)) s (lock wait included), lane load $(rsh cut -d' ' -f1 /proc/loadavg)"
    if [ $r = 75 ]; then
      b=$((b + 1)); mv $C/$n-$k.log $C/$n-$k.busy$b.log
      say "$n send $k: the lock or the box stayed busy (rc 75), wait $b of 12: $(tail -n 1 $C/$n-$k.busy$b.log | cut -c1-200)"
      [ $b -lt 12 ] || return 75
      sleep 60; continue
    fi
    pull
    case $n in tt*) s=$(grep -ao 'ended rc [0-9]* after [0-9]* s' $C/$n-$k.log | tail -n 1 | awk '{print $5}')
      [ -n "$s" ] && tt-project/harness/bin/fasth3-box-hours add yyz2-c21u08 1758 $s "task 1758 scorer trial $n send $k rc $r" > /dev/null 2>&1 ;; esac
    $TTP progress report result --key $n-$k "job $n send $k: rc $r after $((t1 - t0)) s" > /dev/null 2>&1
    [ $r = 0 ] && { touch $C/$n.done; return 0; }
    [ $r = 7 ] || return $r
    k=$((k + 1))
  done
  return 7
}
FIRST=
i=0; while [ ! -s $STAGE_RC ]; do sleep 20; i=$((i + 1)); [ $i -lt 180 ] || { say "CHAIN_END the staging gave no rc in 60 min"; exit 1; }; done
[ "$(tr -dc 0-9 < $STAGE_RC)" = 0 ] || { say "CHAIN_END the staging failed: rc $(cat $STAGE_RC)"; exit 1; }
say "staged; chain starts"
FIRST="FIRST: scorer-wide device run 1 on yyz2-c21u08 (the VBench scorer of https://github.com/tenstorrent/tt-metal/pull/68772 at c75cccda0748 on the pull-request head's build; four clips in one job of at most 570 s, behind the box lock's queue); device run 2 and the four CPU-backend runs (24 threads, nice 19, the same box) follow"
run ttA "" "bash $M/drv/box1758.sh tt A 570 1"; ra=$?
[ $ra = 0 ] || { say "CHAIN_END device run 1 rc $ra: $(tail -n 3 $C/ttA-*.log | tr '\n' ' ' | cut -c1-500)"; exit 1; }
run ttB "" "bash $M/drv/box1758.sh tt B 570 2"; rb=$?
[ $rb = 0 ] || say "device run 2 rc $rb: $(tail -n 3 $C/ttB-*.log | tr '\n' ' ' | cut -c1-500)"
rc=0
# two clips a send (about 15 min of the lock's CPU share each): two turns in the shared lock's queue instead of four
run cpu-ad "--cpu" "bash $M/drv/box1758.sh cpu a,d" || { rc=1; say "cpu a,d failed"; }
run cpu-bc "--cpu" "bash $M/drv/box1758.sh cpu b,c" || { rc=1; say "cpu b,c failed"; }
pull
[ $rb = 0 ] && [ $rc = 0 ] && { say "CHAIN_END all runs in"; exit 0; }
say "CHAIN_END with a failure: device run 2 rc $rb, cpu rc $rc"; exit 1
