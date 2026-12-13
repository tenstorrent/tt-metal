#!/bin/bash
# task 1764: the device jobs of scene 2 on the lane yyz2-c21u08, each under the box lock, back to back:
#   cold = arm v1.2 alone on the owl picture (rebuilds its folded weights), ab = both arms, 10 s and 5 s, seeds 42 and 43.
# At most 4 device jobs in all (the spec's cap); a job that stops on time (rc 7) keeps its clips and is sent again.
# A lock wait that ends busy sends nothing and is tried again (at most 3 waits a step). Never over 570 s a job.
# Usage (detached): chain1764.sh [steps, default: cold ab]; `chain1764.sh ab2` after ab failed at the change of length.  State and logs: tt-project/t1764/chain/.
# Exit: 0 both done, 3 staging or room, 75 box held, 7 the cap of 4 jobs reached, else the failing job's code.
set -u
cd /home/smarton/fasth3/tt-metal || exit 2
C=tt-project/t1764/chain; mkdir -p $C
T=/mnt/raid/smarton/fasth3-c21u08
FOLD=$T/cache/dit/minimax-h3/transformer_resident_adaln_minimax_h3_fl2v_turbo_4step_v1.2_768p_bf16_c3d4a2cf618e_x1.0
TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp; [ -x $TTP ] || TTP=ttp
rsh() { ssh -n -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 -o ServerAliveCountMax=4 yyz2-c21u08 "$@"; }
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') $*" | tee -a $C/chain.log; }
sent() { ls $C/*.sent 2> /dev/null | wc -l; }
run() { # <name>
  local n=$1 k w r t0 t1
  [ -e $C/$n.done ] && { say "$n: done before"; return 0; }
  for k in 1 2 3 4; do
    [ -e $C/$n-$k.sent ] && continue
    [ "$(sent)" -lt 4 ] || { say "$n: 4 device jobs were sent, the cap; nothing more goes"; return 7; }
    for w in 1 2 3; do
      $TTP occupancy yyz2-c21u08 --step test > $C/$n-$k.occ 2>&1 || { say "$n: occupancy says the box is held"; return 75; }
      t0=$(date +%s); say "$n send $k (lock wait $w)"
      $TTP lock --timeout 900 yyz2-c21u08 -- tt-project/t1764/send1764.sh $n $C/$n-$k.sent > $C/$n-$k.log 2>&1; r=$?
      t1=$(date +%s)
      [ -e $C/$n-$k.sent ] && break
      say "$n send $k: the lock was not ours after $((t1 - t0)) s (rc $r)"
    done
    [ -e $C/$n-$k.sent ] || return 75
    say "$n send $k ended rc $r after $((t1 - t0)) s (lock wait included), lane load $(rsh "cut -d' ' -f1 /proc/loadavg")"
    if grep -q '^FOLD-WHOLE\|^ROOM\|^send1764: staging\|^send1764: the staged' $C/$n-$k.log; then
      rm -f $C/$n-$k.sent; mv $C/$n-$k.log $C/$n-$k-nojob.log   # no device job went
      [ $r = 0 ] && { touch $C/$n.done; return 0; }
      return $r
    fi
    tt-project/harness/bin/fasth3-box-hours add yyz2-c21u08 1764 $((t1 - t0)) "task 1764 $n send $k rc $r" > /dev/null 2>&1
    $TTP progress report result --key $n-$k "job $n send $k: rc $r after $((t1 - t0)) s" > /dev/null 2>&1
    [ $r = 0 ] && { touch $C/$n.done; return 0; }
    [ $r = 7 ] || return $r
    if [ $n = cold ] && rsh test -e $FOLD/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json; then
      say "cold: the v1.2 fold is whole after send $k; the cold job's spare clip is left out, both arms next"; touch $C/$n.done; return 0
    fi
  done
  return 7
}
for s in ${@:-cold ab}; do run $s || { r=$?; say "chain ends rc $r at $s"; exit $r; }; done
say "steps done: ${*:-cold ab}"
exit 0
