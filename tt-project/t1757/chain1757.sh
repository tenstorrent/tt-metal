#!/bin/bash
# task 1757: the device jobs on the lane yyz2-c21u08 after the staging, each under the device lock, back to back:
#   cold = arm v1.2 alone (builds its folded weights, about 490 s), ab = both arms from the same noise in one job.
# A job that stops on time (rc 7) keeps what it wrote and is sent again, at most 4 sends each. Never over 570 s a job.
# The cold job takes the env file with T1588_BUILD=1 (without it the driver refuses to convert a missing fold: send 1 of
# 06:30 PST 12-13 ended rc 6 that way); once the fold is whole after a send that stopped on time, both arms go next.
# Usage (detached, from anywhere): chain1757.sh <rc file of the staging step>.  State and logs: tt-project/t1757/chain/.
# Exit: 0 both done, 3 staging failed or too little room, 75 box held, else the failing job's code.
set -u
cd /home/smarton/fasth3/tt-metal || exit 2
STAGE=${1:?rc file of the staging step}
L=/mnt/raid/smarton/fasth3-c21u08/t1757; C=tt-project/t1757/chain; mkdir -p $C
E=served-3dba04a274bc-a29b7b89691c.env; EB=served-3dba04a274bc-a29b7b89691c-build.env
P1=wlex4s-n243-f4-a-s44,lex4s-n243-f4-a-s44
P2=wlex4s-n243-f4-a-s44,lex4s-n243-f4-a-s44,lex4s-n243-f4-a-s42,lex4s-n243-f4-a-s43,wlex4s-n243-f4-e-s44,lex4s-n243-f4-e-s44,lex4s-n243-f4-e-s42,lex4s-n243-f4-e-s43
FOLD=/mnt/raid/smarton/fasth3-c21u08/cache/dit/minimax-h3/transformer_resident_adaln_minimax_h3_fl2v_turbo_4step_v1.2_768p_bf16_c3d4a2cf618e_x1.0
TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp; [ -x $TTP ] || TTP=ttp
rsh() { ssh -n -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 -o ServerAliveCountMax=4 yyz2-c21u08 "$@"; }
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') $*" | tee -a $C/chain.log; }
run() { # <name> <remote command>
  local n=$1 cmd=$2 k r t0 t1
  [ -e $C/$n.done ] && { say "$n: done before"; return 0; }
  for k in 1 2 3 4; do
    [ -e $C/$n-$k.log ] && continue
    $TTP occupancy yyz2-c21u08 --step test > $C/$n-$k.occ 2>&1 || { say "$n: occupancy says the box is held"; return 75; }
    t0=$(date +%s); say "$n send $k"
    [ $n-$k = cold-1 ] && $TTP note "FIRST: task 1757's first device job (adapter v1.2 alone, builds its folded weights, about 490 s) went to yyz2-c21u08 at $(TZ=America/Los_Angeles date '+%H:%M PST'); both arms from the same noise follow in the next job" > /dev/null 2>&1
    $TTP lock --timeout 900 yyz2-c21u08 -- ssh -n -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 \
      -o ServerAliveCountMax=4 yyz2-c21u08 "$cmd" > $C/$n-$k.log 2>&1; r=$?
    t1=$(date +%s); say "$n send $k ended rc $r after $((t1 - t0)) s (lock wait included), lane load $(rsh cut -d' ' -f1 /proc/loadavg)"
    tt-project/harness/bin/fasth3-box-hours add yyz2-c21u08 1757 $((t1 - t0)) "task 1757 $n send $k rc $r" > /dev/null 2>&1
    $TTP progress report result --key $n-$k "job $n send $k: rc $r after $((t1 - t0)) s" > /dev/null 2>&1
    [ $r = 0 ] && { touch $C/$n.done; return 0; }
    [ $r = 7 ] || return $r
    if [ $n = cold ] && rsh test -e $FOLD/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json; then
      say "cold: the v1.2 fold is whole after send $k; the cold job's spare clip is left out, both arms next"; touch $C/$n.done; return 0
    fi
  done
  return 7
}
# 1. the staging step must have ended well (bounded wait: 45 min)
for i in $(seq 180); do [ -s "$STAGE" ] && break; sleep 15; done
[ "$(cat "$STAGE" 2> /dev/null)" = 0 ] || { say "staging did not end 0 (rc file: $(cat "$STAGE" 2> /dev/null))"; exit 3; }
say "staging ended 0"
# 2. room: a new fold is 63 G, the frames about 6 G
if [ ! -e $C/cold.done ] && ! rsh test -e $FOLD/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json; then
  free=$(rsh "df -BG --output=avail $L | tail -1 | tr -dc 0-9")
  have=$(rsh "timeout 60 du -s -BG $FOLD 2> /dev/null | cut -f1 | tr -dc 0-9")
  say "free on the lane: ${free:-?} G, of the v1.2 fold there: ${have:-0} G"
  [ "$(( ${free:-0} + ${have:-0} ))" -ge 68 ] || { say "under 68 G free: the v1.2 fold (63 G) and the frames do not fit; nothing sent"; exit 3; }
fi
run cold "$L/job1757.sh flash t1757-cold 570 t1757v12cold-served $P1 $EB lightx2v" || exit $?
run ab "$L/both1757.sh t1757-ab $P2 $E 570 v13,v12" || exit $?
say "both jobs done"
exit 0
