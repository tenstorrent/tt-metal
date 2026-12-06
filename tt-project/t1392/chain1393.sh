#!/bin/bash
# Task #1393: the resubmit of arm AU after blx04 job 212 (chain1392b.sh's au.1) was cut at 80% of the weight
# conversion. Same spec, state and log files; new keys au.2 and au.3, so job 212 is not adopted again.
# At most 2 jobs here (3 for part B in all). au.3 is submitted only when au.2 ended resumable (exit 7) with no clip
# kept AND either the weight cache is now written or a signal stopped the job: with a clip kept, the table is read
# first (RULE-AUTHOR's end condition: A1 not met at any frame means no further job).
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd)
source "${CHAINLIB:-/home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh}"
N=au; M=$D/$N.done; rm -f "$M"; O=/home/smarton/fasth3/data/t1392/out/$N
LEAF=/home/smarton/fasth3/data/t1392/dit_cache-au/minimax-h3/transformer_resident_adaln_minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16_97b775707bb5_x0.75_mysticV5_4168917daeb6_x1.0/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=1000; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=1
SUB="bash $D/blx04-submit.sh"
trap 'echo $? > "$M"' EXIT
for k in 2 3; do
  chain_job $N.$k $SUB "$D/spec-$N.txt" < /dev/null || true
  [ "$CHAIN_JOB_EXIT" = 7 ] || break
  [ -z "$(ls $O/*.yuv 2>/dev/null | head -1)" ] || break
  [ -e "$LEAF" ] || grep -q '^signal:' $O/stopped 2>/dev/null || tail -3 $O/run.last.log 2>/dev/null | grep -q 'rc 143' || break
done
[ "$CHAIN_JOB_EXIT" = 0 ]
