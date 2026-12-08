#!/bin/bash
# chain1520.sh: task 1520's device jobs on blx04, one after the other, through chain_job (the job id of each is kept
# in chain1520.state, so a relaunch adopts a job instead of submitting it again). chain1519.sh's form.
# spec-j1 (1344x768 at 5 and 15 s), spec-j2 (768x1344 at 4, 5, 6, 8 s), spec-j3 (768x768 at 4, 8, 10, 15 s),
# spec-j4 (1344x768 at 4, 6, 8 s), in that order. A job that ends with exit 7 (its limit came before its plan was
# kept; kept clips are skipped) is submitted again with the same spec, at most 2 more times a spec; at most 9
# broker jobs in all. A job that ends any other way is not submitted again and the next spec follows.
# Writes chain1520.results (one line per job), chain1520.jN.ok after a job of spec N that ended 0, and, at its
# end, chain1520.done with the worst rc (0: all four plans are kept).
# Launch: ttp detach chain1520 --step none --idle-ok "waits on the blx04 broker" -- bash <this folder>/chain1520.sh
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd); N=chain1520
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M" $D/$N.j1.ok $D/$N.j2.ok $D/$N.j3.ok $D/$N.j4.ok
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=240; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=4
MAXJOBS=9; worst=0; jobs=0
trap 'echo $worst > "$M"' EXIT
note() { grep -qsF " $1 " $D/$N.results || echo "$(date '+%F %T') $*" >> $D/$N.results; }  # once a key
run() {  # run <step name> <spec>: one broker job; sets rc and ex
  rc=0; jobs=$((jobs + 1))
  chain_job $1 $D/blx04-submit.sh $D/$2 || rc=$?
  ex=${CHAIN_JOB_EXIT:-?}
  note $1 "($2): rc $rc job ${CHAIN_JOB_ID:-none} ${CHAIN_JOB_STATUS:-?} exit $ex"
}
for j in 1 2 3 4; do
  rc=1
  for t in 1 2 3; do
    if [ $jobs -ge $MAXJOBS ]; then note $N.j$j.$t "(spec-j$j.txt): not submitted, $MAXJOBS jobs used"; rc=1; break; fi
    run $N.j$j.$t spec-j$j.txt
    [ "$ex" = 7 ] || break
  done
  if [ $rc = 0 ]; then touch $D/$N.j$j.ok; elif [ $rc -gt $worst ]; then worst=$rc; fi
done
exit $worst
