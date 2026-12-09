#!/bin/bash
# chain1552.sh: task 1552's jobs on the device box, one after the other, through chain_job (the job id of each is kept
# in chain1552.state, so a relaunch adopts a job instead of submitting it again). chain1519.sh's form.
# Arguments: a tag (the chain is chain1552<tag>) and the spec numbers to run in order (spec-jN.txt). A job that ends with exit 7 (its limit came before its plan was
# kept; kept clips are skipped) is submitted again with the same spec, at most 2 more times a spec; at most 9
# broker jobs in all. A job that ends any other way is not submitted again and the next spec follows.
# Writes chain1552.results (one line per job), chain1552.jN.ok after a job of spec N that ended 0, and, at its
# end, chain1552<tag>.done with the worst rc (0: every plan is kept).
# Launch: ttp detach chain1552<tag> --step none --idle-ok "waits on the device broker" -- bash <this folder>/chain1552.sh <tag> <N>...
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd); TAG=${1:?tag}; shift; [ $# -ge 1 ] || { echo "no spec numbers"; exit 2; }; N=chain1552$TAG
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"; for j in "$@"; do rm -f $D/$N.j$j.ok; done
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=240; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=$#
MAXJOBS=9; worst=0; jobs=0
trap 'echo $worst > "$M"' EXIT
record_once() { grep -qsF " $1 " $D/$N.results || echo "$(date '+%F %T') $*" >> $D/$N.results; }  # once a key
run_chain_job() {  # run_chain_job <step name> <spec>: one broker job; sets rc and ex
  rc=0; jobs=$((jobs + 1))
  chain_job $1 $D/blx04-submit.sh $D/$2 || rc=$?
  ex=${CHAIN_JOB_EXIT:-?}
  record_once $1 "($2): rc $rc job ${CHAIN_JOB_ID:-none} ${CHAIN_JOB_STATUS:-?} exit $ex"
}
for j in "$@"; do
  rc=1
  for t in 1 2 3; do
    if [ $jobs -ge $MAXJOBS ]; then record_once $N.j$j.$t "(spec-j$j.txt): not submitted, $MAXJOBS jobs used"; rc=1; break; fi
    run_chain_job $N.j$j.$t spec-j$j.txt
    [ "$ex" = 7 ] || break
  done
  if [ $rc = 0 ]; then touch $D/$N.j$j.ok; elif [ $rc -gt $worst ]; then worst=$rc; fi
done
exit $worst
