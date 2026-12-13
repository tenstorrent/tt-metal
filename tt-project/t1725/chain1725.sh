#!/bin/bash
# Task 1725 on blx04's broker, after the pair chain of task 1722 (one FastH3 job at a time there): the device case
# on the head's tree, then the served-order pair (base tree, head tree: traces captured on a clip without sound,
# then the first soundtrack, then the twin), then the base-against-head rows of both pairs with a ROWS note each.
# A job that ends resumable (exit 7) is sent again, at most 3 sends. Rerunning adopts recorded jobs.
# Launch: ttp detach chain1725 --idle-ok "waits on the blx04 broker" -- bash /home/smarton/fasth3/data/t1722/job/chain1725.sh
set -o pipefail
D=/home/smarton/fasth3/data/t1722/job; Q=/home/smarton/fasth3/data/t1722
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; CPU=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-cpu
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
M=$Q/chain-1725.done; rm -f "$M"; CHAIN_STATE=$Q/chain-1725.state; CHAIN_LOG=$Q/chain-1725.log; CHAIN_SSH=
CHAIN_BOX=blx04; CHAIN_TASK=1725; CHAIN_SUBMIT_WAIT=120; CHAIN_SUBMIT_TRIES=90
trap 'echo $? > "$M"' EXIT
n=0; while [ ! -e $Q/chain-pair.done ] && [ $n -lt 360 ]; do sleep 60; n=$((n+1)); done
bad=0
send() {  # <name> <spec>
  local t
  for t in 1 2 3; do
    CHAIN_JOB_EXIT=; CHAIN_JOB_ID=
    chain_job $1.$t $D/blx04-submit.sh $2 || true
    echo "$1.$t: job ${CHAIN_JOB_ID:-none} exit ${CHAIN_JOB_EXIT:-none}"
    [ "${CHAIN_JOB_EXIT:-}" = 7 ] || break
  done
  [ "${CHAIN_JOB_EXIT:-1}" = 0 ] || bad=1
}
rows() {  # <run id> <base arm> <head arm>: the base-against-head rows of a run folder, and their ROWS note
  [ -s $Q/out/$1/$2/results.jsonl ] && [ -s $Q/out/$1/$3/results.jsonl ] || return 0
  $CPU $PY $D/rows1725.py $Q/out/$1 $2 $3 > /dev/null 2>&1 || true
  [ -s $Q/out/$1/rows1725-$3.md ] || return 0
  cp $Q/out/$1/rows1725-$3.md $Q/rows1725-$1-$3.md
  ttp note "ROWS $Q/rows1725-$1-$3.md (task 1725, $1: $2 against $3 on blx04): $(grep -v '^|---' $Q/rows1725-$1-$3.md | tr '\n' ' ' | cut -c1-900)" || true
  ttp obligation progress o671 "rows written: $Q/rows1725-$1-$3.md (task 1725, $1: $2 against $3 on blx04)" || true
}
rows pair1 base cut; rows pair1 base cut14
send devtest $D/job-devtest.spec
[ -s $Q/out/devtest/rows.txt ] && ttp note "ROWS $Q/out/devtest/rows.txt (task 1725 device case, blx04 job ${CHAIN_JOB_ID:-none} exit ${CHAIN_JOB_EXIT:-none}, tree 8a4036214369): $(tr '\n' ' ' < $Q/out/devtest/rows.txt | cut -c1-400)" || true
send srv-base $D/job-srv-base.spec
send srv-cut $D/job-srv-cut.spec
rows srv1 base cut
exit $bad
