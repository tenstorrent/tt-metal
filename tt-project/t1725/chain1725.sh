#!/bin/bash
# Task 1725: the device case on blx04, after the pair chain of task 1722 (one FastH3 job at a time there).
set -o pipefail
D=/home/smarton/fasth3/data/t1722/job; Q=/home/smarton/fasth3/data/t1722
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
M=$Q/chain-devtest.done; rm -f "$M"; CHAIN_STATE=$Q/chain-devtest.state; CHAIN_LOG=$Q/chain-devtest.log; CHAIN_SSH=
CHAIN_BOX=blx04; CHAIN_TASK=1725; CHAIN_SUBMIT_WAIT=120; CHAIN_SUBMIT_TRIES=90
trap 'echo $? > "$M"' EXIT
until [ -e $Q/chain-pair.done ]; do sleep 60; done
for t in 1 2 3; do
  CHAIN_JOB_EXIT=; CHAIN_JOB_ID=
  chain_job devtest.$t $D/blx04-submit.sh $D/job-devtest.spec || true
  echo "devtest.$t: job ${CHAIN_JOB_ID:-none} exit ${CHAIN_JOB_EXIT:-none}"
  [ "${CHAIN_JOB_EXIT:-}" = 7 ] || break
done
[ -s $Q/out/devtest/rows.txt ] && ttp note "ROWS $Q/out/devtest/rows.txt (task 1725 device case, blx04 job ${CHAIN_JOB_ID:-none} exit ${CHAIN_JOB_EXIT:-none}, tree 8a4036214369): $(tr '\n' ' ' < $Q/out/devtest/rows.txt | cut -c1-400)" || true
[ "${CHAIN_JOB_EXIT:-1}" = 0 ]
