#!/bin/bash
# Task 1722 pair chain on blx04's broker, one arm a job ('cross-job, same box'): base (2e1ce1686eb7), cut (my head), cut14 (cut 1's
# tree 941156b2a75e plus my change). It starts after the split chain has ended (its marker), so the split job goes first. An arm that
# ends resumable (exit 7) is sent once more. After each arm: rows and a ROWS note. Rerunning adopts recorded jobs.
# Launch: ttp detach pair1722 --idle-ok "waits on the blx04 broker" -- bash /home/smarton/fasth3/data/t1722/job/pair1722.sh
set -o pipefail
D=/home/smarton/fasth3/data/t1722/job; Q=/home/smarton/fasth3/data/t1722; R=pair1
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
M=$Q/chain-pair.done; rm -f "$M"; CHAIN_STATE=$Q/chain-pair.state; CHAIN_LOG=$Q/chain-pair.log; CHAIN_SSH=
CHAIN_BOX=blx04; CHAIN_TASK=1722; CHAIN_SUBMIT_WAIT=120; CHAIN_SUBMIT_TRIES=90
trap 'echo $? > "$M"' EXIT
n=0; while [ ! -e $Q/chain-split.done ] && [ $n -lt 240 ]; do sleep 60; n=$((n+1)); done
bad=0
for a in base cut cut14; do
  for t in 1 2; do
    CHAIN_JOB_EXIT=; CHAIN_JOB_ID=
    chain_job $a.$t $D/blx04-submit.sh $D/job-$a.spec || true
    echo "$a.$t: job ${CHAIN_JOB_ID:-none} exit ${CHAIN_JOB_EXIT:-none}"
    [ "${CHAIN_JOB_EXIT:-}" = 7 ] || break
  done
  [ "${CHAIN_JOB_EXIT:-1}" = 0 ] || bad=1
  python3 $D/rows1722b.py $Q/out/$R > /dev/null 2>&1 || true
  if [ -s $Q/out/$R/rows.md ]; then
    cp $Q/out/$R/rows.md $Q/rows-pair-1722.md
    ttp note "ROWS $Q/rows-pair-1722.md (task 1722 pair, arm $a, blx04 job ${CHAIN_JOB_ID:-none} exit ${CHAIN_JOB_EXIT:-none}): $(cut -c1-700 $Q/out/$R/rows.short 2>/dev/null)" || true
  fi
done
exit $bad
