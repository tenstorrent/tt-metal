#!/bin/bash
# Task 1722 chain on blx04's broker: the encoder-only split job, sent again while it ends resumable (exit 7), then a
# ROWS note. A refused submit (another FastH3 job runs or waits) is tried again every 2 minutes. Rerunning adopts recorded jobs.
# Launch: ttp detach chain1722 --idle-ok "waits on the blx04 broker" -- bash /home/smarton/fasth3/data/t1722/job/chain1722.sh
set -o pipefail
D=/home/smarton/fasth3/data/t1722/job; Q=/home/smarton/fasth3/data/t1722
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
M=$Q/chain-split.done; rm -f "$M"; CHAIN_STATE=$Q/chain-split.state; CHAIN_LOG=$Q/chain-split.log; CHAIN_SSH=
CHAIN_BOX=blx04; CHAIN_TASK=1722; CHAIN_SUBMIT_WAIT=120; CHAIN_SUBMIT_TRIES=60
trap 'echo $? > "$M"' EXIT
for t in 1 2 3; do
  CHAIN_JOB_EXIT=; CHAIN_JOB_ID=
  chain_job split.$t $D/blx04-submit.sh $D/job-split.spec || true
  echo "split.$t: job ${CHAIN_JOB_ID:-none} exit ${CHAIN_JOB_EXIT:-none}"
  [ "${CHAIN_JOB_EXIT:-}" = 7 ] || break
done
O=$(readlink -f $Q/out/last)
if [ -s "$O/rows.md" ]; then
  cp $O/rows.md $Q/rows-split-1722.md
  ttp note "ROWS $Q/rows-split-1722.md (task 1722 encoder split, blx04 job ${CHAIN_JOB_ID:-none} exit ${CHAIN_JOB_EXIT:-none}, tree 2e1ce1686eb7): $(cut -c1-700 $O/rows.short 2>/dev/null)" || true
fi
[ "${CHAIN_JOB_EXIT:-1}" = 0 ]
