#!/bin/bash
# Task 1725 on blx04's broker, after chain1725 (one FastH3 job at a time there): the encoder split once more when
# task 1722's split chain ended with no rows (its 60 submit tries can run out at blx04's gate). With rows there it
# does nothing. A job that ends resumable (exit 7) is sent again, at most 3 sends. Rerunning adopts recorded jobs.
# Launch: ttp detach split1725 --idle-ok "waits on the blx04 broker" -- bash /home/smarton/fasth3/data/t1722/job/split1725.sh
set -o pipefail
D=/home/smarton/fasth3/data/t1722/job; Q=/home/smarton/fasth3/data/t1722
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
M=$Q/chain-split2.done; rm -f "$M"; CHAIN_STATE=$Q/chain-split2.state; CHAIN_LOG=$Q/chain-split2.log; CHAIN_SSH=
CHAIN_BOX=blx04; CHAIN_TASK=1725; CHAIN_SUBMIT_WAIT=120; CHAIN_SUBMIT_TRIES=90
trap 'echo $? > "$M"' EXIT
n=0; while [ ! -e $Q/chain-1725.done ] && [ $n -lt 600 ]; do sleep 60; n=$((n+1)); done
[ -s $Q/rows-split-1722.md ] && exit 0
for t in 1 2 3; do
  CHAIN_JOB_EXIT=; CHAIN_JOB_ID=
  chain_job split.$t $D/blx04-submit.sh $D/job-split.spec || true
  echo "split.$t: job ${CHAIN_JOB_ID:-none} exit ${CHAIN_JOB_EXIT:-none}"
  [ "${CHAIN_JOB_EXIT:-}" = 7 ] || break
done
O=$(readlink -f $Q/out/last)
if [ -s "$O/rows.md" ]; then
  cp $O/rows.md $Q/rows-split-1722.md
  ttp note "ROWS $Q/rows-split-1722.md (task 1725 encoder split, blx04 job ${CHAIN_JOB_ID:-none} exit ${CHAIN_JOB_EXIT:-none}, tree 2e1ce1686eb7): $(cut -c1-700 $O/rows.short 2>/dev/null)" || true
  ttp obligation progress o671 "rows written: $Q/rows-split-1722.md (task 1725 encoder split on blx04)" || true
fi
[ "${CHAIN_JOB_EXIT:-1}" = 0 ]
