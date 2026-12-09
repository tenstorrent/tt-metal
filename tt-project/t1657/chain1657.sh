#!/usr/bin/env bash
# t1657: the timed A/B on blx04 through its broker. At most 2 jobs.
# Job 1: tree c66a4ba22f62 (arm B), then tree 48f9f6a47a13 (arm A, and arm K if the clock allows).
# Job 2 only if (a) a block of A or B is missing after a job that ended by its own clock (same spec: whole
# blocks are skipped), or (b) A and B are whole, K is not, and A is 0.3 s or more slower than B (A2 and K in
# one process).
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd)
source "${CHAINLIB:-/home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh}"
O=/home/smarton/fasth3/data/t1657/out
M=$D/chain1657.done; rm -f "$M"
CHAIN_STATE=${CHAIN_STATE:-$D/chain1657.state}; CHAIN_LOG=$D/chain1657.log
CHAIN_SSH=   # empty: local (blx04 is the project host)
SUB=$D/blx04-submit.sh
trap 'echo $? > "$M"' EXIT

chain_job ab.1 $SUB "$D/spec-ab.txt"
echo "chain1657: ab.1 job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT" | tee -a "$CHAIN_LOG"
if [ ! -e "$O/block-B.done" ] || [ ! -e "$O/block-A.done" ]; then
  [ "$CHAIN_JOB_EXIT" = 7 ] || { echo "chain1657: ab.1 exit $CHAIN_JOB_EXIT with A or B missing: stop" | tee -a "$CHAIN_LOG"; exit 1; }
  chain_job ab.2 $SUB "$D/spec-ab.txt"
  echo "chain1657: ab.2 job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT" | tee -a "$CHAIN_LOG"
elif [ ! -e "$O/block-K.done" ]; then
  gap=$(python3 - "$O/results.jsonl" <<'PY'
import json, sys
w = {}
for line in open(sys.argv[1]):
    r = json.loads(line)
    if r.get("kind") == "timed":
        w.setdefault(r["arm"], []).append(r["wall_s"])
print("%.3f" % (sum(w["A"]) / len(w["A"]) - sum(w["B"]) / len(w["B"])))
PY
)
  echo "chain1657: A minus B = $gap s" | tee -a "$CHAIN_LOG"
  if python3 -c "import sys; sys.exit(0 if float('$gap') >= 0.3 else 1)"; then
    chain_job k.1 $SUB "$D/spec-k.txt"
    echo "chain1657: k.1 job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT" | tee -a "$CHAIN_LOG"
  fi
fi
[ -e "$O/block-B.done" ] && [ -e "$O/block-A.done" ]
