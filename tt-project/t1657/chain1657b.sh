#!/usr/bin/env bash
# t1657: the job with the serving callbacks, on blx04 through its broker, once the freeze is over. At most 2 jobs (the
# task's cap is three and job 485 was the first): cb.1, and cb.2 only when cb.1 ended by its own clock (exit 7) with
# blocks missing (same spec: whole blocks are skipped). Then judge1657b.py checks the twins, prints the table and
# applies RULE-cb.md; its FIRST: line goes out as a note.
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd)
source "${CHAINLIB:-/home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh}"
O=/home/smarton/fasth3/data/t1657/out2
M=$D/chain1657b.done; rm -f "$M"
CHAIN_STATE=${CHAIN_STATE:-$D/chain1657b.state}; CHAIN_LOG=$D/chain1657b.log
CHAIN_SSH=   # empty: local (blx04 is the project host)
SUB=$D/blx04-submit.sh
# device-lint asks why this job goes to blx04 and not to a lane (correction #4346).
export FASTH3_BLX04_REASON=${FASTH3_BLX04_REASON:-"ErosMax's weights, leaves and the builds of both trees exist only on the project host (40 GB at under 2 MB/s to a Beanfield box; f201 busy)."}
trap 'echo $? > "$M"' EXIT

chain_job cb.1 $SUB "$D/spec-cb.txt"
echo "chain1657b: cb.1 job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT" | tee -a "$CHAIN_LOG"
if [ ! -e "$O/done-K-S7-S9-T7" ]; then
  [ "$CHAIN_JOB_EXIT" = 7 ] || { echo "chain1657b: cb.1 exit $CHAIN_JOB_EXIT with blocks missing: stop" | tee -a "$CHAIN_LOG"; exit 1; }
  chain_job cb.2 $SUB "$D/spec-cb.txt"
  echo "chain1657b: cb.2 job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT" | tee -a "$CHAIN_LOG"
fi
[ -e "$O/done-K-S7-S9-T7" ]
# the rule is the one committed before the job (coordinator, 12:07 EST 12-09: never rewritten)
git -C /home/smarton/fasth3/tt-metal diff --quiet f45b9449f667 -- tt-project/t1657/RULE-cb.md
/home/smarton/fasth3/tt-metal/python_env/bin/python "$D/judge1657b.py" | tee "$D/judge1657b.out"
first=$(grep -m1 '^FIRST:' "$D/judge1657b.out" || true)
[ -z "$first" ] || ttp note "$first" || true
