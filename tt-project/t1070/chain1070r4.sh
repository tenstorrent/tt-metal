#!/bin/bash
# t1070 chain: the 4 s reuse job (spec-reuse4.txt) once the 10 s one (job 799, submitted by hand) has left the
# queue: blx04-submit.sh refuses a second t1070 job until then, and chain_job retries the submit every minute.
# Rerunning it after a reboot resumes: the recorded job is adopted, not resubmitted.
# Launch: ttp detach chain1070r4 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1070/chain1070r4.sh
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd)
source "${CHAINLIB:-/home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh}"
M=$D/chain1070r4.done; rm -f "$M"
CHAIN_STATE=$D/chain1070r4.state; CHAIN_LOG=$D/chain1070r4.log; CHAIN_SSH=
CHAIN_SUBMIT_TRIES=45; CHAIN_SUBMIT_WAIT=60
trap 'echo $? > "$M"' EXIT
chain_job r4.1 $D/blx04-submit.sh "$D/spec-reuse4.txt" || true
echo "[chain1070r4] job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT"
[ -n "$CHAIN_JOB_ID" ]
