#!/bin/bash
# Task 1980 chain on the project host: bash chain1980.sh [model...]   (check B: one job per model, erosmax then
# old10eros, each through the blx04 broker by blx04-submit.sh, each ending by itself inside 600 s by run1980.sh). A job
# is sent again only if it ended with 7 and saved no latents, at most 3 tries; a failed job never blocks the next one.
set -o pipefail
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
Q=/home/smarton/fasth3/data/t1980; D=$Q/job; TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
CHAIN_SSH=; CHAIN_BOX=blx04; CHAIN_TASK=1980; CHAIN_LOG=$Q/chain.log
CHAIN_SUBMIT_WAIT=30; CHAIN_SUBMIT_TRIES=600
REASON="the ErosMax and old 10Eros files are only on blx04"
export FASTH3_BLX04_REASON="$REASON" FASTH3_BLX04_DUE=09:45 FASTH3_BLX04_TASK=1980
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
saved() { ls $Q/out/$1/ 2>/dev/null | grep -c '^\(lat\|wav\)-.*\.npy$'; }
send() {  # <model>
  local M=$1 ok=6 t
  for t in 1 2 3; do
    local SPEC=$D/job-$M-$t.spec; CHAIN_STATE=$Q/$M.state
    printf '%s\n' "ID=audio-t1980-$M-$t" TASK=t1980 "CONFIG=audio-t1980-$M-$t" TIMEOUT=600 WORKDIR=$Q ENV=$D/env1980.yaml \
      "CMD=bash $D/run1980.sh 570 $M 43" "# blx04 reason: $REASON" "# blx04 due: 09:45" > $SPEC
    chain_job $M.$t $D/blx04-submit.sh $SPEC || true
    echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') $M try $t: job ${CHAIN_JOB_ID:-none} exit ${CHAIN_JOB_EXIT:-none}" | tee -a $Q/chain-steps.log
    ok=${CHAIN_JOB_EXIT:-6}
    $TTP note "t1980: check B job $M (${CHAIN_JOB_ID:-none}) ended at $(now) with rc $ok (try $t): $(saved $M) stage files saved in $Q/out/$M; the authors' decode on CPU follows."
    { [ "$ok" = 7 ] && [ "$(saved $M)" = 0 ]; } || break
  done
  return 0
}
for m in ${@:-erosmax old10eros}; do send $m; done
exit 0
