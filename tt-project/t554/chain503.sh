#!/bin/bash
# t554-prepared chain for #503 on blx04 (NOT launched by t554). Run stage554.sh first. Launch, once device work is allowed:
#   ttp detach chain503 -- bash /home/smarton/fasth3/tt-metal/tt-project/t554/chain503.sh     (relaunch unchanged after a reboot: recorded jobs are adopted)
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd)
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
M=$D/chain503.done; rm -f "$M"
CHAIN_STATE=${CHAIN_STATE:-$D/chain503.state}; CHAIN_LOG=$D/chain503.log; CHAIN_SSH=
SUB=$D/blx04-submit.sh
trap 'echo $? > "$M"' EXIT
bash $D/stage554.sh
# one A/B pair job (old then new encoder arm); a retry resumes warm (ARM_OK, $R/cache, $R/jit): up to 4 for a cold start (#503)
for t in 1 2 3 4; do chain_job ab.$t $SUB "$D/spec-t503-ab.txt" && break || true; done
[ "$CHAIN_JOB_EXIT" = 0 ]
