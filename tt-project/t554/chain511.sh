#!/bin/bash
# t554-prepared chain for #511 on blx04 (NOT launched by t554). Run stage554.sh first. Launch, once device work is allowed:
#   ttp detach chain511 -- bash /home/smarton/fasth3/tt-metal/tt-project/t554/chain511.sh     (relaunch unchanged after a reboot: recorded jobs are adopted)
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd)
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
M=$D/chain511.done; rm -f "$M"
CHAIN_STATE=${CHAIN_STATE:-$D/chain511.state}; CHAIN_LOG=$D/chain511.log; CHAIN_SSH=
SUB=$D/blx04-submit.sh
trap 'echo $? > "$M"' EXIT
bash $D/stage554.sh
# A/B pair first (off vs LTX25_S2_ANCESTRAL=1, SEED=0); the pre-push standard e2e only after the A/B is judged
MODE=${1:-ab}
for t in 1 2; do chain_job $MODE.$t $SUB "$D/spec-t511-$MODE.txt" && break || true; done
[ "$CHAIN_JOB_EXIT" = 0 ]
