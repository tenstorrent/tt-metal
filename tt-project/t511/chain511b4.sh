#!/bin/bash
# t511 chain on blx04 (one job at a time through blx04's broker): JIT-fill / standard e2e, then the A/B arms off and on,
# each in its own process. No retries: a failed job stops the chain (only a JIT-fill timeout gets another e2e pass, at most 5).
# Launch: ttp detach chain511b4 -- bash <this>   (relaunch unchanged after a reboot: recorded jobs are adopted)
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd)
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
M=$D/chain511b4.done; rm -f "$M"
CHAIN_STATE=$D/chain511b4.state; CHAIN_LOG=$D/chain511b4.log; CHAIN_SSH=
trap 'echo $? > "$M"' EXIT
bash /home/smarton/fasth3/tt-metal/tt-project/t554/stage554.sh
sha256sum /home/smarton/fasth3/data/ltx25/vae/ltx-2.5-video-vae-conv-bf16.safetensors | tee -a "$CHAIN_LOG" | grep -q '^685b06ee3d9b2039647698fc4ea33175112462fc374e2777312c907897dfce8d '
# Cold LTX-2.5 JIT fill can outlast one 600 s job (job 310: exit 124 still compiling); the cache in
# ~/fasth3/data/t511/jit persists, so up to 5 e2e passes, continuing only on a timeout (exit 124), never on a drop/other failure.
for n in 1 2 3 4 5; do
  rc=0; chain_job e2e.$n bash $D/blx04-submit.sh $D/spec-e2e.txt || rc=$?
  ttp progress report result --key t511-e2e "e2e.$n job $CHAIN_JOB_ID: $CHAIN_JOB_STATUS exit $CHAIN_JOB_EXIT" || true
  [ $rc = 0 ] && break
  { [ "$CHAIN_JOB_STATUS" = timeout ] || [ "$CHAIN_JOB_EXIT" = 124 ]; } || exit 21
  [ $n -lt 5 ] || exit 21
done
for a in off on; do
  rc=0; chain_job $a.1 bash $D/blx04-submit.sh $D/spec-$a.txt || rc=$?
  ttp progress report result --key t511-$a "$a job $CHAIN_JOB_ID: $CHAIN_JOB_STATUS exit $CHAIN_JOB_EXIT" || true
  [ $rc = 0 ] || exit 22
done
