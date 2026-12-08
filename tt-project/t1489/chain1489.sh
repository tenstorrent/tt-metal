#!/bin/bash
# chain1489.sh <name> <commit> <label> [<test key>]: one blx04 broker job (600 s, preemptable): run1489.sh <commit> <label> 570 [<test key>].
# A job a preempt or a signal ended (exit 7), or that ended with no verdict file, is followed by one more: at most 3.
# Launch: ttp detach <name> --idle-ok "waits on the blx04 broker" -- bash tt-project/t1489/chain1489.sh <name> <commit> <label>
# Rerun unchanged after a reboot: recorded jobs are adopted (chainlib). <name>.done holds the result: 0 = a verdict.
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); N=${1:?name}; SHA=${2:?commit}; LABEL=${3:?label}; K=${4:-}
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "$M"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=1000; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=1
trap 'echo $? > "$M"' EXIT
S=$D/spec-$N.txt; V=/home/smarton/fasth3/data/t1489/out/$LABEL/e2e.json
[ -e $S ] || printf '%s\n' "ID=flash-t1489-$N" TASK=t1489 "CONFIG=flash-t1489-$LABEL" TIMEOUT=600 WORKDIR=/home/smarton/fasth3/data/t1444 \
  ENV=/home/smarton/fasth3/tt-metal/tt-project/t636/env636.yaml "CMD=bash $D/run1489.sh $SHA $LABEL 570${K:+ $K}" > $S
for t in 1 2 3; do
  chain_job $N.$t $D/blx04-submit.sh $S && rc=0 || rc=$?
  [ $rc -le 1 ] || exit $rc
  [ ! -e $V ] || break
done
[ -e $V ]
