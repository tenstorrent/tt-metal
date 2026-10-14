#!/bin/bash
# t498 chain (g15blx02, local broker): arm old then arm new, one job each, a drop gets one rerun. Rerun after a reboot adopts.
# Waits for the copy of the new encoder (sha check) before submitting anything.
# Launch: ttp detach chain498 -- bash /home/smarton/fasth3/tt-metal/tt-project/t498/chain498.sh
set -eo pipefail
D=/home/smarton/fasth3/tt-metal/tt-project/t498
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
M=$D/chain498.done; rm -f "$M"
CHAIN_STATE=$D/chain498.state; CHAIN_LOG=$D/chain498.log; CHAIN_SSH=""
trap 'echo $? > "$M"' EXIT
NEW=/home/smarton/fasth3/data/t498/text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors
if ! grep -q ef7243612fdae7a75cb4d5cee9433e81380675fb6c213bd98ae74a9cd16561d1 $D/new.sha256 2>/dev/null; then
  for _ in $(seq 60); do [ -e $NEW ] && break; sleep 30; done
  sha256sum $NEW > $D/new.sha256; echo "sha: $(cat $D/new.sha256)" >> $CHAIN_LOG
  grep -q ef7243612fdae7a75cb4d5cee9433e81380675fb6c213bd98ae74a9cd16561d1 $D/new.sha256 || { echo "[t498] sha mismatch" >> $CHAIN_LOG; exit 7; }
fi
for arm in old new; do
  for t in 1 2 3; do  # old.1 was lost to a missing-library env bug (job 656)
    for _ in $(seq 120); do timeout 120 fasth3-box-health g15blx02 >> $CHAIN_LOG 2>&1 && break; sleep 60; done
    chain_job $arm.$t tt-device-mcp run-bg -w $D -e $D/env498.yaml -t 600 "bash $D/run498.sh $arm" && break || true
    cp $D/out_$arm/run.log $D/run_${arm}_try$t.log 2>/dev/null || true
    grep -qE 'T498_EXIT=(3|5|6)$' $D/out_$arm/run.log 2>/dev/null && break  # our guard: no retry (a cold-JIT timeout gets one warm rerun)
  done
  [ "$CHAIN_JOB_EXIT" = 0 ]
done
