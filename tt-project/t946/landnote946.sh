#!/bin/bash
# landnote946.sh MARKER: when this task's detached push ends, post the `landed:` note at once (model-free).
M=$1; T=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp; rc=1
for i in $(seq 1 240); do
  rc=0; $T push --result "$M" --pushed > /dev/null 2>&1 || rc=$?
  [ $rc = 1 ] || break
  sleep 30
done
if [ $rc = 0 ]; then
  sha=$(python3 -I -c 'import json, sys; print(json.load(open(sys.argv[1])).get("sha", ""))' "$M")
  $T note "landed: $sha on ltx-rt: switch H3_SOL_POOLED (default on; H3_SOL_POOLED=0 runs Sol-Attn on its kept blocks only, without the pooled term). No default changes; tests and docstrings only since blx04 job 952's device pass"
else
  $T note "push of the H3_SOL_POOLED switch ended without landing (rc $rc): the next wake of #946 reads $M"
fi
