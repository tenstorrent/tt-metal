#!/bin/bash
# usage: VARIANT=... [BATCH=..] [GROUP=..] [G6_DEVICE_ZONES=1] run_one.sh <case>   -> ops_csv summary line
# Retries (max 3) when tracy captured no host op data (port shared with sibling runs).
cd /localdev/pmilojevic/campaign/bh-qb-15/slots/chip3
source python_env/bin/activate
T=ttnn/ttnn/operations/g6_tilize_with_zero_padding/perf_experiments/batched_dest_tilize/test_batched_dest_tilize.py
for attempt in 1 2 3; do
  out=$(LAUNCHES=${LAUNCHES:-3} TRACY_NO_WEB_SERVER=1 scripts/run_safe_pytest.sh --profile --no-py-zones "$T::test_bench[$1]" 2>&1)
  csv=$(echo "$out" | grep "SAFE_PYTEST: PROFILER CSV" | awk '{print $NF}')
  res=$(echo "$out" | grep -E "SAFE_PYTEST_RESULT")
  [ -n "$csv" ] && s=$(python3 .claude/skills/tooling/scripts/ops_csv.py summary "$csv" --op GenericOp --skip-first 1 2>&1)
  if echo "$s" | grep -q GenericOpDevice; then break; fi
  echo "attempt $attempt failed: $res $(echo "$out" | grep -E '^E ' | head -2)"; s=""; sleep 5
done
echo "variant=$VARIANT batch=$BATCH group=$GROUP zones=$G6_DEVICE_ZONES case=$1 csv=$csv"
echo "$s" | grep GenericOpDevice
