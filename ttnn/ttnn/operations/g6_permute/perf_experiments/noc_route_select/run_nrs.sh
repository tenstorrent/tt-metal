#!/usr/bin/env bash
# Usage: run_nrs.sh <shape_id> <v1,v2,...>   one profiled process; prints ns + per-core spread per variant in order
set -u
ROOT=/localdev/pmilojevic/campaign/bh-qb-15/slots/chip1
D=$ROOT/ttnn/ttnn/operations/g6_permute/perf_experiments/noc_route_select
cd "$ROOT"
SHAPE=$1; ORDER=$2
OUT=$(NRS_ORDER=$ORDER timeout 1200 scripts/run_safe_pytest.sh --profile --no-py-zones --run-all \
  "$D/test_nrs_bench.py" -k "$SHAPE" --import-mode=prepend 2>&1)
echo "$OUT" | grep -E "FAILED|Error|SAFE_PYTEST_RESULT" | head -5
CSV=$(echo "$OUT" | grep "SAFE_PYTEST: PROFILER CSV:" | awk '{print $NF}')
[[ -n "$CSV" ]] || { echo "no CSV"; exit 1; }
REP=$(dirname "$CSV")
mkdir -p "$D/logs"; echo "$SHAPE $ORDER $REP" >> "$D/logs/runs.txt"
python3 "$D/spread.py" "$REP" ${ORDER//,/ }
