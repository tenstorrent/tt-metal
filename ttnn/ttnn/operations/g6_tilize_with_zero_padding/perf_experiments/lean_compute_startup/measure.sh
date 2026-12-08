#!/bin/bash
# usage: measure.sh <variant> <case> [extra env, e.g. G6_DEVICE_ZONES=1]
# One fresh-cache profiled run; prints the ops_csv summary line (median of launches 2..N).
cd "$(dirname "$0")/../../../../../.." || exit 1
source python_env/bin/activate
X=ttnn/ttnn/operations/g6_tilize_with_zero_padding/perf_experiments/lean_compute_startup
for try in 1 2 3; do
out=$(env LEAN_VARIANT=$1 TRACY_NO_WEB_SERVER=1 "${@:3}" timeout 900 scripts/run_safe_pytest.sh --profile --no-py-zones $X/test_lean_startup.py -k "$2" 2>&1)
echo "$out" | grep -q "SAFE_PYTEST_RESULT: PASS" && break
done
csv=$(echo "$out" | grep "PROFILER CSV:" | tail -1 | sed 's/.*PROFILER CSV: //')
echo "$out" | grep -E "SAFE_PYTEST_RESULT"
echo "VARIANT=$1 CASE=$2 CSV=$csv"
python3 .claude/skills/tooling/scripts/ops_csv.py summary "$csv" --op GenericOp --skip-first 1 | sed -n 2,3p
