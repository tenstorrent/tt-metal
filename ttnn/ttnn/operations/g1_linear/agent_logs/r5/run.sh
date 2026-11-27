#!/bin/bash
# usage: run.sh <test node id suffix e.g. "test_prefill128[gate_up_l1]"> "<G1_KNOBS>"  -> prints device ns + acc
cd /localdev/avelickov/2026_11_27/1656_avelickov_g1-matmul-ops/clones/g1_linear_run1/tt-metal
source python_env/bin/activate
T=${3:-tests/ttnn/unit_tests/operations/g1_linear/test_g1_linear_r3_bench.py}
out=$(G1_KNOBS="$2" timeout 900 scripts/run_safe_pytest.sh --profile --no-py-zones "$T::$1" -s 2>&1)
acc=$(echo "$out" | grep -E "^ACC" | head -1)
csv=$(echo "$out" | grep "PROFILER CSV" | sed 's/.*CSV: //')
ns=$(python3 -c "
import csv
rows=[r for r in csv.DictReader(open('$csv'))]
print(' '.join(r['DEVICE KERNEL DURATION [ns]'] for r in rows))" 2>/dev/null)
echo "RESULT $1 [$2] ns=$ns $acc $(echo "$out" | grep -cE ' passed') $(dirname $csv)"
