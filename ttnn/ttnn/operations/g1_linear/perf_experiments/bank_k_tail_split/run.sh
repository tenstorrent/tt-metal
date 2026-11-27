#!/bin/bash
# usage: run.sh <variant base|cand> "<test id e.g. test_prefill128[gate_up_l1]>" "<G1_KNOBS>" -> device ns + acc
cd /localdev/avelickov/2026_11_27/1656_avelickov_g1-matmul-ops/clones/g1_linear_run1/tt-metal
source python_env/bin/activate
T=ttnn/ttnn/operations/g1_linear/perf_experiments/bank_k_tail_split/test_bench.py
out=$(G1_VARIANT="$1" G1_KNOBS="$3" timeout 900 scripts/run_safe_pytest.sh --profile --no-py-zones "$T::$2" -s --import-mode=prepend 2>&1)
echo "$out" > /tmp/bkts_last_$1.log
acc=$(echo "$out" | grep -E "^ACC" | head -1)
csv=$(echo "$out" | grep "PROFILER CSV" | sed 's/.*CSV: //')
ns=$(python3 -c "
import csv
rows=[r for r in csv.DictReader(open('$csv'))]
print(' '.join(r['DEVICE KERNEL DURATION [ns]'] for r in rows))" 2>/dev/null)
echo "RESULT $1 $2 [$3] ns=$ns $acc pass=$(echo "$out" | grep -cE ' passed') $(dirname "$csv")"
