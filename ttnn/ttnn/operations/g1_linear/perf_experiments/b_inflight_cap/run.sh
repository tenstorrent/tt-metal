#!/bin/bash
# usage: run.sh "<test id e.g. test_prefill128[gate_up_l1]>" "<G1_KNOBS>"  -> device ns of the op + ACC line + profiler dir
cd /localdev/avelickov/2026_11_27/1656_avelickov_g1-matmul-ops/clones/g1_linear_run1/tt-metal
source python_env/bin/activate
T=ttnn/ttnn/operations/g1_linear/perf_experiments/b_inflight_cap/test_fork_bench.py
out=$(G1_SAVE="$3" G1_KNOBS="$2" timeout 900 scripts/run_safe_pytest.sh --profile --no-py-zones "$T::$1" -s --import-mode=prepend 2>&1)
acc=$(echo "$out" | grep -E "^ACC|^PLAN" | tr "\n" " " | cut -c1-260)
csv=$(echo "$out" | grep "PROFILER CSV" | sed 's/.*CSV: //')
ns=$(python3 -c "
import csv
rows=[r for r in csv.DictReader(open('$csv'))]
print(' '.join(r['DEVICE KERNEL DURATION [ns]'] for r in rows))" 2>/dev/null)
echo "RESULT $1 [$2] ns=$ns $acc passed=$(echo "$out" | grep -cE ' passed') $(dirname $csv 2>/dev/null)"
[ -z "$ns" ] && echo "$out" | grep -iE "error|fail|hang|timeout|triage|exit" | grep -v "profiler_analysis" | tail -15
