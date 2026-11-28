#!/bin/bash
# usage: run.sh <G1_ASSIGN variant> "<test id e.g. test_prefill128[gate_up_l1]>" ["<G1_KNOBS>"] -> device ns + acc
cd /localdev/avelickov/2026_11_27/1656_avelickov_g1-matmul-ops/clones/g1_linear_run1/tt-metal
source python_env/bin/activate
D=ttnn/ttnn/operations/g1_linear/perf_experiments/late_member_light_units
T=$D/test_assign_bench.py
mkdir -p /tmp/lmlu
out=$(G1_ORDER=${G1_ORDER:-$D/order_focus_base.txt} G1_ASSIGN="$1" G1_SAVE=/tmp/lmlu/out_$1 G1_KNOBS="$3" timeout 900 scripts/run_safe_pytest.sh --profile --no-py-zones "$T::$2" -s --import-mode=prepend 2>&1)
tag=$(echo "$2" | tr -c 'A-Za-z0-9_\n' '_')
echo "$out" > /tmp/lmlu/last_$1_$tag.log
echo "$out" | grep "^LAYOUT" > /tmp/lmlu/layout_$1_$tag.txt
acc=$(echo "$out" | grep -E "^ACC" | head -1)
csv=$(echo "$out" | grep "PROFILER CSV" | sed 's/.*CSV: //')
ns=$(python3 -c "
import csv
rows=[r for r in csv.DictReader(open('$csv'))]
print(' '.join(r['DEVICE KERNEL DURATION [ns]'] for r in rows))" 2>/dev/null)
echo "RESULT $1 $2 [$3] ns=$ns $acc pass=$(echo "$out" | grep -cE ' passed') $(dirname "$csv")"
