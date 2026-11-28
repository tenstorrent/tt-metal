#!/bin/bash
# usage: sweep.sh <G1_ASSIGN variant>  -> one line per case: ACC + device us (one run per case)
cd /localdev/avelickov/2026_11_27/1656_avelickov_g1-matmul-ops/clones/g1_linear_run1/tt-metal
source python_env/bin/activate
D=ttnn/ttnn/operations/g1_linear/perf_experiments/late_member_light_units
T=$D/test_assign_bench.py
ids=""
for c in gate_up_l1 in_proj_l1 out_proj_l1 down_l1 qkvg_dram gate_up_dram o_proj_dram down_dram; do ids="$ids $T::test_prefill128[$c]"; done
for c in fp32 bf16; do ids="$ids $T::test_flux_linear_2[$c]"; done
for c in m32_15360x3072 m64_gate_up m256_gate_up; do ids="$ids $T::test_bank_family[$c]"; done
mkdir -p /tmp/lmlu
out=$(G1_ASSIGN="$1" G1_SAVE=/tmp/lmlu/sw_$1 timeout 1800 scripts/run_safe_pytest.sh --run-all --profile --no-py-zones $ids -s --import-mode=prepend 2>&1)
echo "$out" > /tmp/lmlu/sweep_$1.log
csv=$(echo "$out" | grep "PROFILER CSV" | sed 's/.*CSV: //')
echo "$out" | grep -E "^ACC" > /tmp/lmlu/sweep_acc_$1.txt
echo "$out" | grep -E "^PLAN" > /tmp/lmlu/sweep_plan_$1.txt
python3 - "$csv" "$1" <<'PY'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
acc = [l.strip() for l in open(f"/tmp/lmlu/sweep_acc_{sys.argv[2]}.txt")]
plan = [l.strip() for l in open(f"/tmp/lmlu/sweep_plan_{sys.argv[2]}.txt")]
print("rows", len(rows), "acc", len(acc))
for a, p, r in zip(acc, plan, rows):
    print(f"{a:58s} {'bank' if 'bank' in p else 'other':5s} {int(r['DEVICE KERNEL DURATION [ns]'])/1000:.2f}")
PY
echo "$out" | grep -E " passed| failed" | tail -1
