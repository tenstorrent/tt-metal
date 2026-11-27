#!/bin/bash
# usage: family.sh "<G1_KNOBS>"  -> one line per case: id ns
cd /localdev/avelickov/2026_11_27/1656_avelickov_g1-matmul-ops/clones/g1_linear_run1/tt-metal
source python_env/bin/activate
T=tests/ttnn/unit_tests/operations/g1_linear/test_g1_linear_r3_bench.py
ids=""
for c in gate_up_l1 in_proj_l1 out_proj_l1 down_l1 qkvg_dram gate_up_dram o_proj_dram down_dram; do ids="$ids $T::test_prefill128[$c]"; done
for c in fp32 bf16; do ids="$ids $T::test_flux_linear_2[$c]"; done
for c in m32_15360x3072 m64_gate_up m256_gate_up m256_6144x9216_bf8 m512_gate_up; do ids="$ids $T::test_bank_family[$c]"; done
out=$(G1_KNOBS="$1" timeout 1800 scripts/run_safe_pytest.sh --run-all --profile --no-py-zones $ids -s 2>&1)
csv=$(echo "$out" | grep "PROFILER CSV" | sed 's/.*CSV: //')
echo "$out" | grep -E "^ACC" > /tmp/r5_acc.txt
python3 - "$csv" <<'PY'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
acc = [l.strip() for l in open("/tmp/r5_acc.txt")][-len(rows):]
ns = [r['DEVICE KERNEL DURATION [ns]'] for r in rows]
print("rows", len(rows), "acc", len(acc))
for a, n in zip(acc, ns): print(f"{a:60s} {int(n)/1000:.1f}")
PY
echo "$out" | grep -E " passed| failed" | tail -1
