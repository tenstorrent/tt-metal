#!/bin/bash
# Usage: run.sh <label> [env assignments...]   e.g. run.sh focus BR_CASES=0 BR_VARIANTS=baseline,m1
# One profiled pytest session of test_bank_runs_paced.py (one op call per test, in order); prints each test's
# BR_RESULT (pcc / rel-RMS) next to its DEVICE KERNEL DURATION [ns] and appends to results.txt.
cd /localdev/avelickov/2026_11_27/1656_avelickov_g1-matmul-ops/clones/g1_minimal_matmul_run1/tt-metal
E=ttnn/ttnn/operations/g1_minimal_matmul/perf_experiments/b_bank_runs_paced
label=$1; shift
source python_env/bin/activate
mkdir -p $E/logs; log=$E/logs/${label}.log
env "$@" timeout 3000 scripts/run_safe_pytest.sh --run-all --profile --no-py-zones $E/test_bank_runs_paced.py -k "test_bank_runs_paced and brc" -s > $log 2>&1
csv=$(grep "PROFILER CSV:" $log | tail -1 | awk '{print $NF}')
python3 - "$csv" "$log" "$label" "$*" <<'PY' | tee -a $E/results.txt
import csv, sys
csvp, logp, label, envs = sys.argv[1:5]
res = [l.strip() for l in open(logp) if l.startswith("BR_RESULT")]
try:
    rows = list(csv.DictReader(open(csvp)))
    ns = [r["DEVICE KERNEL DURATION [ns]"] for r in rows if r.get("OP CODE", "GenericOpDeviceOperation") == "GenericOpDeviceOperation"]
except Exception as e:
    ns = []
print(f"== {label} | {envs} | {len(res)} results, {len(ns)} op rows")
for i, r in enumerate(res):
    print(f"   {r}  ns={ns[i] if i < len(ns) else 'NA'}")
PY
grep -E "FAILED|SAFE_PYTEST_RESULT|hang|[0-9]+ passed|[0-9]+ failed" $log | tail -5
