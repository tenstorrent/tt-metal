#!/bin/bash
# Usage: run.sh <label> [env assignments...]   e.g. run.sh focus BR_CASES=0 BR_VARIANTS=baseline,a_rw
# One profiled pytest session of test_bank_runs.py::test_bank_runs (one op call per test, in order); prints each
# test's BR_RESULT (pcc / rel-RMS) next to its DEVICE KERNEL DURATION [ns] and appends to results.txt.
cd /localdev/avelickov/2026_11_27/1656_avelickov_g1-matmul-ops/clones/g1_minimal_matmul_run1/tt-metal
E=ttnn/ttnn/operations/g1_minimal_matmul/perf_experiments/b_bank_run_reads
label=$1; shift
source python_env/bin/activate
mkdir -p $E/logs; log=$E/logs/${label}.log
env "$@" scripts/run_safe_pytest.sh --profile --no-py-zones $E/test_bank_runs.py -k brc -s > $log 2>&1
rc=$?
csv=$(grep "SAFE_PYTEST: PROFILER CSV:" $log | awk '{print $NF}')
python3 - "$csv" "$log" "$label" "$*" <<'PY' | tee -a $E/results.txt
import csv, re, sys
csvp, logp, label, envs = sys.argv[1:5]
res = [l.strip() for l in open(logp) if l.startswith("BR_RESULT")]
try:
    ns = [r["DEVICE KERNEL DURATION [ns]"] for r in csv.DictReader(open(csvp)) if r.get("DEVICE KERNEL DURATION [ns]")]
except Exception as e:
    ns = []
print(f"== {label} | {envs} | {len(res)} results, {len(ns)} csv rows")
for i, r in enumerate(res):
    print(f"   {r}  ns={ns[i] if i < len(ns) else 'NA'}")
PY
grep -E "FAILED|Error|SAFE_PYTEST_RESULT|hang" $log | head -5
