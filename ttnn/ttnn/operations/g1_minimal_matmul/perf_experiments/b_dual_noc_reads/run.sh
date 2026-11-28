#!/bin/bash
# Usage: run.sh <label> [env assignments...]   e.g. run.sh focus DN_CASES=0 DN_VARIANTS=baseline,row12
# One profiled pytest session of test_dual_noc.py (one op call per test, in order); prints each test's DN_RESULT
# (pcc / rel-RMS / output hash) next to its DEVICE KERNEL DURATION [ns] and appends to results.txt.
cd /localdev/avelickov/2026_11_27/1656_avelickov_g1-matmul-ops/clones/g1_minimal_matmul_run1/tt-metal
E=ttnn/ttnn/operations/g1_minimal_matmul/perf_experiments/b_dual_noc_reads
label=$1; shift
source python_env/bin/activate
mkdir -p $E/logs; log=$E/logs/${label}.log
env "$@" timeout 2400 scripts/run_safe_pytest.sh --run-all --profile --no-py-zones $E/test_dual_noc.py -k dnc -s > $log 2>&1
csv=$(grep "SAFE_PYTEST: PROFILER CSV:" $log | awk '{print $NF}')
python3 - "$csv" "$log" "$label" "$*" <<'PY' | tee -a $E/results.txt
import csv, sys
csvp, logp, label, envs = sys.argv[1:5]
res = [l.strip() for l in open(logp) if l.startswith("DN_RESULT")]
try:
    rows = [r for r in csv.DictReader(open(csvp)) if r.get("DEVICE KERNEL DURATION [ns]")]
    ns = [r["DEVICE KERNEL DURATION [ns]"] for r in rows]
    cores = [r.get("CORE COUNT", "") for r in rows]
except Exception:
    ns, cores = [], []
print(f"== {label} | {envs} | {len(res)} results, {len(ns)} csv rows")
for i, r in enumerate(res):
    print(f"   {r}  ns={ns[i] if i < len(ns) else 'NA'} cores={cores[i] if i < len(cores) else 'NA'}")
PY
grep -E "FAILED|Error|SAFE_PYTEST_RESULT|hang|triage" $log | head -8
