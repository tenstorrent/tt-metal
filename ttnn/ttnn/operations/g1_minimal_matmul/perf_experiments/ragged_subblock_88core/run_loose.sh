#!/bin/bash
# Usage: run_loose.sh <label> [env assignments...]   e.g. run_loose.sh r2 RG_LOOSE_ONLY=5,6 G1MM_PD_SET=RAGGED_SUBBLOCK=2 RG_CHECK=1
cd /localdev/avelickov/2026_11_27/1656_avelickov_g1-matmul-ops/clones/g1_minimal_matmul_run1/tt-metal
E=ttnn/ttnn/operations/g1_minimal_matmul/perf_experiments/ragged_subblock_88core
label=$1; shift
source python_env/bin/activate
mkdir -p $E/logs; log=$E/logs/${label}.log
env "$@" scripts/run_safe_pytest.sh --profile --no-py-zones --run-all $E/test_ragged_loose.py -k test_loose_run -s > $log 2>&1
csv=$(grep "SAFE_PYTEST: PROFILER CSV:" $log | awk '{print $NF}')
python3 - "$csv" "$log" "$label" "$*" <<'PY' | tee -a $E/results.txt
import csv, sys
csvp, logp, label, envs = sys.argv[1:5]
lines = [l.strip() for l in open(logp) if l.startswith(("RG_RUN", "RG_PCC"))]
# the precompile collect pass also prints: keep the last occurrence per case
runs, pcc = [], {}
for l in lines:
    if l.startswith("RG_RUN"):
        runs.append(l)
    elif runs:
        pcc[runs[-1]] = l
try:
    ns = [r["DEVICE KERNEL DURATION [ns]"] for r in csv.DictReader(open(csvp)) if r.get("DEVICE KERNEL DURATION [ns]")]
except Exception as e:
    ns = [f"csv error {e}"]
runs = runs[-len(ns):] if ns and len(runs) >= len(ns) else runs
print(f"== {label} | {envs}")
for i, r in enumerate(runs):
    print(f"   ns={ns[i] if i < len(ns) else 'NA'} {pcc.get(r, '')} {r}")
PY
grep -E "FAILED|SAFE_PYTEST_RESULT|hang" $log | head -5
