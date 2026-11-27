#!/bin/bash
# Usage: run.sh <label> [env assignments...]
#   e.g. run.sh r2_full RG_ZONE=512,5120,8704,8,11,2,25,1,rect G1MM_PD_SET=RAGGED_SUBBLOCK=2
# One profiled session of test_ragged_zone.py (one op call); prints the plan, the PCC (RG_CHECK=1) and
# DEVICE KERNEL DURATION [ns]; appends to results.txt.
cd /localdev/avelickov/2026_11_27/1656_avelickov_g1-matmul-ops/clones/g1_minimal_matmul_run1/tt-metal
E=ttnn/ttnn/operations/g1_minimal_matmul/perf_experiments/ragged_subblock_88core
label=$1; shift
source python_env/bin/activate
mkdir -p $E/logs; log=$E/logs/${label}.log
env "$@" scripts/run_safe_pytest.sh --profile --no-py-zones $E/test_ragged_zone.py -k test_ragged -s > $log 2>&1
csv=$(grep "SAFE_PYTEST: PROFILER CSV:" $log | awk '{print $NF}')
python3 - "$csv" "$log" "$label" "$*" <<'PY' | tee -a $E/results.txt
import csv, sys
csvp, logp, label, envs = sys.argv[1:5]
lines = [l.strip() for l in open(logp) if l.startswith(("RG_PLAN", "RG_WIDTHS", "RG_PCC"))]
try:
    ns = [r["DEVICE KERNEL DURATION [ns]"] for r in csv.DictReader(open(csvp)) if r.get("DEVICE KERNEL DURATION [ns]")]
except Exception as e:
    ns = [f"csv error {e}"]
plan = [l for l in lines if l.startswith("RG_PLAN")][-1:] if lines else []
blk = plan[0].split("blk=")[1] if plan else "?"
grid = plan[0].split("grid=")[1].split(" blk=")[0] if plan else "?"
w = [l for l in lines if l.startswith("RG_WIDTHS")][-1:]
p = [l for l in lines if l.startswith("RG_PCC")][-1:]
print(f"== {label} | {envs}\n   ns={ns} {p} {w}\n   grid={grid}\n   blk={blk}")
PY
grep -E "FAILED|SAFE_PYTEST_RESULT|hang" $log | head -3
