#!/bin/bash
# Usage: run_one.sh <label> [env assignments...]   e.g. run_one.sh base G1MM_PD_SET=OTO_NB_N=2
# Runs test_oto_perf.py once under the profiler, prints "<label> <ns>" and appends it to results.txt.
cd /localdev/avelickov/2026_11_27/1656_avelickov_g1-matmul-ops/clones/g1_minimal_matmul_run1/tt-metal
D=ttnn/ttnn/operations/g1_minimal_matmul/perf_experiments/out_tail_overlap
label=$1; shift
source python_env/bin/activate
log=$D/logs/${label}.log; mkdir -p $D/logs
env "$@" scripts/run_safe_pytest.sh --profile --no-py-zones $D/test_oto_perf.py -s > $log 2>&1
rc=$?
csv=$(grep "SAFE_PYTEST: PROFILER CSV:" $log | awk '{print $NF}')
ns=$(python3 - "$csv" <<'PY'
import csv,sys
try:
    rows=[r for r in csv.DictReader(open(sys.argv[1])) if r.get("DEVICE KERNEL DURATION [ns]")]
    print(" ".join(r["DEVICE KERNEL DURATION [ns]"] for r in rows if "GenericOp" in r.get("OP CODE","") or True))
except Exception as e: print("NA", e)
PY
)
# the profiler's own summary line (robust to a tracy-capture flake after the test passed)
summ=$(grep "Device kernel duration perf summary" $log | tail -1 | sed -E 's/.*min=([0-9]+)ns.*/\1/')
ns="$ns summ=$summ"
plan=$(grep "OTO_PLAN case" $log | tail -1); num=$(grep "^OTO_NUMERICS" $log | tail -1)
echo "$label rc=$rc ns=[$ns] | $* | $plan | $num" | tee -a $D/results.txt
