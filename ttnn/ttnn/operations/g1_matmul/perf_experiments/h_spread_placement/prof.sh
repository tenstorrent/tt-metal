#!/bin/bash
# usage: HSP_PLACE=<mode> [G1_MATMUL_KNOBS=...] prof.sh <label> <case id>...
# -> per case: DEVICE KERNEL DURATION [ns] of the g1_matmul op (the longest op of the case) + PCC line
label=$1; shift
T=tests/ttnn/unit_tests/operations/g1_matmul/perf_experiments/h_spread_placement/test_hsp.py
ids=(); for c in "$@"; do ids+=("$T::test_perf[$c]"); done
cd "$(git rev-parse --show-toplevel)"
export G1_MATMUL_PERF_EXPERIMENTS=1
out=$(scripts/run_safe_pytest.sh --profile --no-py-zones -s "${ids[@]}" 2>&1)
csv=$(echo "$out" | grep -o "SAFE_PYTEST: PROFILER CSV: .*" | sed 's/SAFE_PYTEST: PROFILER CSV: //')
echo "$out" | grep -E "HSP_PCC|[0-9]+ (passed|failed)|Error" | tail -12
if [ -z "$csv" ]; then echo "$out" | tail -30; exit 1; fi
python3 - "$csv" "$label" "${HSP_PLACE:-flat}" << 'PY'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
big = [r for r in rows if int(r.get('DEVICE KERNEL DURATION [ns]') or 0) > 1000]
for r in big:
    print(f"RES {sys.argv[2]} place={sys.argv[3]} call={r['GLOBAL CALL COUNT']} device_ns={r['DEVICE KERNEL DURATION [ns]']} "
          f"br={r['DEVICE BRISC KERNEL DURATION [ns]']} nc={r['DEVICE NCRISC KERNEL DURATION [ns]']} cores={r.get('CORE COUNT','')}")
PY
echo "$label place=${HSP_PLACE:-flat} knobs=${G1_MATMUL_KNOBS} $* -> $csv" >> ttnn/ttnn/operations/g1_matmul/perf_experiments/h_spread_placement/runs.log
