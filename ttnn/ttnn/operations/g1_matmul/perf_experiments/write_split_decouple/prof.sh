#!/bin/bash
# usage: G1_MATMUL_KNOBS="..." prof.sh <label> <case id>...   -> DEVICE KERNEL DURATION of each op (matmul = longest)
label=$1; shift
T=tests/ttnn/unit_tests/operations/g1_matmul/perf_experiments/write_split_decouple/test_wsd.py
ids=(); for c in "$@"; do ids+=("$T::test_perf[$c]"); done
cd "$(git rev-parse --show-toplevel)"
out=$(scripts/run_safe_pytest.sh --profile --no-py-zones "${ids[@]}" 2>&1)
csv=$(echo "$out" | grep -o "SAFE_PYTEST: PROFILER CSV: .*" | sed 's/SAFE_PYTEST: PROFILER CSV: //')
echo "$out" | grep -E "passed|failed|error" | tail -2
if [ -z "$csv" ]; then echo "$out" | tail -30; exit 1; fi
python3 - "$csv" "$label" "$*" << 'PY'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
big = [r for r in rows if int(r['DEVICE KERNEL DURATION [ns]'] or 0) > 2000]
for r in big:
    print(f"{sys.argv[2]}: call={r['GLOBAL CALL COUNT']} device_ns={r['DEVICE KERNEL DURATION [ns]']} "
          f"br={r['DEVICE BRISC KERNEL DURATION [ns]']} nc={r['DEVICE NCRISC KERNEL DURATION [ns]']} cases={sys.argv[3]}")
PY
echo "$label $* -> $csv" >> ttnn/ttnn/operations/g1_matmul/perf_experiments/write_split_decouple/runs.log
