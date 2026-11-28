#!/bin/bash
# usage: G1_MATMUL_KNOBS="..." prof.sh <label> <case id>...  -> DEVICE KERNEL DURATION per op (matmul = the >2 us rows)
# The run's profile_log_device.csv stays in its report dir (path logged in runs.log) for zones.py.
label=$1; shift
D=ttnn/ttnn/operations/g1_matmul/perf_experiments/w_injector_rebalance
T=tests/ttnn/unit_tests/operations/g1_matmul/perf_experiments/w_injector_rebalance/test_wi.py
ids=(); for c in "$@"; do ids+=("$T::test_perf[$c]"); done
cd "$(git rev-parse --show-toplevel)"
out=$(scripts/run_safe_pytest.sh --profile --no-py-zones "${ids[@]}" --import-mode=prepend 2>&1)
csv=$(echo "$out" | grep -o "SAFE_PYTEST: PROFILER CSV: .*" | sed 's/SAFE_PYTEST: PROFILER CSV: //')
echo "$out" | grep -E "WI_ACC|passed|failed|^E |^ERROR" | sed 's/Metrics(\(pcc=[0-9.]*\).*/\1/' | tail -8
if [ -z "$csv" ]; then echo "$out" | tail -30; exit 1; fi
python3 - "$csv" "$label" "$*" << 'PY'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
big = [r for r in rows if int(r['DEVICE KERNEL DURATION [ns]'] or 0) > 2000]
for r in big:
    print(f"{sys.argv[2]}: call={r['GLOBAL CALL COUNT']} device_ns={r['DEVICE KERNEL DURATION [ns]']} "
          f"br={r['DEVICE BRISC KERNEL DURATION [ns]']} nc={r['DEVICE NCRISC KERNEL DURATION [ns]']} cases={sys.argv[3]}")
PY
echo "$label [$G1_MATMUL_KNOBS] $* -> $csv" >> $D/runs.log
