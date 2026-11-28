#!/bin/bash
# usage: [G1_MATMUL_KNOBS="..."] [SAVE_LOG=name] prof.sh <label> <case id>...  -> DEVICE KERNEL DURATION of each op
# (the matmul is the longest row). SAVE_LOG copies the device zone log to zones/<name>.csv for zones.py.
label=$1; shift
T=tests/ttnn/unit_tests/operations/g1_matmul/perf_experiments/h_write_head_ramp/test_hwr.py
ids=(); for c in "$@"; do ids+=("$T::test_perf[$c]"); done
cd "$(git rev-parse --show-toplevel)"
E=ttnn/ttnn/operations/g1_matmul/perf_experiments/h_write_head_ramp
out=$(G1_MATMUL_PERF_EXPERIMENTS=1 scripts/run_safe_pytest.sh --profile --no-py-zones "${ids[@]}" 2>&1)
csv=$(echo "$out" | grep -o "SAFE_PYTEST: PROFILER CSV: .*" | sed 's/SAFE_PYTEST: PROFILER CSV: //')
echo "$out" | grep -E "passed|failed|error" | tail -2
if [ -z "$csv" ]; then echo "$out" | tail -40; exit 1; fi
python3 - "$csv" "$label" "$*" "${G1_MATMUL_KNOBS}" << 'PY' | tee -a $E/runs.log
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
big = [r for r in rows if int(r['DEVICE KERNEL DURATION [ns]'] or 0) > 2000]
for r in big:
    print(f"{sys.argv[2]}: device_ns={r['DEVICE KERNEL DURATION [ns]']} br={r['DEVICE BRISC KERNEL DURATION [ns]']} "
          f"nc={r['DEVICE NCRISC KERNEL DURATION [ns]']} cases={sys.argv[3]} knobs=[{sys.argv[4]}]")
PY
if [ -n "$SAVE_LOG" ]; then mkdir -p $E/zones; cp generated/profiler/.logs/profile_log_device.csv $E/zones/$SAVE_LOG.csv; fi
