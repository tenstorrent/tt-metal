#!/bin/bash
# route_aware_write_split: profile one case of test_ra.py::test_ra_perf, print the g1_matmul op's device ns
# (longest op of the run) and save profile_log_device.csv as zones/<label>.csv for zone maps.
# usage: [G1_RA_TABLE=variant.json] [G1_MATMUL_KNOBS=...] prof.sh <label> <case id>
label=$1; case=$2
cd "$(git rev-parse --show-toplevel)"
D=ttnn/ttnn/operations/g1_matmul/perf_experiments/route_aware_write_split
T=tests/ttnn/unit_tests/operations/g1_matmul/perf_experiments/route_aware_write_split/test_ra.py
out=$(scripts/run_safe_pytest.sh --profile --no-py-zones "$T::test_ra_perf[$case]" 2>&1)
csv=$(echo "$out" | grep -o "SAFE_PYTEST: PROFILER CSV: .*" | sed 's/SAFE_PYTEST: PROFILER CSV: //')
mkdir -p $D/logs; echo "$out" > $D/logs/$label.log
echo "$out" | grep -E "[0-9]+ (passed|failed)|^E  .*(PCC|assert|Error)" | head -5
echo "$out" | grep -o "perf summary.*max=[0-9]*ns" | tail -1
if [ -z "$csv" ]; then echo "NO CSV ($label)"; exit 1; fi
mkdir -p $D/zones
cp "$(dirname "$csv")/profile_log_device.csv" $D/zones/$label.csv 2>/dev/null
python3 - "$csv" "$label" "$case" << 'PY'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
r = max(rows, key=lambda r: int(r['DEVICE KERNEL DURATION [ns]'] or 0))
line = (f"{sys.argv[2]} {sys.argv[3]}: device_ns={r['DEVICE KERNEL DURATION [ns]']} "
        f"br={r['DEVICE BRISC KERNEL DURATION [ns]']} nc={r['DEVICE NCRISC KERNEL DURATION [ns]']}")
print(line)
open("ttnn/ttnn/operations/g1_matmul/perf_experiments/route_aware_write_split/results.log", "a").write(line + "\n")
PY
