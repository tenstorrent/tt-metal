#!/bin/bash
# Usage: run.sh <tag> <variants,comma,sep> [cases,comma,sep] -- one profiled session; prints each op's device kernel
# ns in run order (case outer, variant inner) and copies the device profile log to runs/<tag>.device.csv.
cd "$(dirname "$0")/../../../../../.."
source python_env/bin/activate
E=ttnn/ttnn/operations/g1_minimal_matmul_split/perf_experiments/warm_block_schedule
tag=$1; v=${2:-base}; s=${3:-focus}
for attempt in 1 2; do
  out=$(WBS_PERF=1 WBS_VARIANTS=$v WBS_CASES=$s scripts/run_safe_pytest.sh --run-all --profile --no-py-zones $E/test_warm_block.py --import-mode=prepend -s 2>&1)
  echo "$out" > $E/runs/$tag.log
  echo "$out" | grep -E "PCC=|SAFE_PYTEST_RESULT|AssertionError|Error|tracy-capture exited|passed|failed" | grep -v "^WBS_" | sed 's/GridChoice.*raw_none/raw_none/'
  f=$(echo "$out" | grep "PROFILER CSV:" | sed 's/.*PROFILER CSV: //')
  [ -n "$f" ] && break
  echo "retry (no profiler CSV)"
done
cp generated/profiler/.logs/profile_log_device.csv $E/runs/$tag.device.csv 2>/dev/null
f=${f:-generated/profiler/.logs/cpp_device_perf_report.csv}
python3 - "$f" "$tag" "$v" "$s" <<'PY' | tee -a $E/runs/results.txt
import csv, sys
rows = [r for r in csv.DictReader(open(sys.argv[1])) if r.get("DEVICE KERNEL DURATION [ns]") and float(r["DEVICE KERNEL DURATION [ns]"]) > 20000]
print(sys.argv[2], "variants=" + sys.argv[3], "cases=" + sys.argv[4], [int(float(r["DEVICE KERNEL DURATION [ns]"])) for r in rows])
PY
