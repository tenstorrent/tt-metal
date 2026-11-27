#!/bin/bash
# Usage: run.sh <tag> [variants] [shapes] -- one profiled run per (shape, variant); copies the device zone log and
# appends each op's DEVICE KERNEL DURATION [ns] (parametrization order: variants outer, shapes inner) to runs/results.txt.
cd "$(dirname "$0")/../../../../../.."
source python_env/bin/activate
E=ttnn/ttnn/operations/g1_minimal_matmul_split/perf_experiments/final_drain
tag=$1; v=${2:-base}; s=${3:-focus}
for attempt in 1 2; do
  out=$(FD_VARIANTS=$v FD_SHAPES=$s scripts/run_safe_pytest.sh --profile --no-py-zones $E/test_final_drain.py --import-mode=prepend 2>&1)
  echo "$out" | grep -E "^FD |SAFE_PYTEST_RESULT|AssertionError|Error|tracy-capture exited|passed|failed" | sort -u | head -30
  if echo "$out" | grep -q "SAFE_PYTEST_RESULT.*\(PASS\|pass\)\|passed"; then break; fi
  if echo "$out" | grep -q "tracy-capture exited with code 3"; then echo "retry tracy"; continue; fi
  break
done
cp generated/profiler/.logs/profile_log_device.csv $E/runs/$tag.csv 2>/dev/null
f=generated/profiler/.logs/cpp_device_perf_report.csv
python3 - "$f" "$tag" "$v" "$s" <<'PY' | tee -a $E/runs/results.txt
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
cases = [(sh, va) for va in sys.argv[3].split(",") for sh in sys.argv[4].split(",")]
key = [k for k in rows[0] if "DEVICE KERNEL DURATION" in k][0] if rows else None
durs = [int(float(r[key])) for r in rows if key and r.get(key) and int(float(r[key])) > 20000]
print(sys.argv[2], "n_ops", len(durs), "of", len(cases))
for c, d in zip(cases, durs):
    print(sys.argv[2], c[0], c[1], d)
PY
