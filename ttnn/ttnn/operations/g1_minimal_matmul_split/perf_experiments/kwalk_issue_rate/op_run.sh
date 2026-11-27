#!/bin/bash
# Usage: [OPV_ORDER=base,fold OPV_SHAPE=focus OPV_ABLATE=...] op_run.sh <tag> -- one profiled whole-op run per variant
cd "$(dirname "$0")/../../../../../.."
source python_env/bin/activate
E=ttnn/ttnn/operations/g1_minimal_matmul_split/perf_experiments/kwalk_issue_rate
for attempt in 1 2 3; do
  out=$(scripts/run_safe_pytest.sh --profile --no-py-zones $E/test_op_variant.py --import-mode=prepend -s 2>&1)
  echo "$out" | grep -E "^OPV|SAFE_PYTEST_RESULT|AssertionError|tracy-capture exited" | sort -u
  if echo "$out" | grep -q "tracy-capture exited with code 3" && ! ls generated/profiler/.logs/cpp_device_perf_report.csv >/dev/null 2>&1; then echo "retry tracy"; continue; fi
  break
done
python3 - "$1" "${OPV_ORDER:-base,fold}" "${OPV_SHAPE:-focus}" <<'PY' | tee -a $E/runs/op_results.txt
import csv, sys
rows = list(csv.DictReader(open("generated/profiler/.logs/cpp_device_perf_report.csv")))
d = [float(r["DEVICE KERNEL DURATION [ns]"]) for r in rows if r.get("DEVICE KERNEL DURATION [ns]") and float(r["DEVICE KERNEL DURATION [ns]"]) > 50000]
order = sys.argv[2].split(",")
print(sys.argv[1], sys.argv[3], " ".join(f"{v}={x/1000:.1f}us" for v, x in zip(order, d[-len(order):])), f"(all big ops: {[round(x/1000,1) for x in d]})")
PY
