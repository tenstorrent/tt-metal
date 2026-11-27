#!/bin/bash
# Usage: run.sh <tag> [variants] [shapes] -- one profiled run; copies the device zone log + prints the op's kernel ns.
cd "$(dirname "$0")/../../../../../.."
source python_env/bin/activate
E=ttnn/ttnn/operations/g1_minimal_matmul_split/perf_experiments/drain_noc_balance
tag=$1; v=${2:-base}; s=${3:-focus}
for attempt in 1 2 3; do
  out=$(DRAIN_VARIANTS=$v DRAIN_SHAPES=$s scripts/run_safe_pytest.sh --profile --no-py-zones $E/test_drain.py --import-mode=prepend 2>&1)
  echo "$out" | grep -E "^DRAIN|SAFE_PYTEST_RESULT|AssertionError|tracy-capture exited" | sort -u
  if echo "$out" | grep -q "tracy-capture exited with code 3"; then echo "retry tracy"; continue; fi
  break
done
cp generated/profiler/.logs/profile_log_device.csv $E/runs/$tag.csv 2>/dev/null
rep=$(ls -td generated/profiler/reports/*/ | head -1)
f=$(ls $rep/ops_perf_results*.csv | head -1)
python3 - "$f" "$tag" <<'PY' | tee -a $E/runs/results.txt
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
for r in rows:
    if r.get("OP CODE", "").startswith("Generic") or "generic" in r.get("OP CODE", "").lower() or r.get("DEVICE KERNEL DURATION [ns]"):
        if r.get("DEVICE KERNEL DURATION [ns]") and int(float(r["DEVICE KERNEL DURATION [ns]"])) > 20000:
            print(sys.argv[2], r.get("OP CODE"), r["DEVICE KERNEL DURATION [ns]"])
PY
