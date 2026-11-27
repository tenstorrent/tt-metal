#!/bin/bash
# Usage: run.sh <tag> <variants,comma,sep> [cases,comma,sep] -- one profiled session; prints each op's device kernel ns
# in run order (= variant order x case order: pytest parametrizes case outer... see the TDO lines for the order).
cd "$(dirname "$0")/../../../../../.."
source python_env/bin/activate
E=ttnn/ttnn/operations/g1_minimal_matmul_split/perf_experiments/tail_drain_overlap
tag=$1; v=${2:-base}; s=${3:-focus}
for attempt in 1 2 3; do
  out=$(TDO_PERF=1 TDO_VARIANTS=$v TDO_CASES=$s scripts/run_safe_pytest.sh --run-all --profile --no-py-zones $E/test_tail_drain.py --import-mode=prepend -s 2>&1)
  echo "$out" > $E/runs/$tag.log
  echo "$out" | grep -E "PCC=|SAFE_PYTEST_RESULT|AssertionError|tracy-capture exited" | grep -v "^TDO" | sed 's/GridChoice.*raw_none/raw_none/'
  if echo "$out" | grep -q "tracy-capture exited with code 3"; then echo "retry tracy"; continue; fi
  break
done
f=$(echo "$out" | grep "PROFILER CSV:" | sed 's/.*PROFILER CSV: //')
python3 - "$f" "$tag" "$v" "$s" <<'PY' | tee -a $E/runs/results.txt
import csv, sys
rows = [r for r in csv.DictReader(open(sys.argv[1])) if r.get("DEVICE KERNEL DURATION [ns]") and float(r["DEVICE KERNEL DURATION [ns]"]) > 20000]
print(sys.argv[2], "variants=" + sys.argv[3], "cases=" + sys.argv[4], [int(float(r["DEVICE KERNEL DURATION [ns]"])) for r in rows])
PY
