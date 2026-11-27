#!/bin/bash
# Refinement 3 perf tooling: profile test_g1_matmul_perf_upsample.py cases under the Tracy profiler and print each
# g1_matmul op's DEVICE KERNEL DURATION [ns] (one fresh run per variant, /perf-measure).
# usage: G1_MATMUL_KNOBS="..." G1_MATMUL_NOCHECK=1 r3_prof.sh <label> <case id>...
label=$1; shift
T=tests/ttnn/unit_tests/operations/g1_matmul/test_g1_matmul_perf_upsample.py
ids=(); for c in "$@"; do ids+=("$T::test_pdl_upsample_perf[$c]"); done
cd "$(git rev-parse --show-toplevel)"
out=$(scripts/run_safe_pytest.sh --profile --no-py-zones \
  "${ids[@]}" 2>&1)
csv=$(echo "$out" | grep -o "SAFE_PYTEST: PROFILER CSV: .*" | sed 's/SAFE_PYTEST: PROFILER CSV: //')
if [ -z "$csv" ]; then echo "$out" | tail -30; exit 1; fi
python3 - "$csv" "$label" << 'PY'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
# Every op of the run (the tensor moves before each case are small); the case's matmul is the longest row.
for r in rows:
    print(f"{sys.argv[2]}: call={r['GLOBAL CALL COUNT']} device_ns={r['DEVICE KERNEL DURATION [ns]']} "
          f"br={r['DEVICE BRISC KERNEL DURATION [ns]']} nc={r['DEVICE NCRISC KERNEL DURATION [ns]']} "
          f"t1={r['DEVICE TRISC1 KERNEL DURATION [ns]']}")
PY
