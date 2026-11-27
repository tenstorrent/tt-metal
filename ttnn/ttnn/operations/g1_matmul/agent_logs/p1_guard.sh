#!/bin/bash
# Perf 1 (this run) guard (copy of r6_guard.sh): profile the acceptance + perf-bench files and dump every op's device kernel ns (in call order)
# to agent_logs/p1_guard_<label>.txt. Run once on the base (b675907e3b2: git stash the op files) and once on the new code.
label=$1
cd "$(git rev-parse --show-toplevel)"
out=$(scripts/run_safe_pytest.sh --profile --no-py-zones --run-all \
  tests/ttnn/unit_tests/operations/g1_matmul/test_g1_matmul.py \
  "tests/ttnn/unit_tests/operations/g1_matmul/test_g1_matmul_perf_upsample.py::test_pdl_upsample_perf" 2>&1)
csv=$(echo "$out" | grep -o "SAFE_PYTEST: PROFILER CSV: .*" | sed 's/SAFE_PYTEST: PROFILER CSV: //')
python3 - "$csv" > ttnn/ttnn/operations/g1_matmul/agent_logs/p1_guard_$label.txt << 'PY'
import csv, sys
for r in csv.DictReader(open(sys.argv[1])):
    print(r["GLOBAL CALL COUNT"], r["DEVICE KERNEL DURATION [ns]"])
PY
wc -l ttnn/ttnn/operations/g1_matmul/agent_logs/p1_guard_$label.txt
