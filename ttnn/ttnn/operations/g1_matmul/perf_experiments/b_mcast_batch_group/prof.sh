#!/bin/bash
# Profile test_b_pair_perf ids (in the given order) under Tracy; print each g1_matmul op's DEVICE KERNEL DURATION [ns].
# usage: prof.sh <label> <case-variant>...   e.g. prof.sh r1 h_pass-base h_pass-pair
# (test ids are [<case>-<variant>]; G1_MATMUL_KNOBS is not used here.)
label=$1; shift
cd "$(git rev-parse --show-toplevel)"
T=tests/ttnn/unit_tests/operations/g1_matmul/perf_experiments/b_mcast_batch_group/test_b_pair.py
ids=(); for c in "$@"; do ids+=("$T::test_b_pair_perf[${c%-*}-variant=${c##*-}]"); done
out=$(scripts/run_safe_pytest.sh --run-all --profile --no-py-zones "${ids[@]}" 2>&1)
csv=$(echo "$out" | grep -o "SAFE_PYTEST: PROFILER CSV: .*" | sed 's/SAFE_PYTEST: PROFILER CSV: //')
if [ -z "$csv" ]; then echo "$out" | tail -30; exit 1; fi
echo "$out" | grep -E "PASSED|FAILED" | sed 's/20[0-9][0-9]-.*//' | head -20
python3 - "$csv" "$label" "$@" << 'PY'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
names = sys.argv[3:]
# the matmul of each test is its longest op (input moves are small); tests run in the given order
big = [r for r in rows if r['OP CODE'].startswith('GenericOp')]
for n, r in zip(names, big):
    print(f"{sys.argv[2]}: {n} call={r['GLOBAL CALL COUNT']} device_ns={r['DEVICE KERNEL DURATION [ns]']} "
          f"br={r['DEVICE BRISC KERNEL DURATION [ns]']} nc={r['DEVICE NCRISC KERNEL DURATION [ns]']}")
if len(big) != len(names):
    print("WARNING: op count mismatch", len(big), len(names), [r['DEVICE KERNEL DURATION [ns]'] for r in rows])
PY
