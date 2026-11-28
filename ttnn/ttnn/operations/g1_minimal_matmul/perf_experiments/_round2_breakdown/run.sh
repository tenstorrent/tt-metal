#!/bin/bash
# run.sh <name> <loose idx list> [knobs] [pd_set] : one fresh profiled run of the LOOSE perf probe; prints device ns per case.
cd "$(git rev-parse --show-toplevel)"
D=ttnn/ttnn/operations/g1_minimal_matmul/perf_experiments/_round2_breakdown
name=$1; only=$2; knobs=${3:-}; pdset=${4:-}
G1MM_LOOSE_ONLY="$only" G1_MINIMAL_MATMUL_KNOBS="$knobs" G1MM_PD_SET="$pdset" timeout 1500 scripts/run_safe_pytest.sh --run-all --profile --no-py-zones \
  tests/ttnn/unit_tests/operations/g1_minimal_matmul/test_g1_minimal_matmul_loose_perf.py > $D/logs/$name.log 2>&1
csv=$(grep "PROFILER CSV:" $D/logs/$name.log | tail -1 | awk '{print $NF}')
python3 - "$csv" "$only" "$name" <<'PY'
import csv,sys
rows=[r for r in csv.DictReader(open(sys.argv[1])) if r['OP CODE']=='GenericOpDeviceOperation']
idx=[int(i) for i in sys.argv[2].split(',') if i.strip()] or list(range(len(rows)))
for i,r in zip(idx,rows): print(f"{sys.argv[3]}\tL{i}\t{int(r['DEVICE KERNEL DURATION [ns]'])/1000:.1f}us\tcores={r['CORE COUNT']}")
PY
grep -E "SAFE_PYTEST_RESULT|passed|failed" $D/logs/$name.log | tail -2
