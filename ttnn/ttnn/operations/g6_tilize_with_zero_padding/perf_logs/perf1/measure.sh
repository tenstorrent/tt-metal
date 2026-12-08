#!/bin/bash
# usage: g6m.sh <tag> <case...>
cd /localdev/pmilojevic/campaign/bh-qb-15/slots/chip3; source python_env/bin/activate
D=ttnn/ttnn/operations/g6_tilize_with_zero_padding/perf_logs/perf1; tag=$1; shift
for c in "$@"; do for try in 1 2 3; do
 BENCH_IMPL=${BENCH_IMPL:-op} BENCH_CASES=$c TRACY_NO_WEB_SERVER=1 scripts/run_safe_pytest.sh --profile --no-py-zones generated/meta/g6_tilize_with_zero_padding/bench/bench_cases.py::test_bench > $D/${tag}_${c}.log 2>&1
 csv=$(grep -o 'PROFILER CSV: .*' $D/${tag}_${c}.log | cut -d' ' -f3)
 ok=$(grep -c "^BENCH_OK" $D/${tag}_${c}.log)
 if [ -n "$csv" ] && [ "$ok" = 1 ]; then
  echo "$tag $c $(python3 .claude/skills/tooling/scripts/ops_csv.py summary $csv --op GenericOp --skip-first 1 2>&1 | sed -n 3p | awk '{print "median="$5, "first2last="$10, "BR="$11, "NC="$12, "T0="$13, "T1="$14, "T2="$15}')"; break
 fi; echo "$tag $c retry ($try)"; done; done
