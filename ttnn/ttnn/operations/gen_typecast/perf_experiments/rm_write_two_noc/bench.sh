#!/bin/bash
# usage: bench.sh <variant> <case> [<case>...]  (variants: see test_rm_two_noc.py)
# One profiler session per case; prints the device kernel median of launches 2..12 (same reader as _coord2/bench.sh).
cd /localdev/pmilojevic/campaign/bh-qb-15/slots/chip0; source python_env/bin/activate; export TT_METAL_HOME=$PWD
v=$1; shift
T=ttnn/ttnn/operations/gen_typecast/perf_experiments/rm_write_two_noc/test_rm_two_noc.py
for c in "$@"; do
  log=$(mktemp /tmp/g6rmnoc.XXXX)
  for try in 1 2 3; do
    RMNOC_VARIANT=$v BENCH_CASES=$c TRACY_NO_WEB_SERVER=1 scripts/run_safe_pytest.sh --profile --no-py-zones $T::test_bench --import-mode=prepend > $log 2>&1
    csv=$(grep -o '/[^ ]*ops_perf_results_[^ ]*\.csv' $log | tail -1)
    [ -n "$csv" ] && break
  done
  ok=$(grep -c "BENCH_OK" $log)
  if [ -z "$csv" ]; then echo "$c $v FAIL (log $log)"; tail -5 $log; continue; fi
  line=$(python3 .claude/skills/tooling/scripts/ops_csv.py summary $csv --skip-first 1 2>/dev/null | grep -E "GenericOp" | head -1)
  echo "$c $v ok=$ok $line" | awk '{printf "%-6s %-8s %s cores=%s med=%s B=%s N=%s T0=%s T1=%s T2=%s\n",$1,$2,$3,$6,$8,$14,$15,$16,$17,$18}'
  [ -z "$line" ] && python3 .claude/skills/tooling/scripts/ops_csv.py summary $csv --skip-first 1 | tail -5
  rm -f $log
done
