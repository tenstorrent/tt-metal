#!/bin/bash
# usage: bench.sh <variant|stock> <case>...   (variant: base stride1 rm rmblk near rm_burst near_burst ...)
cd /localdev/pmilojevic/campaign/bh-qb-15/slots/chip0; source python_env/bin/activate; export TT_METAL_HOME=$PWD
v=$1; shift
T=ttnn/ttnn/operations/gen_typecast/perf_experiments/tile_bank_affine/bench_tba.py
side=op; [ "$v" = stock ] && side=stock
for c in "$@"; do
  log=$(mktemp /tmp/tba.XXXX)
  for try in 1 2 3; do
    TBA_VARIANT=$v BENCH_SIDE=$side BENCH_CASES=$c TRACY_NO_WEB_SERVER=1 scripts/run_safe_pytest.sh --profile --no-py-zones $T::test_bench --import-mode=prepend > $log 2>&1
    csv=$(grep -o '/[^ ]*ops_perf_results_[^ ]*\.csv' $log | tail -1)
    [ -n "$csv" ] && break
  done
  ok=$(grep -c "BENCH_OK\|BENCH_STOCK_CHECK" $log); plan=$(grep -o "TBA_PLAN.*\|TBA_VARIANT=.*" $log | sort -u | tr "\n" " ")
  if [ -z "$csv" ]; then echo "$c $v FAIL (log $log)"; grep -E "Error|FAIL|assert" $log | tail -8; continue; fi
  line=$(python3 .claude/skills/tooling/scripts/ops_csv.py summary $csv --skip-first 1 2>/dev/null | grep -E "GenericOp|Typecast" | head -1)
  echo "$c $v ok=$ok $line" | awk '{printf "%-6s %-10s %s cores=%s med=%s B=%s N=%s T0=%s T1=%s T2=%s\n",$1,$2,$3,$6,$8,$14,$15,$16,$17,$18}'
  echo "   $plan"
  rm -f $log
done
