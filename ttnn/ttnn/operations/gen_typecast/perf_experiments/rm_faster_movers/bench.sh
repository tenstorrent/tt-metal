#!/bin/bash
# usage: RMF_DEFS=... bench.sh <case> [<case>...]   (copy of _coord2/bench.sh driving bench_rmf.py)
cd /localdev/pmilojevic/campaign/bh-qb-15/slots/chip0; source python_env/bin/activate; export TT_METAL_HOME=$PWD
B=ttnn/ttnn/operations/gen_typecast/perf_experiments/rm_faster_movers/bench_rmf.py
for c in "$@"; do
  log=$(mktemp /tmp/rmfbench.XXXX)
  for try in 1 2 3; do
    BENCH_SIDE=op BENCH_CASES=$c TRACY_NO_WEB_SERVER=1 scripts/run_safe_pytest.sh --profile --no-py-zones $B::test_bench --import-mode=prepend > $log 2>&1
    csv=$(grep -o '/[^ ]*ops_perf_results_[^ ]*\.csv' $log | tail -1)
    [ -n "$csv" ] && break
    grep -q "TT_THROW\|triage report" $log && break
  done
  ok=$(grep -c "BENCH_OK" $log)
  if [ -z "$csv" ]; then echo "$c [$RMF_DEFS;d$RMF_DEPTH;b$RMF_BLOCK;q$RMF_BUFDEPTH;p$RMF_PCOMPACT;e$RMF_PEXPAND;g$RMF_GRAD] FAIL (log $log)"; grep -E "Error|error:|FAILED|differ" $log | head -8; continue; fi
  line=$(python3 .claude/skills/tooling/scripts/ops_csv.py summary $csv --skip-first 1 2>/dev/null | grep -E "GenericOp" | head -1)
  echo "$c [$RMF_DEFS;d$RMF_DEPTH;b$RMF_BLOCK;q$RMF_BUFDEPTH;p$RMF_PCOMPACT;e$RMF_PEXPAND;g$RMF_GRAD] ok=$ok $line" | awk '{printf "%-6s %-24s %s cores=%s med=%s B=%s N=%s T0=%s T1=%s T2=%s\n",$1,$2,$3,$6,$8,$14,$15,$16,$17,$18}'
  if [ "$ok" = "0" ]; then grep -E "differ|Error" $log | head -3; fi
  rm -f $log
done
