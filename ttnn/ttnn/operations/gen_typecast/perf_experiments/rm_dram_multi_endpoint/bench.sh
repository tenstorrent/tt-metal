#!/bin/bash
# usage: bench.sh <EP_WR> <EP_RD> <case> [<case>...] -> "case wr rd ok med B N ..." (median of launches 2..12)
cd /localdev/pmilojevic/campaign/bh-qb-15/slots/chip0; source python_env/bin/activate; export TT_METAL_HOME=$PWD
D=ttnn/ttnn/operations/gen_typecast/perf_experiments/rm_dram_multi_endpoint
wr=$1; rd=$2; shift 2
for c in "$@"; do
  log=$(mktemp /tmp/epbench.XXXX)
  for try in 1 2 3; do
    EP_WR=$wr EP_RD=$rd EP_RD_NOC1=${EP_RD_NOC1:-0} BENCH_SIDE=op BENCH_CASES=$c TRACY_NO_WEB_SERVER=1 scripts/run_safe_pytest.sh --profile --no-py-zones $D/test_ep_bench.py::test_bench --import-mode=prepend > $log 2>&1
    csv=$(grep -o '/[^ ]*ops_perf_results_[^ ]*\.csv' $log | tail -1)
    [ -n "$csv" ] && break
  done
  ok=$(grep -c "BENCH_OK" $log); poi=$(grep -c "EP_POISONED" $log)
  if [ -z "$csv" ] || [ "$ok" = 0 ]; then echo "$c wr=$wr rd=$rd FAIL (log $log)"; grep -E "EP_INSTALL|Error|error:|FAILED|assert|mismatch" $log | head -10; continue; fi
  line=$(python3 .claude/skills/tooling/scripts/ops_csv.py summary $csv --skip-first 1 2>/dev/null | grep -E "GenericOp" | head -1)
  echo "$c wr=$wr rd=$rd$([ "${EP_RD_NOC1:-0}" = 1 ] && echo @n1) ok=$ok,p$poi $line" | awk '{printf "%-6s %-12s %-12s %s cores=%s med=%s B=%s N=%s T0=%s T1=%s T2=%s\n",$1,$2,$3,$4,$7,$9,$15,$16,$17,$18,$19}'
  [ -z "$line" ] && echo "noparse log $log csv $csv"
done
