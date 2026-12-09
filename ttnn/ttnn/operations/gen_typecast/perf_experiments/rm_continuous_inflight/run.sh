#!/bin/bash
# usage: run.sh <CASE> <VAR base|cand> <S> <BT>  -> one profiled process, prints exactness + median device ns (launches 2..N)
cd /localdev/pmilojevic/campaign/bh-qb-15/slots/chip0; source python_env/bin/activate; export TT_METAL_HOME=$PWD
D=ttnn/ttnn/operations/gen_typecast/perf_experiments/rm_continuous_inflight
log=$(mktemp /tmp/rmci.XXXX)
for try in 1 2 3; do
  CASE=$1 VAR=$2 S=$3 BT=$4 TRACY_NO_WEB_SERVER=1 scripts/run_safe_pytest.sh --profile --no-py-zones $D/bench_rm.py::test_bench -s > $log 2>&1
  csv=$(grep -o '/[^ ]*ops_perf_results_[^ ]*\.csv' $log | tail -1)
  [ -n "$csv" ] && break
done
ex=$(grep -o "BENCH_EXACT.*" $log | head -1)
if [ -z "$csv" ]; then echo "$* FAIL log=$log"; grep -E "BENCH_|Error|FAIL|hang" $log | tail -8; exit 1; fi
line=$(python3 .claude/skills/tooling/scripts/ops_csv.py summary $csv --skip-first 1 2>/dev/null | grep -E "GenericOp|device-only report" | grep -v WARNING | head -1)
echo "RESULT $* | $ex | $line"
rm -f $log
