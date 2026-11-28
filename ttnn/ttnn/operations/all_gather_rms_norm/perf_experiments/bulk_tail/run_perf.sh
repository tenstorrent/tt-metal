#!/bin/bash
# usage: env AGRN_...=.. run_perf.sh <label> [cases]   harness (eval ccl_perf, 5 exp, traced) on the op copy agrn_tail
# (AGRN_EXP_OP=base: the live op). Results: results/<label>/<case>.json
cd "$(dirname "$0")/../../../../../.."
source python_env/bin/activate
E=ttnn/ttnn/operations/all_gather_rms_norm/perf_experiments/bulk_tail
T=tests/ttnn/unit_tests/operations/all_gather_rms_norm/perf_experiments/bulk_tail/harness
rm -rf $E/results/$1
CCL_PERF_CASES=${2:-focus} CCL_PERF_EXPERIMENTS=${CCL_PERF_EXPERIMENTS:-5} CCL_PERF_OUT=$E/results/$1 timeout 1800 \
  scripts/run_safe_pytest.sh --no-precompile $T/perf_tail.py -s > $E/results/$1.log 2>&1
grep -E "SAFE_PYTEST_RESULT|passed|failed|Error" $E/results/$1.log | tail -3
for f in $E/results/$1/*.json; do python -m eval.ccl_perf show $f 2>/dev/null | grep -iE "fastest|slowest" | head -2; done
