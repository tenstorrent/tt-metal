#!/bin/bash
# usage: env AGRN_...=.. run_perf.sh <label> [cases]   harness (eval ccl_perf, 5 exp, traced) on the op copy agrn_tv2
# (AGRN_EXP_OP=base: the live op). Results: results/<label>/<case>.json
cd "$(dirname "$0")/../../../../../.."
source python_env/bin/activate
E=ttnn/ttnn/operations/all_gather_rms_norm/perf_experiments/tail_v2
T=tests/ttnn/unit_tests/operations/all_gather_rms_norm/perf_experiments/tail_v2/harness
rm -rf $E/results/$1
CCL_PERF_CASES=${2:-focus} CCL_PERF_EXPERIMENTS=${CCL_PERF_EXPERIMENTS:-5} CCL_PERF_OUT=$E/results/$1 timeout 1800 \
  scripts/run_safe_pytest.sh --no-precompile $T/perf_tv2.py -s > $E/results/$1.log 2>&1
grep -E "SAFE_PYTEST_RESULT|passed|failed|Error" $E/results/$1.log | tail -3
for i in 1 2 3 4 5 6; do ls $E/results/$1/*.json >/dev/null 2>&1 && break; sleep 10; done
for f in $E/results/$1/*.json; do echo $f; python -m eval.ccl_perf show $f 2>/dev/null | grep -iE "fastest|slowest" | head -2; done
