#!/bin/bash
# usage: env AGRN_SR=.. [AGRN_ABLATE=..] [CCL_PERF_CASES=..] hm.sh <label>  harness (5 exp) of the copy agrn_sr
cd "$(dirname "$0")/../../../../../../.."
source python_env/bin/activate
E=ttnn/ttnn/operations/all_gather_rms_norm/perf_experiments/stats_round_p2
T=tests/ttnn/unit_tests/operations/all_gather_rms_norm/perf_experiments/stats_round_p2
mkdir -p $E/results/$1
CCL_PERF_EXPERIMENTS=${CCL_PERF_EXPERIMENTS:-5} CCL_PERF_OUT=$E/results/$1 timeout 1800 scripts/run_safe_pytest.sh --no-precompile $T/perf_sr.py -s > $E/results/$1/run.log 2>&1
grep "SAFE_PYTEST_RESULT" $E/results/$1/run.log | tail -1
for f in $E/results/$1/*.json; do python -m eval.ccl_perf show $f 2>/dev/null | grep -iE "fastest|slowest|dispatch" | head -4; done
