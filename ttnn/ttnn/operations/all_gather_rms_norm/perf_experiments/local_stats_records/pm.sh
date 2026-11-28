#!/bin/bash
# usage: [AGRN_EXP_OP=base] [AGRN_ABLATE=NO_GAMMA] [AGRN_LSR_*=..] pm.sh <label>   harness timing (5 exp) of the target
cd "$(dirname "$0")/../../../../../.."
source python_env/bin/activate
E=ttnn/ttnn/operations/all_gather_rms_norm/perf_experiments/local_stats_records
CCL_PERF_EXPERIMENTS=${CCL_PERF_EXPERIMENTS:-5} CCL_PERF_OUT=$E/results/$1 timeout 580 scripts/run_safe_pytest.sh --no-precompile tests/ttnn/unit_tests/operations/all_gather_rms_norm/perf_experiments/local_stats_records/harness/perf_lsr.py -s > $E/results/$1.log 2>&1
grep "SAFE_PYTEST_RESULT\|fastest\|FAILED\|Error" $E/results/$1.log | tail -5
python -m eval.ccl_perf show $E/results/$1/*.json 2>&1 | head -20
