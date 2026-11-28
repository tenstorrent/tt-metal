#!/bin/bash
# usage: measure.sh <label> [ENV=VAL ...]   — harness (traced, 5 experiments) on the target, op copy via swap_plugin
cd "$(dirname "$0")/../../../../../.."
D=ttnn/ttnn/operations/all_gather_rms_norm/perf_experiments/stats_handoff
label=$1; shift
source python_env/bin/activate
env "$@" CCL_PERF_EXPERIMENTS=5 CCL_PERF_OUT=$D/results/$label CCL_PERF_CASES=${SH_CASES:-ids:73e2c368790d} timeout 1500 \
  scripts/run_safe_pytest.sh --no-precompile -p ttnn.operations.all_gather_rms_norm.perf_experiments.stats_handoff.swap_plugin \
  eval/golden_tests/all_gather_rms_norm/perf_measure.py -s 2>&1 | grep -E "fastest chip|slowest chip|spread|PASSED|FAILED|Error|error:|assert|SAFE_PYTEST_RESULT" | grep -v riscv | head -20
