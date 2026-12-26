#!/bin/bash
# usage: run_variant.sh <label> [ENV=VAL ...]   (e.g. AGRMS_ABLATE=xport,norm_c,norm_dm AGRMS_SCF_C_GROUP=4)
# One eval/ccl_perf measurement of the stats_chain_fast copy; prints the summary lines.
cd "$(dirname "$0")/../../../../../../.."
source python_env/bin/activate
label=$1; shift
env "$@" CCL_PERF_OUT=generated/agrms_perf/scf CCL_PERF_LABEL=$label scripts/run_safe_pytest.sh --no-precompile \
  tests/ttnn/unit_tests/operations/all_gather_rms_norm/perf_experiments/stats_chain_fast/scf_perf_measure.py -s 2>&1 \
  | grep -E "CCL_PERF $label|fastest chip|slowest chip|spread|dispatch |FAILED|Error|SAFE_PYTEST_RESULT|Mismatch|assert"
