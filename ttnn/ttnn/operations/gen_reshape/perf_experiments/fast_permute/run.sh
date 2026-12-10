#!/usr/bin/env bash
# run.sh: FP_PATTERNS=... FP_VARIANTS=... run.sh  -> FP_RESULT lines (also appended to logs/results.txt)
R=/localdev/pmilojevic/campaign/bh-qb-15/slots/chip1
cd $R
export TT_METAL_HOME=$R PYTHONPATH=$R; unset TT_METAL_SIMULATOR
source python_env/bin/activate
D=ttnn/ttnn/operations/gen_reshape/perf_experiments/fast_permute
mkdir -p $D/logs
log=$D/logs/run_$(date +%H%M%S).log
scripts/run_safe_pytest.sh --run-all $D/test_fast_permute.py::test_fast_permute --rootdir=$D --confcutdir=$R > $log 2>&1
grep -E "FP_RESULT|SAFE_PYTEST_RESULT|Error|error:" $log | head -40
