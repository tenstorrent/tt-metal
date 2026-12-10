#!/bin/bash
# usage: run_perf.sh <label> <variant dir: opcopy|opcopy_base> [MRS_OV json] [nodeid file]
# one eval/ccl_perf run (CCL_PERF_EXPERIMENTS, default 5) of the copy; result in results/ccl/<label>/
cd "$(dirname "$0")/../../../../../.."
E=ttnn/ttnn/operations/matmul_reduce_scatter/perf_experiments/overlap_first_send
source python_env/bin/activate
export MRS_VARIANT=$2 MRS_OV="${3:-}" CCL_PERF_OUT=$E/results/ccl/$1 CCL_PERF_LABEL=$1
export CCL_PERF_NODEIDS=${4:-$PWD/ttnn/ttnn/operations/matmul_reduce_scatter/perf/p1/focus_nodeids.json}
unset TT_MRS_ZONES TT_MRS_ABLATE
scripts/run_safe_pytest.sh --no-precompile $E/perf_entry_ofs.py::test_perf_measure -s --import-mode=prepend > $E/results/ccl_$1.log 2>&1
grep -E "passed|failed|SAFE_PYTEST_RESULT|Error" $E/results/ccl_$1.log | tail -4
for f in $E/results/ccl/$1/*.json; do python -m eval.ccl_perf show $f 2>&1 | head -12; done
