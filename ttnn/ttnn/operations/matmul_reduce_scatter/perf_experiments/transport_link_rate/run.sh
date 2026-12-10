#!/bin/bash
# usage: run.sh <label> <mode: full|xport> [nodeids.json] ; variant knobs via TT_TLR_* env
# full  = golden-checked + timed (CCL_PERF_QUICK unset); xport = TT_MRS_ABLATE=no_math,no_read CCL_PERF_QUICK=1
set -u
ROOT=/home/dstoiljkovic/evalruns/2026_12_09/0703_dstoiljkovic_llk_helper_library_mrs_prefill_shapes/clones/matmul_reduce_scatter_proposal_run1/tt-metal
D=$ROOT/ttnn/ttnn/operations/matmul_reduce_scatter/perf_experiments/transport_link_rate
label=$1; mode=$2; nid=${3:-$D/focus_nodeids.json}
cd $ROOT && source python_env/bin/activate
mkdir -p $D/results/$label $D/logs
if [ "$mode" = xport ]; then export TT_MRS_ABLATE=no_math,no_read CCL_PERF_QUICK=1; fi
CCL_PERF_NODEIDS=$nid CCL_PERF_OUT=$D/results/$label CCL_PERF_LABEL=$label \
  scripts/run_safe_pytest.sh --no-precompile --run-all $D/perf_tlr.py -k test_perf_measure -s --import-mode=prepend \
  > $D/logs/$label.log 2>&1
grep -E "SAFE_PYTEST_RESULT|passed|failed|^E |fastest|slowest" $D/logs/$label.log | cut -c1-300 | tail -15
