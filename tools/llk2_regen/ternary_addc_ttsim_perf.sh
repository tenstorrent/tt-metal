#!/bin/bash
# usage: ternary_addc_ttsim_perf.sh <stock|ivan> <out.json> [case (default traced_r512)] [repeats (default 5)]
#   ESTIMATED cycles (ttsim-perf, bh_perf) of 1.0 (A) vs 2.0 (B) for the ternary addc row-bcast kernel: the real
#   ttnn.addcmul through ttsim_op_cycles.py --case, with this worktree's build (as ternary_addc_kernel_run.sh).
set -u
comp=$1; out=$2; case=${3:-traced_r512}; reps=${4:-5}
W=/localdev/pmilenkovic/llk2-regen-work/wan22_t2v_qb2-20261211-2106
WT=$W/wt-k-ternary_addc
source /localdev/pmilenkovic/llk2-regen-data/wan22_t2v_qb2-20261211-2106/evidence/infra-base/env.sh
source $W/base/python_env/bin/activate
export REGEN_RUN_ID=wan22_t2v_qb2-20261211-2106
T=$WT/tools/llk2_regen
eval "$($T/compiler_env.sh $comp --cache-tag k-ternary_addc-perf)"
export TT_METAL_RUNTIME_ROOT=$WT TT_METAL_HOME=$WT PYTHONPATH=$WT/ttnn:$WT
cd $WT
$T/ttsim_env.sh bh_perf -- python $T/ttsim_op_cycles.py --case $T/compare/cases/ternary_addc.py:$case --repeats $reps --out "$out"
