#!/bin/bash
# usage: ternary_addc_board_pass.sh <out dir> [timing repeats (default 7)]   (inside `regen board run`)
#   One board pass for k:ternary_ternary_addc_ops_fpu_rowbcast_b6937275: kernel-level correctness (every case,
#   ternary_addc_kernel_run.sh) on stock then Ivan, then timing.py kernel of the traced shape (traced_full), 1.0 (A)
#   vs 2.0 (B) interleaved, Ivan then stock. Worktree build; one JIT cache per compiler (and for Ivan's fold dump).
set -u
out=$1; reps=${2:-7}
W=/localdev/pmilenkovic/llk2-regen-work/wan22_t2v_qb2-20261211-2106
WT=$W/wt-k-ternary_addc
T=$WT/tools/llk2_regen
mkdir -p "$out"
date
$T/ternary_addc_kernel_run.sh stock board "$out/kernel_stock"; echo "kernel stock rc=$?"
$T/ternary_addc_kernel_run.sh ivan board "$out/kernel_ivan"; echo "kernel ivan rc=$?"
(
  source /localdev/pmilenkovic/llk2-regen-data/wan22_t2v_qb2-20261211-2106/evidence/infra-base/env.sh
  source $W/base/python_env/bin/activate
  export REGEN_RUN_ID=wan22_t2v_qb2-20261211-2106 REGEN_CACHE_TAG=k-ternary_addc-board
  export TT_METAL_RUNTIME_ROOT=$WT TT_METAL_HOME=$WT PYTHONPATH=$WT/ttnn:$WT
  cd $WT
  mkdir -p "$out/timing"
  for comp in ivan stock; do
    python $T/timing/timing.py kernel --case $T/compare/cases/ternary_addc.py:traced_full --compiler $comp \
      --repeats $reps --iters 3 --out "$out/timing/traced_full_$comp.json" > "$out/timing/traced_full_$comp.log" 2>&1
    echo "timing $comp rc=$?"
    grep -E "diff|median" "$out/timing/traced_full_$comp.log" | tail -4
  done
)
date
