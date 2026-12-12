#!/bin/bash
# usage: binary_ng_board_pass.sh <out dir> [timing repeats (default 7)] [skip-correctness]   (inside `regen board run`)
#   One board pass for the binary_ng kernels (k:binary_ng_*, 12 variants): kernel-level correctness of every case
#   (binary_ng_run.sh, all traced per-device shapes) on stock then Ivan, then timing.py kernel at one traced shape
#   per variant, 1.0 (A) vs 2.0 (B) interleaved, Ivan then stock. Worktree build; one JIT cache per compiler.
set -u
out=$1; reps=${2:-7}; skip=${3:-}
W=/localdev/pmilenkovic/llk2-regen-work/wan22_t2v_qb2-20261211-2106
WT=$W/wt-k-binary_ng
T=$WT/tools/llk2_regen
mkdir -p "$out"
date
if [ -z "$skip" ]; then
  $T/binary_ng_run.sh stock board "$out/kernel_stock"; echo "kernel stock rc=$?"
  $T/binary_ng_run.sh ivan board "$out/kernel_ivan"; echo "kernel ivan rc=$?"
fi
TCASES="sfpu_scalar_add_f32_t1 no_bcast_add_bf16_t16384 sfpu_no_bcast_add_f32_t6 sfpu_no_bcast_add_f32_t16384x64
sfpu_scalar_mul_f32_t16384x64 sfpu_no_bcast_sub_f32_t16384x64 sfpu_bcast_mul_f32_t1x128 sfpu_scalar_mul_bf16_t3x81
scalar_add_bf16_t3x81 scalar_sub_bf16_t512 sfpu_no_bcast_mul_bf16_t512x5120
row_bcast_add_bf16_t32x512 sfpu_col_bcast_mul_bf16_t512x4096"
(
  source /localdev/pmilenkovic/llk2-regen-data/wan22_t2v_qb2-20261211-2106/evidence/infra-base/env.sh
  source $W/base/python_env/bin/activate
  export REGEN_RUN_ID=wan22_t2v_qb2-20261211-2106 REGEN_CACHE_TAG=k-binary_ng-board
  export TT_METAL_RUNTIME_ROOT=$WT TT_METAL_HOME=$WT PYTHONPATH=$WT/ttnn:$WT
  cd $WT
  mkdir -p "$out/timing"
  args=()
  for c in $TCASES; do args+=(--case $T/compare/cases/binary_ng.py:$c); done
  for comp in ivan stock; do
    python $T/timing/timing.py kernel "${args[@]}" --compiler $comp --repeats $reps --iters 3 \
      --out-dir "$out/timing/$comp" > "$out/timing/$comp.log" 2>&1
    echo "timing $comp rc=$?"
    grep -E "diff" "$out/timing/$comp.log" | tail -14
  done
)
date
