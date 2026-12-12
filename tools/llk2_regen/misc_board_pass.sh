#!/bin/bash
# usage: misc_board_pass.sh <out dir> [timing repeats (default 7)]   (inside `regen board run`)
#   One board pass for the kernel:misc group (k:layer_norm_layernorm_9ccc0c3e + siblings): kernel-level correctness of
#   every traced shape and the negative controls (misc_kernel_run.sh) on stock then Ivan, then timing.py kernel of
#   each variant's most-called traced shape, 1.0 (A) vs 2.0 (B) interleaved, Ivan then stock. The mcast tail
#   reservation is timed on the 1D multicast matmul with the bmm compute kept on 1.0 (TT_LLK2_KEEP_1_0 on B), so B
#   differs from A only in the storage-only cores' kernel. Env MISC_CASES / MISC_TIMING override the case lists.
set -u
out=$1; reps=${2:-7}
W=/localdev/pmilenkovic/llk2-regen-work/wan22_t2v_qb2-20261211-2106
WT=$W/wt-k-misc
T=$WT/tools/llk2_regen
mkdir -p "$out"
date
CASES=${MISC_CASES:-"$(cd $T/compare/cases && python3 misc.py list | awk '$4=="traced"{print $1}' | tr '\n' ' ') neg_ln neg_ln_large neg_un_2b28b85e neg_un_c41854d2 neg_un_bafbef7c neg_un_b5d241b3 neg_un_8f512b2b neg_lerp neg_sm neg_mm_dit neg_mm_te"}
$T/misc_kernel_run.sh stock board "$out/kernel_stock" $CASES; echo "kernel stock rc=$?"
$T/misc_kernel_run.sh ivan board "$out/kernel_ivan" $CASES; echo "kernel ivan rc=$?"
TIMING=${MISC_TIMING:-"ln_9ccc0c3e_t0 ln_823e49aa_t0 tail:mm_3bfb4bd3_t0 ln_a8ea7e8a_t0 ln_b538192a_t0 ln_e10b5c06_t0 ln_c3b5e0e6_t0 lerp_8d5c378a_t0 mm_3bfb4bd3_t0 mm_73ad9215_t0 mm_c023b136_t0 ln_f576afb0_t0 un_2b28b85e_t0 ln_c23a3819_t0 sm_e91694fd_t0 un_c41854d2_t0 mm_ac1d5ada_t0 mm_5c494407_t0 un_bafbef7c_t0 un_b5d241b3_t0 un_8f512b2b_t0 ln_148d2b7e_t0"}
(
  source /localdev/pmilenkovic/llk2-regen-data/wan22_t2v_qb2-20261211-2106/evidence/infra-base/env.sh
  source $W/base/python_env/bin/activate
  export REGEN_RUN_ID=wan22_t2v_qb2-20261211-2106 REGEN_CACHE_TAG=k-misc-board
  export TT_METAL_RUNTIME_ROOT=$WT TT_METAL_HOME=$WT PYTHONPATH=$WT/ttnn:$WT
  cd $WT
  mkdir -p "$out/timing"
  for comp in ivan stock; do
    for t in $TIMING; do
      c=${t#tail:}
      extra=()
      name=$c
      if [ "$t" != "$c" ]; then
        extra=(--b-env "TT_LLK2_KEEP_1_0=matmul_bmm_large_block_zm_fused_bias_activation_metal2_*")
        name=tail_$c
      fi
      timeout 1800 python $T/timing/timing.py kernel --case $T/compare/cases/misc.py:$c --compiler $comp \
        --repeats $reps --iters 3 "${extra[@]}" --out "$out/timing/${name}_$comp.json" > "$out/timing/${name}_$comp.log" 2>&1
      echo "timing $comp $name rc=$? $(grep -E 'diff' "$out/timing/${name}_$comp.log" | tail -1)"
    done
  done
)
date
