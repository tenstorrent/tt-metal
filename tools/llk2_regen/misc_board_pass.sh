#!/bin/bash
# usage: misc_board_pass.sh <out dir> <ivan|stock> [timing repeats (default 5)]   (inside `regen board run`)
#   One board batch (~30-45 min) for the kernel:misc group (k:layer_norm_layernorm_9ccc0c3e + siblings): timing.py
#   kernel, 1.0 (A) vs 2.0 (B) interleaved, of the largest-share variant per source plus a few representatives, each
#   at its most-called traced shape, with one compiler. Correctness runs on ttsim (misc_kernel_run.sh), not here.
#   The mcast tail reservation is timed on the 1D multicast matmul with the bmm compute kept on 1.0
#   (TT_LLK2_KEEP_1_0 on B), so B differs from A only in the storage-only cores' kernel.
#   Env MISC_TIMING overrides the case list; MISC_CASE_TIMEOUT (default 600 s) bounds each case.
set -u
out=$1; comp=$2; reps=${3:-5}
W=/localdev/pmilenkovic/llk2-regen-work/wan22_t2v_qb2-20261211-2106
WT=$W/wt-k-misc
T=$WT/tools/llk2_regen
mkdir -p "$out/timing"
date
TIMING=${MISC_TIMING:-"ln_9ccc0c3e_t0 ln_823e49aa_t0 ln_a8ea7e8a_t0 tail:mm_3bfb4bd3_t0 lerp_8d5c378a_t0 mm_3bfb4bd3_t0 mm_73ad9215_t0 un_2b28b85e_t0 sm_e91694fd_t0 mm_ac1d5ada_t0 ln_148d2b7e_t0"}
source /localdev/pmilenkovic/llk2-regen-data/wan22_t2v_qb2-20261211-2106/evidence/infra-base/env.sh
source $W/base/python_env/bin/activate
export REGEN_RUN_ID=wan22_t2v_qb2-20261211-2106 REGEN_CACHE_TAG=k-misc-board
export TT_METAL_RUNTIME_ROOT=$WT TT_METAL_HOME=$WT PYTHONPATH=$WT/ttnn:$WT
cd $WT
for t in $TIMING; do
  c=${t#tail:}
  extra=()
  name=$c
  if [ "$t" != "$c" ]; then
    extra=(--b-env "TT_LLK2_KEEP_1_0=matmul_bmm_large_block_zm_fused_bias_activation_metal2_*")
    name=tail_$c
  fi
  timeout ${MISC_CASE_TIMEOUT:-600} python $T/timing/timing.py kernel --case $T/compare/cases/misc.py:$c --compiler $comp \
    --repeats $reps --iters 3 "${extra[@]}" --out "$out/timing/${name}_$comp.json" > "$out/timing/${name}_$comp.log" 2>&1
  echo "timing $comp $name rc=$? $(grep -E 'diff' "$out/timing/${name}_$comp.log" | tail -1)"
done
date
