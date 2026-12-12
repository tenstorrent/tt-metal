#!/bin/bash
# usage: datamove_board_pass.sh <out dir> [timing repeats (default 7)] [--no-kernel] [--no-timing]
#   (inside `regen board run`)
#   One board pass for the data-movement group (k:tilize_with_val_padding_tilize_wh_38c32119 + 128 siblings):
#   kernel-level correctness of every traced per-device shape (datamove_kernel_run.sh board_*) on stock, then Ivan;
#   the transposes on Ivan judged against 1.0 stock (datamove_cross.py: Ivan's 1.0 transpose_tile is miscompiled);
#   then timing.py kernel of the largest-share variant of each source (time_*), 1.0 (A) vs 2.0 (B) interleaved,
#   Ivan then stock. Worktree build; one JIT cache per compiler.
set -u
out=$1; reps=${2:-7}; shift; [ $# -gt 0 ] && shift
kernel=1; timing=1
for a in "$@"; do case $a in --no-kernel) kernel=0 ;; --no-timing) timing=0 ;; esac; done
W=/localdev/pmilenkovic/llk2-regen-work/wan22_t2v_qb2-20261211-2106
WT=$W/wt-k-datamove
T=$WT/tools/llk2_regen
mkdir -p "$out"
date
if [ $kernel = 1 ]; then
  $T/datamove_kernel_run.sh stock board "$out/kernel_stock"; echo "kernel stock rc=$?"
  $T/datamove_kernel_run.sh ivan board "$out/kernel_ivan"; echo "kernel ivan rc=$?"
  (
    source $W/base/python_env/bin/activate
    python $T/datamove_cross.py "$out/kernel_stock/save" "$out/kernel_ivan/save" \
      board_transpose_heads board_permute_tiled board_permute_rm > "$out/cross_ivan2_vs_stock1.txt" 2>&1
    echo "cross ivan 2.0 vs stock 1.0 rc=$? $(tail -1 $out/cross_ivan2_vs_stock1.txt)"
    python $T/datamove_cross.py "$out/kernel_stock/save" "$out/kernel_ivan/save" --ref-side b --test-side b \
      > "$out/cross_ivan2_vs_stock2.txt" 2>&1
    echo "cross ivan 2.0 vs stock 2.0 (all) rc=$? $(tail -1 $out/cross_ivan2_vs_stock2.txt)"
  )
fi
if [ $timing = 1 ]; then
  (
    source /localdev/pmilenkovic/llk2-regen-data/wan22_t2v_qb2-20261211-2106/evidence/infra-base/env.sh
    source $W/base/python_env/bin/activate
    export REGEN_RUN_ID=wan22_t2v_qb2-20261211-2106 REGEN_CACHE_TAG=k-datamove-board
    export TT_METAL_RUNTIME_ROOT=$WT TT_METAL_HOME=$WT PYTHONPATH=$WT/ttnn:$WT
    cd $WT
    mkdir -p "$out/timing"
    cases=()
    for s in tilize_wh untilize_wh tilize_metal2 typecast compute_untilize untilize_metal2 transpose_xw \
             transpose_wh_heads transpose_wh_permute; do
      cases+=(--case $T/compare/cases/datamove.py:time_$s)
    done
    for comp in ivan stock; do
      python $T/timing/timing.py kernel "${cases[@]}" --compiler $comp --repeats $reps --iters 3 \
        --out-dir "$out/timing/$comp" > "$out/timing/$comp.log" 2>&1
      echo "timing $comp rc=$?"
      grep -E "diff|median" "$out/timing/$comp.log" | tail -30
    done
  )
fi
date
