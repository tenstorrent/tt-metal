#!/bin/bash
# usage: ternary_addc_kernel_run.sh <stock|ivan> <ttsim|board> <out dir> [case ...]
#   k:ternary_ternary_addc_ops_fpu_rowbcast_b6937275 kernel level: compare.py kernel on the real ttnn.addcmul
#   (compare/cases/ternary_addc.py), A = TT_LLK2 unset (1.0), B = TT_LLK2=1 (2.0), judged bit-exact, with this
#   worktree's own build (python: PYTHONPATH=<wt>/ttnn:<wt>; TT_METAL_HOME = TT_METAL_RUNTIME_ROOT = <wt>).
#   ttsim: single-chip bh (slow dispatch); board: run it inside `regen board run`. ivan uses the fold-dump cache.
#   The trace hook logs both sides under <out>/trace_<case> (kernel ids, sources, defines).
#   neg_value gets TA_NEG_VALUE=1 on B and must fail. Default cases: all but traced_full on ttsim, all on board.
set -u
comp=$1; mode=$2; out=$3; shift 3
W=/localdev/pmilenkovic/llk2-regen-work/wan22_t2v_qb2-20261211-2106
WT=$W/wt-k-ternary_addc
if [ $# -gt 0 ]; then CASES="$*"
elif [ "$mode" = board ]; then CASES="traced_full traced_r512 ragged_r96 value_half value_odd specials gate_wide neg_value"
else CASES="traced_r512 ragged_r96 value_half value_odd specials gate_wide neg_value"; fi
source /localdev/pmilenkovic/llk2-regen-data/wan22_t2v_qb2-20261211-2106/evidence/infra-base/env.sh
source $W/base/python_env/bin/activate
export REGEN_RUN_ID=wan22_t2v_qb2-20261211-2106
T=$WT/tools/llk2_regen
tag=k-ternary_addc-$mode
if [ "$comp" = ivan ]; then
  eval "$($T/compiler_env.sh ivan --cache-tag $tag --fold-dump)"
else
  eval "$($T/compiler_env.sh stock --cache-tag $tag)"
fi
export TT_METAL_RUNTIME_ROOT=$WT TT_METAL_HOME=$WT PYTHONPATH=$WT/ttnn:$WT
cd $WT
mkdir -p "$out"
echo "compiler=$comp mode=$mode TT_METAL_CACHE=$TT_METAL_CACHE SFPI=$TT_METAL_SFPI_PATH head=$(git -C $WT rev-parse --short HEAD)" | tee -a $out/summary.txt
rc=0
for c in $CASES; do
  extra=()
  [ "$c" = neg_value ] && extra=(--b-env TA_NEG_VALUE=1)
  pre=()
  [ "$mode" = ttsim ] && pre=($T/ttsim_env.sh bh --)
  timeout 3000 "${pre[@]}" python $T/compare/compare.py kernel \
    --case $T/compare/cases/ternary_addc.py:$c --tol '{"bit_exact": true, "nonfinite": 0}' \
    --a-env TT_LLK2_TRACE_DIR=$out/trace_${c} --b-env TT_LLK2_TRACE_DIR=$out/trace_${c} "${extra[@]}" \
    --out $out/$c.json > $out/$c.log 2>&1
  r=$?
  want=0; [ "$c" = neg_value ] && want=1
  [ $r -eq $want ] && s=OK || { s=BAD; rc=1; }
  echo "$s $c rc=$r want=$want $(grep -E 'LLK2_SWITCH|note:|verdict' $out/$c.log | sort | uniq -c | tr '\n' ' ' | cut -c1-500)" | tee -a $out/summary.txt
done
if [ "$comp" = ivan ]; then $T/fold_check.sh "$TT_METAL_CACHE" > $out/fold_check.txt 2>&1; echo "fold_check rc=$? $(tail -1 $out/fold_check.txt)" | tee -a $out/summary.txt; fi
exit $rc
