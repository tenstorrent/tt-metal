#!/bin/bash
# usage: datamove_kernel_run.sh <stock|ivan> <ttsim|board> <out dir> [case ...]
#   The data-movement compute group (k:tilize_with_val_padding_tilize_wh_38c32119 + 128 sibling variants) at kernel
#   level: compare.py kernel on the real ttnn ops (compare/cases/datamove.py), A = TT_LLK2 unset (1.0), B = TT_LLK2=1
#   (2.0), judged bit-exact, with this worktree's own build (PYTHONPATH=<wt>/ttnn:<wt>; TT_METAL_HOME =
#   TT_METAL_RUNTIME_ROOT = <wt>). ttsim: single-chip bh (slow dispatch); board: run it inside `regen board run`.
#   Both sides log to the trace hook under <out>/trace_<case>, and with TT_LLK2_DATAMOVE_DEBUG=1 the factory prints
#   one "LLK2_DATAMOVE op= id= src= -> 2.0|1.0 (why)" line per selection (in <out>/<case>.log).
#   --save keeps both sides' outputs under <out>/save (the cross check for the transposes on Ivan uses them).
#   neg_typecast gets DM_NEG=1 on B and must fail; *keep10* cases must print LLK2_SWITCH_MISS (and match), all
#   others must not. Default cases: sim_* on ttsim, board_* on board.
#   ivan uses the fold-dump cache and runs fold_check.sh at the end.
set -u
comp=$1; mode=$2; out=$3; shift 3
W=/localdev/pmilenkovic/llk2-regen-work/wan22_t2v_qb2-20261211-2106
WT=$W/wt-k-datamove
G="tilize_wh tilize_bf16 tilize_fp32 embed untilize_bf16 untilize_fp32 untilize_codegen typecast transpose_heads permute_tiled permute_rm"
if [ $# -gt 0 ]; then CASES="$*"
elif [ "$mode" = board ]; then CASES="$(for g in $G; do printf 'board_%s ' $g; done) neg_typecast"
else CASES="$(for g in $G specials keep10; do printf 'sim_%s ' $g; done) neg_typecast"; fi
source /localdev/pmilenkovic/llk2-regen-data/wan22_t2v_qb2-20261211-2106/evidence/infra-base/env.sh
source $W/base/python_env/bin/activate
export REGEN_RUN_ID=wan22_t2v_qb2-20261211-2106
T=$WT/tools/llk2_regen
tag=k-datamove-$mode
if [ "$comp" = ivan ]; then
  eval "$($T/compiler_env.sh ivan --cache-tag $tag --fold-dump)"
else
  eval "$($T/compiler_env.sh stock --cache-tag $tag)"
fi
export TT_METAL_RUNTIME_ROOT=$WT TT_METAL_HOME=$WT PYTHONPATH=$WT/ttnn:$WT TT_LLK2_DATAMOVE_DEBUG=1
cd $WT
mkdir -p "$out"
echo "compiler=$comp mode=$mode TT_METAL_CACHE=$TT_METAL_CACHE SFPI=$TT_METAL_SFPI_PATH head=$(git -C $WT rev-parse --short HEAD) $(date -Is)" | tee -a $out/summary.txt
rc=0
for c in $CASES; do
  extra=()
  [ "$c" = neg_typecast ] && extra=(--b-env DM_NEG=1)
  pre=()
  [ "$mode" = ttsim ] && pre=($T/ttsim_env.sh bh --)
  t0=$(date +%s)
  timeout 5400 "${pre[@]}" python $T/compare/compare.py kernel \
    --case $T/compare/cases/datamove.py:$c --tol '{"bit_exact": true}' --save $out/save \
    --a-env TT_LLK2_TRACE_DIR=$out/trace_${c} --b-env TT_LLK2_TRACE_DIR=$out/trace_${c} "${extra[@]}" \
    --out $out/$c.json > $out/$c.log 2>&1
  r=$?
  want=0; [ "$c" = neg_typecast ] && want=1
  [ $r -eq $want ] && s=OK || { s=BAD; rc=1; }
  # keep10 cases: B must have kept 1.0 (the hook's MISS line); every other case must not print one
  if [[ $c == *keep10* ]]; then grep -q LLK2_SWITCH_MISS $out/$c.log || { s=BAD; rc=1; }
  else grep -q LLK2_SWITCH_MISS $out/$c.log && { s=BAD; rc=1; }; fi
  echo "$s $c rc=$r want=$want $(( $(date +%s) - t0 ))s $(grep -E 'LLK2_SWITCH|note:|verdict' $out/$c.log | sed 's/ src=.*//' | sort | uniq -c | tr '\n' ' ' | cut -c1-400)" | tee -a $out/summary.txt
done
grep -h "^LLK2_DATAMOVE" $out/*.log 2>/dev/null | sort -u > $out/selection.txt
echo "selection: $(grep -c -- '-> 2.0' $out/selection.txt) to 2.0, $(grep -c -- '-> 1.0' $out/selection.txt) kept on 1.0" | tee -a $out/summary.txt
python $T/datamove_ids.py $out --variants /localdev/pmilenkovic/llk2-regen-data/wan22_t2v_qb2-20261211-2106/evidence/kernel:datamove/variants.json --json $out/ids.json > $out/ids.txt 2>&1
echo "ids rc=$? $(grep -c '^BAD' $out/ids.txt) bad case(s); $(grep 'reproduced:' $out/ids.txt | head -1)" | tee -a $out/summary.txt
if [ "$comp" = ivan ]; then $T/fold_check.sh "$TT_METAL_CACHE" > $out/fold_check.txt 2>&1; echo "fold_check rc=$? $(tail -1 $out/fold_check.txt)" | tee -a $out/summary.txt; fi
exit $rc
