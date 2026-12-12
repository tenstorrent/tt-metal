#!/bin/bash
# usage: binary_ng_run.sh <stock|ivan> <ttsim|board> <out dir> [case ...]
#   binary_ng kernels (k:binary_ng_*, 12 variants, 7 sources) at kernel level: compare.py kernel on the real ttnn
#   add / subtract / multiply (compare/cases/binary_ng.py), A = TT_LLK2 unset (1.0), B = TT_LLK2=1 (2.0), judged
#   bit-exact, with this worktree's own build (PYTHONPATH=<wt>/ttnn:<wt>; TT_METAL_HOME = TT_METAL_RUNTIME_ROOT = <wt>).
#   ttsim: single-chip bh (slow dispatch); board: run it inside `regen board run`. ivan uses the fold-dump cache.
#   Default cases: ttsim = all but the large traced shapes; board = all. neg_* get BNG_NEG=1 on B and must fail.
#   Each case's trace (<out>/trace_<case>) is checked by binary_ng_trace_check.py (variant id on A (1.0 events), a 2.0 twin on B, one of them the twin of the source A compiled for that id).
set -u
comp=$1; mode=$2; out=$3; shift 3
W=/localdev/pmilenkovic/llk2-regen-work/wan22_t2v_qb2-20261211-2106
WT=$W/wt-k-binary_ng
source /localdev/pmilenkovic/llk2-regen-data/wan22_t2v_qb2-20261211-2106/evidence/infra-base/env.sh
source $W/base/python_env/bin/activate
export REGEN_RUN_ID=wan22_t2v_qb2-20261211-2106
T=$WT/tools/llk2_regen
tag=k-binary_ng-$mode
if [ "$comp" = ivan ]; then
  eval "$($T/compiler_env.sh ivan --cache-tag $tag --fold-dump)"
else
  eval "$($T/compiler_env.sh stock --cache-tag $tag)"
fi
export TT_METAL_RUNTIME_ROOT=$WT TT_METAL_HOME=$WT PYTHONPATH=$WT/ttnn:$WT
cd $WT
mkdir -p "$out"
if [ $# -gt 0 ]; then CASES="$*"
else CASES=$(python $T/compare/cases/binary_ng.py list $([ "$mode" = board ] && echo all || echo ttsim) | awk '{print $1}'); fi
echo "compiler=$comp mode=$mode TT_METAL_CACHE=$TT_METAL_CACHE SFPI=$TT_METAL_SFPI_PATH head=$(git -C $WT rev-parse --short HEAD)" | tee -a $out/summary.txt
rc=0
for c in $CASES; do
  extra=()
  case $c in neg_*) extra=(--b-env BNG_NEG=1);; esac
  pre=()
  [ "$mode" = ttsim ] && pre=($T/ttsim_env.sh bh --)
  t0=$(date +%s)
  timeout 3000 "${pre[@]}" python $T/compare/compare.py kernel \
    --case $T/compare/cases/binary_ng.py:$c --tol '{"bit_exact": true, "nonfinite": 0}' \
    --a-env TT_LLK2_TRACE_DIR=$out/trace_${c} --b-env TT_LLK2_TRACE_DIR=$out/trace_${c} "${extra[@]}" \
    --out $out/$c.json > $out/$c.log 2>&1
  r=$?
  want=0; case $c in neg_*) want=1;; esac
  [ $r -eq $want ] && s=OK || { s=BAD; rc=1; }
  tr=$(python $T/binary_ng_trace_check.py $out/trace_${c} $c 2>&1 | tail -1)
  case "$tr" in OK*) ;; *) s=BAD; rc=1;; esac
  echo "$s $c rc=$r want=$want wall=$(( $(date +%s) - t0 ))s $(grep -E 'LLK2_SWITCH|note:|verdict|max_rel|ERROR' $out/$c.log | sort | uniq -c | tr '\n' ' ' | cut -c1-400) | $tr" | tee -a $out/summary.txt
done
if [ "$comp" = ivan ]; then $T/fold_check.sh "$TT_METAL_CACHE" > $out/fold_check.txt 2>&1; echo "fold_check rc=$? $(tail -1 $out/fold_check.txt)" | tee -a $out/summary.txt; fi
exit $rc
