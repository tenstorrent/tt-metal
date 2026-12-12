#!/bin/bash
# usage: misc_kernel_run.sh <stock|ivan> <ttsim|board> <out dir> case ...
#   kernel:misc group (k:layer_norm_layernorm_9ccc0c3e + siblings) kernel level: compare.py kernel on the real ttnn ops
#   (compare/cases/misc.py), A = TT_LLK2 unset (1.0), B = TT_LLK2=1 (2.0), with this worktree's own build
#   (PYTHONPATH=<wt>/ttnn:<wt>; TT_METAL_HOME = TT_METAL_RUNTIME_ROOT = <wt>). Tolerance class per case prefix, from
#   the run's run.yaml: ln_/sm_ composite (kernel class: pcc 0.9999, max_rel 0.02), un_/lerp_ sfpu, mm_ matmul.
#   Verdict: a positive case must pass its tolerance class AND be bit-exact (metrics.bit_exact on every output: every
#   2.0 kernel here keeps 1.0's arithmetic order, so anything else is a regression); mm_tail_* is judged as
#   data_movement (bit-exact only). neg_* cases get MISC_NEG=1 on B (a different input) and must fail the tolerance;
#   negk_* cases build B's 2.0 kernel with a test-only define (NEGK_DEFINES in misc.py, appended to SFPI_EXTRA_FLAGS
#   on B, in a fresh JIT cache) and must not be bit-exact. ttsim: single-chip bh (slow dispatch); board: inside
#   `regen board run`. ivan uses the fold-dump cache and runs fold_check at the end. Trace logs per case under
#   <out>/trace_<case> (kernel ids, sources, defines). Env MISC_TAG overrides the cache tag suffix.
set -u
comp=$1; mode=$2; out=$3; shift 3
CASES="$*"
W=/localdev/pmilenkovic/llk2-regen-work/wan22_t2v_qb2-20261211-2106
WT=$W/wt-k-misc
RUN=/localdev/pmilenkovic/llk2-model-regen/runs/wan22_t2v_qb2-20261211-2106
source /localdev/pmilenkovic/llk2-regen-data/wan22_t2v_qb2-20261211-2106/evidence/infra-base/env.sh
source $W/base/python_env/bin/activate
export REGEN_RUN_ID=wan22_t2v_qb2-20261211-2106
T=$WT/tools/llk2_regen
tag=k-misc-$mode${MISC_TAG:-}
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
bitexact() {  # all outputs of a compare JSON bit-exact -> True / False / None (no outputs)
  python3 -c "import json,sys
try:
    o = json.load(open(sys.argv[1])).get('outputs') or []
    print(all(x.get('metrics', {}).get('bit_exact') for x in o) if o else None)
except Exception:
    print(None)" "$1"
}
for c in $CASES; do
  base=${c#neg_}
  base=${base#negk_}
  tolarg=()
  case $base in
    mm_tail*) cls=data_movement; tolarg=(--tol '{"bit_exact": true}') ;;
    ln*|sm*) cls=kernel ;;
    un*|lerp*) cls=sfpu ;;
    mm*) cls=matmul ;;
    *) cls=kernel ;;
  esac
  extra=()
  kind=pos
  cache_save=$TT_METAL_CACHE
  if [ "${c#neg_}" != "$c" ]; then extra=(--b-env MISC_NEG=1); kind=neg; fi
  if [ "${c#negk_}" != "$c" ]; then
    kind=negk
    def=$(cd $T/compare/cases && python3 -c "import misc; print(misc.NEGK_DEFINES['$c'])")
    extra=(--b-env "SFPI_EXTRA_FLAGS=${SFPI_EXTRA_FLAGS:-} -D$def")
    export TT_METAL_CACHE=$cache_save-negk-$c
    rm -rf "$TT_METAL_CACHE"
  fi
  [ ${#tolarg[@]} -gt 0 ] || tolarg=(--tol-run $RUN --tol-class $cls)
  pre=()
  [ "$mode" = ttsim ] && pre=($T/ttsim_env.sh bh --)
  timeout ${MISC_TIMEOUT:-3000} "${pre[@]}" python $T/compare/compare.py kernel \
    --case $T/compare/cases/misc.py:$c "${tolarg[@]}" \
    --a-env TT_LLK2_TRACE_DIR=$out/trace_${c} --b-env TT_LLK2_TRACE_DIR=$out/trace_${c} "${extra[@]}" \
    --out $out/$c.json > $out/$c.log 2>&1
  r=$?
  export TT_METAL_CACHE=$cache_save
  be=$(bitexact $out/$c.json)
  case $kind in
    pos) want="rc=0 bit_exact"; [ $r -eq 0 ] && [ "$be" = True ] ;;
    neg) want="rc=1"; [ $r -eq 1 ] ;;
    negk) want="not bit_exact"; [ $r -le 1 ] && [ "$be" = False ] ;;
  esac
  [ $? -eq 0 ] && s=OK || { s=BAD; rc=1; }
  echo "$s $c class=$cls rc=$r bit_exact=$be want=[$want] $(grep -E 'LLK2_SWITCH|note:|verdict' $out/$c.log | sort | uniq -c | tr '\n' ' ' | cut -c1-600)" | tee -a $out/summary.txt
done
if [ "$comp" = ivan ]; then $T/fold_check.sh "$TT_METAL_CACHE" > $out/fold_check.txt 2>&1; echo "fold_check rc=$? $(tail -1 $out/fold_check.txt)" | tee -a $out/summary.txt; fi
exit $rc
