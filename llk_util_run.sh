#!/bin/bash
# llk_util_run.sh NAME -- COMMAND...   (COMMAND may use $PROF as the tracy output dir)
# Runs COMMAND twice: normal build and LLK-null build (TT_METAL_LLK_NULL / trial TT_LLK_NULL), and keeps each
# arm's ops_perf_results CSVs and log under generated/test_reports/llk_util/NAME/<arm>/.
name=$1; shift; [ "$1" = "--" ] && shift
skip="argmax|topk|top_k|sampl|embedding|sort|sdpa|cq_|dispatch|gdn|deltanet|conv1d${LLK_SKIP_EXTRA:+|$LLK_SKIP_EXTRA}"
out=$PWD/generated/test_reports/llk_util/$name
for arm in ${ARMS:-base null}; do
  unset TT_METAL_LLK_NULL TT_METAL_LLK_NULL_SKIP TT_LLK_NULL TT_LLK_NULL_SKIP
  if [ $arm = null ]; then export TT_METAL_LLK_NULL=. TT_METAL_LLK_NULL_SKIP="$skip" TT_LLK_NULL=. TT_LLK_NULL_SKIP="$skip"; fi
  export PROF=$PWD/generated/llk_util_prof/$name/$arm
  rm -rf $PROF; mkdir -p $PROF $out/$arm
  [ -n "$RESET" ] && { tt-smi -r > /dev/null 2>&1 || true; }
  start=$(date +%s)
  TT_METAL_CACHE=/tmp/llk_util_cache_$arm timeout -k 30 ${ARM_TIMEOUT:-1800} bash -c "$*" > $out/$arm/run.log 2>&1; rc=$?
  find $PROF generated/profiler -newermt "@$start" -name "ops_perf_results_*.csv" -exec cp {} $out/$arm/ \; 2>/dev/null
  echo "=== $name $arm rc=$rc secs=$(( $(date +%s) - start )) nulled=$(grep -c -E "TT_(METAL_)?LLK_NULL: " $out/$arm/run.log) csv=$(ls $out/$arm/*.csv 2>/dev/null | wc -l)"
  grep -E "passed|failed|Timeout|TT_THROW|Error" $out/$arm/run.log | tail -3 || true
  [ $rc = 124 ] && [ $arm = base ] && { echo "base timed out; skip null"; break; }
done

exit 0
