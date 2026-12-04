#!/usr/bin/env bash
# nan_scan_trisc: one profiled same-process A/B session per case (nst_ab.py: stock, the op as it is, the candidate).
# Usage: nst_bench.sh <tag> <case> [<case> ...]
#   env NST_DEFINES (candidate defines), NST_KERNELS (candidate kernels, default kernels/), NST_ORDER (default
#   stock,op,nst), BENCH_LAUNCHES (default 6), G6_TO_LAYOUT_STAGE_ZONES.
cd /localdev/pmilojevic/campaign/bh-lb-18/slots/chip2 || exit 1
source python_env/bin/activate
D=ttnn/ttnn/operations/g6_to_layout/perf_experiments/nan_scan_trisc
export TT_METAL_HOME=$PWD PYTHONPATH=$PWD:$PWD/$D
unset TT_METAL_SIMULATOR TT_METAL_PROFILER_DIR
L=$D/logs; mkdir -p $L
tag=$1; shift
order=${NST_ORDER:-stock,op,nst}
for c in "$@"; do
  log=$L/${tag}_$c.log
  for attempt in 1 2; do
    NST_ORDER=$order BENCH_FORM=ab BENCH_LAUNCHES=${BENCH_LAUNCHES:-6} BENCH_CASES=$c TRACY_NO_WEB_SERVER=1 \
      scripts/run_safe_pytest.sh --profile --no-py-zones --no-precompile $D/nst_ab.py -p nst_plugin --import-mode=prepend > $log 2>&1
    csv=$(grep -aoE 'SAFE_PYTEST: PROFILER CSV: \S+' $log | tail -1 | awk '{print $4}')
    [ -n "$csv" ] && [ -f "$csv" ] && break
  done
  ok=$(grep -ac '^BENCH_OK' $log)
  echo "$tag $c defs=${NST_DEFINES:-} order=$order ok=$ok csv=$csv" | tee -a $L/results.txt
  if [ -z "$csv" ] || [ ! -f "$csv" ]; then echo "  NO_CSV (tail of log:)" | tee -a $L/results.txt; tail -5 $log; continue; fi
  python3 $D/tools/groups.py "$csv" "$order" | tee -a $L/results.txt
done
