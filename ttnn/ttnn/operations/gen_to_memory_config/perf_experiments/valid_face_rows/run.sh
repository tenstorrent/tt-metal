#!/bin/bash
# run.sh <tag> <case> <variant>[,<variant>...] : one profiled bench process PER variant (the device profiler kept only
# the first variant's launches when several ran in one process); appends median of launches 2..12 to logs/results.txt
set -u
ROOT=/localdev/pmilojevic/campaign/bh-qb-15/slots/chip3
E=$ROOT/ttnn/ttnn/operations/gen_to_memory_config/perf_experiments/valid_face_rows
cd $ROOT
source python_env/bin/activate
tag=$1; case=$2; line=""
for v in ${3//,/ }; do
  for attempt in 1 2 3 4; do
    L=$E/logs/${tag}_${case}_${v}.log
    BENCH_CASE=$case BENCH_VARIANTS=$v TRACY_NO_WEB_SERVER=1 scripts/run_safe_pytest.sh --profile --no-py-zones $E/bench_vfr.py --import-mode=prepend > $L 2>&1
    rc=$?
    csv=$(grep -a 'PROFILER CSV' $L | grep -o '/[^ ]*ops_perf_results[^ ]*\.csv' | tail -1)
    ok=$(grep -c "^BENCH_OK" $L)
    if [ $rc -eq 0 ] && [ -n "$csv" ]; then
      line=$(python3 $ROOT/generated/meta/gen_to_memory_config/bench/bench_median.py "$csv" 12 2>&1)
      if echo "$line" | grep -q "launches=12"; then
        echo "$tag $case $v ok=$ok $line" | tee -a $E/logs/results.txt
        break
      fi
    fi
    echo "$tag $case $v attempt $attempt failed rc=$rc csv=$csv $line" | tee -a $E/logs/results.txt
  done
done
