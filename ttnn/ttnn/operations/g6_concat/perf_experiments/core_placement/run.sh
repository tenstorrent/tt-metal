#!/usr/bin/env bash
# run.sh <out.tsv> <label|ENV=VAL ...>... : the coordinator's perf1/run.sh, logs kept in this dir, plus the
# measured start skew (skew.py) of each run. One profiled bench process per label, median of launches 2..12.
set -u
cd /localdev/pmilojevic/campaign/bh-lb-18/slots/chip7
source python_env/bin/activate
export TT_METAL_HOME=$PWD PYTHONPATH=$PWD TRACY_NO_WEB_SERVER=1
X=ttnn/ttnn/operations/g6_concat/perf_experiments/core_placement; L=$X/logs; mkdir -p $L
out=$1; shift
for spec in "$@"; do
  label=${spec%%|*}; envs=${spec#*|}
  log=$L/$label.log
  for attempt in 1 2 3 4 5; do
    env $envs scripts/run_safe_pytest.sh --profile --no-py-zones generated/meta/g6_concat/bench/bench_cases.py::test_bench > $log 2>&1
    csv=$(grep -a '^SAFE_PYTEST: PROFILER CSV:' $log | tail -1 | sed 's/^SAFE_PYTEST: PROFILER CSV: //')
    case "$envs" in *BENCH_IMPL=stock*) op=Concat ;; *) op=GenericOp ;; esac
    summ=""
    [ -n "$csv" ] && summ=$(python3 .claude/skills/tooling/scripts/ops_csv.py summary "$csv" --op $op --skip-first 1 2>/dev/null | awk '$1 ~ /^[0-9]+$/ {print "n="$1" cores="$3" median="$5" min="$6" max="$7}' | head -1)
    n=$(echo "$summ" | grep -o '^n=[0-9]*' | cut -d= -f2)
    [ "${n:-0}" -ge 11 ] && break
    echo "retry $label attempt $attempt n=${n:-none}" >&2
  done
  sk=""
  [ -n "$csv" ] && sk=$(python3 $X/skew.py "$(dirname "$csv")/profile_log_device.csv" 2>/dev/null)
  ok=$(grep -ac '^BENCH_OK' $log)
  res=$(grep -a '^SAFE_PYTEST_RESULT' $log | tail -1 | awk '{print $2}')
  printf '%s\t%s\tok=%s\t%s\t%s\t%s\t%s\n' "$label" "$res" "$ok" "$summ" "$sk" "$envs" "$csv" | tee -a $out
done
