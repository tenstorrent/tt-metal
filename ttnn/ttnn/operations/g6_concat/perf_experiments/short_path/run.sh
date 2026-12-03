#!/usr/bin/env bash
# run.sh <out.tsv> <label|ENV=VAL ...>... : copy of perf1/run.sh that keeps logs in this dir.
set -u
cd /localdev/pmilojevic/campaign/bh-lb-18/slots/chip7
source python_env/bin/activate
export TT_METAL_HOME=$PWD PYTHONPATH=$PWD TRACY_NO_WEB_SERVER=1
D=ttnn/ttnn/operations/g6_concat/perf_experiments/short_path; L=$D/logs; mkdir -p $L
out=$1; shift
for spec in "$@"; do
  label=${spec%%|*}; envs=${spec#*|}
  log=$L/$label.log
  for attempt in 1 2 3; do
    env $envs scripts/run_safe_pytest.sh --profile --no-py-zones generated/meta/g6_concat/bench/bench_cases.py::test_bench > $log 2>&1
    csv=$(grep -a '^SAFE_PYTEST: PROFILER CSV:' $log | tail -1 | sed 's/^SAFE_PYTEST: PROFILER CSV: //')
    case "$envs" in *BENCH_IMPL=stock*) op=Concat ;; *) op=GenericOp ;; esac
    summ=""
    [ -n "$csv" ] && summ=$(python3 .claude/skills/tooling/scripts/ops_csv.py summary "$csv" --op $op --skip-first 1 2>/dev/null | awk '$1 ~ /^[0-9]+$/ {print "n="$1" cores="$3" median="$5" min="$6" max="$7" BRISC="$11" NCRISC="$12}' | head -1)
    n=$(echo "$summ" | grep -o '^n=[0-9]*' | cut -d= -f2)
    [ "${n:-0}" -ge 11 ] && break
    echo "retry $label attempt $attempt n=${n:-none}" >&2
  done
  ok=$(grep -ac '^BENCH_OK' $log)
  res=$(grep -a '^SAFE_PYTEST_RESULT' $log | tail -1 | awk '{print $2}')
  span=""
  if [ -n "$csv" ]; then
    dev=$(dirname "$csv")/profile_log_device.csv
    span=$(python3 $D/span.py "$dev" 2>/dev/null)
  fi
  printf '%s\t%s\t%s\tok=%s\t%s\t%s\t%s\n' "$label" "$envs" "$res" "$ok" "$summ" "$span" "$csv" | tee -a $out
done
