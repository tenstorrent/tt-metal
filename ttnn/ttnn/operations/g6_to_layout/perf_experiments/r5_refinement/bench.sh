#!/usr/bin/env bash
# Refinement 5 bench: bench.sh <tag> <case>...; env R5_IMPL, R5_LAUNCHES. One summary per case in logs/.
cd /localdev/pmilojevic/campaign/bh-qb-15/slots/chip2 || exit 1
source python_env/bin/activate
export TT_METAL_HOME=$PWD PYTHONPATH=$PWD
unset TT_METAL_SIMULATOR TT_METAL_PROFILER_DIR
L=ttnn/ttnn/operations/g6_to_layout/perf_experiments/r5_refinement/logs
mkdir -p $L
tag=$1; shift
VARS=${R5_VARIANTS:-"[{}]"}
for c in "$@"; do
  log=$L/${tag}_$c.log
  for attempt in 1 2 3 4; do
    R5_CASES=$c R5_VARIANTS="$VARS" TRACY_NO_WEB_SERVER=1 scripts/run_safe_pytest.sh --profile --no-py-zones \
      tests/ttnn/unit_tests/operations/g6_to_layout/probes/test_r5_ab.py::test_ab > $log 2>&1
    csv=$(grep -aoE 'SAFE_PYTEST: PROFILER CSV: \S+' $log | tail -1 | awk '{print $4}')
    [ -n "$csv" ] && [ -f "$csv" ] || continue
    got=$(python3 ttnn/ttnn/operations/g6_to_layout/perf_experiments/r5_refinement/parse.py "$csv" ${R5_LAUNCHES:-4} ${R5_NB:-2} | grep -c '^block')
    [ "$got" -ge "${R5_NB:-2}" ] && break
  done
  grep -aq "1 passed" $log || echo "$c TEST_NOT_PASSED"
  echo "== $c"; python3 ttnn/ttnn/operations/g6_to_layout/perf_experiments/r5_refinement/parse.py "$csv" ${R5_LAUNCHES:-4} ${R5_NB:-2}
done
