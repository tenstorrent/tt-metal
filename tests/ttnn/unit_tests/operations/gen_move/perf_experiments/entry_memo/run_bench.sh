#!/bin/bash
# run_bench.sh TAG: 3 runs x {c1_half,c1_full,c1_d0} x {gen,memo,stock}, impl order alternated per run.
cd /localdev/pmilojevic/campaign/bh-qb-15/slots/chip0; source python_env/bin/activate; export TT_METAL_HOME=$PWD
D=tests/ttnn/unit_tests/operations/gen_move/perf_experiments/entry_memo; tag=${1:-r}; mkdir -p $D/logs/$tag
for run in 1 2 3; do
  if [ $((run % 2)) = 1 ]; then order="gen memo stock"; else order="stock memo gen"; fi
  for c in c1_half c1_full c1_d0; do for impl in $order; do
    L=$D/logs/$tag/${c}_${impl}_${run}.log
    BENCH_IMPL=$impl BENCH_CASES=$c scripts/run_safe_pytest.sh $D/bench_cases_memo.py::test_bench > $L 2>&1
    echo "$c $impl run$run $(grep -aoE 'call_us_median_launch2_on=[0-9.]+' $L) $(grep -aoE 'programs_per_launch=[0-9]+' $L) $(grep -aE 'SAFE_PYTEST_RESULT' $L | tail -1)"
  done; done
done
