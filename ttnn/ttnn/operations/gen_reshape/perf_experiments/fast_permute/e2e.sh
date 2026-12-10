#!/usr/bin/env bash
# e2e.sh <case> <base|cand> -> op DEVICE KERNEL DURATION median (launches 2..N) + g6 zone medians, real op host,
# mover kernel from this dir's e2e_<arm>/ snapshot.
R=/localdev/pmilojevic/campaign/bh-qb-15/slots/chip1
cd $R
D=ttnn/ttnn/operations/gen_reshape/perf_experiments/fast_permute
export TT_METAL_HOME=$R PYTHONPATH=$R:$R/$D FP_E2E_DIR=$R/$D/e2e_$2; unset TT_METAL_SIMULATOR TT_METAL_PROFILER_DIR
source python_env/bin/activate
c=$1; L=$D/logs; mkdir -p $L; log=$L/e2e_${c}_$2.log
for try in 1 2; do
  BENCH_CASES=$c BENCH_IMPL=gen TRACY_NO_WEB_SERVER=1 scripts/run_safe_pytest.sh --profile --no-py-zones \
      generated/meta/gen_reshape/bench/bench_cases.py::test_bench -p fp_plugin > $log 2>&1
  csv=$(grep -o 'PROFILER CSV: .*' $log | sed 's/PROFILER CSV: //')
  [ -n "$csv" ] && break
done
grep -E 'FP_PLUGIN|BENCH_OK|FAILED|SAFE_PYTEST_RESULT' $log | head -4
python3 ttnn/ttnn/operations/gen_reshape/perf_experiments/_coord2/parse.py $log $c $2
