#!/bin/bash
# usage: run_variant.sh <kernel_dir_name> <result_tag>  (from the tt-metal root)
E=$(cd "$(dirname "$0")" && pwd)
PYTHONPATH=$E/plugin AGRN_KDIR=$E/$1 CCL_PERF_EXPERIMENTS=5 CCL_PERF_OUT=$E/results/$2 CCL_PERF_CASES=ids:73e2c368790d \
  scripts/run_safe_pytest.sh --no-precompile eval/golden_tests/all_gather_rms_norm/perf_measure.py -p agrn_kdir_oh -s > $E/results/$2.log 2>&1
echo "$2 rc=$?"
grep -v "riscv-tt-elf-g++" $E/results/$2.log | grep -E "fastest chip|slowest chip|PASSED|FAILED|SAFE_PYTEST_RESULT" | cut -c1-120
