#!/bin/bash
# Usage: EPI_CELLS="cfg:m1,m2;cfg2:m3" run.sh <tag>   -- one device session over the cells, EPI lines printed.
TT=$(cd "$(dirname "$0")"/../../../../../.. && pwd)
D=$TT/ttnn/ttnn/operations/gen_dit_minimal_matmul_addcmul_fused/perf_experiments/epilogue_sfpu_fast
mkdir -p $D/logs
cd $TT
source python_env/bin/activate
scripts/run_safe_pytest.sh --run-all --import-mode=prepend $D/test_epi_bench.py -k "${EPI_K:-test_epi}" > $D/logs/$1.txt 2>&1
echo "exit=$?"
grep -E "^EPI [a-z]|SAFE_PYTEST_RESULT|^FAILED|^ERROR|AssertionError|hang" $D/logs/$1.txt | grep -v "^EPI [a-z_0-9]* [a-zA-Z0-9]* ns=" | head -40
