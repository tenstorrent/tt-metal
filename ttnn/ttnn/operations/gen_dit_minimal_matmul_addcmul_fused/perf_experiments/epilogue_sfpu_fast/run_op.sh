#!/bin/bash
# Usage: [OPC_KNOBS=...] [OPC_ORDER=real,copy] run_op.sh <tag> <-k expr>   -- real op vs the op copy, one session.
TT=$(cd "$(dirname "$0")"/../../../../../.. && pwd)
D=$TT/ttnn/ttnn/operations/gen_dit_minimal_matmul_addcmul_fused/perf_experiments/epilogue_sfpu_fast
mkdir -p $D/logs
cd $TT
source python_env/bin/activate
tag=$1; shift
scripts/run_safe_pytest.sh --run-all --import-mode=prepend $D/test_op.py "$@" > $D/logs/$tag.txt 2>&1
echo "exit=$?"
grep -E "^OPC [A-Za-z]|SAFE_PYTEST_RESULT|^FAILED|^ERROR|AssertionError|hang" $D/logs/$tag.txt | grep -v "^OPC [A-Za-z0-9_]* [a-z]* ns=" | head -60
