#!/usr/bin/env bash
# usage: run.sh <tag> <case> [ENV=...]   ENV: RTNOC=1, RTNOC_MIN_CORES=n, BENCH_* of the shared bench
cd /localdev/pmilojevic/campaign/bh-qb-15/slots/chip0; source python_env/bin/activate 2>/dev/null
D=ttnn/ttnn/operations/g6_slice/perf_experiments/rt_noc_one_group
export TT_METAL_HOME=$PWD PYTHONPATH=$PWD:$PWD/$D
tag=$1; c=$2; shift 2
L=$D/runs/$tag.log
env "$@" BENCH_CASES=$c TRACY_NO_WEB_SERVER=1 timeout 1500 scripts/run_safe_pytest.sh --profile --no-py-zones generated/meta/g6_slice/bench/bench_cases.py::test_bench -p rtnoc_plugin > $L 2>&1
echo "$tag rc=$? $(grep -a BENCH_DEVICE $L | grep -o 'worker_grid=[0-9x]*') $(grep -ac BENCH_OK $L)ok"
csv=$(grep -a "PROFILER CSV:" $L | tail -1 | sed "s/.*PROFILER CSV: //")
[ -n "$csv" ] && cp $csv $D/runs/$tag.csv && python3 generated/meta/g6_slice/bench/median.py $D/runs/$tag.csv | sed "s|^[^:]*: ||" | sed "s/^/$tag: /" | tee -a $D/runs/medians.txt
