#!/usr/bin/env bash
# usage: run.sh <tag> <case> [ENV=VAL ...]   e.g. run.sh lead_l1352_rh_wh_1 l1352 BENCH_LEAD=1 HALF_MODE=rh_wh
cd /localdev/pmilojevic/campaign/bh-qb-15/slots/chip0; source python_env/bin/activate 2>/dev/null
E=ttnn/ttnn/operations/g6_slice/perf_experiments/half_tile_narrow_col
export TT_METAL_HOME=$PWD PYTHONPATH=$PWD:$PWD/$E
L=$E/logs; tag=$1; c=$2; shift 2
env "$@" BENCH_CASES=$c TRACY_NO_WEB_SERVER=1 timeout 1500 scripts/run_safe_pytest.sh --profile --no-py-zones -p half_plugin generated/meta/g6_slice/bench/bench_cases.py::test_bench > $L/$tag.log 2>&1
echo "$tag rc=$? $(grep -a BENCH_DEVICE $L/$tag.log | grep -o 'worker_grid=[0-9x]*') $(grep -ac BENCH_OK $L/$tag.log)ok $(grep -a -m1 -o 'HALF_MODE [a-z=_ 0-9A-Za-z]*' $L/$tag.log)"
csv=$(grep -a "PROFILER CSV:" $L/$tag.log | tail -1 | sed "s/.*PROFILER CSV: //")
if [ -n "$csv" ]; then cp $csv $L/$tag.csv
python3 generated/meta/g6_slice/bench/median.py $L/$tag.csv | sed "s|^[^:]*: ||" | sed "s/^/$tag: /" | tee -a $L/medians.txt; fi
