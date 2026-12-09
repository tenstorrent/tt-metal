#!/bin/bash
# usage: RMF_DEFS=sumz,... sumz.sh <case>  -> zone_table collapse of the per-RISC sum zones (wait times)
cd /localdev/pmilojevic/campaign/bh-qb-15/slots/chip0; source python_env/bin/activate; export TT_METAL_HOME=$PWD
B=ttnn/ttnn/operations/gen_typecast/perf_experiments/rm_faster_movers/bench_rmf.py
log=$(mktemp /tmp/rmfz.XXXX)
BENCH_LAUNCHES=4 BENCH_SIDE=op BENCH_CASES=$1 TRACY_NO_WEB_SERVER=1 scripts/run_safe_pytest.sh --profile --no-py-zones $B::test_bench --import-mode=prepend > $log 2>&1
dcsv=$(grep -o '/[^ ]*profile_log_device\.csv' $log | tail -1); [ -z "$dcsv" ] && dcsv=$(ls -t $(find generated/profiler -name profile_log_device.csv -mmin -5) | head -1)
echo "csv=$dcsv"
python3 .claude/skills/tooling/scripts/zone_table.py $dcsv --programs=-1: --grid 2>&1 | grep -E "kernel span|per-core|y=|NCRISC|BRISC|  0   1"
rm -f $log
