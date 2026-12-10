#!/usr/bin/env bash
# run.sh <kernel base|cf> <lanes> <case>  -> median DEVICE KERNEL DURATION (launches 2..12) + zone medians
cd /localdev/pmilojevic/campaign/bh-qb-15/slots/chip1
export TT_METAL_HOME=$PWD PYTHONPATH=$PWD; unset TT_METAL_SIMULATOR TT_METAL_PROFILER_DIR
source python_env/bin/activate
k=$1; lanes=$2; c=$3
D=ttnn/ttnn/operations/gen_reshape/perf_experiments/lane_walk; L=$D/logs; mkdir -p $L
log=$L/${c}_${k}_${lanes}.log
LW_KERNEL=$k LW_LANES=$lanes TRACY_NO_WEB_SERVER=1 scripts/run_safe_pytest.sh --profile --no-py-zones "$D/test_lane_walk.py::test_perf[$c]" --rootdir=$D --confcutdir=$PWD > $log 2>&1
grep -E 'LW_OK|FAILED|Error|error:' $log | head -5
csv=$(grep -o 'PROFILER CSV: .*' $log | sed 's/PROFILER CSV: //')
python3 - "$csv" "$c" "$k" "$lanes" <<'PY'
import csv, sys, statistics
rows=[r for r in csv.DictReader(open(sys.argv[1])) if r["DEVICE KERNEL DURATION [ns]"].strip()][-12:]
d=[int(r["DEVICE KERNEL DURATION [ns]"]) for r in rows][1:]
print(f"RESULT {sys.argv[2]} {sys.argv[3]} lanes={sys.argv[4]} n={len(d)} median={statistics.median(d):.0f} min={min(d)} max={max(d)}")
PY
[ -n "$ZONES" ] && python3 $D/../_coord2/zones.py $(dirname $csv)/profile_log_device.csv | grep g6
echo CSV $csv
