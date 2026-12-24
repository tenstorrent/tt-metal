#!/bin/bash
# usage: RMS_VARIANT=baseline|variant [RMS_CHUNK=n] run.sh <pytest -k token> [zones]
cd "$(dirname "$0")/../../../../../.."
source python_env/bin/activate
T=tests/ttnn/unit_tests/operations/rms_norm_rows_tail_compression
out=$(scripts/run_safe_pytest.sh --profile --no-py-zones $T/test_tc_perf.py -k "$1" 2>&1)
csvp=$(echo "$out" | grep "SAFE_PYTEST: PROFILER CSV" | awk '{print $NF}')
echo "$out" | grep -E "SAFE_PYTEST_RESULT|passed|failed|Error|assert" | tail -4
echo "variant=${RMS_VARIANT:-variant} chunk=${RMS_CHUNK:-10} k=$1 csv=$csvp"
python3 -c "
import csv;r=list(csv.DictReader(open('$csvp')))
for x in r: print('DEVICE_KERNEL_NS', x['DEVICE KERNEL DURATION [ns]'])"
[ -n "$2" ] && python3 generated/solo_tools/zones.py $(dirname $csvp)/profile_log_device.csv | grep -E "risc|WR-|RD-|CO-|KERNEL"
