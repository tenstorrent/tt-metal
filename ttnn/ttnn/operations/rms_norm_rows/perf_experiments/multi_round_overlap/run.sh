#!/bin/bash
# usage: RMS_MR_VARIANT=base|mr RMS_MR_MIN_BR=N run.sh <test_id_k> [zones]
cd "$(dirname "$0")/../../../../../.."
source python_env/bin/activate
D=ttnn/ttnn/operations/rms_norm_rows/perf_experiments/multi_round_overlap
out=$(scripts/run_safe_pytest.sh --profile --no-py-zones $D/test_mr_perf.py -k "$1" 2>&1)
csvp=$(echo "$out" | grep "SAFE_PYTEST: PROFILER CSV" | awk '{print $NF}')
echo "$out" | grep -E "SAFE_PYTEST_RESULT|passed|failed|Error|PCC" | tail -4
echo "variant=${RMS_MR_VARIANT:-mr} minbr=${RMS_MR_MIN_BR:-2} k=$1 csv=$csvp"
python3 -c "
import csv;r=list(csv.DictReader(open('$csvp')))
for x in r: print('DEVICE_KERNEL_NS', x['DEVICE KERNEL DURATION [ns]'])"
[ -n "$2" ] && python3 generated/solo_tools/zones.py $(dirname $csvp)/profile_log_device.csv | grep -E "risc|WR-|RD-|CO-|KERNEL"
