#!/bin/bash
# usage: [SPLIT_RD_FRAC=..] [SPLIT_RD_FORMULA=..] [SPLIT_RD_MAP=..] [RMS_ABLATE=..] run.sh <variant|orig> <test_id_k> [zones]
cd "$(dirname "$0")/../../../../../.."
source python_env/bin/activate
D=ttnn/ttnn/operations/rms_norm_rows/perf_experiments/split_input_reads
T=$D/test_sir_perf.py; [ "$1" = orig ] && T=$D/test_sir_perf_orig.py
out=$(scripts/run_safe_pytest.sh --profile --no-py-zones $T -k "$2" 2>&1)
csvp=$(echo "$out" | grep "SAFE_PYTEST: PROFILER CSV" | awk '{print $NF}')
echo "$out" | grep -E "SAFE_PYTEST_RESULT|passed|failed|Error|killed|timeout" | tail -4
echo "pkg=$1 frac=${SPLIT_RD_FRAC:-0} formula=${SPLIT_RD_FORMULA:-} abl=${RMS_ABLATE:-none} k=$2 csv=$csvp"
python3 -c "
import csv;r=list(csv.DictReader(open('$csvp')))
for x in r: print('DEVICE_KERNEL_NS', x['DEVICE KERNEL DURATION [ns]'])"
[ -n "$3" ] && python3 generated/solo_tools/zones.py $(dirname $csvp)/profile_log_device.csv | grep -E "risc|WR-|RD-|CO-norm|KERNEL"
[ -n "$3" ] && cp $(dirname $csvp)/profile_log_device.csv $D/logs/$3.csv
exit 0
