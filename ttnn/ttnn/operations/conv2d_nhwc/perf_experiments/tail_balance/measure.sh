#!/bin/bash
# usage: [TB_*=...] [ZONES=1] measure.sh case_id [case_id ...]
# One fresh profiled session (private profiler dir); prints DEVICE KERNEL DURATION [ns] per conv + per-core end p50/max.
cd /localdev/ipotkonjak/opgen-conv/sessions/2026_11_26/1602_ipotkonjak_conv2d-eval/clones/conv2d_nhwc_run1/tt-metal
source python_env/bin/activate
export CHIP=${CHIP:-1}
export TT_METAL_PROFILER_DIR=${TT_METAL_PROFILER_DIR:-/tmp/tail_prof}
mkdir -p $TT_METAL_PROFILER_DIR
H=ttnn/ttnn/operations/conv2d_nhwc/perf_experiments/tail_balance
T=$H/test_tail_balance.py
ids=""; for c in "$@"; do ids="$ids $T::test_tail_balance[$c]"; done
before=$(ls -t $TT_METAL_PROFILER_DIR/reports/*/ops_perf_results*.csv 2>/dev/null | head -1)
out=$(scripts/run_safe_pytest.sh --profile $ids --import-mode=prepend 2>&1)
echo "$out" | grep -E " passed| failed|HANG|hang detected|Error|PCC" | grep -v DEBUG | tail -4
csv=$(ls -t $TT_METAL_PROFILER_DIR/reports/*/ops_perf_results*.csv | head -1)
if [ "$csv" = "$before" ]; then echo "NO NEW REPORT"; echo "$out" | grep -v DEBUG | tail -30; exit 1; fi
python3 -c "
import csv
for x in csv.DictReader(open('$csv')):
    if 'eneric' in x['OP CODE']:
        print('kernel_ns', x['DEVICE KERNEL DURATION [ns]'], 'cores', x['CORE COUNT'])
"
python3 $H/percore.py $TT_METAL_PROFILER_DIR/.logs/profile_log_device.csv ${PERCORE_ARGS:-summary}
