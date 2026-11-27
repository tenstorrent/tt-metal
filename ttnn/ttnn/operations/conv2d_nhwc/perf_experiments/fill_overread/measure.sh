#!/bin/bash
# usage: FO_VARIANT=<kernels subdir or empty> [FO_*=...] [ZONES=1] measure.sh case_id [case_id ...]
# One fresh profiled session; prints DEVICE KERNEL DURATION [ns] of each conv (GenericOp) in case order,
# then per-core end p50/max of the LAST case and (ZONES=1) the stage zones of the last case.
cd /localdev/ipotkonjak/opgen-conv/sessions/2026_11_26/1602_ipotkonjak_conv2d-eval/clones/conv2d_nhwc_run1/tt-metal
source python_env/bin/activate
export CHIP=${CHIP:-2}
export TT_METAL_PROFILER_DIR=${TT_METAL_PROFILER_DIR:-/tmp/fo_prof}
mkdir -p $TT_METAL_PROFILER_DIR
E=ttnn/ttnn/operations/conv2d_nhwc/perf_experiments/fill_overread
T=$E/test_fill_overread.py
ids=""; for c in "$@"; do ids="$ids $T::test_fill_overread[$c]"; done
before=$(ls -t $TT_METAL_PROFILER_DIR/reports/*/ops_perf_results*.csv 2>/dev/null | head -1)
out=$(scripts/run_safe_pytest.sh --profile $ids --import-mode=prepend 2>&1)
echo "$out" | grep -E " passed| failed|HANG|hang detected|Error|error:|conv2d_nhwc plan|edge_split=|tilize_from_window=" | grep -v DEBUG | tail -8
csv=$(ls -t $TT_METAL_PROFILER_DIR/reports/*/ops_perf_results*.csv 2>/dev/null | head -1)
[ "$csv" == "$before" ] && { echo "NO NEW CSV"; echo "$out" | tail -30; exit 1; }
python3 -c "
import csv
for x in csv.DictReader(open('$csv')):
    if 'generic' in x['OP CODE'].lower():
        print('variant=${FO_VARIANT:-head} env=${FO_TAG:-} kernel_ns', x['DEVICE KERNEL DURATION [ns]'], 'cores', x['CORE COUNT'])
"
python3 $E/../fill_ahead/zones_core.py $TT_METAL_PROFILER_DIR/.logs/profile_log_device.csv 0 | tail -1
[ -n "$ZONES" ] && python3 /tmp/conv_perf/zones.py $TT_METAL_PROFILER_DIR/.logs/profile_log_device.csv
exit 0
