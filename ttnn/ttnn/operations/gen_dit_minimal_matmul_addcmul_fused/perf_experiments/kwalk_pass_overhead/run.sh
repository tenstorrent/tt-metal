#!/bin/bash
# kwalk_pass_overhead: one profiled run. usage: run.sh <tag> <-k token> "<KWP_KNOBS>" [real|copy]
# Prints pcc, DEVICE KERNEL DURATION and the cmp_matmul zone (per-core p50 / max, all TRISCs).
set -u
X=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$X"/../../../../../.. && pwd)
cd "$ROOT"
source python_env/bin/activate
tag=$1
KWP_OP=${4:-copy} KWP_KNOBS="$3" scripts/run_safe_pytest.sh --run-all --profile --no-py-zones "$X/test_kwp.py::test_walk" -k "$2" \
    --rootdir="$X" --confcutdir="$ROOT" -s > "$X/logs/run_$tag.txt" 2>&1
rc=$?
csv=$(grep -a "PROFILER CSV" "$X/logs/run_$tag.txt" | sed 's/.*PROFILER CSV: //' | tail -1)
echo "=== $tag [$2] knobs=$3 op=${4:-copy} rc=$rc"
grep -a "KWPCASE" "$X/logs/run_$tag.txt" | grep -o "pcc=[0-9.-]*"
grep -a "SAFE_PYTEST_RESULT\|Error\|error:\|hang" "$X/logs/run_$tag.txt" | grep -v "^ccache" | head -5
if [ -n "$csv" ]; then
  python3 "$X/../residual_whole_block/parse_csv.py" "$csv"
  cp "$(dirname "$csv")/profile_log_device.csv" "$X/logs/$tag.device.csv"
  python3 "$X/../r2_breakdown/zones.py" "$X/logs/$tag.device.csv" | grep -E "cmp_matmul|KWZ"
fi
