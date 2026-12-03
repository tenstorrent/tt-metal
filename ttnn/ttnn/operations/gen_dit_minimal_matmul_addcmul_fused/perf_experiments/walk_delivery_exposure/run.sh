#!/bin/bash
# walk_delivery_exposure: one profiled run of the bench. usage: run.sh <name> <-k token> "<WDE_KNOBS>" [WDE_OP]
# Copies the run's own device log (from its report dir) to logs/<name>.csv and prints pcc + device kernel ns.
set -u
ROOT=$(cd "$(dirname "$0")"/../../../../../.. && pwd)
X=$(cd "$(dirname "$0")" && pwd)
cd "$ROOT"
source python_env/bin/activate
WDE_OP=${4:-copy} WDE_KNOBS="$3" scripts/run_safe_pytest.sh --profile --no-py-zones "$X/test_walk_exposure.py" -k "$2" \
    --rootdir="$X" --confcutdir="$ROOT" > "$X/logs/run_$1.txt" 2>&1
csv=$(grep -a "PROFILER CSV" "$X/logs/run_$1.txt" | sed 's/.*PROFILER CSV: //')
[ -n "$csv" ] && cp "$(dirname "$csv")/profile_log_device.csv" "$X/logs/$1.csv"
echo "=== $1 [$2] knobs=$3 op=${4:-copy}"
grep -a "WDECASE" "$X/logs/run_$1.txt" | grep -o "pcc=[0-9.]* rel_rms=[0-9.]*"
grep -a "perf summary" "$X/logs/run_$1.txt" | grep -o "min=[0-9]*ns"
grep -a "SAFE_PYTEST_RESULT\|AssertionError\|error:" "$X/logs/run_$1.txt" | grep -v "^ccache" | head -3
