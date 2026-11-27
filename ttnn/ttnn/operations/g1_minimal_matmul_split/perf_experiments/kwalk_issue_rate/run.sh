#!/bin/bash
# Usage: [KW_* env] run.sh <tag> -- one isolated bench run (in-process device profiler); appends KW_SUMMARY to runs/results.txt
cd "$(dirname "$0")/../../../../../.."
source python_env/bin/activate
E=ttnn/ttnn/operations/g1_minimal_matmul_split/perf_experiments/kwalk_issue_rate
out=$(scripts/run_safe_pytest.sh --run-all $E/test_kwalk_issue.py --import-mode=prepend -s 2>&1)
res=$(echo "$out" | grep -E "SAFE_PYTEST_RESULT" | tail -1)
summ=$(echo "$out" | grep -E "^KW_SUMMARY" | tail -n +1 | awk 'BEGIN{n=0} /KW_SUMMARY sb=/{n++} {if(n>=2) print}')
[ -z "$summ" ] && summ=$(echo "$out" | grep -E "^KW_SUMMARY")
{ echo "## $1 $(date +%H:%M:%S) $res"; echo "$summ"; } | tee -a $E/runs/results.txt
echo "$out" | grep -E "AssertionError|error:" | head -5
