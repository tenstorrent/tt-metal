#!/bin/bash
# Golden suite through run_safe_pytest.sh (eval_test_runner.sh refuses this checkout: its ttnn loads from the shared
# build). Writes junit.xml, test_axes.json, test_results.json into <out_dir> for `python3 -m eval.verify_supported`.
#   tests/ttnn/unit_tests/operations/matmul_reduce_scatter/run_golden.sh <out_dir> [pytest args / test paths...]
set -u
OUT="$1"; shift
mkdir -p "$OUT"
PATHS=("$@")
[ ${#PATHS[@]} -eq 0 ] && PATHS=(eval/golden_tests/matmul_reduce_scatter/)
PYTEST_AXES_JSON="$OUT/test_axes.json" PYTEST_EXTRAS_JSON="$OUT/test_extras.json" \
    scripts/run_safe_pytest.sh --run-all "${PATHS[@]}" --junitxml="$OUT/junit.xml" -p eval.axes_plugin \
    > "$OUT/pytest_stdout.log" 2>&1
python3 -m eval.classify_failures "$OUT/junit.xml" -o "$OUT/test_results.json"
python3 - "$OUT" << 'PY'
import json, sys, collections
r = json.load(open(sys.argv[1] + "/test_results.json"))
print(collections.Counter(x["status"] for x in r))
PY
tail -3 "$OUT/pytest_stdout.log"
