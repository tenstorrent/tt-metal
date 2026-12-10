#!/bin/bash
# usage: run.sh <variant off|0|5> <nodeid json> <ablation | full> [label suffix]
# one eval/ccl_perf run (5 experiments) of the copy; result in results/<nodeids>/<variant>/<ablation><suffix>/
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../../../../.." && pwd)
V=$1; N=$2; A=$3; S=${4:-}
OUT=$HERE/results/$(basename $N .json)/$V/$A$S
mkdir -p "$OUT"
cd "$ROOT"; source python_env/bin/activate
export MRS_A_SHARED=$V CCL_PERF_NODEIDS=$N CCL_PERF_OUT=$OUT CCL_PERF_LABEL="$V/$A$S"
unset TT_MRS_ZONES TT_MRS_ABLATE CCL_PERF_QUICK
if [ "$A" != "full" ]; then export TT_MRS_ABLATE=$A CCL_PERF_QUICK=1; fi
scripts/run_safe_pytest.sh --no-precompile "$HERE/perf_ash.py::test_perf_measure" -s --import-mode=prepend > $OUT/run.log 2>&1
grep -E "passed|failed|SAFE_PYTEST_RESULT|Error|Device lock" $OUT/run.log | tail -4
for f in $OUT/*.json; do python -m eval.ccl_perf show $f 2>&1 | head -8; done
