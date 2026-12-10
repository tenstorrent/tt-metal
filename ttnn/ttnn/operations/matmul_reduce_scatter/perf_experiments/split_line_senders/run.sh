#!/bin/bash
# usage: run.sh <label> <nodeid json> <ablation|full> [quick 0|1]   (variant knobs via TT_SLS_* env)
# results -> runs/<label>/<nodeids>/<ablation>/<golden id>.json
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../../../../.." && pwd)
V=$1; N=$2; A=$3; Q=${4:-0}
OUT=$HERE/runs/$V/$(basename $N .json)/$A
mkdir -p "$OUT"
cd "$ROOT"
export CCL_PERF_NODEIDS=$HERE/$N CCL_PERF_OUT=$OUT CCL_PERF_LABEL="$V/$A"
if [ "$A" != "full" ]; then export TT_MRS_ABLATE=$A CCL_PERF_QUICK=1; elif [ "$Q" = "1" ]; then export CCL_PERF_QUICK=1; fi
scripts/run_safe_pytest.sh $RSP_FLAGS --no-precompile "$HERE/perf_sls.py" -s --import-mode=prepend 2>&1 | grep -v "^\s*$\|DEBUG\|^Config" | tail -30
for f in $OUT/*.json; do python -m eval.ccl_perf show $f | head -4; done
