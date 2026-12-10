#!/bin/bash
# usage: run.sh <variant base|brisc> <nodeid json> <ablation | "full" | "once" (golden check only)> [quick=1]
# env RSP_FLAGS: extra run_safe_pytest flags (e.g. --dev); env MRS_WMC_ROUND: W round tiles override (round_tiles)
# results -> results/<variant>[_r<round>]/<nodeid json>/<ablation>/
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../../../../.." && pwd)
V=$1; N=$2; A=$3; Q=${4:-0}
TAG=$V; [ -n "$MRS_WMC_ROUND" ] && TAG=${V}_r$MRS_WMC_ROUND
OUT=$HERE/results/$TAG/$(basename $N .json)/$A
mkdir -p "$OUT"
cd "$ROOT"
export MRS_WMC=$V CCL_PERF_NODEIDS=$HERE/$N CCL_PERF_OUT=$OUT CCL_PERF_LABEL="$TAG/$A"
if [ "$A" != "full" ]; then export TT_MRS_ABLATE=$A CCL_PERF_QUICK=1; elif [ "$Q" = "1" ]; then export CCL_PERF_QUICK=1; fi
TEST=test_perf_measure; [ "$A" = "once" ] && { TEST=test_once; unset TT_MRS_ABLATE CCL_PERF_QUICK; }
scripts/run_safe_pytest.sh $RSP_FLAGS --no-precompile "$HERE/perf_entry.py::$TEST" -s --import-mode=prepend 2>&1 | tee $OUT/run.log | grep -v "^\s*$" | tail -40; T=$ROOT/generated/tt-triage/triage.txt; [ -f $T ] && [ $T -nt $OUT/run.log -o $T -ot $OUT/run.log ] && cp $T $OUT/triage.txt 2>/dev/null; true
