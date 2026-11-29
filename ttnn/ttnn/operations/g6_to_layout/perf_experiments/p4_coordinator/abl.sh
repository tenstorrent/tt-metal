#!/usr/bin/env bash
# Perf 4 ablation: abl.sh <tag> <case> <defines>   (defines: comma list for G6_ABL_DEFINES, "-" for none)
# One profiled bench process (BENCH_FORM=ab, op only unless BENCH_IMPL is set) against abl/kernels.
# Prints the op's median DEVICE KERNEL DURATION of launches 2..N and per-RISC spans into logs/<tag>.txt.
cd /localdev/pmilojevic/campaign/bh-lb-18/slots/chip2 || exit 1
source python_env/bin/activate
D=ttnn/ttnn/operations/g6_to_layout/perf_experiments/p4_coordinator
export TT_METAL_HOME=$PWD PYTHONPATH=$PWD:$PWD/$D
unset TT_METAL_SIMULATOR TT_METAL_PROFILER_DIR
L=$D/logs
tag=$1 c=$2 defs=$3
[ "$defs" = "-" ] && defs=""
log=$L/abl_${tag}_$c.log
G6_ABL_DEFINES=$defs BENCH_FORM=ab BENCH_IMPL=${BENCH_IMPL:-new} BENCH_CASES=$c TRACY_NO_WEB_SERVER=1 \
  scripts/run_safe_pytest.sh --profile --no-py-zones generated/meta/g6_to_layout/bench/bench_cases.py::test_bench -p p4_plugin > $log 2>&1
csv=$(grep -aoE 'SAFE_PYTEST: PROFILER CSV: \S+' $log | tail -1 | awk '{print $4}')
ok=$(grep -ac '^BENCH_OK' $log)
python3 .claude/skills/tooling/scripts/ops_csv.py summary "$csv" --skip-first 1 > $L/abl_${tag}_$c.sum 2>&1
awk -v c=$c -v t=$tag -v d="$defs" -v ok=$ok 'NF > 14 && $1 ~ /^[0-9]+$/ && /GenericOp/ {printf "%s %s defs=%s op=%s BR=%s NC=%s T0=%s T2=%s ok=%s\n", t, c, d, $5, $11, $12, $13, $15, ok}' $L/abl_${tag}_$c.sum | tee -a $L/abl.txt
