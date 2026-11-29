#!/usr/bin/env bash
# bfp8_condition_sfpu domain sweep: sweep.sh <tag> <defines: - | A;B=2> <shape> [<shape> ...]  (shape = 1,1,H,W)
# One profiled process per shape (test_perf_synth.py: base kernels then candidate, 6 launches each).
# One line per shape into logs/sweep.txt: base and candidate median DEVICE KERNEL DURATION (launch 1 dropped).
cd /localdev/pmilojevic/campaign/bh-lb-18/slots/chip2 || exit 1
source python_env/bin/activate
D=ttnn/ttnn/operations/g6_to_layout/perf_experiments/bfp8_condition_sfpu
export TT_METAL_HOME=$PWD PYTHONPATH=$PWD
unset TT_METAL_SIMULATOR TT_METAL_PROFILER_DIR
L=$D/logs
tag=$1 defs=$2; shift 2
[ "$defs" = "-" ] && defs=""
for s in "$@"; do
  log=$L/sweep_${tag}_${s//,/x}.log
  G6_CAND_DEFINES=$defs PERF_SHAPE=$s TRACY_NO_WEB_SERVER=1 \
    scripts/run_safe_pytest.sh --profile --no-py-zones $D/test_perf_synth.py --import-mode=prepend > $log 2>&1
  csv=$(grep -aoE 'SAFE_PYTEST: PROFILER CSV: \S+' $log | tail -1 | awk '{print $4}')
  plan=$(grep -ao 'PERF_PLAN.*' $log | head -1 | sed 's/PERF_PLAN //')
  bit=$(grep -ao 'PERF_BITIDENT.* \(OK\|MISMATCH\)' $log | tail -1 | awk '{print $NF}')
  python3 .claude/skills/tooling/scripts/ops_csv.py summary "$csv" --skip-first 1 > $L/sweep_${tag}_${s//,/x}.sum 2>&1
  awk -v t=$tag -v p="$plan" -v b="$bit" 'BEGIN {n = 0} ''NF > 14 && $1 ~ /^[0-9]+$/ && /GenericOp/ {m[n]=$5; r[n]="BR=" $11 " NC=" $12 " T0=" $13 " T1=" $14 " T2=" $15; n++}
    END {if (n >= 2) printf "%s %s base=%s cand=%s cand/base=%.4f bit=%s | base %s | cand %s\n", t, p, m[0], m[1], m[1]/m[0], b, r[0], r[1]; else print t, p, "NO_ROWS", n}' \
    $L/sweep_${tag}_${s//,/x}.sum | tee -a $L/sweep.txt
done
