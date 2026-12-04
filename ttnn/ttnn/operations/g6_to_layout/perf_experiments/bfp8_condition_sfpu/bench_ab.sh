#!/usr/bin/env bash
# bfp8_condition_sfpu: the lead's A/B form (BENCH_FORM=ab, op and stock in one process, launch 1 dropped)
# for one kernel folder. Usage: bench_ab.sh <tag> <kernels: base | cand | path> <defines: - | A;B=2> <case> [<case> ...]
#   base = the op's own kernels/ (the current approach), cand = ./kernels next to this file.
# One line per case into logs/ab.txt: tag, case, op median, stock median, op/stock, per-RISC spans.
cd /localdev/pmilojevic/campaign/bh-lb-18/slots/chip2 || exit 1
source python_env/bin/activate
OPD=ttnn/ttnn/operations/g6_to_layout
D=$OPD/perf_experiments/bfp8_condition_sfpu
P4=$OPD/perf_experiments/p4_coordinator
export TT_METAL_HOME=$PWD PYTHONPATH=$PWD:$PWD/$P4
unset TT_METAL_SIMULATOR TT_METAL_PROFILER_DIR
L=$D/logs
tag=$1 kdir=$2 defs=$3; shift 3
case $kdir in
  base) kdir=$PWD/$OPD/kernels ;;
  cand) kdir=$PWD/$D/kernels ;;
esac
[ "$defs" = "-" ] && defs=""
for c in "$@"; do
  log=$L/ab_${tag}_$c.log
  for attempt in 1 2 3; do
    G6_P4_KERNELS=$kdir G6_ABL_DEFINES=${defs//;/,} BENCH_FORM=ab BENCH_IMPL=${BENCH_IMPL:-both} BENCH_LAUNCHES=${BENCH_LAUNCHES:-6} \
      BENCH_CASES=$c TRACY_NO_WEB_SERVER=1 \
      scripts/run_safe_pytest.sh --profile --no-py-zones generated/meta/g6_to_layout/bench/bench_cases.py::test_bench -p p4_plugin > $log 2>&1
    csv=$(grep -aoE 'SAFE_PYTEST: PROFILER CSV: \S+' $log | tail -1 | awk '{print $4}')
    [ -n "$csv" ] && [ -f "$csv" ] || continue
    python3 .claude/skills/tooling/scripts/ops_csv.py summary "$csv" --skip-first 1 > $L/ab_${tag}_$c.sum 2>&1
    want=$([ "${BENCH_IMPL:-both}" = both ] && echo 2 || echo 1)
    got=$(awk 'NF > 14 && $1 ~ /^[0-9]+$/ && !/Softmax/' $L/ab_${tag}_$c.sum | wc -l)
    [ "$got" -ge "$want" ] && break
  done
  ok=$(grep -ac '^BENCH_OK' $log)
  kd=$(grep -ao 'P4_PLUGIN kernel_dir=[^ ]*' $log | head -1 | sed 's/.*kernels/k/')
  python3 - "$tag" "$c" "$ok" "$L/ab_${tag}_$c.sum" "$defs" <<'EOF' | tee -a $L/ab.txt
import sys
tag, case, ok, path, defs = sys.argv[1:6]
op = st = None
for line in open(path):
    f = line.split()
    if len(f) > 13 and f[0].isdigit():
        rec = dict(med=float(f[4]), br=f[10], nc=f[11], t0=f[12], t1=f[13], t2=f[14])
        if "Softmax" in line:
            continue
        if "GenericOp" in line:
            op = rec
        else:
            st = rec
if op is None:
    print(f"{tag} {case} defs={defs} NO_OP_ROWS ok={ok}")
elif st is None:
    print(f"{tag} {case} defs={defs} op={op['med']:.0f} BR={op['br']} NC={op['nc']} T0={op['t0']} T1={op['t1']} T2={op['t2']} ok={ok}")
else:
    print(
        f"{tag} {case} defs={defs} op={op['med']:.0f} stock={st['med']:.0f} op/stock={op['med']/st['med']:.4f} "
        f"| op BR={op['br']} NC={op['nc']} T0={op['t0']} T1={op['t1']} T2={op['t2']} ok={ok}"
    )
EOF
done
