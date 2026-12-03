#!/usr/bin/env bash
# nan_fixup_writes bench (after nan_scan_fast/nsf_bench.sh): one profiled bench process per case, A/B form,
# stock then the op in the same process. The op variant:
#   V=op   the op's host descriptor + kernels (current tree)
#   V=nsf  nan_scan_fast's candidate (its candidate host + kernels_candidate/)
#   V=nfw  this dir's host copy + kernels/ (default), extra defines $DEFS (comma list)
#   V=nfw5 the reader-issued fix-up variant: nfw5_program_descriptor.py + kernels_v5_reader_issued/
# Usage: nfw_bench.sh <tag> <case> [<case> ...]   env: V, DEFS, BENCH_IMPL (default both), BENCH_FORM (default ab)
# One line per case into logs/results.txt.
cd /localdev/pmilojevic/campaign/bh-lb-18/slots/chip2 || exit 1
source python_env/bin/activate
OPD=ttnn/ttnn/operations/g6_to_layout
D=$OPD/perf_experiments/nan_fixup_writes
export TT_METAL_HOME=$PWD PYTHONPATH=$PWD:$PWD/$D
unset TT_METAL_SIMULATOR TT_METAL_PROFILER_DIR
L=$D/logs; mkdir -p $L
B=generated/meta/g6_to_layout/bench/bench_cases.py
V=${V:-nfw}
case $V in
  op)  K=$PWD/$OPD/kernels; H=op ;;
  nsf) K=$PWD/$OPD/perf_experiments/nan_scan_fast/kernels_candidate; H=nsf ;;
  nfw) K=$PWD/$D/kernels; H=nfw ;;
  nfw5) K=$PWD/$D/kernels_v5_reader_issued; H=nfw5 ;;
  *) echo "unknown V=$V"; exit 1 ;;
esac
tag=$1; shift
for c in "$@"; do
  log=$L/${tag}_$c.log
  for attempt in 1 2 3; do
    NFW_HOST=$H G6_P4_KERNELS=$K G6_ABL_DEFINES=${DEFS:-} BENCH_FORM=${BENCH_FORM:-ab} BENCH_IMPL=${BENCH_IMPL:-both} \
      BENCH_CASES=$c TRACY_NO_WEB_SERVER=1 \
      scripts/run_safe_pytest.sh --profile --no-py-zones $B::test_bench -p nfw_plugin > $log 2>&1
    csv=$(grep -aoE 'SAFE_PYTEST: PROFILER CSV: \S+' $log | tail -1 | awk '{print $4}')
    [ -n "$csv" ] && [ -f "$csv" ] || continue
    python3 .claude/skills/tooling/scripts/ops_csv.py summary "$csv" --skip-first 1 > $L/${tag}_$c.sum 2>&1
    want=$([ "${BENCH_IMPL:-both}" = both ] && echo 2 || echo 1)
    got=$(awk 'NF > 14 && $1 ~ /^[0-9]+$/ && !/Softmax/' $L/${tag}_$c.sum | wc -l)
    [ "$got" -ge "$want" ] && break
  done
  ok=$(grep -ac '^BENCH_OK' $log)
  if [ -z "$csv" ] || [ ! -f "$csv" ]; then echo "$tag $c V=$V NO_CSV ok=$ok" | tee -a $L/results.txt; continue; fi
  python3 - "$tag" "$c" "$ok" "$V" "${DEFS:-}" $L/${tag}_$c.sum <<'PY' | tee -a $L/results.txt
import sys
tag, case, ok, v, defs, path = sys.argv[1:7]
op = st = None
for line in open(path):
    f = line.split()
    if len(f) > 13 and f[0].isdigit():
        if "Softmax" in line:
            continue
        rec = dict(med=float(f[4]), br=f[10], nc=f[11], t0=f[12], t2=f[14])
        if "GenericOp" in line:
            op = rec
        else:
            st = rec
if op is None:
    print(f"{tag} {case} V={v} NO_OP_ROWS ok={ok}")
elif st is None:
    print(f"{tag} {case} V={v} defs={defs} op={op['med']:.0f} BR={op['br']} NC={op['nc']} T0={op['t0']} T2={op['t2']} ok={ok}")
else:
    print(f"{tag} {case} V={v} defs={defs} op={op['med']:.0f} stock={st['med']:.0f} op/stock={op['med']/st['med']:.4f} "
          f"| op BR={op['br']} NC={op['nc']} T0={op['t0']} T2={op['t2']} ok={ok}")
PY
done
