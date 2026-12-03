#!/usr/bin/env bash
# nan_scan_two_riscs: one profiled bench process in the lead's A/B form (BENCH_FORM=ab), stock then op in
# one process (BENCH_IMPL=both), the op's CURRENT program descriptor run against <kernel dir> through
# p4_coordinator/p4_plugin.py, extra kernel defines from <defines> ("-" for none).
# Usage: ab.sh <tag> <kernel dir (relative to this dir)> <defines> <case> [<case> ...]
# One line per case into logs/ab.txt: tag, case, op median, stock median, op/stock, per-RISC spans.
cd /localdev/pmilojevic/campaign/bh-lb-18/slots/chip2 || exit 1
source python_env/bin/activate
X=ttnn/ttnn/operations/g6_to_layout/perf_experiments/nan_scan_two_riscs
P=ttnn/ttnn/operations/g6_to_layout/perf_experiments/p4_coordinator
export TT_METAL_HOME=$PWD PYTHONPATH=$PWD:$PWD/$P
unset TT_METAL_SIMULATOR TT_METAL_PROFILER_DIR
L=$X/logs
tag=$1 kdir=$2 defs=$3; shift 3
[ "$defs" = "-" ] && defs=""
for c in "$@"; do
  log=$L/ab_${tag}_$c.log
  G6_P4_KERNELS=$PWD/$X/$kdir G6_ABL_DEFINES=$defs BENCH_FORM=ab BENCH_IMPL=${BENCH_IMPL:-both} BENCH_LAUNCHES=${BENCH_LAUNCHES:-6} \
    BENCH_CASES=$c TRACY_NO_WEB_SERVER=1 \
    scripts/run_safe_pytest.sh --profile --no-py-zones generated/meta/g6_to_layout/bench/bench_cases.py::test_bench -p p4_plugin > $log 2>&1
  csv=$(grep -aoE 'SAFE_PYTEST: PROFILER CSV: \S+' $log | tail -1 | awk '{print $4}')
  ok=$(grep -ac '^BENCH_OK' $log)
  if [ -z "$csv" ] || [ ! -f "$csv" ]; then echo "$tag $c NO_CSV ok=$ok" | tee -a $L/ab.txt; continue; fi
  echo "$csv" > $L/ab_${tag}_$c.csvpath
  python3 .claude/skills/tooling/scripts/ops_csv.py summary "$csv" --skip-first 1 > $L/ab_${tag}_$c.sum 2>&1
  python3 - "$tag" "$c" "$ok" $L/ab_${tag}_$c.sum <<'PY' | tee -a $L/ab.txt
import sys
tag, case, ok, path = sys.argv[1:5]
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
    print(f"{tag} {case} NO_OP_ROWS ok={ok}")
elif st is None:
    print(f"{tag} {case} op={op['med']:.0f} BR={op['br']} NC={op['nc']} T0={op['t0']} T2={op['t2']} ok={ok}")
else:
    print(f"{tag} {case} op={op['med']:.0f} stock={st['med']:.0f} op/stock={op['med']/st['med']:.4f} "
          f"| op BR={op['br']} NC={op['nc']} T0={op['t0']} T2={op['t2']} | stock BR={st['br']} NC={st['nc']} ok={ok}")
PY
done
