#!/usr/bin/env bash
# Perf 3 coordinator: one bench session, op then stock in one process per case (BENCH_IMPL=both).
# Usage: bench.sh <tag> <case> [<case> ...]
#   env BENCH_FORM (sync | ab, default sync), BENCH_IMPL (default both), G6_TO_LAYOUT_STAGE_ZONES (compile the stage zones in).
# One line per case into logs/<tag>.txt: case, op median, stock median, op/stock (stock/op), per-RISC spans.
cd /localdev/pmilojevic/campaign/bh-lb-18/slots/chip2 || exit 1
source python_env/bin/activate
export TT_METAL_HOME=$PWD PYTHONPATH=$PWD
unset TT_METAL_SIMULATOR TT_METAL_PROFILER_DIR
D=ttnn/ttnn/operations/g6_to_layout/perf_experiments/p3_coordinator
L=$D/logs
B=generated/meta/g6_to_layout/bench/bench_cases.py
tag=$1; shift
out=$L/$tag.txt
for c in "$@"; do
  log=$L/${tag}_$c.log
  for attempt in 1 2 3; do
    BENCH_FORM=${BENCH_FORM:-sync} BENCH_IMPL=${BENCH_IMPL:-both} BENCH_CASES=$c TRACY_NO_WEB_SERVER=1 \
      scripts/run_safe_pytest.sh --profile --no-py-zones $B::test_bench > $log 2>&1
    csv=$(grep -aoE 'SAFE_PYTEST: PROFILER CSV: \S+' $log | tail -1 | awk '{print $4}')
    ok=$(grep -ac '^BENCH_OK' $log)
    [ -n "$csv" ] && [ -f "$csv" ] || continue
    # The capture tool sometimes loses launches after the test passed: rerun unless both ops have rows.
    python3 .claude/skills/tooling/scripts/ops_csv.py summary "$csv" --skip-first 1 > $L/${tag}_$c.sum 2>&1
    want=$([ "${BENCH_IMPL:-both}" = both ] && echo 2 || echo 1)
    got=$(awk 'NF > 14 && $1 ~ /^[0-9]+$/' $L/${tag}_$c.sum | wc -l)
    [ "$got" -ge "$want" ] && break
  done
  if [ -z "$csv" ] || [ ! -f "$csv" ]; then
    echo "$c NO_CSV ok=$ok" | tee -a $out
    continue
  fi
  python3 .claude/skills/tooling/scripts/ops_csv.py summary "$csv" --skip-first 1 > $L/${tag}_$c.sum 2>&1
  python3 - "$c" "$ok" $L/${tag}_$c.sum <<'EOF' | tee -a $out
import sys
case, ok, path = sys.argv[1], sys.argv[2], sys.argv[3]
op = st = None
for line in open(path):
    f = line.split()
    if len(f) > 13 and f[0].isdigit():
        rec = dict(med=float(f[4]), br=f[10], nc=f[11], t0=f[12], t2=f[14])
        if "Softmax" in line:
            continue
        if "GenericOp" in line:
            op = rec
        else:
            st = rec
if op is None:
    print(f"{case} NO_OP_ROWS ok={ok}")
elif st is None:
    print(f"{case} op={op['med']:.0f} BR={op['br']} NC={op['nc']} T0={op['t0']} T2={op['t2']} ok={ok}")
else:
    print(
        f"{case} op={op['med']:.0f} stock={st['med']:.0f} op/stock={op['med']/st['med']:.4f} "
        f"stock/op={st['med']/op['med']:.4f} | op BR={op['br']} NC={op['nc']} T0={op['t0']} T2={op['t2']} "
        f"| stock BR={st['br']} NC={st['nc']} T0={st['t0']} T2={st['t2']} ok={ok}"
    )
EOF
done
