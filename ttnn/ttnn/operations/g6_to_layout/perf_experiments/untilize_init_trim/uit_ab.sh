#!/usr/bin/env bash
# untilize_init_trim A/B: uit_ab.sh <log tag> <case> [<case> ...]
# Runs the Perf 2 variant harness (tests/ttnn/unit_tests/operations/g6_to_layout/probes/test_probe_p2_ab.py) in one
# process per case: the variants of G6_VARIANTS in order, then stock ttnn.to_layout, each checked by the golden
# suite's own gate. Prints one line per variant: median DEVICE KERNEL DURATION [ns] (launch 1 dropped), per-RISC
# spans, ratio to the first variant and to stock.
#   env G6_VARIANTS (JSON, see the harness), BENCH_FORM (ab | sync, default ab), BENCH_LAUNCHES (default 12),
#       G6_TO_LAYOUT_STAGE_ZONES=1 for a zoned breakdown run (never a timing).
# Variants are grouped by program hash, so every variant must differ in a knob (UIT_VARIANT) or a define.
cd /localdev/pmilojevic/campaign/bh-lb-18/slots/chip2 || exit 1
source python_env/bin/activate
export TT_METAL_HOME=$PWD PYTHONPATH=$PWD
unset TT_METAL_SIMULATOR TT_METAL_PROFILER_DIR
HERE=ttnn/ttnn/operations/g6_to_layout/perf_experiments/untilize_init_trim
L=$HERE/logs
mkdir -p $L
N=${BENCH_LAUNCHES:-12}
FORM=${BENCH_FORM:-ab}
tag=$1; shift
for c in "$@"; do
  log=$L/${tag}_$c.log
  for attempt in 1 2 3; do
    BENCH_FORM=$FORM BENCH_LAUNCHES=$N BENCH_CASES=$c TRACY_NO_WEB_SERVER=1 \
      scripts/run_safe_pytest.sh --profile --no-py-zones \
      tests/ttnn/unit_tests/operations/g6_to_layout/probes/test_probe_p2_ab.py::test_ab > $log 2>&1
    csv=$(grep -aoE 'SAFE_PYTEST: PROFILER CSV: \S+' $log | tail -1 | awk '{print $4}')
    [ -n "$csv" ] && [ -f "$csv" ] || continue
    python3 .claude/skills/tooling/scripts/ops_csv.py summary "$csv" --skip-first 1 > $L/${tag}_$c.sum 2>&1
    want=$(grep -ac '^AB_VARIANT ' $log)
    got=$(awk 'NF > 14 && $1 ~ /^[0-9]+$/ && !/Softmax/' $L/${tag}_$c.sum | wc -l)
    [ "$want" = "$got" ] && break
  done
  res=$(grep -aoE 'SAFE_PYTEST_RESULT: \S+' $log | tail -1)
  if [ -z "$csv" ] || [ ! -f "$csv" ]; then
    echo "$c NO_CSV $res (log $log)"
    continue
  fi
  python3 - "$c" "$log" "$L/${tag}_$c.sum" "$res" "$FORM" <<'EOF'
import re, sys
case, log, path, res, form = sys.argv[1:6]
text = open(log, errors="replace").read()
names = re.findall(r"^AB_VARIANT (\S+)", text, re.M)
oks = len(re.findall(r"^BENCH_OK", text, re.M))
plans = dict(re.findall(r"^AB_PLAN (\S+) (.*)$", text, re.M))
rows = []
for line in open(path):
    f = line.split()
    if len(f) > 14 and f[0].isdigit() and "Softmax" not in line:
        rows.append(dict(med=float(f[4]), br=f[10], nc=f[11], t0=f[12], t2=f[14], op="GenericOp" in line))
failed = re.findall(r"^(?:FAILED|ERROR) .*$", text, re.M) + re.findall(r"^AB_CHECK_FAILED .*$", text, re.M)
print(f"== {case} form={form} {res} checks_passed={oks}/{len(names)} rows={len(rows)}")
for line in failed[:6]:
    print(f"   !! {line[:220]}")
if len(rows) != len(names):
    print(f"   row count {len(rows)} != variants {len(names)}: read {path}")
first = rows[0]["med"] if rows else None
stock = rows[names.index("stock")]["med"] if "stock" in names and len(rows) == len(names) else None
for name, row in zip(names, rows):
    extra = f" vs_first={row['med']/first:.4f}" if first else ""
    extra += f" op/stock={row['med']/stock:.4f}" if stock and name != "stock" else ""
    print(f"   {name:<14} {row['med']:>10.0f} ns{extra} | BR={row['br']} NC={row['nc']} T0={row['t0']} T2={row['t2']} | {plans.get(name, '')}")
EOF
done
