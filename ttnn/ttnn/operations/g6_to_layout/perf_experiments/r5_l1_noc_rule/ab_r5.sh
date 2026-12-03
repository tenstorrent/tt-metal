#!/usr/bin/env bash
# r5_l1_noc_rule A/B driver: p2_coordinator/ab.sh plus the path of the run's device profile log
# (logs/<tag>_<case>.devpath, read by percore.py).
#   ab_r5.sh <tag> <case> [<case> ...]   with G6_VARIANTS in the environment.
cd /localdev/pmilojevic/campaign/bh-lb-18/slots/chip2 || exit 1
source python_env/bin/activate
export TT_METAL_HOME=$PWD PYTHONPATH=$PWD
unset TT_METAL_SIMULATOR TT_METAL_PROFILER_DIR
HERE=ttnn/ttnn/operations/g6_to_layout/perf_experiments/r5_l1_noc_rule
L=$HERE/logs
mkdir -p $L
N=${BENCH_LAUNCHES:-12}
tag=$1; shift
for c in "$@"; do
  log=$L/${tag}_$c.log
  for attempt in 1 2 3; do
    BENCH_LAUNCHES=$N BENCH_CASES=$c TRACY_NO_WEB_SERVER=1 \
      scripts/run_safe_pytest.sh --profile --no-py-zones tests/ttnn/unit_tests/operations/g6_to_layout/probes/test_probe_p2_ab.py::test_ab > $log 2>&1
    csv=$(grep -aoE 'SAFE_PYTEST: PROFILER CSV: \S+' $log | tail -1 | awk '{print $4}')
    [ -n "$csv" ] && [ -f "$csv" ] || continue
    echo "$(dirname $csv)/profile_log_device.csv" > $L/${tag}_$c.devpath
    python3 .claude/skills/tooling/scripts/ops_csv.py summary "$csv" --block $N --skip-first 1 > $L/${tag}_$c.sum 2>&1
    want=$(grep -ac '^AB_VARIANT ' $log)
    got=$(awk 'NF > 14 && $1 ~ /^[0-9]+$/' $L/${tag}_$c.sum | wc -l)
    [ "$want" = "$got" ] && break
  done
  res=$(grep -aoE 'SAFE_PYTEST_RESULT: \S+' $log | tail -1)
  if [ -z "$csv" ] || [ ! -f "$csv" ]; then
    echo "$c NO_CSV $res (log $log)"
    continue
  fi
  python3 - "$c" "$log" "$L/${tag}_$c.sum" "$res" <<'PYEOF'
import re, sys
case, log, path, res = sys.argv[1:5]
text = open(log, errors="replace").read()
names = [m.group(1) for m in re.finditer(r"^AB_VARIANT (\S+)", text, re.M)]
oks = len(re.findall(r"^BENCH_OK", text, re.M))
plans = dict(re.findall(r"^AB_PLAN (\S+) (.*)$", text, re.M))
rows = []
for line in open(path):
    f = line.split()
    if len(f) > 14 and f[0].isdigit():
        rows.append(dict(med=float(f[4]), br=f[10], nc=f[11], t0=f[12], t2=f[14]))
failed = re.findall(r"^(?:FAILED|ERROR) .*$", text, re.M) + re.findall(r"^AB_CHECK_FAILED .*$", text, re.M)
print(f"== {case} {res} checks_passed={oks}/{len(names)} blocks={len(rows)}")
for line in failed[:6]:
    print(f"   !! {line[:220]}")
if len(rows) != len(names):
    print(f"   block count {len(rows)} != variants {len(names)}: read {path}")
first = rows[0]["med"] if rows else None
stock = rows[names.index("stock")]["med"] if "stock" in names and len(rows) == len(names) else None
for name, row in zip(names, rows):
    extra = f" vs_first={row['med']/first:.4f}" if first else ""
    extra += f" op/stock={row['med']/stock:.4f}" if stock and name != "stock" else ""
    print(f"   {name:<16} {row['med']:>12.0f} ns{extra} | BR={row['br']} NC={row['nc']} T0={row['t0']} T2={row['t2']} | {plans.get(name, '')}")
PYEOF
done
