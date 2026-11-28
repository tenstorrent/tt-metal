#!/bin/bash
# usage: prof.sh <label> <pytest target> [G1_KNOBS]  -> "label: name ns" per op row (DEVICE KERNEL DURATION), r3/guard benches
cd /localdev/avelickov/2026_11_27/1656_avelickov_g1-matmul-ops/clones/g1_linear_run1/tt-metal
source python_env/bin/activate
out=$(G1_KNOBS="$3" timeout 1500 scripts/run_safe_pytest.sh --run-all --profile --no-py-zones $2 -s 2>&1)
csv=$(echo "$out" | grep "PROFILER CSV" | sed 's/.*CSV: //')
echo "$out" | grep -E "passed|failed" | tail -1
names=$(echo "$out" | grep -E "^ACC" | grep -v nan | sed 's/: pcc.*//; s/^ACC //; s/ /_/g')
python3 - "$csv" "$1" $names <<'PY'
import csv, sys
rows=[r for r in csv.DictReader(open(sys.argv[1]))]
names=sys.argv[3:]
ns=[r['DEVICE KERNEL DURATION [ns]'] for r in rows]
print(f"{sys.argv[2]} rows={len(ns)} names={len(names)}")
for i,v in enumerate(ns): print(f"{sys.argv[2]}: {names[i] if i < len(names) else i} {v}")
PY
