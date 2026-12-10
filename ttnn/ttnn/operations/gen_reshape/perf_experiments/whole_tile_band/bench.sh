#!/usr/bin/env bash
# bench.sh <tag> [ENV=VAL ...] -> median DEVICE KERNEL DURATION of launches 2..N (last N rows of the ops CSV)
cd /localdev/pmilojevic/campaign/bh-qb-15/slots/chip1
export TT_METAL_HOME=$PWD PYTHONPATH=$PWD; unset TT_METAL_SIMULATOR TT_METAL_PROFILER_DIR
source python_env/bin/activate
D=ttnn/ttnn/operations/gen_reshape/perf_experiments/whole_tile_band; L=$D/logs; mkdir -p $L
tag=$1; shift
log=$L/$tag.log
for try in 1 2; do
  env "$@" TRACY_NO_WEB_SERVER=1 scripts/run_safe_pytest.sh --profile --no-py-zones $D/bench_wtb.py::test_bench --import-mode=prepend > $log 2>&1
  csv=$(grep -o 'PROFILER CSV: .*' $log | sed 's/PROFILER CSV: //')
  [ -n "$csv" ] && break
done
grep -E 'WTB_|FAILED|Error|error:' $log | head -6
python3 - "$csv" "$tag" "${WTB_LAUNCHES:-12}" <<'PY'
import sys,csv,statistics
p,tag,n=sys.argv[1],sys.argv[2],int(sys.argv[3])
rows=[r for r in csv.DictReader(open(p)) if r['DEVICE KERNEL DURATION [ns]'].strip()]
d=[int(r['DEVICE KERNEL DURATION [ns]']) for r in rows][-n:]
m=d[1:]
print(f"RESULT {tag} n={len(m)} median={statistics.median(m):.0f} min={min(m)} max={max(m)} rows={len(rows)}")
PY
echo CSV $csv
