#!/usr/bin/env bash
# bfp8_condition_dm_fast A/B: ab.sh <tag> <case> <defines|off|->   [values]
#   defines: comma list for BFP8DM_DEFINES ("-" none: the experiment kernels as copied, "off": the op as it is).
#   values: optional comma list NAME=VAL for BFP8DM_VALUES.
# One profiled bench process in the lead's A/B form (BENCH_FORM=ab, BENCH_IMPL=both: stock then op, launch 1
# dropped, median of the rest). Appends "tag case op stock" to logs/ab.txt.
cd /localdev/pmilojevic/campaign/bh-lb-18/slots/chip2 || exit 1
source python_env/bin/activate
D=ttnn/ttnn/operations/g6_to_layout/perf_experiments/bfp8_condition_dm_fast
export TT_METAL_HOME=$PWD PYTHONPATH=$PWD:$PWD/$D
unset TT_METAL_SIMULATOR TT_METAL_PROFILER_DIR
L=$D/logs
mkdir -p $L
tag=$1 c=$2 defs=$3 vals=${4:-}
off=0
[ "$defs" = "-" ] && defs=""
[ "$defs" = "off" ] && { defs=""; off=1; }
log=$L/ab_${tag}_$c.log
BFP8DM_AUTO=${BFP8DM_AUTO:-0} BFP8DM_PLACE=${BFP8DM_PLACE:-0} BFP8DM_HELPERS=${BFP8DM_HELPERS:-0} BFP8DM_OFF=$off BFP8DM_DEFINES=$defs BFP8DM_VALUES=$vals BENCH_FORM=ab BENCH_IMPL=${BENCH_IMPL:-both} \
  BENCH_LAUNCHES=${BENCH_LAUNCHES:-12} BENCH_CASES=$c TRACY_NO_WEB_SERVER=1 \
  scripts/run_safe_pytest.sh --profile --no-py-zones generated/meta/g6_to_layout/bench/bench_cases.py::test_bench \
  -p bfp8dm_plugin > $log 2>&1
csv=$(grep -aoE 'SAFE_PYTEST: PROFILER CSV: \S+' $log | tail -1 | awk '{print $4}')
ok=$(grep -ac '^BENCH_OK' $log)
plug=$(grep -ac 'BFP8DM_PLUGIN' $log)
python3 .claude/skills/tooling/scripts/ops_csv.py summary "$csv" --skip-first 1 > $L/ab_${tag}_$c.sum 2>&1
python3 - "$tag" "$c" "$ok" "$defs" "$L/ab_${tag}_$c.sum" "$plug" <<'PY' | tee -a $L/ab.txt
import sys
tag, case, ok, defs, path, plug = sys.argv[1:]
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
else:
    s = f"stock={st['med']:.0f} op/stock={op['med']/st['med']:.3f}" if st else "stock=NA"
    print(f"{tag} {case} defs={defs or '-'} op={op['med']:.0f} {s} | op BR={op['br']} NC={op['nc']} T0={op['t0']} T2={op['t2']} ok={ok} plugin_lines={plug}")
PY
