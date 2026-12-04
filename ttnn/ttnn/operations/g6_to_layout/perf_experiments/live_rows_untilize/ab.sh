#!/usr/bin/env bash
# live_rows_untilize A/B: ab.sh <log tag> <case> [<case> ...]
# One process and one profiler session per case: the variants of $LR_VARIANTS (a space-separated list run in
# that order: op = the op's own program descriptor; any other name = this folder's lr_program_descriptor.py
# with the knobs its letters name set: r LIVE_ROWS, f LIVE_FACES, o LIVE_ONCE, x LIVE_FAST; e.g. r, rf, ro,
# rfo, rfox; "base" = no knob; "grad" = the graduate/ kernel folder, no knob) and stock ttnn.to_layout,
# through test_lr_ab.py.
#   env G6_SYN: one synthetic scenario instead of a bench case (test_lr_ab.py; pass its "case" as <case>),
#   env LR_VARIANTS (default "op r ro"), BENCH_FORM (default ab), BENCH_LAUNCHES (default 12),
#       G6_STOCK (default 1), G6_STOCK_FIRST (default 1: stock first, as bench_cases.py's ab form).
# One line per variant into logs/<tag>.txt (ab_parse.py).
cd /localdev/pmilojevic/campaign/bh-lb-18/slots/chip2 || exit 1
source python_env/bin/activate
export TT_METAL_HOME=$PWD PYTHONPATH=$PWD
unset TT_METAL_SIMULATOR TT_METAL_PROFILER_DIR G6_TO_LAYOUT_STAGE_ZONES
HERE=ttnn/ttnn/operations/g6_to_layout/perf_experiments/live_rows_untilize
L=$HERE/logs
mkdir -p $L
N=${BENCH_LAUNCHES:-12}
PD=$PWD/$HERE/lr_program_descriptor.py
variants="["
sep=""
for v in ${LR_VARIANTS:-op r ro}; do
  if [ "$v" = op ]; then
    variants+="$sep{\"name\":\"op\"}"
  elif [ "$v" = grad ]; then
    variants+="$sep{\"name\":\"grad\",\"pd\":\"$PD\",\"knobs\":{\"KERNEL_SUBDIR\":\"graduate\"}}"
  else
    knobs=""
    [[ $v == *r* ]] && knobs+="\"LIVE_ROWS\":true,"
    [[ $v == *f* ]] && knobs+="\"LIVE_FACES\":true,"
    [[ $v == *o* ]] && knobs+="\"LIVE_ONCE\":true,"
    [[ $v == *x* ]] && knobs+="\"LIVE_FAST\":true,"
    variants+="$sep{\"name\":\"$v\",\"pd\":\"$PD\",\"knobs\":{${knobs%,}}}"
  fi
  sep=","
done
variants+="]"
tag=$1; shift
for c in "$@"; do
  log=$L/${tag}_$c.log
  for attempt in 1 2 3; do
    G6_VARIANTS="$variants" G6_STOCK=${G6_STOCK:-1} G6_STOCK_FIRST=${G6_STOCK_FIRST:-1} BENCH_FORM=${BENCH_FORM:-ab} \
      BENCH_LAUNCHES=$N BENCH_CASES=$([ -n "$G6_SYN" ] && echo c20 || echo $c) TRACY_NO_WEB_SERVER=1 \
      scripts/run_safe_pytest.sh --profile --no-py-zones $HERE/test_lr_ab.py::test_ab --import-mode=prepend > $log 2>&1
    csv=$(grep -aoE 'SAFE_PYTEST: PROFILER CSV: \S+' $log | tail -1 | awk '{print $4}')
    [ -n "$csv" ] && [ -f "$csv" ] || continue
    want=$(( $(grep -ac '^AB_VARIANT ' $log) * N ))
    got=$(python3 - "$csv" <<'EOF'
import csv, sys
print(sum(1 for r in csv.DictReader(open(sys.argv[1], newline="")) if r.get("DEVICE KERNEL DURATION [ns]") and "Softmax" not in r.get("OP CODE", "")))
EOF
)
    [ "$want" = "$got" ] && break
  done
  if [ -z "$csv" ] || [ ! -f "$csv" ]; then
    echo "$c NO_CSV $(grep -aoE 'SAFE_PYTEST_RESULT: \S+' $log | tail -1) (log $log)" | tee -a $L/$tag.txt
    continue
  fi
  python3 $HERE/ab_parse.py "$c" "$log" "$csv" "$N" | tee -a $L/$tag.txt
done
