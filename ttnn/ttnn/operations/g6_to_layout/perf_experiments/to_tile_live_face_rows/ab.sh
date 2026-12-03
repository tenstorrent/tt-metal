#!/usr/bin/env bash
# to_tile_live_face_rows A/B: ab.sh <log tag> <case> [<case> ...]   (env LTF_VARIANTS, default "op m1 m2";
# G6_SYN: a synthetic scenario, pass its case id as <case>; BENCH_LAUNCHES default 12)
# One process / profiler session per case; one line per variant into logs/<tag>.txt (ab_parse.py).
cd /localdev/pmilojevic/campaign/bh-qb-15/slots/chip2 || exit 1
source python_env/bin/activate
export TT_METAL_HOME=$PWD PYTHONPATH=$PWD
unset TT_METAL_SIMULATOR TT_METAL_PROFILER_DIR G6_TO_LAYOUT_STAGE_ZONES
HERE=ttnn/ttnn/operations/g6_to_layout/perf_experiments/to_tile_live_face_rows
L=$HERE/logs
mkdir -p $L
N=${BENCH_LAUNCHES:-12}
tag=$1; shift
for c in "$@"; do
  log=$L/${tag}_$c.log
  for attempt in 1 2 3; do
    LTF_VARIANTS="${LTF_VARIANTS:-op m1 m2}" BENCH_LAUNCHES=$N BENCH_CASES=$([ -n "$G6_SYN" ] && echo Q2022 || echo $c) \
      TRACY_NO_WEB_SERVER=1 scripts/run_safe_pytest.sh --profile --no-py-zones $HERE/test_ltf_ab.py::test_ab \
      --import-mode=prepend > $log 2>&1
    csv=$(grep -aoE 'SAFE_PYTEST: PROFILER CSV: \S+' $log | tail -1 | awk '{print $4}')
    [ -n "$csv" ] && [ -f "$csv" ] && break
  done
  if [ -z "$csv" ] || [ ! -f "$csv" ]; then
    echo "$c NO_CSV $(grep -aoE 'SAFE_PYTEST_RESULT: \S+' $log | tail -1) (log $log)" | tee -a $L/$tag.txt
    continue
  fi
  python3 $HERE/ab_parse.py "$c" "$log" "$csv" "$N" | tee -a $L/$tag.txt
  grep -a "^AB_POISON\|^BENCH_OK\|^AB_PLAN" $log | tee -a $L/$tag.txt
done
