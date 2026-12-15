#!/bin/bash
# K-B1 ttsim matrix (CPU only, no chip, no chips.sh claim; sim.sh aborts if /dev/tenstorrent is ever opened): ONE sim job at a time, each ~15-60 s.
#   bash wide_sim_matrix.sh [TREE]      logs + digests in $OUT (default qwen4_program/dfl_kb1/sim); the digests are what the chip's first run is compared against (wide_smoke.py --digests)
# cells: W 2 (with the shipped k = 1 commit cross-check), 3, 5, 6, 7, 8 at B = 4 (2 layers, 7 cores: uneven unit split, several units per core = the double-buffer loop), W 4 at B = 8, W 8 pending mode (ring only).
# CPU rules: nice 19 + taskset on 2 cores (12,13); the sim is single threaded.
set -u
TREE=${1:-/home/ttuser/ssinghal/wt/qwen4_wide_b}
OUT=${OUT:-/home/ttuser/ssinghal/qwen4_program/dfl_kb1/sim}; mkdir -p "$OUT"
PY=${PY:-/home/ttuser/ssinghal/main/tt-metal/python_env/bin/python}
SMOKE=models/demos/blackhole/qwen4_35b_a3b/tests/perf/commit/wide_smoke.py
fail=0
cell() { # cell <tag> <smoke args...>
  tag=$1; shift
  ( cd "$TREE" && nice -n 19 taskset -c 12,13 /home/ttuser/ssinghal/qwen4_program/bin/sim.sh run kb1_$tag -t 1700 -- env PYTHONPATH="$TREE" TT_METAL_OPERATION_TIMEOUT_SECONDS=900 OMP_NUM_THREADS=1 "$PY" $SMOKE --label kb1_sim_$tag --digests "$OUT/digests_$tag.json" "$@" ) > "$OUT/$tag.log" 2>&1
  rc=$?; n=$(grep -c '"ev": "check", .*"ok": true' "$OUT/$tag.log"); b=$(grep -c '"ev": "check", .*"ok": false' "$OUT/$tag.log")
  echo "cell $tag rc=$rc checks_ok=$n checks_bad=$b"; [ $rc = 0 ] && [ "$b" = 0 ] && [ "$n" -gt 0 ] || fail=1
}
cell w2_k1 --W 2 --rows 4 --layers 2 --cap-cores 7 --cross-k1
for W in 3 5 6 7 8; do cell w$W --W $W --rows 4 --layers 2 --cap-cores 7; done
cell b8_w4 --W 4 --rows 8 --layers 2 --cap-cores 7
cell w8_pending --W 8 --rows 4 --layers 2 --cap-cores 7 --mode pending
echo "MATRIX $([ $fail = 0 ] && echo PASS || echo FAIL)"; exit $fail
