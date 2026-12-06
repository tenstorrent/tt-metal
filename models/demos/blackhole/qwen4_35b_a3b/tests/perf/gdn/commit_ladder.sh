#!/bin/bash
# b2-gdn gdn_commit ladder (UNRUN until a chip slot): ONE chip, ONE lone job at a time, SIGTERM only, op timeout 30 s.
#   chips.sh acquire b2-gdn <ttl> <chip>;  chips.sh run b2-gdn -- bash <this> s1|s2|s30|g1|g3 [B]
# s1   1 synthetic layer, rows 4: the first launch of the program (64 ring units, 8 x 1 state units at most), bit-exact vs the where chain, 5 flag patterns
# s2   2 layers, rows 4 16 32 (all pages / lanes of a tile row, state units of 2 layers)
# s30  30 layers, rows 4 8 16 32, + the time in a trace: commit program (alpha 0.75 / all reject) vs the stock where chain  [gate: commit <= 0.15 ms at B=4 alpha .75]
# g1   G1' of ttnn/mtp_v2.py with QWEN4_GDN_COMMIT=1 (tokens of every user vs the plain reference ref_B<B>.json of b5-model): needs REF=<path>
# g3   replay-only round and commit microseconds of the real slice (40 layers), flag 0 vs 1 at B (default 4)  [gate: commit gain >= 50 % of est. (B=4 1.3, B=8 1.9, B=16 3.4 ms)]
set -u
cd "$(dirname "$0")/../../../../../../.." || exit 1  # repo root
OUT=${OUT:-/home/ttuser/ssinghal/qwen4_program/b2/b2-gdn/logs/commit}; mkdir -p "$OUT"
PY=${PY:-/home/ttuser/ssinghal/main/tt-metal/python_env/bin/python}
T=models/demos/blackhole/qwen4_35b_a3b/tests/perf
export TT_METAL_OPERATION_TIMEOUT_SECONDS=${TT_METAL_OPERATION_TIMEOUT_SECONDS:-30}
smoke() { # smoke <label> <timeout> <args...>
  local label=$1 t=$2; shift 2
  echo "== $label"; timeout -s TERM "$t" "$PY" $T/gdn/commit_smoke.py --label "$label" "$@" 2>&1 | tee "$OUT/$label.log" | grep -E '^\{"ev": "(check|built|rows_done|time)|Error|error'
  return "${PIPESTATUS[0]}"
}
v2() { # v2 <tag> <flag> <mode> <timeout> <args...>
  local tag=$1 flag=$2 mode=$3 t=$4; shift 4
  echo "== $tag (QWEN4_GDN_COMMIT=$flag)"; QWEN4_GDN_COMMIT=$flag timeout -s TERM "$t" "$PY" $T/mtp/run_mtp_v2.py "$mode" "$@" 2>&1 | tee "$OUT/$tag.log" | grep -E '^\{|Error|error'
  return "${PIPESTATUS[0]}"
}
case ${1:-s1} in
  s1) smoke commit_s1 120 --layers 1 --rows 4;;
  s2) smoke commit_s2 180 --layers 2 --rows 4 16 32;;
  s30) smoke commit_s30 600 --layers 30 --rows 4 8 16 32 --time;;
  g1) B=${2:-4}; : "${REF:?set REF=<plain tokens json of the same build>}"
      v2 commit_g1_b$B 1 g1 1800 --live "$B" --layers 40 --ref "$REF";;
  g3) B=${2:-4}
      v2 commit_g3_off_b$B 0 g3 1800 --live "$B" --layers 40 || exit $?
      v2 commit_g3_on_b$B 1 g3 1800 --live "$B" --layers 40 || exit $?
      # D-81 record: 30 layers x 4 where = 120 programs -> 1 per round (119 removed); est saved 1300 / 1600 / 2300 us at B = 4 / 8 / 16
      case $B in 4) E=1300;; 8) E=1600;; 16) E=2300;; *) E=0;; esac
      "$PY" $T/gdn/gain_record.py "$OUT/commit_g3_off_b$B.log" "$OUT/commit_g3_on_b$B.log" --key commit_us --programs-removed 119 --B "$B" --est-us $E | tee "$OUT/commit_gain_b$B.json"
      # the same with every lane rejected (worst case of the batched program: the full state copy; est 0 = informational)
      "$PY" $T/gdn/gain_record.py "$OUT/commit_g3_off_b$B.log" "$OUT/commit_g3_on_b$B.log" --ev g3_all_reject --key commit_us --programs-removed 119 --B "$B" | tee "$OUT/commit_gain_reject_b$B.json";;
  *) echo "usage: $0 s1|s2|s30|g1|g3 [B]"; exit 1;;
esac
