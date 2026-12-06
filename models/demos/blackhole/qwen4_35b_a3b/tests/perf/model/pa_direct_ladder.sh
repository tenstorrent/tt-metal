#!/bin/bash
# b2-gdn P-A ladder for QWEN4_GDN_DIRECT (UNRUN until a chip slot): ONE chip, ONE lone job at a time, SIGTERM only.
#   chips.sh acquire b2-gdn 120 <chip>;  chips.sh run b2-gdn -- bash <this> smoke|ident|slice [B]
# smoke  1 layer (GDN layer 0), 2 steps eager, B=4, flags 1 / 2 / 4 (3 lone jobs) + the flag-off reference, then cmp (gate: bit-identical)
# ident  4 layers (0..3, GDN + QSA), eager + traced, flag 7 vs 0 at B (default 4): hidden / candidates / GDN states bit-identical, eager == traced
# slice  all 40 layers traced, flag 0 vs 7 at B (default 4): the replay-only step (us) of both; gate = gain >= 50 % of the estimate
set -u
cd "$(dirname "$0")/../../../../../../.." || exit 1  # repo root
OUT=${OUT:-/home/ttuser/ssinghal/qwen4_program/b2/b2-gdn/logs/pa}; mkdir -p "$OUT"
PY=${PY:-/home/ttuser/ssinghal/main/tt-metal/python_env/bin/python}
H=models/demos/blackhole/qwen4_35b_a3b/tests/perf/model/p3_compare.py
export QWEN4_LAYER_IMPL= TT_METAL_OPERATION_TIMEOUT_SECONDS=${TT_METAL_OPERATION_TIMEOUT_SECONDS:-60}
run() { # run <tag> <flag> <B> <timeout> <args...>
  local tag=$1 flag=$2 b=$3 t=$4; shift 4
  echo "== $tag (QWEN4_GDN_DIRECT=$flag QWEN4_B=$b)"
  QWEN4_GDN_DIRECT=$flag QWEN4_B=$b timeout -s TERM "$t" "$PY" $H run "$@" --out "$OUT/$tag.pt" 2>&1 | tee "$OUT/$tag.log" | grep -E '^\{|Error|error|done in'
  return "${PIPESTATUS[0]}"
}
case ${1:-smoke} in
  smoke) B=${2:-4}
    run s_off 0 "$B" 120 --layers 1 --steps 2 --modes eager || exit $?
    for f in 1 2 4; do run "s_f$f" "$f" "$B" 120 --layers 1 --steps 2 --modes eager || exit $?; done
    for f in 1 2 4; do echo "-- cmp off vs flag $f"; "$PY" $H cmp "$OUT/s_off.pt" "$OUT/s_f$f.pt"; done;;
  ident) B=${2:-4}
    run i_off 0 "$B" 600 --layers 4 --steps 6 || exit $?
    run i_f7 7 "$B" 600 --layers 4 --steps 6 || exit $?
    "$PY" $H cmp "$OUT/i_off.pt" "$OUT/i_f7.pt";;
  slice) B=${2:-4}
    run sl_off 0 "$B" 1500 --layers 40 --steps 6 --modes traced || exit $?
    run sl_f7 7 "$B" 1500 --layers 40 --steps 6 --modes traced || exit $?
    "$PY" $H cmp "$OUT/sl_off.pt" "$OUT/sl_f7.pt"
    # D-81 record: 3 programs x 30 GDN layers = 90 removed per step; est 135-261 us (B-independent, b4 chain 225.2 -> 220.7 us/layer)
    "$PY" $H gain "$OUT/sl_off.pt" "$OUT/sl_f7.pt" --programs-removed 90 --B "$B" --est-us 135 | tee "$OUT/sl_gain_b$B.json";;
  *) echo "usage: $0 smoke|ident|slice [B]"; exit 1;;
esac
