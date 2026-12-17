#!/bin/bash
# C5 chip window (KV_TWOTILE_K7.md s4, D-796): B = 8 K = 7 = 64 verify rows as TWO 32-row tiles on ONE chip.  Written host-only, NOT RUN (chips busy).  Same rules as km_window.sh
# (own claim, own JIT cache, taskset 0-3, load1 <= 4, SIGTERM only, one lone job); run it AFTER km_window.sh C1-C4 passed (C5 times the same RG-32 kernel).
#   cd /home/ttuser/ssinghal/qwen4_program && bin/watch_local.sh | tail -n1
#   bin/chips.sh acquire km5 40 <ANY ONE free chip>
#   bin/chips.sh run km5 -- bash <this file> [label]            # from wt/qwen4_k7_rows (flags QWEN4_MOE_STREAM=1 QWEN4_MOE32=1 are not read: the bench builds the ops directly)
#   bin/chips.sh release km5
# Round i = the SAME window of 8 users x 8 consecutive steps (km_cut_route.py): half0 = compact rows 0..31 (steps 0..3), half1 = rows 32..63 (steps 4..7), A ~27 each.
#   c5pre   host only: cut the three route files from kc/route_proxy_A.npz (idempotent)
#   c5h0    RG-32 on half0 rounds, --time 1 (gate|up + down trace replay), --route dev, bits vs host route (--route both on 2 cases first: smoke)
#   c5h1    the same on half1 (bench seed 7: case real{i} of both files = one round)
#   c5k8    K2a rows-8 on the 8-row blocks of the same windows (the old floor: x 8 calls per round)
#   c5stock stock moe_compute at B = 8 W = 4 replay (= one 32-row tile), A-B-A: before and after the RG cells (drift check)
#   readout km_model.py c5: RG-32 x2 per layer vs the rule <= 290 us CALL_TWICE (exit 0) / <= 330 CONDITIONAL (10) / WEIGHT_REUSE (12); prints stock x2 and K2a x8 for the table of s2.
# Cell order is one new-kernel cell: nothing here builds a new kernel (RG-32 is C1-C4's); C5 only adds the B = 8 routing and the x2 / x8 arithmetic.
set -u
cd "$(dirname "$0")/../../../../../../.." || exit 1
PY=${PY:-/home/ttuser/ssinghal/main/tt-metal/python_env/bin/python}
P=models/demos/blackhole/qwen4_35b_a3b/tests/perf
L=${1:-c5_$(date -u +%m%d_%H%MZ)}
OUT=${KM_OUT:-/home/ttuser/ssinghal/qwen4_program/km/win}; mkdir -p "$OUT"
KMD=/home/ttuser/ssinghal/qwen4_program/km
NPZ=${KM_NPZ:-/home/ttuser/ssinghal/qwen4_program/kc/route_proxy_A.npz}
TS=${KM_TASKSET:-"taskset -c 0-3"}
NC=${KM_C5_CASES:-24}                      # rounds timed per half (cases cycle over the 4 chips' expert slices)
. /home/ttuser/ssinghal/qwen4_program/b5/b5-model/p0/p0_tree_env_v1.sh "$PWD" "${KM_BUILT_TREE:-/home/ttuser/ssinghal/wt/qwen4_merged_build}"
for part in half0 half1 blocks; do
  [ -s "$KMD/real_route_B8W8_$part.pt" ] || nice -n 19 taskset -c 4-7 "$PY" $P/moeblock/km_cut_route.py --npz "$NPZ" --B 8 --W 8 --part $part --out "$KMD/real_route_B8W8_$part.pt" || { echo "C5 STOP: route cut $part failed"; exit 2; }
done
load1=$(cut -d' ' -f1 /proc/loadavg)
if [ "${KM_FORCE:-0}" != 1 ] && awk -v l="$load1" 'BEGIN{exit !(l>4)}'; then echo "C5 window STOP: load1=$load1 > 4 (contaminated box)"; exit 4; fi
echo "C5 $L start $(date -u +%FT%TZ) load1=$load1 chip=${TT_VISIBLE_DEVICES:-unset} cache=${TT_METAL_CACHE:-unset}"
[ -n "${TT_VISIBLE_DEVICES:-}" ] && [ -n "${TT_METAL_CACHE:-}" ] || { echo "C5 window STOP: not under chips.sh run (no TT_VISIBLE_DEVICES / TT_METAL_CACHE)"; exit 5; }
cell() { local n=$1 t=$2; shift 2; timeout -s TERM "$t" "$@" > "$OUT/${L}_$n.log" 2>&1; local rc=$?; echo "$n rc=$rc"; return $rc; }
export TT_METAL_OPERATION_TIMEOUT_SECONDS=30
BR="$PY $P/experts/bench_cmm_pcc.py --shared --route dev --trim 1.0"
STOCK="$PY $P/moeblock/bench_wide_experts.py --src replay --routing-npz $NPZ --B 8 --widths 4 --samples $NC --chip 0 --pcc 0"
# smoke first: A-edge case + device route == host route on the half-0 file (2 cases), then the timed cells
cell c5smoke 240 $TS $BR --rows 32 --real_routing "$KMD/real_route_B8W8_half0.pt" --routings 2 --edges_first --max_cases 2 --vs_k2a8 --route both --out "$OUT/${L}_smoke.jsonl" || { echo "C5 STOP at smoke"; exit 3; }
cell c5stockA 900 $TS $STOCK --out "$OUT/${L}_stockA.jsonl" || echo "C5 note: stock A cell failed (rc above); readout runs without it"
cell c5h0 1200 $TS $BR --rows 32 --real_routing "$KMD/real_route_B8W8_half0.pt" --routings $NC --time 1 --out "$OUT/${L}_h0.jsonl" || { echo "C5 STOP at h0"; exit 3; }
cell c5h1 1200 $TS $BR --rows 32 --real_routing "$KMD/real_route_B8W8_half1.pt" --routings $NC --time 1 --out "$OUT/${L}_h1.jsonl" || { echo "C5 STOP at h1"; exit 3; }
cell c5k8 1200 $TS $BR --rows 8 --real_routing "$KMD/real_route_B8W8_blocks.pt" --routings $NC --time 1 --out "$OUT/${L}_k8.jsonl" || echo "C5 note: K2a rows-8 cell failed"
cell c5stockB 900 $TS $STOCK --out "$OUT/${L}_stockB.jsonl" || echo "C5 note: stock B cell failed"
cat "$OUT/${L}_stockA.jsonl" "$OUT/${L}_stockB.jsonl" > "$OUT/${L}_stock.jsonl" 2>/dev/null
"$PY" $P/moeblock/km_model.py c5 --h0 "$OUT/${L}_h0.jsonl" --h1 "$OUT/${L}_h1.jsonl" --stock-jsonl "$OUT/${L}_stock.jsonl" --k2a8-jsonl "$OUT/${L}_k8.jsonl" | tee "$OUT/${L}_verdict.json"
rc=${PIPESTATUS[0]}
echo "C5 $L end $(date -u +%FT%TZ) rc=$rc; logs $OUT/${L}_*"
exit $rc
