#!/bin/bash
# K-M chip window (KM_MOE32.md, D-759): the 32-row row-group expert kernel on ONE chip, ONE lone job, SIGTERM only.  NOT RUN (written host-only under CHIP_HOLD, D-755).
#   cd /home/ttuser/ssinghal/qwen4_program && bin/watch_local.sh | tail -n1       # load1 <= 4, hold lifted by the user
#   bin/chips.sh acquire km 40 <chip>                                             # ANY ONE free chip: the cell is single-chip, own claim, own JIT cache (chips.sh run sets TT_VISIBLE_DEVICES + TT_METAL_CACHE)
#   bin/chips.sh run km -- bash <this file> [label]                               # from wt/qwen4_wide_km
#   bin/chips.sh release km
# Cells (stop at the first failing cell; every cell is a plain bench_cmm_pcc.py rows-32 run, host-routed control + device-routed in one process):
#   C1  smoke, 30 s     A = 1 case only (edges first), LLK asserts on, 30 s op timeout
#   C2  smoke, 60 s     the same under the watcher + NoC sanitizer with read / write DEBUG DELAYS on every core (perturbs NoC timing: the credit / valid order of rg_mc.h, which the sim cannot see)
#   C3  correctness     24 real-routing cases (B = 4 W = 8 routing of the G0 tap-A rows) + 4 edge cases, --vs_k2a8 (every 8-row block BIT-equal to the shipped K2a rows-8 program on the same chip),
#                       --route both (device decode == host), act / out bits equal to the ttsim bits (--ref sim_ref_real.pt)
#   C4  timing (K=20 trace replay inside the bench, plain build, taskset 0-3, load1 <= 4): RG rows 32 at A in ACTIVES, then K2a rows 8 at the same A, then the stock block (bench_wide_experts synthetic, G-M0 curve)
#       again at the end (A-B-A drift check); km_model.py readout = fit RG us = F + s A, saving vs the stock curve, verdict PASS / CONDITIONAL / STOP (exit 0 / 10 / 12)
# Env: python-only on the built tree of the p0 env helper (no build step).  Logs: $KM_OUT (default /home/ttuser/ssinghal/qwen4_program/km/win).
set -u
cd "$(dirname "$0")/../../../../../../.." || exit 1
PY=${PY:-/home/ttuser/ssinghal/main/tt-metal/python_env/bin/python}
P=models/demos/blackhole/qwen4_35b_a3b/tests/perf
L=${1:-km_$(date -u +%m%d_%H%MZ)}
OUT=${KM_OUT:-/home/ttuser/ssinghal/qwen4_program/km/win}; mkdir -p "$OUT"
KMD=/home/ttuser/ssinghal/qwen4_program/km
ROUTE=${KM_ROUTE:-$KMD/real_route_B4W8.pt}      # route_idx of 4 users x 8 consecutive steps (kc/route_proxy_A.npz), [steps, 32, 8]
REF=${KM_REF:-$KMD/sim_ref_real.pt}             # the ttsim act / out bits of the C3 command
ACTIVES=${KM_ACTIVES:-1,8,14,18,22,26,32,41,45}
TS=${KM_TASKSET:-"taskset -c 0-3"}
. /home/ttuser/ssinghal/qwen4_program/b5/b5-model/p0/p0_tree_env_v1.sh "$PWD" "${KM_BUILT_TREE:-/home/ttuser/ssinghal/wt/qwen4_merged_build}"
load1=$(cut -d' ' -f1 /proc/loadavg)
if [ "${KM_FORCE:-0}" != 1 ] && awk -v l="$load1" 'BEGIN{exit !(l>4)}'; then echo "KM window STOP: load1=$load1 > 4 (contaminated box)"; exit 4; fi
echo "KM $L start $(date -u +%FT%TZ) load1=$load1 chip=${TT_VISIBLE_DEVICES:-unset} cache=${TT_METAL_CACHE:-unset}"
[ -n "${TT_VISIBLE_DEVICES:-}" ] && [ -n "${TT_METAL_CACHE:-}" ] || { echo "KM window STOP: not under chips.sh run (no TT_VISIBLE_DEVICES / TT_METAL_CACHE)"; exit 5; }
B="$PY $P/experts/bench_cmm_pcc.py --rows 32 --shared"
cell() { # name timeout cmd...
  local n=$1 t=$2; shift 2
  timeout -s TERM "$t" "$@" > "$OUT/${L}_$n.log" 2>&1; local rc=$?
  echo "$n rc=$rc"; grep -E '"ev": "(exception|route_dev_vs_host|sim_ref)"' "$OUT/${L}_$n.jsonl" 2>/dev/null | cut -c1-300
  return $rc
}
export TT_METAL_OPERATION_TIMEOUT_SECONDS=30
RR="--real_routing $ROUTE --routings 24 --edges_first"
# C1
cell c1 120 $TS $B $RR --max_cases 1 --vs_k2a8 --route both --trim 1.0 --out "$OUT/${L}_c1.jsonl" || { echo "KM STOP at C1"; exit 3; }
# C2 (watcher + debug delays)
( export TT_METAL_WATCHER=2 TT_METAL_WATCHER_DEBUG_DELAY=2000 TT_METAL_READ_DEBUG_DELAY_CORES=all TT_METAL_WRITE_DEBUG_DELAY_CORES=all; unset TT_METAL_WATCHER_DISABLE_NOC_SANITIZE
  cell c2 180 $TS $B $RR --max_cases 2 --vs_k2a8 --route both --trim 1.0 --out "$OUT/${L}_c2.jsonl" ) || { echo "KM STOP at C2"; exit 3; }
# C3
cell c3 900 $TS $B $RR --vs_k2a8 --route both --trim 1.0 --ref "$REF" --out "$OUT/${L}_c3.jsonl" || { echo "KM STOP at C3"; exit 3; }
# C4 timing: stock A, RG, K2a-8, stock B (A-B-A)
J=$OUT/${L}_c4.jsonl
cell c4s1 600 $TS $PY $P/moeblock/bench_wide_experts.py --src synthetic --out "$OUT/${L}_stockA.jsonl" --chip 0 --actives "$ACTIVES"
cell c4rg 900 $TS $PY $P/experts/bench_cmm_pcc.py --rows 32 --shared --route dev --actives "$ACTIVES" --time 1 --out "$J"
cell c4k8 900 $TS $PY $P/experts/bench_cmm_pcc.py --rows 8 --shared --route dev --actives "$ACTIVES" --time 1 --out "$OUT/${L}_c4k8.jsonl"
cell c4s2 600 $TS $PY $P/moeblock/bench_wide_experts.py --src synthetic --out "$OUT/${L}_stockB.jsonl" --chip 0 --actives "$ACTIVES"
cat "$OUT/${L}_stockA.jsonl" "$OUT/${L}_stockB.jsonl" > "$OUT/${L}_stock.jsonl"
"$PY" $P/moeblock/km_model.py readout --jsonl "$J" --stock-jsonl "$OUT/${L}_stock.jsonl" | tee "$OUT/${L}_verdict.json"
rc=${PIPESTATUS[0]}
echo "KM $L end $(date -u +%FT%TZ) rc=$rc; logs $OUT/${L}_*"
exit $rc
