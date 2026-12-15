#!/bin/bash
# G-C1 chip window (DFLASH2_PLAN K-C, D-714): ONE chip, ONE lone job, SIGTERM only, <= 30 min of device time (typically ~12), op timeout 60 s.  NOT RUN yet (written host-only).  The caller holds the claim:
#   cd /home/ttuser/ssinghal/qwen4_program && bin/watch_local.sh | tail -n1        # claims=[] foreign=0 (or only the chips this window takes); load1 <= 4
#   bin/chips.sh acquire gc1 35 1                                                   # ONE chip (the remap makes the chip role irrelevant: the bench plays the busiest chip of every sample)
#   bin/chips.sh run gc1 -- bash <this file> [label]                               # label default gc1_<date>
#   bin/chips.sh release gc1
# M0 (~2 min)   synthetic curve: stock moe_compute block, LoFi, EXACTLY A active experts at A = 14,18,26,32,41,45 = the G-M0 curve in this process (must read ~107 us at 14 and ~236 at 45, D-702).
# M1 (~10 min)  replay: widths 2,4,5,6,8 at B = 4 (8..32 rows; rows >= 4 W padded with row 0's routing = the fold), 12 AgentX users' routing (kc/route_proxy_A.npz = tap-A hidden states through the real routers, a PROXY
#               of the MoE input; GC1_REAL_NPZ=<file from kc_model.dump_expert_log> replays REAL recorded wide-round routing instead and tags the records src=real), 10 samples per width (one per sampled layer),
#               busiest-chip active set remapped onto this chip, LoFi, trace-timed; one PCC per width vs the plain-torch expert MLP on the device weights (pcc >= 0.999, gain ~0.991, finite).
# Verdict: kc_model.py readout = c_moe(W) = 40 (us_W - us_2 + 28.5) / (W - 2) / 1000 per source; PASS if max over W in {5, 6, 8} <= 0.95, STOP if > 1.4, else CONDITIONAL (exit 0 / 12 / 10; 3 = no records).
#   The W = 2 row is the stock op at the 8-row round's own routing: the 28.5 us/layer K2a saving (D-256) is added back because today's round runs K2a at 8 rows.
# Env: python-only on the merged build (the p0 tree env), no build step.  Logs: $GC1_OUT (default /home/ttuser/ssinghal/qwen4_program/kc/gc1).
set -u
cd "$(dirname "$0")/../../../../../../.." || exit 1
PY=${PY:-/home/ttuser/ssinghal/main/tt-metal/python_env/bin/python}; T=models/demos/blackhole/qwen4_35b_a3b/tests/perf/moeblock
L=${1:-gc1_$(date -u +%m%d_%H%MZ)}
OUT=${GC1_OUT:-/home/ttuser/ssinghal/qwen4_program/kc/gc1}; mkdir -p "$OUT"
NPZ=${GC1_NPZ:-/home/ttuser/ssinghal/qwen4_program/kc/route_proxy_A.npz}
TS=${GC1_TASKSET:-"taskset -c 0-3"}   # timing cells on cores 0-3 only (CPU rules)
. /home/ttuser/ssinghal/qwen4_program/b5/b5-model/p0/p0_tree_env_v1.sh "$PWD" "${GC1_BUILT_TREE:-/home/ttuser/ssinghal/wt/qwen4_merged_build}"
export TT_METAL_OPERATION_TIMEOUT_SECONDS=${TT_METAL_OPERATION_TIMEOUT_SECONDS:-60}
load1=$(cut -d' ' -f1 /proc/loadavg)
if [ "${GC1_FORCE:-0}" != 1 ] && awk -v l="$load1" 'BEGIN{exit !(l>4)}'; then echo "G-C1 window STOP: load1=$load1 > 4 (contaminated box)"; exit 4; fi
J=$OUT/${L}.jsonl
echo "G-C1 $L start $(date -u +%FT%TZ) load1=$load1 npz=$NPZ"
timeout -s TERM 420 $TS "$PY" $T/bench_wide_experts.py --src synthetic --out "$J" --chip 0 --actives 14,18,26,32,41,45 2>&1 | grep -E '"ev": "(synthetic_op|exception)"' | cut -c1-240
n0=$(grep -c '"ev": "synthetic_op"' "$J" 2>/dev/null); n0=${n0:-0}; echo "M0 synthetic_records=$n0"
[ "$n0" -ge 6 ] || { echo "G-C1 window STOP: M0 incomplete (need 6 records), no M1"; exit 3; }
timeout -s TERM 1200 $TS "$PY" $T/bench_wide_experts.py --src replay --src-tag proxy --routing-npz "$NPZ" --users 0,1,2,3,4,5,6,7,8,9,10,11 --samples 10 --widths 2,4,5,6,8 --out "$J" --chip 0 2>&1 \
  | grep -E '"ev": "(wide_op|pcc|exception)"' | cut -c1-240
if [ -n "${GC1_REAL_NPZ:-}" ]; then
  timeout -s TERM 1200 $TS "$PY" $T/bench_wide_experts.py --src replay --src-tag real --routing-npz "$GC1_REAL_NPZ" --samples 10 --out "$J" --chip 0 2>&1 | grep -E '"ev": "(wide_op|pcc|exception)"' | cut -c1-240
fi
n1=$(grep -c '"ev": "wide_op"' "$J" 2>/dev/null); n1=${n1:-0}; echo "M1 wide_op_records=$n1"
[ "$n1" -ge 25 ] || { echo "G-C1 window: M1 incomplete (need 25 records)"; exit 3; }
"$PY" $T/kc_model.py readout --jsonl "$J" | tee "$OUT/${L}_verdict.json" | python3 -c "import sys,json; d=json.load(sys.stdin); print('c_moe',json.dumps(d['c_moe']),'verdict',d['verdict'])"
v=$(python3 -c "import json; print(json.load(open('$OUT/${L}_verdict.json'))['verdict'])")
case "$v" in PASS) rc=0;; STOP) rc=12;; CONDITIONAL) rc=10;; *) rc=3;; esac
echo "G-C1 $L end $(date -u +%FT%TZ) verdict=$v rc=$rc; logs $OUT/${L}*"
exit $rc
