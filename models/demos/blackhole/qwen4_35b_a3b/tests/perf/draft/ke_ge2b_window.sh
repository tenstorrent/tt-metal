#!/bin/bash
# K-E G-E2b chip window: the TRACED fused draft round with the G-E2 profile cuts, one rank, ONE chip (any free one), ~12 min sequential (3 chips + PAR=1: ~5 min), SIGTERM only, op timeout 60 s.
# The caller holds the claim:
#   cd /home/ttuser/ssinghal/qwen4_program && bin/chips.sh acquire ke_ge2b 30 1 && bin/chips.sh run ke_ge2b -- bash <this file> [label]; bin/chips.sh release ke_ge2b
#   (3 chips at once:  bin/chips.sh acquire ke_ge2b 30 1 2 3 && bin/chips.sh run ke_ge2b -- env PAR=1 bash <this file> [label])
# One draft_ge2.py process per variant (rank 0's real shard, random tables of the real shape; trace capture + 5 replay windows; failure isolated: a variant that fails is reported and the window goes on):
#   v0 base          as G-E2 (stock configs, bf16 head, stock norm / SDPA)               -> must reproduce the 4.43 ms of ke_ge2_1215_1428Z (the cross-check that the chip / session is comparable)
#   v1 mm32          --mm-tiles 32                (explicit 1D-mcast weight matmul configs, ~32 weight tiles in flight per block)
#   v2 mm32+bf8      v1 + --head-bf8              (the target's production bfp8 head)
#   v3 +norm16       v2 + --norm-cores 16         (sharded [32, 2048] rms_norm: 12 programs of 33 us on one core -> 16 cores + 2 memory moves)
#   v4 +attn         v3 + --attn-mm               (QK^T + mask add + softmax + PV, fp32 scores, instead of the 143 us flash SDPA)
#   v5 all/mm64      v4 with --mm-tiles 64
#   v6 all/attn-bf16 v4 with --attn-bf16          (bf16 scores / probabilities: ~half the softmax bytes; numerics: ttsim PCC 0.99999 on random data, real data to be judged by AL)
# Report: traced ms per variant (median of 5 windows), D = traced + 0.156 ms (10 ring all-reduces, G-E2 ar.log [M]) vs the gate 4.0 / budget 3.5; also the eager segments.
# Python-only on the merged build (the p0 tree env); timing cells on cores 0-3 (CPU rules).  Numerics are NOT checked here (random tables): the host gates are ttsim PCC / equality (draft_sim_check, attn_mm_sim) and the AL check is draft_ge1.py.
set -u
cd "$(dirname "$0")/../../../../../../.." || exit 1
PY=${PY:-/home/ttuser/ssinghal/main/tt-metal/python_env/bin/python}; T=models/demos/blackhole/qwen4_35b_a3b/tests/perf/draft
L=${1:-ke_ge2b_$(date -u +%m%d_%H%MZ)}
G0=/home/ttuser/ssinghal/qwen4_program/g0
OUT=${KE_OUT:-/home/ttuser/ssinghal/qwen4_program/demo_runs/$L}; mkdir -p "$OUT"
[ -n "${TT_VISIBLE_DEVICES:-}" ] || { echo "K-E window STOP: TT_VISIBLE_DEVICES unset (run it under: bin/chips.sh run ke_ge2b -- bash $0)"; exit 2; }
CLAIM=$TT_VISIBLE_DEVICES; CACHE=${TT_METAL_CACHE:-/home/ttuser/ssinghal/qwen4_program/cache/ke_ge2b}
MGD1=/home/ttuser/ssinghal/main/tt-metal/tt_metal/fabric/mesh_graph_descriptors/p150_mesh_graph_descriptor.textproto
. /home/ttuser/ssinghal/qwen4_program/b5/b5-model/p0/p0_tree_env_v1.sh "$PWD" "${KE_BUILT_TREE:-/home/ttuser/ssinghal/wt/qwen4_merged_build}"
unset TT_METAL_MOCK_CLUSTER_DESC_PATH
export TT_METAL_OPERATION_TIMEOUT_SECONDS=${TT_METAL_OPERATION_TIMEOUT_SECONDS:-60} OMP_NUM_THREADS=1
IFS=, read -ra CHIPS <<< "$CLAIM"
echo "K-E window ge2b $L: claim=$CLAIM par=${PAR:-0} load1=$(cut -d' ' -f1 /proc/loadavg) out=$OUT"
VARIANTS=(
  "v0_base|"
  "v1_mm32|--mm-tiles 32"
  "v2_mm32_bf8|--mm-tiles 32 --head-bf8"
  "v3_norm16|--mm-tiles 32 --head-bf8 --norm-cores 16"
  "v4_attn|--mm-tiles 32 --head-bf8 --norm-cores 16 --attn-mm"
  "v5_mm64|--mm-tiles 64 --head-bf8 --norm-cores 16 --attn-mm"
  "v6_attn_bf16|--mm-tiles 32 --head-bf8 --norm-cores 16 --attn-mm --attn-bf16"
)
run() {  # run <chip> <variant spec>   (the chip's own mask + the p150 1x1 descriptor + its own JIT cache)
  local c=$1 n=${2%%|*} fl=${2#*|}
  env TT_VISIBLE_DEVICES=$c TT_MESH_GRAPH_DESC_PATH=$MGD1 TT_METAL_CACHE=$CACHE/$n timeout -s TERM 600 taskset -c 0-3 "$PY" $T/draft_ge2.py --label "${L}_$n" --rank 0 --eager 2 --replays 50 $fl > "$OUT/$n.log" 2>&1
  echo "variant $n (chip $c) exit $?"; grep -E "SUMMARY|FATAL|Error|Traceback|TRACE FAILED" "$OUT/$n.log" | cut -c1-260 | tail -n 3
}
if [ "${PAR:-0}" = 1 ] && [ ${#CHIPS[@]} -ge 3 ]; then
  i=0
  for v in "${VARIANTS[@]}"; do
    run ${CHIPS[$((i % ${#CHIPS[@]}))]} "$v" &
    i=$((i + 1))
    [ $((i % ${#CHIPS[@]})) = 0 ] && wait   # one process per chip at a time
  done
  wait
else
  for v in "${VARIANTS[@]}"; do run ${CHIPS[0]} "$v"; done
fi
"$PY" - "$G0" "$L" <<'EOF'
import glob, json, sys
g0, L = sys.argv[1:3]
rows = []
for f in sorted(glob.glob(f"{g0}/ke_ge2_{L}_*_r0.json")):
    d = json.load(open(f))
    t = d.get("traced_ms")
    rows.append((f.split(f"{L}_")[1].rsplit("_r0", 1)[0], t["median"] if t else None, d.get("trace_error"), d["eager_ms"], d.get("opts")))
base = next((r[1] for r in rows if r[0].startswith("v0") and r[1]), None)
print(f"{'variant':16s} {'traced ms':>10s} {'D ms':>7s} {'vs v0':>8s}   (D = traced + 0.156 ms of ring all-reduces [M]; gate 4.0, budget 3.5)")
for n, t, err, eg, o in rows:
    print(f"{n:16s} {t if t else float('nan'):10.3f} {t + 0.156 if t else float('nan'):7.3f} {(t - base) if (t and base) else float('nan'):+8.3f}   {err or ''} {o}")
json.dump([dict(variant=n, traced_ms=t, D_ms=(t + 0.156 if t else None), trace_error=err, opts=o) for n, t, err, eg, o in rows], open(f"{g0}/ke_ge2b_{L}.json", "w"), indent=1)
EOF
/home/ttuser/ssinghal/qwen4_program/bin/receipt.sh /home/ttuser/ssinghal/wt/qwen4_dfl_ke "$OUT/v0_base.log" "bash ke_ge2b_window.sh $L" 2>/dev/null
exit 0
