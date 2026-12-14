#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# MiniMax-M4 galaxy prefill KV accuracy (the M3 galaxy_prefill_kv_pcc analogue, on the common pipeline runner):
# launch the M4 pipeline ranks (one [8,1] SP8 x TP1 column each, 4 per galaxy), send PREFILL_M4_REQUESTS requests
# from the common prefill_producer, read every layer's latent + pooled index keys back THROUGH THE KV CHUNK TABLE (the
# bytes the KVM migrates) and score them against reference goldens, then send the H2D SHUTDOWN.
#
#   run_prefill_kv_pcc.sh 4rank    one galaxy, layers 0-19 (PP 5,5,5,5): the first production host's stages
#   run_prefill_kv_pcc.sh 12rank   three cabled galaxies, all 68 layers (PP 5,5,5,5,6x8): the production split
#
# Distilled from the 12-rank launcher that ran the 2026-12-13 P/D benchmark (jobs/m4_pd_full_prefill_quad2*.sh);
# NEVER RUN AS THIS SCRIPT (written 2026-12-14, CPU-only round). Gates: reference/thresholds.py (model.kv_latent,
# model.kv_index_k; gated depth kv_gate_layers) per weights mode. Goldens: tt/runners/kv_validation.py (the
# reference/golden.py seam), generated on the CPU when absent (20 full-config layers take hours: stage them for CI,
# as M3 does on Weka).
#
# Env:
#   PREFILL_HOSTS         comma list, rank-0 host first; 12rank: the three galaxies in CABLED CHAIN order
#                         [the first 1 / 3 hosts of the CI hostfile ${TTRUN_DIR:-/etc/ttop}/hostfile, else $(hostname)]
#   PREFILL_M4_BINDINGS   12rank only, REQUIRED: a 12-rank rank_bindings yaml (TT_VISIBLE_DEVICES per rank, ranks
#                         4h..4h+3 on host h) whose columns carry the cross-galaxy cables. The per-host column probe
#                         left both hops with zero links on Quad2; the Phase-1 bindings did not.
#   PREFILL_TRACE_DIR     dir with metadata.json {"token_ids": [...]} (+ goldens) [created: synthetic, seed 87]
#   PREFILL_WORK          node-local scratch for weight cache / bank / device map [/scratch/$USER/m4-prefill-ci]
#   M4_WEIGHTS / HF_MODEL weights seam (reference/weights_source.py). Real mode needs the release-day loader.
#   M4_SYNTHETIC_DISTINCT_EXPERTS [8]   PREFILL_CHUNK_SIZE [5120]   PREFILL_M4_REQUESTS [2]   PREFILL_M4_CHUNKS [2]
#   PREFILL_TCP_INTERFACE [ens5f0np0]   PREFILL_M4_READY_TIMEOUT_S [10800] (first run tilizes the weights)
set -uo pipefail

MODE="${1:?usage: run_prefill_kv_pcc.sh 4rank|12rank}"
: "${TT_METAL_HOME:?TT_METAL_HOME must be set}"
cd "${TT_METAL_HOME}"
export PYTHONPATH="${TT_METAL_HOME}${PYTHONPATH:+:${PYTHONPATH}}" ARCH_NAME="${ARCH_NAME:-blackhole}"
HERE=models/demos/minimax_m4/scripts/ci
TOPO=models/demos/common/prefill/runners/topology_configuration
PY="${PYTHON:-python3}"

HOSTFILE=${TTRUN_DIR:-/etc/ttop}/hostfile
CI_HOSTS=$( [ -s "${HOSTFILE}" ] && awk 'NF && $1 !~ /^#/ {printf "%s,", $1}' "${HOSTFILE}" | sed 's/,$//' )
first() { echo "$2" | cut -d, -f1-"$1"; }
case "${MODE}" in
  4rank)
    IFS=, read -r -a HOSTS <<< "${PREFILL_HOSTS:-$(first 1 "${CI_HOSTS:-$(hostname)}")}"
    [ "${#HOSTS[@]}" = 1 ] || { echo "4rank runs on one galaxy (PREFILL_HOSTS=${PREFILL_HOSTS})" >&2; exit 2; }
    COUNTS=5,5,5,5; NUM_LAYERS=20; RANKS=4
    MGD=tt_metal/fabric/mesh_graph_descriptors/single_bh_galaxy_4x8x1_z_chain_torus_y_graph_descriptor.textproto ;;
  12rank)
    IFS=, read -r -a HOSTS <<< "${PREFILL_HOSTS:-$(first 3 "${CI_HOSTS}")}"
    [ "${#HOSTS[@]}" = 3 ] || { echo "12rank needs 3 hosts (PREFILL_HOSTS or ${HOSTFILE})" >&2; exit 2; }
    : "${PREFILL_M4_BINDINGS:?12rank needs PREFILL_M4_BINDINGS (cable-carrying columns per rank)}"
    COUNTS=5,5,5,5,6,6,6,6,6,6,6,6; NUM_LAYERS=68; RANKS=12
    MGD=${HERE}/m4_3glx_12x8x1_chain_torus_y_mgd.textproto ;;
  *) echo "unknown mode ${MODE}" >&2; exit 2 ;;
esac

CHUNK=${PREFILL_CHUNK_SIZE:-5120} REQS=${PREFILL_M4_REQUESTS:-2} CHUNKS=${PREFILL_M4_CHUNKS:-2}
TOKENS=$((CHUNK * CHUNKS)) MAX_SEQ=$(( (CHUNK * CHUNKS + 8191) / 8192 * 8192 ))
DISTINCT=${M4_SYNTHETIC_DISTINCT_EXPERTS:-8} QUANT=${M4_REF_EXPERT_QUANT:-bf4} SERVICE_ID=m4_prefill_ci
WORK=${PREFILL_WORK:-/scratch/${USER}/m4-prefill-ci}
TRACE=${PREFILL_TRACE_DIR:-${WORK}/trace_m4_synth_${TOKENS}}
RUN=${PREFILL_SUMMARIES:-${WORK}}/m4_kv_pcc_${MODE}_$(date -u +%m%dT%H%M%S)
TABLE=${RUN}/m4_kv_chunk_table.pb DMAP=${WORK}/m4_kv_device_map.json
IFACE=${PREFILL_TCP_INTERFACE:-ens5f0np0}
mkdir -p "${RUN}" "${WORK}"
SSHO=(-o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20)
on() { local h=$1; shift; if [ "$h" = "$(hostname)" ] || [ "$h" = localhost ]; then bash -c "$*"; else ssh "${SSHO[@]}" "$h" "cd ${TT_METAL_HOME} && export PYTHONPATH=${PYTHONPATH} ARCH_NAME=${ARCH_NAME} TT_METAL_HOME=${TT_METAL_HOME} && $*"; fi; }
export M4_SEED=${M4_SEED:-51} M4_SYNTHETIC_DISTINCT_EXPERTS=${DISTINCT} M4_REF_EXPERT_QUANT=${QUANT}

# Gates: the weights mode's thresholds; the producer gates every cache at one value, so the lower of the two.
read -r G_LAT G_IDX <<< "$(${PY} -c 'from models.demos.minimax_m4.reference.thresholds import threshold as t; print(t("model.kv_latent"), t("model.kv_index_k"))')"
GATE=$(${PY} -c "print(min(${G_LAT}, ${G_IDX}))")
# Layers [0, DEPTH) are gated, deeper ones reported (synthetic stacks decorrelate with depth; real: all layers).
DEPTH=$(${PY} -c "from models.demos.minimax_m4.reference.thresholds import kv_gate_layers; print(kv_gate_layers(${NUM_LAYERS}))")
MODE_W=$(${PY} -c 'from models.demos.minimax_m4.reference.weights_source import weights_mode; print(weights_mode())')
echo "=== M4 prefill KV PCC ${MODE}: hosts ${HOSTS[*]} layers 0-$((NUM_LAYERS - 1)) PP ${COUNTS} weights ${MODE_W}" \
     "requests ${REQS}x${TOKENS} tok gate L0-$((DEPTH - 1)) latent ${G_LAT} index_k ${G_IDX} (producer ${GATE}) run ${RUN}"

# 1. Trace + goldens (CPU). Goldens are per (seed, quant, distinct); stage them for CI.
if [ ! -s "${TRACE}/metadata.json" ]; then
  mkdir -p "${TRACE}"
  ${PY} - "${TRACE}" "${TOKENS}" <<'PY' || exit 3
import json, sys, torch
from models.demos.minimax_m4.reference.weights_source import load_config
ids = torch.randint(0, load_config().vocab, (int(sys.argv[2]),), generator=torch.Generator().manual_seed(87))
json.dump({"token_ids": ids.tolist(), "note": "synthetic M4 token ids"}, open(f"{sys.argv[1]}/metadata.json", "w"))
PY
fi
GDIR=$(${PY} -c "from models.demos.minimax_m4.tt.runners.kv_validation import golden_dir; print(golden_dir('${TRACE}', ${M4_SEED}, '${QUANT}'))")
if [ ! -s "${GDIR}/L$((NUM_LAYERS - 1)).pt" ]; then
  echo "goldens missing in ${GDIR}: generating ${NUM_LAYERS} layers x ${TOKENS} tokens on the CPU (slow)"
  ${PY} -m models.demos.minimax_m4.tt.runners.kv_validation --trace-dir "${TRACE}" --layers "${NUM_LAYERS}" \
    --tokens "${TOKENS}" --seed "${M4_SEED}" --quant "${QUANT}" || { echo "GOLDEN GENERATION FAILED"; exit 3; }
fi

# 2. Rank binding.
B=${RUN}/m4_${MODE}_8x1_torus_y.yaml
if [ "${MODE}" = 4rank ]; then
  # Per-galaxy column map (a wrong map does not error, it silently builds stages that are not columns).
  ${PY} models/demos/deepseek_v3_d_p/utils/gen_pipeline_binding.py --layout 8x1 \
    --template ${TOPO}/pipeline_prefill_request_intragalaxy_4rank_8x1_torus_y.yaml --out "${RUN}/cols.yaml" \
    > "${RUN}/probe.log" 2>&1 && [ -s "${RUN}/cols.yaml" ] || { echo "COLUMN PROBE FAILED"; tail -20 "${RUN}/probe.log"; exit 5; }
  SRC=${RUN}/cols.yaml
else
  SRC=${PREFILL_M4_BINDINGS}
fi
${PY} - "${SRC}" "${B}" "${RANKS}" "${MGD}" <<PY || { echo "BINDING FAILED"; exit 6; }
import sys, yaml
src, out, ranks, mgd = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
b = {x["rank"]: x["env_overrides"]["TT_VISIBLE_DEVICES"] for x in yaml.safe_load(open(src))["rank_bindings"]}
assert sorted(b) == list(range(ranks)), f"{src}: need ranks 0..{ranks - 1}, got {sorted(b)}"
env = {
    "PREFILL_MANIFEST": "models/demos/minimax_m4/tt/runners/manifests/minimax_m4.json",
    "PYTHONPATH": "${PYTHONPATH}",
    "PREFILL_FABRIC_MODE": "2d_torus_y", "PREFILL_SP": "8", "PREFILL_TP": "1",
    "PREFILL_NUM_LAYERS": "${NUM_LAYERS}", "PREFILL_PP_LAYER_COUNTS": "${COUNTS}",
    "PREFILL_CHUNK_SIZE": "${CHUNK}", "PREFILL_MAX_SEQ_LEN": "${MAX_SEQ}", "PREFILL_NUM_USERS": "${REQS}",
    "PREFILL_H2D_SERVICE_ID": "${SERVICE_ID}", "PREFILL_TTNN_CACHE": "${WORK}/wcache-d${DISTINCT}",
    "PREFILL_USE_TRACE": "0", "PREFILL_PP_D2D_FIFO_BYTES": "32768",
    "PREFILL_ENABLE_MIGRATION": "0", "PREFILL_MIGRATION_EXPORT_TO_FILE": "1",
    "PREFILL_MIGRATION_TABLE_PATH": "${TABLE}", "PREFILL_MIGRATION_DEVICE_MAP_PATH": "${DMAP}",
    "PREFILL_M4_MIGRATE_INDEX_K": "1",
    "M4_SEED": "${M4_SEED}", "M4_SYNTHETIC_DISTINCT_EXPERTS": "${DISTINCT}",
    "M4_EXPERT_BANK": "1", "M4_EXPERT_BANK_ROOT": "${WORK}/bank-d${DISTINCT}", "LOGURU_LEVEL": "INFO",
}
for k in ("M4_WEIGHTS", "HF_MODEL"):  # the weights seam, forwarded to every rank
    import os
    if os.environ.get(k):
        env[k] = os.environ[k]
yaml.safe_dump({
    "rank_bindings": [{"rank": r, "mesh_id": r, "mesh_host_rank": 0, "env_overrides": {"TT_VISIBLE_DEVICES": b[r]}}
                      for r in range(ranks)],
    "mesh_graph_desc_path": mgd,
    "global_env": env,
}, open(out, "w"), sort_keys=False)
print("binding", out)
PY

# 3. Layers per host (4 ranks each); synthetic expert bank per host for its MoE layers (skipped in real mode).
IFS=, read -r -a CNT <<< "${COUNTS}"
lo=0
for h in "${!HOSTS[@]}"; do
  n=0; for r in 0 1 2 3; do n=$((n + CNT[4 * h + r])); done
  HLO[h]=${lo}; HHI[h]=$((lo + n - 1)); lo=$((lo + n))
  [ "${MODE_W}" = synthetic ] || continue
  moe=$(seq -s ' ' $((HLO[h] > 4 ? HLO[h] : 4)) ${HHI[h]})
  on "${HOSTS[h]}" "${PY} -m models.demos.minimax_m4.tt.expert_bank --layers ${moe} --distinct ${DISTINCT} --root ${WORK}/bank-d${DISTINCT}" \
    > "${RUN}/bank_${h}.log" 2>&1 || { echo "BANK BUILD FAILED on ${HOSTS[h]}"; tail -5 "${RUN}/bank_${h}.log"; exit 4; }
done

# 4. Launch; wait for the H2D descriptor (rank 0 serving).
for h in "${HOSTS[@]}"; do on "$h" "rm -f /dev/shm/tt_h2d_${SERVICE_ID}* /dev/shm/tt_d2h_${SERVICE_ID}* ${DMAP%.json}*.json; true"; done
HL=$(printf '%s:4,' "${HOSTS[@]}"); HL=${HL%,}
RL=${RUN}/runner.log
export PP_BINDING_OUT_DIR=${RUN}
for v in $(compgen -v | grep -E '^(SLURM_|PMIX_|PMI_)'); do unset "$v"; done
models/demos/common/prefill/runners/run_pipeline_prefill.sh "${B}" "${HL}" "${IFACE}" > "${RL}" 2>&1 &
RP=$!
deadline=$(( $(date +%s) + ${PREFILL_M4_READY_TIMEOUT_S:-10800} ))
until grep -a -q "descriptor service_id" "${RL}"; do
  kill -0 ${RP} 2>/dev/null || { echo "PREFILL_DIED"; grep -a -E "Error|Traceback|TT_FATAL|TT_THROW" "${RL}" | head -25; exit 7; }
  [ "$(date +%s)" -lt "${deadline}" ] || { echo "PREFILL_NO_DESCRIPTOR"; kill -TERM -- -${RP} 2>/dev/null; exit 8; }
  sleep 10
done
for h in "${HOSTS[@]}"; do on "$h" "for i in \$(seq 1 30); do [ -s ${DMAP} ] && break; sleep 2; done; [ -s ${DMAP} ]" \
  || { echo "DEVICE MAP MISSING on $h"; exit 9; }; done

producer() {  # requests, max_requests, check_pcc, shutdown
  env PREFILL_MODEL=minimax_m4 PREFILL_SP=8 PREFILL_TP=1 PREFILL_MAX_SEQ_LEN=${MAX_SEQ} PREFILL_NUM_USERS=${REQS} \
      PREFILL_CHUNK_SIZE=${CHUNK} PREFILL_H2D_SERVICE_ID=${SERVICE_ID} PREFILL_NUM_LAYERS=${NUM_LAYERS} \
      PREFILL_TRACE_DIR=${TRACE} PREFILL_PRODUCER_CHUNKS=$1 PREFILL_PRODUCER_MAX_REQUESTS=$2 \
      PREFILL_PRODUCER_INTERLEAVE=round_robin PREFILL_PRODUCER_CHECK_PCC=$3 PREFILL_SEND_SHUTDOWN=$4 \
      PREFILL_STANDALONE_CHUNKED_PCC=${GATE} PREFILL_MIGRATION_TABLE_PATH=${TABLE} PREFILL_MIGRATION_DEVICE_MAP_PATH=${DMAP} \
      M4_KV_CHECK_LAYERS=0-$(( (DEPTH < HHI[0] + 1 ? DEPTH : HHI[0] + 1) - 1 )) \
      timeout 3600 ${PY} -m models.demos.common.prefill.runners.prefill_producer
}

# 5. Requests + KV check of the rank-0 host's gated layers through the table (the producer's verdict is the gate).
producer "${CHUNKS}" "${REQS}" 1 0 > "${RUN}/producer.log" 2>&1; RC=$?
grep -a -E "m4 kv check|kv_cache_pcc_complete" "${RUN}/producer.log" | tail -$((NUM_LAYERS + 2))

# 6. The remaining layers (rank-0 host past the gate depth; other hosts' layers): dumped device-less through the
#    table on their host, scored against the goldens; gated below DEPTH, reported beyond.
for h in "${!HOSTS[@]}"; do
  lo=${HLO[h]}; [ "$h" = 0 ] && lo=${DEPTH}
  [ "${lo}" -le "${HHI[h]}" ] || continue
  D=${RUN}/kv_slot0_h${h}.pt
  on "${HOSTS[h]}" "${PY} -m models.demos.minimax_m4.tt.runners.kv_validation --dump ${D} --slot 0 --tokens ${TOKENS} --first-layer ${lo} --layers $((HHI[h] + 1)) --table ${TABLE} --device-map ${DMAP}" \
    > "${RUN}/dump_${h}.log" 2>&1 || { echo "KV DUMP FAILED on ${HOSTS[h]}"; RC=10; continue; }
  ${PY} - "${D}" "${GDIR}" "${G_LAT}" "${G_IDX}" "${DEPTH}" <<'PY' || RC=11
import sys, torch
d, gdir, depth = torch.load(sys.argv[1]), sys.argv[2], int(sys.argv[5])
bars = {"latent": float(sys.argv[3]), "index_k": float(sys.argv[4])}
bad = []
for k in sorted((x for x in d if x.startswith("L")), key=lambda s: int(s[1:])):
    g, gated = torch.load(f"{gdir}/{k}.pt"), int(k[1:]) < depth
    for name, bar in bars.items():
        a, b = g[name][: d[k][name].shape[0]].float().flatten(), d[k][name].float().flatten()
        p = torch.corrcoef(torch.stack((a, b)))[0, 1].item()
        print(f"[m4 kv check] slot0 {k} {name}: PCC {p:.6f}" + (f" (bar {bar})" if gated else " (reported)"))
        bad += [f"{k}.{name}={p:.4f}"] if gated and p < bar else []
sys.exit(f"below gate: {bad}" if bad else 0)
PY
done

# 7. SHUTDOWN (always), then wait for the ranks.
producer 1 1 0 1 > "${RUN}/shutdown.log" 2>&1 || echo "WARN: shutdown producer rc=$?"
wait ${RP}; RRC=$?
echo "=== M4 prefill KV PCC ${MODE}: producer/validators rc=${RC} runner rc=${RRC} (evidence ${RUN})"
[ "${RC}" = 0 ] && [ "${RRC}" = 0 ]
