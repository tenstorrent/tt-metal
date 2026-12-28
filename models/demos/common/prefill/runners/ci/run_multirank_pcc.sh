#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
set -euo pipefail

USAGE="usage: run_multirank_pcc.sh <model-key> [config] [--variant <manifest-suffix>]"
VARIANT=""
POSITIONAL=()
while [ $# -gt 0 ]; do
  case "$1" in
    --variant) VARIANT="_${2:?--variant needs a manifest suffix, e.g. mtp_kv_share or dflash}"; shift 2 ;;
    -*) echo "unknown option '$1'; ${USAGE}" >&2; exit 2 ;;
    *) POSITIONAL+=("$1"); shift ;;
  esac
done
set -- "${POSITIONAL[@]+"${POSITIONAL[@]}"}"

MODEL="${1:?${USAGE}}"
RUN_NAME="${MODEL}${VARIANT}"
# First entry is the default; membership is the validation. These models support sc1 only.
# Kimi-K3's and Kimi-K3.1's sc4 and sc1 are 4x4 stages, two per galaxy (their manifests' layout); their _8x4
# configs keep the one-stage-per-galaxy layout for hand comparisons; K3.1's sc4_rr runs its sc4 stages on the
# [RING,RING] carve. GLM-5.3's sc4 and sc1 are 8x4 stages; its _4x4 configs run 4x4 stages, two per galaxy, and its
# _rr configs [RING,RING] 4x4 stages. GLM-5.4's production placement is sc4: one 8x4 stage per galaxy, four of them.
# Its sc1 runs all 106 layer passes on one 8x4 stage, one rank. Mistral-Large-4 runs only as two 4x4 stages on one
# galaxy (its manifest: cut 35): sc1_4x4 checks its KV accuracy, sc1_4x4_perf times a 1M request.
case "${MODEL}" in
  gptoss120b|minimax_m3) MODEL_CONFIGS="sc1" ;;
  mistral_large_4)     MODEL_CONFIGS="sc1_4x4 sc1_4x4_perf" ;;
  kimi_k3)             MODEL_CONFIGS="sc4 sc1 sc4_8x4 sc1_8x4" ;;
  kimi_k3_1)           MODEL_CONFIGS="sc4 sc1 sc4_8x4 sc1_8x4 sc4_rr" ;;
  glm53)               MODEL_CONFIGS="sc4 sc1 sc4_4x4 sc1_4x4 sc4_rr sc1_rr" ;;
  glm54)               MODEL_CONFIGS="sc4 sc1 sc1_4x4 sc4_4x4 sc4_rr sc1_rr" ;;
  *)                   MODEL_CONFIGS="sc4 sc1" ;;
esac
CONFIG="${2:-${MODEL_CONFIGS%% *}}"
case " ${MODEL_CONFIGS} " in
  *" ${CONFIG} "*) ;;
  *) echo "${MODEL} does not support config '${CONFIG}' (supported: ${MODEL_CONFIGS})" >&2; exit 2 ;;
esac
# The galaxy count without the layout suffix: sc4_8x4 and sc4_4x4 run on sc4's descriptor.
SCALE="${CONFIG%%_*}"

: "${TT_METAL_HOME:?TT_METAL_HOME must be set}"
: "${PREFILL_SUMMARIES:?PREFILL_SUMMARIES must be set by the blaze impl (shared /ci scratch for the KV table)}"
# CI's auto-triage hook (TT_METAL_DISPATCH_TIMEOUT_COMMAND_TO_EXECUTE) runs inside a hung rank and writes to
# TRIAGE_OUTPUT_DIR, the directory the job uploads. tt-run forwards only TT_* (and a few other) variables to the ranks,
# so the hook arrives without its destination and falls back to the rank's /tmp. Pass it under a TT_ name; the runner
# restores TRIAGE_OUTPUT_DIR from it.
[ -n "${TRIAGE_OUTPUT_DIR:-}" ] && export TT_TRIAGE_OUTPUT_DIR="${TRIAGE_OUTPUT_DIR}"
export PYTHONPATH="${TT_METAL_HOME}${PYTHONPATH:+:${PYTHONPATH}}"
printf -v CHILD_PYTHONPATH '%q' "${PYTHONPATH}"
MANIFEST_DIR="${TT_METAL_HOME}/models/demos/deepseek_v3_d_p/tt/runners/manifests"
MGD_DIR="${TT_METAL_HOME}/models/demos/common/prefill/runners/topology_configuration/ci"

manifest_env() {
  python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["env"][sys.argv[2]])' "${MANIFEST}" "$1"
}

# The SC4 [RING,RING] carve (sc4_4x4_rr_mgd): 8 [4,4] stages, the odd (seam) ones on two hosts each, so 12 ranks; the 4x4
# tray-half cache serves it (same mesh coordinates, only the fabric differs).
sc4_rr_layout() {
  PP_RR=1
  PP_4X4_HOSTS=4
  PP_RANKS=12
  RUNNER_ENV+=" export PREFILL_STAGE_HOSTS=1,2,1,2,1,2,1,2; export PREFILL_FABRIC_MODE=2d_torus_xy;"
  GATE_STAGE_HOSTS=1,2,1,2,1,2,1,2
  RUNNER_ENV+=" export TT_METAL_FABRIC_DISABLE_INTERMESH_VC=${PREFILL_RR_RELAY:-0};"
  # Both hosts of a seam stage build matching row-block D2D sockets (see mesh_socket.cpp).
  RUNNER_ENV+=" export TT_METAL_SOCKET_COOWNERS_MIRROR=1;"
  # Layer acks take the manifest's transport (D2H), as on sc1 and sc4: a seam stage's leader host reports its layers
  # and the other host mirrors the D2H records and discards them, packed or one chunk per forward.
  PRODUCER_ENV+=" export PREFILL_STAGE_HOSTS=1,2,1,2,1,2,1,2;"
}

# Kimi-K3's and Kimi-K3.1's stage layout for ${CONFIG}: <cache root> <cache model name> <8x4 slots> <checkpoint>.
# The manifests describe a 4x4 stage: SP=4 and TP=4, 2560-token chunks (640 tokens per chip), and the slots that layout
# fits. Runner and producer both read them.
kimi_layout() {
  CHUNK_SIZE=$(manifest_env PREFILL_CHUNK_SIZE)
  case "${CONFIG}" in
    sc4|sc1|sc4_rr)
      # Two ranks per galaxy, one per tray half, bound by tt-run discovery against the 4x4
      # descriptor: 8 stages of 12 layers (9 on the last) for sc4, and sc4's first two for sc1, at
      # sc4's slot count. sc4_rr runs the same 8 stages on the [RING,RING] carve.
      PP_4X4_HOSTS=1
      [ "${SCALE}" = sc4 ] && PP_4X4_HOSTS=4
      PP_RANKS=$((2 * PP_4X4_HOSTS))
      [ "${CONFIG}" = sc4_rr ] && sc4_rr_layout
      # The cache the runner resolves for a [4,4] stage on 16 visible chips: below the model directory, the
      # checkpoint's at TP axis 1 (KimiK3Adapter.weight_cache_key). The key reads the checkpoint's index on Weka, so
      # the pre-launch probe resolves it on each host, as it checks the cache there.
      PP_CACHE_DIR="$1/$2_bh_16dev"
      PP_CACHE_CHECKPOINT="$4"
      RUNNER_ENV+=" export PREFILL_TTNN_CACHE='$1';"
      ;;
    *_8x4)
      # One 8x4 stage per galaxy, SP=8 on axis 0, at the 8x4 chunk and slot count.
      # Exported to runner and producer, ahead of the manifest.
      CHUNK_SIZE=5120
      : "${PREFILL_NUM_USERS:=$3}"
      export PREFILL_NUM_USERS
      LAYOUT_8X4="export PREFILL_SP=8; export PREFILL_TP=4; export PREFILL_CHUNK_SIZE=${CHUNK_SIZE};"
      RUNNER_ENV+=" ${LAYOUT_8X4}"
      PRODUCER_ENV+=" ${LAYOUT_8X4}"
      ;;
  esac
  # sc1 opens sc4's slots.
  SC1_NUM_USERS=${PREFILL_NUM_USERS:-$(manifest_env PREFILL_NUM_USERS)}
}

MGD="${MGD_DIR}/${SCALE}_mgd.textproto"

# Same value the runner and producer resolve: $PREFILL_CHUNK_SIZE, else chunk_config.py's default.
CHUNK_SIZE="$(PYTHONPATH="${TT_METAL_HOME}" python3 -c 'from models.demos.deepseek_v3_d_p.utils.chunk_config import prefill_chunk_tokens; print(prefill_chunk_tokens())')"
WARMUP_CHUNKS=10
PCC_THRESHOLD=0.85
GOLDEN_LEN=56320
EXPECTED_TPS="${PREFILL_EXPECTED_TPS:-}"
PERF_BASELINES="${TT_METAL_HOME}/models/demos/common/prefill/runners/ci/perf_baselines.json"
PERF_GATE="${TT_METAL_HOME}/models/demos/common/prefill/runners/ci/perf_gate.py"
# Demand a measurement even before a baseline exists, so a leg being calibrated cannot pass green
# on nothing.
REQUIRE_TPS="${PREFILL_REQUIRE_TPS:-0}"
# The perf_baselines.json key under the model when a gated variant sets its own (below); else CONFIG.
PERF_CONFIG=""
RUNNER_ENV=""
# Hosts per stage ("1,2,1,..."; empty: one each) for the PCC gate: the MTP caches must be on the last stage's ranks.
GATE_STAGE_HOSTS=""
PRODUCER_ENV=""
PRODUCER_USERS="${PREFILL_PRODUCER_NUM_USERS:-1}"
TCP_INTERFACE="${PREFILL_TCP_INTERFACE:-ens5f0np0}"
# Non-zero for a pipeline-parallel model: the rank count its binding fixes. Set in the case block.
PP_RANKS=0
# Non-zero for a 4x4 layout: the galaxy count, two 4x4 stages (tray halves) on each.
PP_4X4_HOSTS=0
# 1 for the [RING,RING] 4x4 carve: in-Galaxy tori alternating with two-host seam tori (12 ranks on SC4).
PP_RR=0
# A 4x4 stage's weight cache, checked non-empty on every host before launch (weight_cache_path mkdirs it, so a failed
# run leaves an empty one behind). With a checkpoint, the directory is the model directory and the cache below it is
# keyed by that checkpoint and the TP axis (cache_layout), resolved on the host.
PP_CACHE_DIR=""
PP_CACHE_CHECKPOINT=""
# PCC verdicts, rank logs and any rank binding, kept for the run's artifact upload.
EVIDENCE_DIR="${PREFILL_SUMMARIES}/pcc/${RUN_NAME}"
MTP_PCC_THRESHOLD=""
DFLASH_PCC_THRESHOLD=""
EXPECTED_MEDIA_REFS=""
# A leg's per-layer KV PCC and NRMSE bars (runners/kv_error_bars.py); empty: the KV caches are gated on one PCC floor.
KV_ERROR_BARS=""
TABLE_WAIT_DEFAULT=3600
VARIANT_MAX_SEQ_LEN=""
MTP=0
# The manifest that holds a 4x4 run's stage layout when it is not the run's own (GLM-5.3's MTP variants).
LAYOUT_MANIFEST=""
# 1 when the model's golden is a tail window of a longer request, which rejects a PREFILL_PCC_GOLDEN_LEN cap.
TAIL_GOLDEN=0
DFLASH=0
# sc1 runs a single galaxy, so both of these exist to shrink the sc4 model down to what one fits.
SC1_MAX_SEQ_LEN=""
SC1_NUM_LAYERS=""
SC1_NUM_USERS=1
REQUEST_LEN=""
SC1_REQUEST_LEN=""
# 1 for a perf-only leg: no golden, so no KV table, PCC or validators. Its runner publishes no KV table, so readiness is
# READY_RANKS runner ranks logging that they entered the request loop; one producer process feeds rank 0 and drains
# every rank's layer acks into CHUNK_RETIRE lines (PREFILL_PRODUCER_DRAIN_ACKS), and the PCC gate is skipped.
PERF_ONLY=0
READY_RANKS=0

case "${MODEL}" in
  gptoss120b)
    source "${TT_METAL_HOME}/models/demos/gpt_oss_d_p/scripts/ci/runner_config.sh"
    ;;
  llama31)
    source "${TT_METAL_HOME}/models/demos/llama_3p1_8b_d_p/scripts/ci/runner_config.sh"
    ;;
  minimax_m3)
    source "${TT_METAL_HOME}/models/demos/minimax_m3/scripts/ci/runner_config.sh"
    ;;
  glm53)
    export PIPELINE_DIR="${PREFILL_SUMMARIES/prefill_summaries/glm53_prefill_runner_kv}"
    MANIFEST="${MANIFEST_DIR}/glm53.json"
    RUNNER_ENV="export LOGURU_LEVEL=ERROR;"
    # The rank 2 KV cache PCC changes from run to run. On SC4 with the D2D relay (the GLM default) it ranged
    # 0.8277-0.8337 over 17 runs; without the relay 0.8318-0.8331 over 13 runs. 0.82 keeps CI from failing on that.
    # Tracked in https://github.com/tenstorrent/tt-metal/issues/62682.
    PCC_THRESHOLD=0.82
    PRODUCER_ENV="export PREFILL_TRACE_DIR=/mnt/weka/model-cache/scratch/zai-org/GLM-5.3-Cache/golden_traces/glm53-1020k-last5120;"
    REQUEST_LEN=1044480
    TAIL_GOLDEN=1
    if [ "${VARIANT#_mtp}" != "${VARIANT}" ]; then
      MTP=1
      MANIFEST="${MANIFEST_DIR}/glm53${VARIANT}.json"
      # 1M tail on CI SC4: MTP kvpe 0.955, MTP index 0.987 (GPU A-vs-A floor 0.985 / 0.994).
      MTP_PCC_THRESHOLD=0.93
      # Same 1M request and tail window as the trunk golden above, so the MTP compare reuses its window.
      MTP_TRACE="${PREFILL_MTP_TRACE_DIR:-/mnt/weka/model-cache/scratch/zai-org/GLM-5.3-Cache/golden_traces/mtp-tail-1M-last5120}"
      PRODUCER_ENV+=" export PREFILL_MTP_TRACE_DIR='${MTP_TRACE}'; export PREFILL_MTP_PCC=${MTP_PCC_THRESHOLD};"
      [ "${SCALE}" = sc1 ] && TABLE_WAIT_DEFAULT=5400
    elif [ "${VARIANT}" = _packed ] || [ "${VARIANT}" = _packed4 ]; then
      # Packed forwards, traced with D2H acks, every chunk's indexer indices crossing ranks: the producer packs the
      # same golden request. 8x4: two 5,120-token chunks (glm53_packed.json). 4x4 (below): two (_packed) or four
      # (_packed4) 2,560-token chunks. Same golden and PCC gate: packing moves the MoE output by rounding only.
      MANIFEST="${MANIFEST_DIR}/glm53${VARIANT}.json"
    fi
    case "${CONFIG}" in
      *_4x4|*_rr)
        # 4x4 stages, two per galaxy, bound by tt-run discovery as for Kimi-K3 below: 8 stages for sc4, two
        # (all 78 layers) for sc1. glm53_4x4.json holds the layout: SP=4 and TP=4, 2560-token chunks
        # (640 tokens per chip, GLM's 8x4 per-chip load), TP-deduped KV and the slots it fits. Its 1064960
        # window is a multiple of the deduped cache's 16 x 256 = 4096-token bank quantum and of the chunk.
        # The trunk runs that manifest; the MTP variants export its layout over their own, keeping their
        # slot counts.
        LAYOUT_MANIFEST="${MANIFEST_DIR}/glm53_4x4.json"
        if [ "${MTP}" -eq 0 ] && [ -n "${VARIANT}" ]; then
          MANIFEST="${MANIFEST_DIR}/glm53_4x4${VARIANT}.json"  # glm53_4x4_packed.json: the layout, packed
        elif [ "${MTP}" -eq 0 ]; then
          MANIFEST="${LAYOUT_MANIFEST}"
        else
          LAYOUT_4X4=""
          for k in PREFILL_SP PREFILL_TP PREFILL_CHUNK_SIZE PREFILL_TP_SHARD_KV; do
            LAYOUT_4X4+=" export ${k}=$(MANIFEST="${LAYOUT_MANIFEST}" manifest_env "${k}");"
          done
          RUNNER_ENV+="${LAYOUT_4X4}"
          PRODUCER_ENV+="${LAYOUT_4X4}"
        fi
        CHUNK_SIZE=$(MANIFEST="${LAYOUT_MANIFEST}" manifest_env PREFILL_CHUNK_SIZE)
        PP_4X4_HOSTS=1
        [ "${SCALE}" = sc4 ] && PP_4X4_HOSTS=4
        PP_RANKS=$((2 * PP_4X4_HOSTS))
        if [ "${CONFIG}" = sc1_rr ]; then
          # One [RING,RING] stage on the in-Galaxy torus, one rank. The first 38 layers: 38 is a `full`-indexer layer
          # start (the next stage would begin there), about half of the 78 that two 4x4 stages hold. Runner and
          # producer both read PREFILL_NUM_LAYERS, so the stage runs and PCCs layers 0-37, its last one KV-only.
          PP_RR=1
          PP_RANKS=1
          SC1_NUM_LAYERS=38
          RUNNER_ENV+=" export PREFILL_FABRIC_MODE=2d_torus_xy;"
        elif [ "${CONFIG}" = sc4_rr ]; then
          sc4_rr_layout
        fi
        # The cache the runner resolves for a [4,4] stage on 16 visible chips (mesh_cache_key), tray half or
        # [RING,RING]. Checked non-empty on every host before launch.
        GLM_CACHE="${PREFILL_TTNN_CACHE:-/mnt/weka/model-cache/scratch/zai-org/GLM-5.3-Cache/GLM-5.3-Cache-prefill}"
        PP_CACHE_DIR="${GLM_CACHE}/glm_5_3_bh_16dev/4x4"
        RUNNER_ENV+=" export PREFILL_TTNN_CACHE='${GLM_CACHE}';"
        ;;
    esac
    ;;
  glm54)
    # GLM-5.4 (GLM-5.3 with layers 27-54 run twice) on its production placement: four 8x4 stages, one per galaxy, over
    # the adapter's 106 layer passes. The runner's default split is that placement: G0 = passes 0-25 (L1-26), G1 =
    # 26-53 (loop pass 1 + gate 1), G2 = 54-81 (loop pass 2 + gate 2, sent G1's loop handoff), G3 = 82-105 (L55-78),
    # with MTP on G3 at GLM-5.3's production MTP settings (glm53_mtp_kv_share.json).
    # Use the released BF16 checkpoint and learned loop gates on both scales. The adapter verifies the
    # matching GLM-5.4 cache, which includes MTP. GLM-5.3's trace supplies only the 1M prompt tokens.
    if [[ -z "${GLM54_HF_MODEL:-}" && -z "${PREFILL_HF_MODEL:-}" ]]; then
      GLM54_HF_MODEL=/mnt/weka/model-weights/llm/zai-org/GLM-5.4-BF16
    fi
    export PIPELINE_DIR="${PREFILL_SUMMARIES/prefill_summaries/glm54_prefill_runner_kv}"
    MANIFEST="${MANIFEST_DIR}/glm54.json"
    PERF_ONLY=1
    READY_RANKS=4
    if [ "${CONFIG}" = sc1_rr ] || [ "${PREFILL_VISIT_PROBE:-0}:${PREFILL_MTP_LEVELS:-}" = 1:0 ]; then
      # The prelude has no coda. Its compact index cache has no row for the global MTP layer.
      # The transport probe has no layers and also checks the links without the MTP segments.
      MTP_ENV="export PREFILL_MTP_LEVELS=0; export PREFILL_MTP_DECODE_LEVELS=0;"
    else
      MTP_ENV=""
      for k in PREFILL_MTP_LEVELS PREFILL_MTP_DECODE_LEVELS; do
        MTP_ENV+=" export ${k}=$(MANIFEST="${MANIFEST_DIR}/glm53_mtp_kv_share.json" manifest_env "${k}");"
      done
    fi
    # PREFILL_D2D_TIMING: per-chunk stage and D2D boundary stamps (the G1->G2 loop handoff), which the summary reports.
    # PREFILL_D2D_TIMING=0 in the leg's cmd turns it off, e.g. to rule it out of a failure.
    RUNNER_ENV="${MTP_ENV} export PREFILL_D2D_TIMING=${PREFILL_D2D_TIMING:-1};"
    PRODUCER_ENV="${MTP_ENV} export PREFILL_TRACE_DIR=/mnt/weka/model-cache/scratch/zai-org/GLM-5.3-Cache/golden_traces/glm53-1020k-last5120;"
    for key in GLM54_HF_MODEL PREFILL_HF_MODEL TT_GLM54_PREFILL_TTNN_CACHE PREFILL_TTNN_CACHE; do
      if [[ -v "$key" ]]; then
        assignment=" export ${key}=$(printf '%q' "${!key}");"
        RUNNER_ENV+="$assignment"
        PRODUCER_ENV+="$assignment"
      fi
    done
    REQUEST_LEN=1044480
    # Gated on perf_baselines.json glm54/sc4 at @1020k (throughput and TTFT, two-sided). The summary reports chunk_time
    # per stage (each rank logs the ids its passes ack under), but it is not gated yet: glm54 has no chunk_time
    # baseline. Still demand a measurement, so a run that measured nothing cannot pass green.
    REQUIRE_TPS="${PREFILL_REQUIRE_TPS:-1}"
    # Four galaxies bring up 106 traced layer passes: all 4 ranks entered the request loop 235 s after launch in run
    # 45418316719 (d20054ac6ca, TtMoe). The MoE block lays out each layer's routed experts at the first forward, which
    # took a stage alone on one galaxy 160-190 s against TtMoe's ~50 s, so about 415 s is expected (235 s plus 140 s,
    # plus ~40 s for a cold page cache), and 1500 s is 3.6x that. The leg's timeout leaves room after it for the
    # request and the stall watchdog (blaze_models_prefill_tests.yaml).
    TABLE_WAIT_DEFAULT=1500
    if [ "${SCALE}" = sc1 ]; then
      # One 8x4 stage holds every layer's KV, so use fewer slots than the SC4 manifest.
      # Both layouts reserve all slots and time one 1M request with the same MTP settings and checks.
      # Gated on perf_baselines.json glm54/sc1 at @1020k, as sc4 is on glm54/sc4.
      READY_RANKS=1
      SC1_NUM_USERS="${PREFILL_NUM_USERS:-6}"
    fi
    case "${CONFIG}" in
      sc1_4x4|sc4_4x4|sc4_rr|sc1_rr)
        PP_4X4_HOSTS=1
        [ "${SCALE}" = sc4 ] && PP_4X4_HOSTS=4
        PP_RANKS=$((2 * PP_4X4_HOSTS))
        PLAN="glm54_pp${PP_RANKS}"
        [ "${PREFILL_VISIT_PLAN:-}" != "${PLAN}_balanced" ] || PLAN+=_balanced
        [ "${CONFIG}" = sc4_rr ] && sc4_rr_layout
        LAYOUT_MANIFEST="${MANIFEST_DIR}/glm53_4x4.json"
        CHUNK_SIZE=$(MANIFEST="${LAYOUT_MANIFEST}" manifest_env PREFILL_CHUNK_SIZE)
        if [ -n "${PREFILL_HF_MODEL:-}" ] && [ -z "${GLM54_HF_MODEL:-}" ]; then
          # The legacy benchmark: GLM-5.3 weights with synthetic loop gates.
          GLM_CACHE="${PREFILL_TTNN_CACHE:-/mnt/weka/model-cache/scratch/zai-org/GLM-5.3-Cache/GLM-5.3-Cache-prefill}"
          PP_CACHE_DIR="${GLM_CACHE}/glm_5_3_bh_16dev/4x4"
        else
          GLM_CACHE="${PREFILL_TTNN_CACHE:-/mnt/weka/model-cache/scratch/zai-org/GLM-5.4-BF16-Cache/GLM-5.4-BF16-Cache-prefill}"
          PP_CACHE_DIR="${GLM_CACHE}/glm_5_4_bh_16dev/4x4"
        fi
        PREFILL_NUM_USERS=${PREFILL_NUM_USERS:-1}
        SC1_NUM_USERS=${PREFILL_NUM_USERS}
        if [ "${CONFIG}" = sc1_rr ]; then
          # One in-Galaxy ring x ring mesh. Stop at the first loop boundary, like the unrolled prelude.
          [ -z "${PREFILL_VISIT_PLAN:-}${PREFILL_INFLIGHT_DEPTH:-}" ] ||
            { echo "glm54 sc1_rr runs the prelude only" >&2; exit 2; }
          PP_RR=1
          PP_RANKS=1
          SC1_NUM_LAYERS=26
          RUNNER_ENV+=" export PREFILL_FABRIC_MODE=2d_torus_xy;"
          VISITS=""
        else
          DEPTH=${PREFILL_INFLIGHT_DEPTH:-2}
          [[ "${DEPTH}" =~ ^[1-4]$ && "${PREFILL_VISIT_PLAN:-${PLAN}}" = "${PLAN}" &&
             -z "${PREFILL_PP_LAYER_COUNTS:-}" && -z "${PREFILL_PP_LAYER_OFFSET:-}" ]] ||
            { echo "expected ${PLAN}, depth 1..4 and no PREFILL_PP_LAYER_COUNTS or offset" >&2; exit 2; }
          VISITS=" export PREFILL_VISIT_PLAN=${PLAN}; export PREFILL_INFLIGHT_DEPTH=${DEPTH};"
          if [ -n "${PREFILL_VISIT_INTERVAL:-}" ]; then
            [[ "${PREFILL_VISIT_INTERVAL}" =~ ^[1-9][0-9]*$ && -z "${PREFILL_INFLIGHT_DEPTH:-}" &&
               "${PREFILL_VISIT_STARTS:-0}" =~ ^[0-9]+(,[0-9]+)*$ ]] ||
              { echo "PREFILL_VISIT_INTERVAL needs a positive count, no PREFILL_INFLIGHT_DEPTH and comma-separated PREFILL_VISIT_STARTS" >&2; exit 2; }
            VISITS=" export PREFILL_VISIT_PLAN=${PLAN}; export PREFILL_VISIT_INTERVAL=${PREFILL_VISIT_INTERVAL};"
            [ -z "${PREFILL_VISIT_STARTS:-}" ] || VISITS+=" export PREFILL_VISIT_STARTS=${PREFILL_VISIT_STARTS};"
          fi
          case "${PREFILL_LOOP_RETURN:-relay}" in
            relay) ;;
            host)
              [ -n "${PREFILL_VISIT_INTERVAL:-}" ] && [[ "${PLAN}" = glm54_pp8* ]] ||
                { echo "PREFILL_LOOP_RETURN=host needs glm54_pp8 and PREFILL_VISIT_INTERVAL" >&2; exit 2; }
              VISITS+=" export PREFILL_LOOP_RETURN=host;"
              RUNNER_ENV+=" export PREFILL_LOOP_RETURN_INTERFACE=${TCP_INTERFACE};"
              ;;
            *) echo "PREFILL_LOOP_RETURN must be relay or host" >&2; exit 2 ;;
          esac
          RUNNER_ENV+=" export PREFILL_LAYER_ACK_D2H=0;"
          # Include host rendezvous and link reclaim in the timeout. tt-run only propagates explicit exports.
          [[ "${TT_PREFILL_STAGE_HANG_DETECTION_ENABLED:-1}" =~ ^[01]$ ]] || { echo "invalid TT_PREFILL_STAGE_HANG_DETECTION_ENABLED" >&2; exit 2; }
          for k in TT_PREFILL_STAGE_HANG_TIMEOUT_SECONDS TT_PREFILL_STAGE_HANG_FIRST_CHUNK_TIMEOUT_SECONDS; do
            if [ -n "${!k:-}" ]; then
              [[ "${!k}" =~ ^[0-9]+([.][0-9]+)?$ ]] || { echo "invalid ${k}" >&2; exit 2; }
              RUNNER_ENV+=" export ${k}=${!k};"
            fi
          done
          RUNNER_ENV+=" export TT_PREFILL_STAGE_HANG_DETECTION_ENABLED=${TT_PREFILL_STAGE_HANG_DETECTION_ENABLED:-1};"
        fi
        READY_RANKS=${PP_RANKS}
        for k in PREFILL_SP PREFILL_TP PREFILL_TP_SHARD_KV; do
          VISITS+=" export ${k}=$(MANIFEST="${LAYOUT_MANIFEST}" manifest_env "${k}");"
        done
        RUNNER_ENV+="${VISITS} export PREFILL_TTNN_CACHE='${GLM_CACHE}';"
        PRODUCER_ENV+="${VISITS} export PREFILL_PRODUCER_MAX_REQUESTS=${PREFILL_PRODUCER_MAX_REQUESTS:-${PRODUCER_USERS}};"
        for k in PREFILL_PRODUCER_SLOT_TRACES PREFILL_PRODUCER_INTERLEAVE; do
          [ -z "${!k:-}" ] || PRODUCER_ENV+=" export ${k}=$(printf %q "${!k}");"
        done
        ;;
      sc1)
        [ -z "${PREFILL_VISIT_PLAN:-}${PREFILL_INFLIGHT_DEPTH:-}" ] ||
          { echo "glm54 sc1 is a single stage without visits" >&2; exit 2; }
        ;;
      sc4)
        if [ -n "${PREFILL_VISIT_PLAN:-}${PREFILL_INFLIGHT_DEPTH:-}" ]; then
          [ "${PREFILL_VISIT_PLAN:-}" = glm54_u4 ] && [ "${PREFILL_INFLIGHT_DEPTH:-1}" = 1 ] &&
            [ -z "${PREFILL_PP_LAYER_COUNTS:-}${PREFILL_PP_LAYER_OFFSET:-}" ] ||
            { echo "glm54 sc4 requires glm54_u4 at depth 1 without a layer split" >&2; exit 2; }
          RUNNER_ENV+=" export PREFILL_VISIT_PLAN=glm54_u4;"
          PRODUCER_ENV+=" export PREFILL_VISIT_PLAN=glm54_u4;"
        fi
        ;;
    esac
    ;;
  kimi_k3)
    export PIPELINE_DIR="${PREFILL_SUMMARIES/prefill_summaries/kimi_k3_prefill_runner_kv}"
    MANIFEST="${MANIFEST_DIR}/kimi_k3.json"
    # 93 layers do not fit one galaxy -- MLA's static CBs become unplaceable past ~36 layers on a
    # rank (#54876) and a 48-layer single rank OOMs at 2 users. 24 fits, ends on an MLA layer, and
    # is the deepest depth the golden's decoder-output stream covers, so sc1 is a real accuracy gate
    # rather than a smaller copy of sc4. sc1 keeps the default 256k context, so its perf probes are
    # the 5k..250k ones GLM-5.3 reports and sc4's 1M request adds 510k and 1M on top. Not a
    # baseline for sc4 -- 24 layers against 93. CI's sc4 leg and summary now run K3.1 (kimi_k3_1 below);
    # K3's sc4 stays runnable by hand and keeps its perf_baselines.json entry.
    SC1_NUM_LAYERS=24
    K3_CHECKPOINT="${PREFILL_HF_MODEL:-/mnt/weka/model-weights/llm/moonshotai/Kimi-K3-dequantized}"
    RUNNER_ENV="export PREFILL_HF_MODEL=$(printf %q "${K3_CHECKPOINT}"); export LOGURU_LEVEL=ERROR;"
    # The sc4 93-layer leg's KV PCC
    # collapsed to ~0 past layer ~24 on run 36717057668 with the Weka trace (it reads 0.900..0.994 on
    # run 36524165128), and the two candidates -- the Weka golden copy and the Weka TTNN cache -- give
    # the same symptom.
    PRODUCER_ENV="export PREFILL_TRACE_DIR=/mnt/weka/model-cache/stable/deepseek-prefill-cache/golden/k3_vllm_code_debug_1M;"
    # Deliberately only the first 55k: the K3 golden trace is currently unreliable.
    PRODUCER_ENV+=" export PREFILL_PCC_GOLDEN_LEN=${GOLDEN_LEN};"
    REQUEST_LEN=1049600
    if [ "${VARIANT}" = _dspark ]; then
      [ "${SCALE}" = sc4 ] || { echo "${MODEL} runs sc4 only" >&2; exit 2; }
      DFLASH=1
      MANIFEST="${MANIFEST_DIR}/kimi_k3_dspark.json"
      DFLASH_PCC_THRESHOLD="${PREFILL_DFLASH_PCC:-0.85}"
      PRODUCER_ENV="export PREFILL_DFLASH_PCC=${DFLASH_PCC_THRESHOLD};"
      TABLE_WAIT_DEFAULT=7200
    elif [ "${VARIANT}" = _packed ]; then
      # Four 2,560-token chunks per forward (kimi_k3_packed.json), as K3.1's packed variant below; 110 slots, under the
      # ~118 the full SC4 pipeline's tightest stages (5-6) fit with four chunks' MoE buffers. 4x4 only.
      case "${CONFIG}" in
        sc1|sc4) ;;
        *) echo "${MODEL} --variant packed runs the 4x4 configs (sc1, sc4) only" >&2; exit 2 ;;
      esac
      MANIFEST="${MANIFEST_DIR}/kimi_k3_packed.json"
    fi
    # 8x4 slots as #63502 measured them: 100, 34 with the drafter.
    kimi_layout "${PREFILL_TTNN_CACHE:-/mnt/weka/model-cache/scratch/moonshotai/Kimi-K3-Cache/Kimi-K3-Cache-prefill}" \
      kimi_k3 "$([ "${DFLASH}" = 1 ] && echo 34 || echo 100)" "${K3_CHECKPOINT}"
    ;;
  kimi_k3_1)
    # Kimi-K3 with its 24 MLA layers changed to DSA: kimi_k3's depths, gate and layouts. kimi_k3_1.json holds
    # the 4x4 stage (SP=4 on mesh axis 0, 2560-token chunks); the *_8x4 configs run one 8x4 stage per galaxy.
    # The adapter's defaults already name the K3.1 weights and golden, so only the 4x4 cache is resolved here.
    export PIPELINE_DIR="${PREFILL_SUMMARIES/prefill_summaries/kimi_k3_1_prefill_runner_kv}"
    MANIFEST="${MANIFEST_DIR}/kimi_k3_1.json"
    if [ "${VARIANT}" = _packed ]; then
      # Four 2,560-token chunks per forward (kimi_k3_1_packed.json), the production shape, traced with D2H acks.
      # Stage 6 limits the slot count. Same golden and PCC gate. 4x4 only: on the 8x4 layout's 5,120-token chunks the
      # budget would pack two, not the four production runs.
      case "${CONFIG}" in
        sc1|sc4|sc4_rr) ;;
        *) echo "${MODEL} --variant packed runs the 4x4 configs (sc1, sc4, sc4_rr) only" >&2; exit 2 ;;
      esac
      MANIFEST="${MANIFEST_DIR}/kimi_k3_1_packed.json"
    elif [ "${VARIANT}" = _dflash ]; then
      # Only the ring/ring layout has a measured DFlash2 baseline. Keep sc4 available for calibration.
      case "${CONFIG}" in
        sc4_rr) ;;
        sc4)
          if [ "${PREFILL_REQUIRE_BASELINE:-1}" = 1 ]; then
            echo "sc4_dflash has no baseline. Use sc4_rr or set PREFILL_REQUIRE_BASELINE=0 for calibration." >&2
            exit 2
          fi ;;
        *) echo "${MODEL} --variant dflash runs the 4x4 SC4 configs (sc4, sc4_rr) only" >&2; exit 2 ;;
      esac
      DFLASH=1
      MANIFEST="${MANIFEST_DIR}/kimi_k3_1_dflash.json"
      DFLASH_PCC_THRESHOLD="${PREFILL_DFLASH_PCC:-0.85}"
      PRODUCER_ENV="export PREFILL_DFLASH_PCC=${DFLASH_PCC_THRESHOLD};"
      # Keep the captured prompt's final window in a spare slot through the 1M timing run.
      PRODUCER_ENV+=" export PREFILL_DFLASH_PCC_TOKENS=8192;"
    fi
    SC1_NUM_LAYERS=24
    # The checkpoint keys the weight cache, so the runner gets the one the pre-launch check keys (tt-run does not
    # forward a caller's PREFILL_HF_MODEL to remote ranks).
    K31_CHECKPOINT="${PREFILL_HF_MODEL:-/mnt/weka/model-weights/llm/moonshotai/Kimi-K3.1-Pro-dequantized}"
    RUNNER_ENV="export PREFILL_HF_MODEL=$(printf %q "${K31_CHECKPOINT}"); export LOGURU_LEVEL=ERROR;"
    if [ "${DFLASH}" = 1 ]; then
      K31_DFLASH_CHECKPOINT="${DFLASH_HF_MODEL:-$(manifest_env DFLASH_HF_MODEL)}"
      RUNNER_ENV+=" export DFLASH_HF_MODEL=$(printf %q "${K31_DFLASH_CHECKPOINT}");"
      PRODUCER_ENV+=" export DFLASH_HF_MODEL=$(printf %q "${K31_DFLASH_CHECKPOINT}");"
    fi
    # The cache root is the adapter's ttnn_cache_default and the checkpoint its hf_model_default.
    kimi_layout "${PREFILL_TTNN_CACHE:-/mnt/weka/model-cache/scratch/moonshotai/Kimi-K3.1-Cache/Kimi-K3.1-Cache-prefill}" \
      kimi_k3_1 79 "${K31_CHECKPOINT}"
    # K3's 1M request, as K3 times it: whole chunks in both layouts (410 of 2560 at 4x4, 205 of 5120 at 8x4).
    # The golden is the 8192-token prompt of a vLLM capture and its span bounds the compare, so the first 8192
    # positions are PCC'd and the rest of the request (the trace's tokens repeated) is timed.
    REQUEST_LEN=1049600
    # Demand a measurement: until perf_baselines.json has a kimi_k3_1 entry for the config, the gate otherwise
    # returns before reading the metrics, and a leg that measured nothing would pass green.
    REQUIRE_TPS="${PREFILL_REQUIRE_TPS:-1}"
    ;;
  mistral_large_4)
    # All 72 layers as two 4x4 stages, one per tray half of one galaxy (the only binding the adapter accepts), bound
    # by tt-run discovery as GLM-5.3's sc1_4x4. mistral_large_4_4x4.json holds the layout: SP=4 on mesh axis 0,
    # 2560-token chunks, five slots, and the cut, layers [0, 35) and [35, 72) (its PREFILL_PP_LAYER_COUNTS, the only split
    # the adapter accepts). The golden is the adapter's prefill_trace_default, the serving
    # capture whose 8192-token prompt the producer pushes; three whole chunks of it are pushed and PCC'd.
    export PIPELINE_DIR="${PREFILL_SUMMARIES/prefill_summaries/mistral_large_4_prefill_runner_kv}"
    MANIFEST="${MANIFEST_DIR}/mistral_large_4_4x4.json"
    # Five slots were measured with scaled FP8 only. Keep the BF16 fallback at one unless explicitly overridden.
    if [ "${PREFILL_SCALED_FP8_KV_CACHE:-1}" = 0 ]; then
      SC1_NUM_USERS=${PREFILL_NUM_USERS:-1}
    else
      SC1_NUM_USERS=${PREFILL_NUM_USERS:-$(manifest_env PREFILL_NUM_USERS)}
    fi
    CHUNK_SIZE=$(manifest_env PREFILL_CHUNK_SIZE)
    PP_4X4_HOSTS=1
    PP_RANKS=2
    ML4_CACHE="${PREFILL_TTNN_CACHE:-/mnt/weka/model-cache/scratch/mistralai/Mistral-Large-4-Cache/prefill}"
    PP_CACHE_DIR="${ML4_CACHE}/mistral_large_4_bh_16dev/4x4"
    RUNNER_ENV="export PREFILL_TTNN_CACHE='${ML4_CACHE}';"
    if [ "${CONFIG}" = sc1_4x4_perf ]; then
      # Perf only, as GLM-5.4's legs: a 1,044,480-token request of real text and real weights, timed at the probes
      # GLM-5.3's sc1_4x4 gates (the same request length and 2560-token chunks) and gated two-sided on
      # perf_baselines.json mistral_large_4/sc1_4x4_perf at @1020k. No golden and no KV check: the request is
      # GLM-5.3's 1M CI text re-tokenized for this model (ml4-glm53-1m-text-perf/README.md); the producer reads only
      # its token ids. Its evidence goes to its own directory, so the accuracy launch's in the same job is kept.
      # The 14 kW targets use the @1020k measurements from CI run 49318010048, job 151866344558
      # (408 x 2560 tokens, 35 + 37 layers, auto overlap, full-layer dispatch from 163840).
      EVIDENCE_DIR="${PREFILL_SUMMARIES}/pcc/${RUN_NAME}_${CONFIG}"
      PERF_ONLY=1
      READY_RANKS=2
      REQUIRE_TPS="${PREFILL_REQUIRE_TPS:-1}"
      PRODUCER_ENV="export PREFILL_TRACE_DIR=/mnt/weka/model-cache/scratch/mistralai/Mistral-Large-4-Cache/golden_traces/ml4-glm53-1m-text-perf;"
      REQUEST_LEN=1044480
    else
      # Min KVPE PCC (one 130 W Galaxy, 2026-12-10): 0.9943 on rank 0 and 0.9804 on rank 1 (layer 66's nope half; error
      # grows with depth); two runs on another 130 W Galaxy (2026-12-09, at a split whose per-layer KV is bit-identical)
      # read the same minima with bit-identical KV dumps. So no run-to-run or host spread was seen at 4 digits; 0.97
      # leaves ~0.01 below rank 1's minimum for one.
      PCC_THRESHOLD=0.97
      # PCC cannot see a scale error, and one floor for all 72 layers is set by the deepest: each layer's halves are also
      # held to their own PCC and NRMSE, measured on clean runs of this leg.
      KV_ERROR_BARS="${TT_METAL_HOME}/models/demos/common/prefill/runners/ci/kv_error_bars/mistral_large_4_sc1_4x4.json"
      # Three whole 2560-token chunks of the golden's 8192 rows: the request and the PCC compare window.
      REQUEST_LEN=7680
    fi
    # The bf16 row-major KV fallback, PREFILL_SCALED_FP8_KV_CACHE=0 (forwarded to every rank below): supported, not
    # validated. No CI leg runs it and no bars are committed; a host test keeps the switch working (the KV table
    # publishes the bf16 cache as stored, 32 x 1152 B = 36,864 B chunks: test_kv_chunk_table.py::
    # test_mistral_large_4_table_publishes_72_kv_rows_as_stored[bf16-fallback]). When the fallback is needed,
    # use PREFILL_SCALED_FP8_KV_CACHE=0 for one slot. The scaled-FP8 bars still apply. A
    # breach fails the gate, and says only that bf16 reads worse than scaled FP8 on that layer. Every layer's measured
    # PCC and NRMSE land in <run dir>/prefill_summaries/pcc/mistral_large_4/pcc_verdict/rank*.json either way.
    ;;
  *)
    echo "unknown model key '${MODEL}'" >&2
    exit 2
    ;;
esac

# A perf-only leg has no golden, but still gates its output: the last rank checks that every KV row of its last cache
# layer it wrote is finite (deepseek_v3_d_p/tt/runners/output_check.py), and the output gate below demands that verdict.
if [ "${PERF_ONLY}" = 1 ]; then
  RUNNER_ENV+=" export PREFILL_CHECK_OUTPUT_FINITE=1;"
fi

if [ -n "${VARIANT}" ]; then
  [ "${MANIFEST##*/}" = "${RUN_NAME}.json" ] || [ "${MANIFEST##*/}" = "${MODEL}_4x4${VARIANT}.json" ] ||
    { echo "${MODEL} has no ${VARIANT#_} variant" >&2; exit 2; }
  [ -f "${MANIFEST}" ] || { echo "no manifest for ${RUN_NAME} at ${MANIFEST}" >&2; exit 2; }
  export PIPELINE_DIR="${PIPELINE_DIR}${VARIANT}"
  # A windowed (tail) golden rejects a length cap, so a model whose golden is the 1M tail (GLM-5.3, every variant)
  # takes none.
  [ "${TAIL_GOLDEN}" = 1 ] || PRODUCER_ENV+=" export PREFILL_PCC_GOLDEN_LEN=${GOLDEN_LEN};"
  PRODUCER_ENV+=" export PREFILL_PRODUCER_MAX_REQUESTS=1; export PREFILL_PRODUCER_MULTI_TURN_PROB=0;"
  EXPECTED_TPS=""
  # Every variant is gated on its own baseline (perf_baselines.json <model>/<config><variant>, e.g. sc1_packed or
  # sc4_rr_mtp_kv_share), and must measure something even before it has one.
  PERF_CONFIG="${CONFIG}${VARIANT}"
  REQUIRE_TPS=1
fi
# Kimi-K3's, Kimi-K3.1's, GLM-5.3's legs and Mistral-Large-4's perf leg are perf legs: one with no baseline fails (after
# reporting what it measured, so the baseline can be taken from that run) rather than pass ungated. Mistral-Large-4's
# sc1_4x4 checks accuracy only.
case "${MODEL}/${CONFIG}" in
  kimi_k3/*|kimi_k3_1/*|glm53/*|mistral_large_4/sc1_4x4_perf) REQUIRE_BASELINE="${PREFILL_REQUIRE_BASELINE:-1}" ;;
  *) REQUIRE_BASELINE=0 ;;
esac
PRODUCER_ENV="export PREFILL_PRODUCER_MANIFEST='${MANIFEST}'; ${PRODUCER_ENV}"
if [ -n "${KV_ERROR_BARS}" ]; then
  [ -f "${KV_ERROR_BARS}" ] || { echo "no KV error bars for ${MODEL}/${CONFIG} at ${KV_ERROR_BARS}" >&2; exit 2; }
  PRODUCER_ENV+=" export PREFILL_KV_ERROR_BARS='${KV_ERROR_BARS}';"
fi

# Per-run /dev/shm names in CI (MINFRA-2672). The runner creates its layer-completion ring, the scheduler ack segment
# and the H2D descriptor afresh under fixed names, after removing a prior run's; CI containers share a host's /dev/shm,
# and a killed job can leave a root-owned ring this job may not remove. The service id names the ack segment and the
# H2D descriptor, which the runner and producer both derive from it; the ring base names the runner's ring. A caller's
# value wins; manual runs keep the defaults (ds_prefill).
if [ -n "${GITHUB_RUN_ID:-}" ]; then
  : "${PREFILL_H2D_SERVICE_ID:=${RUN_NAME}_${CONFIG}_${GITHUB_RUN_ID}_${GITHUB_RUN_ATTEMPT:-1}}"
  : "${PREFILL_LAYER_COMPLETION_RING:=/tt_prefill_layer_completion_ring_${PREFILL_H2D_SERVICE_ID}}"
fi
# tt-run does not forward PREFILL_*: pass both to the ranks, and the service id to the producer.
if [ -n "${PREFILL_H2D_SERVICE_ID:-}" ]; then
  [[ "${PREFILL_H2D_SERVICE_ID}" =~ ^[A-Za-z0-9_.-]+$ ]] ||
    { echo "PREFILL_H2D_SERVICE_ID must be letters, digits, '_', '-' or '.', got '${PREFILL_H2D_SERVICE_ID}'" >&2; exit 2; }
  RUNNER_ENV+=" export PREFILL_H2D_SERVICE_ID=${PREFILL_H2D_SERVICE_ID};"
  PRODUCER_ENV+=" export PREFILL_H2D_SERVICE_ID=${PREFILL_H2D_SERVICE_ID};"
fi
if [ -n "${PREFILL_LAYER_COMPLETION_RING:-}" ]; then
  [[ "${PREFILL_LAYER_COMPLETION_RING}" =~ ^/[A-Za-z0-9_.-]+$ ]] ||
    { echo "PREFILL_LAYER_COMPLETION_RING must be '/' then letters, digits, '_', '-' or '.', got '${PREFILL_LAYER_COMPLETION_RING}'" >&2; exit 2; }
  RUNNER_ENV+=" export PREFILL_LAYER_COMPLETION_RING=${PREFILL_LAYER_COMPLETION_RING};"
fi

# A PP model carries its descriptor in its rank binding, so only the discovery path needs one.
if [ "${PP_RANKS}" -eq 0 ]; then
  [ -f "${MGD}" ] || { echo "no mesh-graph descriptor for ${CONFIG} at ${MGD}" >&2; exit 2; }
fi

MAX_SEQ_LEN=${VARIANT_MAX_SEQ_LEN:-$(manifest_env PREFILL_MAX_SEQ_LEN)}
NUM_USERS=$(manifest_env PREFILL_NUM_USERS)
# Packed manifests set a forward budget; the runtime packs budget // chunk size chunks per forward, and they retire
# together, so the summary times the throughput window over whole forwards.
FORWARD_TOKENS_BUDGET=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["env"].get("PREFILL_FORWARD_TOKENS_BUDGET", ""))' "${MANIFEST}")

RUNNER_OVERRIDES="${VARIANT_MAX_SEQ_LEN:+export PREFILL_MAX_SEQ_LEN=${MAX_SEQ_LEN};}"
SC4_MAX_SEQ_LEN=${MAX_SEQ_LEN}
SC1_MAX_SEQ_LEN=${SC1_MAX_SEQ_LEN:-${MAX_SEQ_LEN}}
NUM_LAYERS_ENV=""
if [ "${SCALE}" = sc1 ]; then
  MAX_SEQ_LEN=${SC1_MAX_SEQ_LEN}
  NUM_USERS=${SC1_NUM_USERS}
  RUNNER_OVERRIDES="export PREFILL_MAX_SEQ_LEN=${MAX_SEQ_LEN}; export PREFILL_NUM_USERS=${NUM_USERS};"
  # Exported to BOTH runner and producer, and only when the model asked for it: the manifest's depth
  # is applied with setdefault, so an explicit export is what shrinks it.
  [ -n "${SC1_NUM_LAYERS}" ] && NUM_LAYERS_ENV="export PREFILL_NUM_LAYERS=${SC1_NUM_LAYERS};"
fi
if [ -n "${PREFILL_NUM_USERS:-}" ]; then
  NUM_USERS=${PREFILL_NUM_USERS}
  RUNNER_OVERRIDES="${RUNNER_OVERRIDES} export PREFILL_NUM_USERS=${NUM_USERS};"
fi
# tt-run does not forward PREFILL_*: pass a cache-format override to every rank.
if [ -n "${PREFILL_SCALED_FP8_KV_CACHE:-}" ]; then
  RUNNER_OVERRIDES="${RUNNER_OVERRIDES} export PREFILL_SCALED_FP8_KV_CACHE=${PREFILL_SCALED_FP8_KV_CACHE};"
fi
if [[ -v PREFILL_INDEXER_CACHE_DTYPE ]]; then
  [[ "${PREFILL_INDEXER_CACHE_DTYPE}" =~ ^bfloat[48]_b$ ]] ||
    { echo "PREFILL_INDEXER_CACHE_DTYPE must be bfloat4_b or bfloat8_b" >&2; exit 2; }
  RUNNER_OVERRIDES+=" export PREFILL_INDEXER_CACHE_DTYPE=${PREFILL_INDEXER_CACHE_DTYPE};"
fi
# Stage balancing: a stage split (PREFILL_PP_LAYER_COUNTS, one TRUNK count per stage, e.g. 8,10,10,10,10,10,10,10 for
# GLM-5.3's 8 stages) and an eager run of a traced config (PREFILL_USE_TRACE=0). Every other setting stays the
# config's; only the runner reads either knob (the producer takes the split from the runner's published layout).
# Exported after the model's RUNNER_ENV, which may set tracing itself, so the caller's value wins.
MEASURE_OVERRIDES=""
if [ -n "${PREFILL_PP_LAYER_COUNTS:-}" ]; then
  [[ "${PREFILL_PP_LAYER_COUNTS}" =~ ^[1-9][0-9]*(,[1-9][0-9]*)*$ ]] ||
    { echo "PREFILL_PP_LAYER_COUNTS must be comma-separated positive layer counts, got '${PREFILL_PP_LAYER_COUNTS}'" >&2; exit 2; }
  MEASURE_OVERRIDES+=" export PREFILL_PP_LAYER_COUNTS=${PREFILL_PP_LAYER_COUNTS};"
fi
if [ -n "${PREFILL_USE_TRACE:-}" ]; then
  [[ "${PREFILL_USE_TRACE}" =~ ^[01]$ ]] ||
    { echo "PREFILL_USE_TRACE must be 0 or 1, got '${PREFILL_USE_TRACE}'" >&2; exit 2; }
  MEASURE_OVERRIDES+=" export PREFILL_USE_TRACE=${PREFILL_USE_TRACE};"
fi

# Capacity probes replace the config's request with one of their own, e.g. a full context at a probed
# PREFILL_NUM_USERS, resolved here so the perf probes cover that request: whole chunks, within the context the
# slots are allocated for.
SC1_REQUEST_LEN=${PREFILL_REQUEST_LEN:-${SC1_REQUEST_LEN:-${REQUEST_LEN:-${SC1_MAX_SEQ_LEN}}}}
SC4_REQUEST_LEN=${PREFILL_REQUEST_LEN:-${REQUEST_LEN:-${SC4_MAX_SEQ_LEN}}}
REQUEST_LEN=${SC4_REQUEST_LEN}
[ "${SCALE}" = sc1 ] && REQUEST_LEN=${SC1_REQUEST_LEN}
ACCURACY_ONLY=0
if [ -n "${PREFILL_REQUEST_LEN:-}" ]; then
  if [ "${MODEL}" = glm54 ] && [[ "${REQUEST_LEN}" =~ ^[1-9][0-9]*$ ]] && [ "${REQUEST_LEN}" -le "${MAX_SEQ_LEN}" ]; then
    # Slot traces bring their own lengths. PREFILL_REQUEST_LEN then states slot 0's.
    if [ -z "${PREFILL_PRODUCER_SLOT_TRACES:-}" ]; then
      SLOT_LENGTHS=$(printf ",${REQUEST_LEN}%.0s" $(seq "${PRODUCER_USERS}"))
      PRODUCER_ENV+=" export PREFILL_PRODUCER_SLOT_LENGTHS=${SLOT_LENGTHS#,};"
    fi
    if [ "$((REQUEST_LEN % CHUNK_SIZE))" -ne 0 ] || [ "${REQUEST_LEN}" -le "${CHUNK_SIZE}" ]; then
      ACCURACY_ONLY=1
      WARMUP_CHUNKS=1
    fi
  else
    [ "${REQUEST_LEN}" -gt 0 ] && [ $((REQUEST_LEN % CHUNK_SIZE)) -eq 0 ] && [ "${REQUEST_LEN}" -le "${MAX_SEQ_LEN}" ] || {
      echo "PREFILL_REQUEST_LEN=${PREFILL_REQUEST_LEN} must be whole ${CHUNK_SIZE}-token chunks within max_seq_len=${MAX_SEQ_LEN}" >&2; exit 2;
    }
  fi
fi
echo "resolved shape for ${RUN_NAME}/${CONFIG}: max_seq_len=${MAX_SEQ_LEN} request_len=${REQUEST_LEN} num_users=${NUM_USERS}"

if [ -n "${PREFILL_GLM54_KV_SNAPSHOT:-}" ]; then
  [ "${MODEL}" = glm54 ] || { echo "KV snapshots require GLM-5.4" >&2; exit 2; }
  ACCURACY_ONLY=1
  WARMUP_CHUNKS=1
  printf -v KV_FILE '%q' "${PREFILL_GLM54_KV_SNAPSHOT}"
  RUNNER_ENV+=" export PREFILL_GLM54_KV_SNAPSHOT=${KV_FILE};"
fi
if [ "${ACCURACY_ONLY}" = 1 ]; then
  RUNNER_ENV+=" export PREFILL_REQUEST_LEN=${REQUEST_LEN};"
fi
REAL_CHUNKS=$(((REQUEST_LEN + CHUNK_SIZE - 1) / CHUNK_SIZE))

SC1_CHUNKS=$((SC1_REQUEST_LEN / CHUNK_SIZE))
SC4_CHUNKS=$((SC4_REQUEST_LEN / CHUNK_SIZE))
# Start, ~50k, ~100k, ~255k, and the midpoint + tail of each config's window. Deduped: a model with
# one config yields the same chunk twice, and the summary drops chunks past a short window.
PROBE_CHUNKS="${PROBE_CHUNKS:-$(printf '%s\n' 0 "$((50000 / CHUNK_SIZE))" "$((100000 / CHUNK_SIZE))" \
  "$((256000 / CHUNK_SIZE))" "$((SC1_CHUNKS / 2 - 1))" "$((SC1_CHUNKS - 1))" "$((SC4_CHUNKS / 2 - 1))" \
  "$((SC4_CHUNKS - 1))" | sort -n -u | paste -sd, -)}"


mkdir -p "${PIPELINE_DIR}"
TTRUN_DIR="${TTRUN_DIR:-/etc/ttop}"
TTRUN_PY="${TT_METAL_HOME}/ttnn/ttnn/distributed/ttrun.py"
MPIRUN=$(command -v mpirun-ulfm || command -v mpirun)

RESOLVED_HOSTS=$(awk 'NF && $1 !~ /^#/ {printf "%s,", $1}' "${TTRUN_DIR}/hostfile" | sed 's/,$//')
TTRUN_CWD="${PIPELINE_DIR}/ttrun-cwd"
mkdir -p "${TTRUN_CWD}"

MR_DIR=$(mktemp -d "${PIPELINE_DIR}/${RUN_NAME}_prefill_ci_mr.XXXXXX")
GATE_LOG="${MR_DIR}/gates.log"
export TABLE_PATH="${MR_DIR}/kv_chunk_table.pb"
PCC_DIR="${MR_DIR}/pcc_verdict"
RANKLOGS="${MR_DIR}/ranklogs"
PRODUCER_LOG="${MR_DIR}/producer.log"
# Written by the rank-crash watchdog: the rank logs that showed a traceback.
CRASH_FLAG="${MR_DIR}/rank_crashed"
# Written by the stall watchdog: when it fired and what it collected.
STALL_FLAG="${MR_DIR}/stalled"

SUMMARY_DONE=0
emit_summary() {
  [ "${ACCURACY_ONLY}" = 1 ] && return 0
  [ "${SUMMARY_DONE}" = 1 ] && return 0
  SUMMARY_DONE=1
  python3 "${TT_METAL_HOME}/models/demos/common/prefill/runners/ci/summarize_ci_run.py" \
    --ranklogs "${RANKLOGS}" --real-chunks "${REAL_CHUNKS}" \
    --chunk-size "${CHUNK_SIZE}" --pipeline-ranks "${EXPECTED_RANKS:-1}" \
    --chunks-per-forward "$(( ${FORWARD_TOKENS_BUDGET:-${CHUNK_SIZE}} / CHUNK_SIZE ))" \
    --probe-chunks "${PROBE_CHUNKS}" \
    --summary-name "${RUN_NAME}_${CONFIG}" \
    || echo "summary generation failed (non-fatal)"
}

cleanup() {
  for pid in ${WATCHDOG_PID:-} ${STALL_WATCHDOG_PID:-}; do
    kill "${pid}" 2>/dev/null || true
  done
  if [ -n "${RUNNER_PID:-}" ] && kill -0 "${RUNNER_PID}" 2>/dev/null; then
    kill -- "-${RUNNER_PID}" 2>/dev/null || true
    timeout 10 tail --pid="${RUNNER_PID}" -f /dev/null 2>/dev/null || kill -KILL -- "-${RUNNER_PID}" 2>/dev/null || true
    wait "${RUNNER_PID}" 2>/dev/null || true
  fi
  echo "==================== per-cache PCC verdicts (PROD_RC=${PROD_RC:-<unset>}) ===================="
  for f in "${PCC_DIR}"/rank*.json; do
    [ -e "$f" ] || { echo "no PCC verdict files under ${PCC_DIR}"; break; }
    echo "$(basename "$f"): $(cat "$f")"
  done
  if [ "${MTP}" = 1 ]; then
    echo "==================== MTP per-level KV PCC ===================="
    find "${RANKLOGS}" -type f 2>/dev/null -exec grep -h -E "MTP level|MTP KV PCC|MTP: golden|MTP:.*level slots" {} + \
      | tail -40 || echo "no MTP PCC lines in the rank logs"
  elif [ "${DFLASH}" = 1 ]; then
    echo "==================== drafter KV PCC ===================="
    grep -h -E "drafter KV PCC|min over all|kv_cache_pcc_complete" "${PRODUCER_LOG}" 2>/dev/null | tail -20 \
      || echo "no drafter PCC lines -- were the dflash_* configs in the table?"
  fi
  mkdir -p "${EVIDENCE_DIR}"
  for path in "${PCC_DIR}" "${RANKLOGS}" "${PRODUCER_LOG}" "${BINDING:-}" "${CRASH_FLAG}" "${STALL_FLAG}"; do
    [ -n "${path}" ] && [ -e "${path}" ] && cp -r "${path}" "${EVIDENCE_DIR}/" || true
  done
  # A failed request leaves the Inspector's dump (written on a dispatch timeout) on each host's
  # local disk; pull it onto the shared evidence dir so the upload carries it.
  if [ -n "${RUNNER_PID:-}" ] && [ "${PROD_RC:-1}" != 0 ]; then
    IFS=, read -r -a INSPECT_HOSTS <<< "${RESOLVED_HOSTS}"
    timeout 120 "${MPIRUN}" -np "${#INSPECT_HOSTS[@]}" --host "$(printf '%s:1,' "${INSPECT_HOSTS[@]}" | sed 's/,$//')" \
      --map-by slot --bind-to none --allow-run-as-root \
      bash -lc "src='${TT_METAL_HOME}/generated/inspector'; \
        [ -d \"\${src}\" ] || exit 0; \
        dst='${EVIDENCE_DIR}/inspector/'\$(hostname); mkdir -p \"\${dst}\" && cp -r \"\${src}/.\" \"\${dst}/\"" \
      || echo "inspector collection failed (non-fatal)"
  fi
  if [ -d "${RANKLOGS}" ]; then
    echo "==================== ranklog tails ===================="
    find "${RANKLOGS}" -type f | sort | while read -r f; do
      echo "---- ${f#"${RANKLOGS}"/} ----"
      tail -n 40 "$f" 2>/dev/null || true
    done
    emit_summary
    if [ "${EXPECTED_RANKS:-1}" -ge 2 ]; then
      GANTT_DIR="${PREFILL_SUMMARIES}/plots"
      mkdir -p "${GANTT_DIR}"
      GANTT_PY=python3
      GANTT_TMP=""
      if ! python3 -c "import matplotlib" 2>/dev/null; then
        GANTT_TMP=$(mktemp -d)
        if UV_CACHE_DIR="${GANTT_TMP}/uvcache" timeout 120 uv venv --quiet "${GANTT_TMP}/venv" \
           && UV_CACHE_DIR="${GANTT_TMP}/uvcache" timeout 180 uv pip install --quiet \
                --python "${GANTT_TMP}/venv/bin/python" matplotlib; then
          GANTT_PY="${GANTT_TMP}/venv/bin/python"
        else
          echo "matplotlib install failed (gantt skipped, non-fatal)"
        fi
      fi
      "${GANTT_PY}" "${TT_METAL_HOME}/models/demos/deepseek_v3_d_p/scripts/plot_pipeline_trace.py" \
        --ranklogs "${RANKLOGS}" --real-chunks "${REAL_CHUNKS}" \
        -o "${GANTT_DIR}/${RUN_NAME}_${CONFIG}_pipeline_gantt.png" \
        || echo "gantt render failed (non-fatal)"
      if [ -n "${GANTT_TMP}" ]; then
        rm -rf "${GANTT_TMP}"
      fi
    fi
  fi
  # Last in the log, after the rank-log tails, so a failed gate is what a tail reader sees.
  echo "==================== gate verdicts ===================="
  echo "producer rc=${PROD_RC:-<unset>} runner rc=${RUNNER_RC:-<unset>} perf gate rc=${PERF_GATE_RC:-<unset>} pcc gate rc=${PCC_GATE_RC:-<unset>}"
  grep -h "GATE" "${GATE_LOG}" 2>/dev/null || true
  if [ -n "${PREFILL_KEEP_RUN_DIR:-}" ]; then
    echo "keeping run dir (PREFILL_KEEP_RUN_DIR set): ${MR_DIR}"
  else
    rm -rf "${MR_DIR}"
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

if [ "${PP_4X4_HOSTS}" -ne 0 ]; then
  # tt-run discovery binds two 4x4 meshes per host: it solves the descriptor (8 meshes for sc4, 2 for
  # sc1) against the live cabling, so it picks the host ring order (the hostfile's order does not
  # matter) and gives each rank its tray half's chips. Mock-checked on pod2 and pod6 against
  # assemble_pipeline_binding.py predict: same halves per host, even meshes on the top half.
  IFS=, read -r -a HOST_LIST <<< "${RESOLVED_HOSTS}"
  [ "${#HOST_LIST[@]}" -eq "${PP_4X4_HOSTS}" ] || {
    echo "${MODEL}/${CONFIG} requires exactly ${PP_4X4_HOSTS} cabled Galaxy hosts in ${TTRUN_DIR}/hostfile; got '${RESOLVED_HOSTS}'" >&2; exit 2;
  }
  if [ "${CONFIG}" = sc1_rr ]; then
    MGD="${MGD_DIR}/sc1_4x4_rr_mgd.textproto"
  elif [ "${PP_RR}" = 1 ]; then
    MGD="${MGD_DIR}/sc4_4x4_rr_mgd.textproto"
  elif [ "${PP_4X4_HOSTS}" -eq 1 ]; then
    MGD="${MGD_DIR%/ci}/pipeline_prefill_intragalaxy_2x4x4_sp1_mgd.textproto"
  else
    MGD="${MGD_DIR}/sc4_4x4_sp1_mgd.textproto"
  fi
  [ -f "${MGD}" ] || { echo "no mesh-graph descriptor for ${CONFIG} at ${MGD}" >&2; exit 2; }
  # The stage shape comes from the manifest (the runner applies it under the launch line's exports);
  # a manifest without it would bring 8x4 settings up on a 4x4 mesh.
  LAYOUT_SOURCE="${LAYOUT_MANIFEST:-${MANIFEST}}"
  [ "$(MANIFEST="${LAYOUT_SOURCE}" manifest_env PREFILL_SP)" = 4 ] || { echo "${LAYOUT_SOURCE} does not set the 4x4 stage's PREFILL_SP to 4" >&2; exit 2; }
  # The CI controller mounts no Weka: each host resolves and checks the cache it will read.
  CACHE_PROBE="d='${PP_CACHE_DIR}';"
  if [ -n "${PP_CACHE_CHECKPOINT}" ]; then
    CACHE_PROBE="d='${PP_CACHE_DIR}'/\$(cd '${TT_METAL_HOME}' && PYTHONPATH='${TT_METAL_HOME}' python3 -m models.demos.deepseek_v3_d_p.tt.kimi_k3.cache_layout '${PP_CACHE_CHECKPOINT}' 4 4 1) || \
      { echo \"\$(hostname): no ${MODEL} checkpoint index at ${PP_CACHE_CHECKPOINT} to key its weight cache by (set PREFILL_HF_MODEL)\" >&2; exit 1; };"
  fi
  "${MPIRUN}" -np "${PP_4X4_HOSTS}" --host "$(printf '%s:1,' "${HOST_LIST[@]}" | sed 's/,$//')" --map-by slot \
    --bind-to none --allow-run-as-root \
    bash -lc "${CACHE_PROBE} [ -n \"\$(ls -A \"\$d\" 2>/dev/null)\" ] || { echo \"\$(hostname): no 4x4 weight cache at \$d (or set PREFILL_TTNN_CACHE)\" >&2; exit 1; }; echo \"\$(hostname): 4x4 weight cache \$d\""
  TTRUN_ARGS=(--force-rediscovery --mesh-graph-descriptor "${MGD}" --hosts "${RESOLVED_HOSTS}")
  RUNNER_PLACEMENT=""
  # Each producer rank reads its own stage's map (device_map_r<rank>.json); none can reach the others.
  RUNNER_ENV+=" export PREFILL_MIGRATION_DEVICE_MAP_PATH='${MR_DIR}/device_map.json';"
  PRODUCER_ENV+=" export PREFILL_MIGRATION_DEVICE_MAP_PATH='${MR_DIR}/device_map.json';"
else
  TTRUN_ARGS=(--force-rediscovery --mesh-graph-descriptor "${MGD}" --hosts "${RESOLVED_HOSTS}")
  RUNNER_PLACEMENT=""
fi

# TTRUN_CWD outlives runs, so only a rankfile newer than this mark is this launch's (readiness, below).
LAUNCH_MARK="${MR_DIR}/runner_launched"
touch "${LAUNCH_MARK}"
RUNNER_MODULE=models.demos.common.prefill.runners.prefill_runner
if [ "${PREFILL_VISIT_PROBE:-0}" = 1 ]; then
  # Check the directed links alone, under the runner's own binding and exports. No weights, no producer.
  [[ "${VISITS:-}" == *PREFILL_VISIT_PLAN=* ]] || { echo "PREFILL_VISIT_PROBE needs a glm54 visit configuration" >&2; exit 2; }
  RUNNER_MODULE=models.demos.deepseek_v3_d_p.tests.glm54.visit_transport
fi
cd "${TTRUN_CWD}"
setsid python3 "${TTRUN_PY}" \
  --skip-executable-check \
  --tcp-interface "${TCP_INTERFACE}" \
  "${TTRUN_ARGS[@]}" \
  --mpi-args "${RUNNER_PLACEMENT} --bind-to none --tag-output --allow-run-as-root --wdir ${TT_METAL_HOME} --output-filename ${RANKLOGS}/runner -x PATH -x LD_LIBRARY_PATH" \
  bash -lc "cd '${TT_METAL_HOME}'; \
    export PYTHONPATH=${CHILD_PYTHONPATH}; \
    export TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES=0; \
    export PYTHONUNBUFFERED=1; \
    export PREFILL_MANIFEST='${MANIFEST}'; \
    export PREFILL_CHUNK_SIZE=${CHUNK_SIZE}; \
    export PREFILL_ENABLE_MIGRATION=0; \
    export PREFILL_MIGRATION_TABLE_PATH='${TABLE_PATH}'; \
    ${RUNNER_OVERRIDES} \
    ${NUM_LAYERS_ENV} \
    export LOGURU_LEVEL=INFO; \
    ${RUNNER_ENV} \
    ${MEASURE_OVERRIDES} \
    exec python3 -m ${RUNNER_MODULE}" &
RUNNER_PID=$!
cd "${TT_METAL_HOME}"

if [ "${PREFILL_VISIT_PROBE:-0}" = 1 ]; then
  RUNNER_RC=0
  wait "${RUNNER_PID}" || RUNNER_RC=$?
  SUMMARY_DONE=1 PROD_RC=${RUNNER_RC}
  exit "${RUNNER_RC}"
fi

# A rank that dies leaves its peers blocked on it: mpirun waits for every rank, and a rank whose
# device timed out can hang in teardown and never exit (run 40947298596 sat two hours after rank 1's
# dispatch timeout until the job timeout killed the container, so the EXIT trap never copied the
# rank logs). On the first uncaught exception in any rank or producer (the marker runner_utils'
# install_crash_diagnostics prints; a handled exception's traceback does not count), give the other ranks a
# grace period to write theirs, then stop both launches, killing a runner still alive 10 s after SIGTERM, as
# cleanup() does; the script then fails through the EXIT trap as usual.
RANK_CRASH_GRACE_SECS="${RANK_CRASH_GRACE_SECS:-60}"
(
  while kill -0 "${RUNNER_PID}" 2>/dev/null; do
    CRASHED=$(find "${RANKLOGS}" -type f \( -name stderr -o -name '*.err' \) \
      -exec grep -l -F "PREFILL_UNCAUGHT_EXCEPTION" {} + 2>/dev/null || true)
    if [ -n "${CRASHED}" ]; then
      printf '%s\n' "${CRASHED}" > "${CRASH_FLAG}"
      echo "a rank crashed: ${CRASHED//$'\n'/ }; stopping all ranks in ${RANK_CRASH_GRACE_SECS}s" >&2
      sleep "${RANK_CRASH_GRACE_SECS}"
      kill -- "-${RUNNER_PID}" 2>/dev/null || true
      timeout 10 tail --pid="${RUNNER_PID}" -f /dev/null 2>/dev/null || kill -KILL -- "-${RUNNER_PID}" 2>/dev/null || true
      # The producer may not have launched yet; keep stopping it until the EXIT trap stops us.
      while :; do
        pkill -f -- "--output-filename ${RANKLOGS}/producer" 2>/dev/null || true
        sleep 10
      done
    fi
    sleep 10
  done
) &
WATCHDOG_PID=$!

# Bounds mesh bringup + weight load + warmup compile, not the chunk loop -- the table is published
# once the runner starts serving. Scales with model depth, so it is sized for the deepest model on
# the rig: Kimi-K3 at 93 layers over 4 ranks measured 42.6 min from step start to _serve_request
# (run 34648535999), which overran the previous 30 min and made the script exit 1 while the ranks
# were still compiling. The loop breaks as soon as the table appears, so a larger bound costs the
# shallower models nothing. Keep it below the leg's job timeout, or the container is killed first
# and this diagnostic never prints.
TABLE_WAIT_SECS="${TABLE_WAIT_SECS:-${TABLE_WAIT_DEFAULT}}"
# A CI job running several launches sets PREFILL_JOB_DEADLINE (epoch seconds) once: each launch then waits no longer
# than the job has left, less a margin, so a stuck bringup in a later launch still prints the line below before the
# container is killed.
if [ -n "${PREFILL_JOB_DEADLINE:-}" ]; then
  JOB_LEFT=$(( PREFILL_JOB_DEADLINE - $(date +%s) - 120 ))
  [ "${JOB_LEFT}" -lt 5 ] && JOB_LEFT=5
  [ "${JOB_LEFT}" -lt "${TABLE_WAIT_SECS}" ] && TABLE_WAIT_SECS=${JOB_LEFT}
fi
# A perf-only leg's runner publishes no table: it is ready once every rank has entered its request loop.
READY_WHAT="publishing the KV table"
[ "${PERF_ONLY}" = 1 ] && READY_WHAT="all ${READY_RANKS} ranks entered the request loop"
# Perf-only readiness reads the rank logs as the summary does: by content over every file under RANKLOGS, since the
# --output-filename layout differs between OpenMPI builds (run 45402728033 matched no file by name and counted 0/4
# while all 4 ranks served). The rank logs start only once tt-run launches the ranks: with --force-rediscovery its
# Phase 1 first runs its own discovery mpirun (18 s in run 45418316719, output on tt-run's stdout, not in RANKLOGS)
# and writes its rankfile. So the grace runs from that rankfile; with a given --rank-binding there is no Phase 1 and it
# runs from the launch. A live runner with no rank log READY_LOG_GRACE_SECS after the ranks launched has its logs
# somewhere else, and readiness could never be seen.
READY_LOG_GRACE_SECS=120
READY_LOG_FILES=0
READY_RANK_COUNT=0
RANKS_LAUNCHED_AT=""
ranks_launched() {
  [ "${TTRUN_ARGS[0]}" != --force-rediscovery ] \
    || [ -n "$(find "${TTRUN_CWD}/generated/ttrun" -name rankfile -newer "${LAUNCH_MARK}" 2>/dev/null | head -1)" ]
}
runner_ready() {
  if [ "${PERF_ONLY}" = 1 ]; then
    read -r READY_LOG_FILES READY_RANK_COUNT < <(
      python3 "${TT_METAL_HOME}/models/demos/common/prefill/runners/ci/summarize_ci_run.py" \
        --ranklogs "${RANKLOGS}" --ready-ranks 2>/dev/null || echo "0 0"
    )
    [ "${READY_RANK_COUNT}" -ge "${READY_RANKS}" ]
  else
    [ -f "${TABLE_PATH}" ]
  fi
}
WAITED=0
while [ "${WAITED}" -lt "${TABLE_WAIT_SECS}" ]; do
  runner_ready && break
  kill -0 "${RUNNER_PID}" 2>/dev/null || {
    echo "runner exited before ${READY_WHAT}"
    [ -f "${CRASH_FLAG}" ] && echo "a rank crashed: $(tr '\n' ' ' < "${CRASH_FLAG}")"
    wait "${RUNNER_PID}"; exit 1;
  }
  if [ "${PERF_ONLY}" = 1 ]; then
    [ -z "${RANKS_LAUNCHED_AT}" ] && ranks_launched && RANKS_LAUNCHED_AT=${WAITED}
    if [ -n "${RANKS_LAUNCHED_AT}" ] && [ $((WAITED - RANKS_LAUNCHED_AT)) -ge "${READY_LOG_GRACE_SECS}" ] \
      && [ "${READY_LOG_FILES}" -eq 0 ]; then
      echo "runner alive for ${WAITED}s, $((WAITED - RANKS_LAUNCHED_AT))s since tt-run launched the ranks, but no rank" \
        "log under ${RANKLOGS}: their logs land elsewhere, so cannot see ${READY_WHAT}"
      exit 1
    fi
  fi
  sleep 5
  WAITED=$((WAITED + 5))
  if [ $((WAITED % 60)) -eq 0 ]; then
    echo "[$(date -u +%FT%TZ)] waiting ${WAITED}s for the runner: ${READY_WHAT}$([ "${PERF_ONLY}" = 1 ] && echo " (${READY_RANK_COUNT}/${READY_RANKS} ready)")"
  fi
done
runner_ready || {
  echo "runner not ready within ${TABLE_WAIT_SECS}s: ${READY_WHAT}"
  [ "${PERF_ONLY}" = 1 ] && [ -z "${RANKS_LAUNCHED_AT}" ] && echo "tt-run never wrote its rankfile: Phase 1 discovery did not finish"
  exit 1
}
echo "[$(date -u +%FT%TZ)] runner ready after ~${WAITED}s"

# Derive producer host order and rank counts from the binding selected by tt-run.
RANKFILE=$(ls -t "${TTRUN_CWD}"/generated/ttrun/*/rankfile 2>/dev/null | head -1)
[ -f "${RANKFILE}" ] || { echo "tt-run rankfile not found under ${TTRUN_CWD}/generated/ttrun/*/rankfile"; exit 1; }
RANK_HOSTS=$(awk '/^rank[[:space:]]+[0-9]+=/ {n=$2; sub(/=.*/,"",n); h=$2; sub(/^[0-9]+=/,"",h); print n" "h}' "${RANKFILE}" | sort -n | awk '{print $2}')
# One --host entry per host with its rank count, in first-rank order.
HOSTS=$(printf '%s\n' "${RANK_HOSTS}" | awk 'NF && !($1 in n) {order[++k]=$1} NF {n[$1]++} END {for (i=1;i<=k;i++) printf "%s%s:%d", (i>1?",":""), order[i], n[order[i]]}')
[ -n "${HOSTS}" ] || { echo "failed to parse producer host order from ${RANKFILE}"; exit 1; }
echo "producer host order from tt-run discovery: ${HOSTS}"
EXPECTED_RANKS=$(printf '%s\n' "${RANK_HOSTS}" | grep -c .)
if [ "${PP_RANKS}" -ne 0 ] && [ "${EXPECTED_RANKS}" -ne "${PP_RANKS}" ]; then
  echo "tt-run discovery bound ${EXPECTED_RANKS} ranks; ${MODEL}/${CONFIG} needs ${PP_RANKS}"; exit 1
fi
if [ "${READY_RANKS}" -ne 0 ] && [ "${EXPECTED_RANKS}" -ne "${READY_RANKS}" ]; then
  echo "tt-run discovery bound ${EXPECTED_RANKS} ranks; ${MODEL}/${CONFIG} is ${READY_RANKS} stages"; exit 1
fi
# The binding tt-run solved, kept with the run's evidence.
BINDING="${RANKFILE%/*}/rank_bindings.yaml"

PRODUCER_PLACEMENT=(-np "${EXPECTED_RANKS}" --map-by slot)
PRODUCER_CHECK_ENV="export PREFILL_PRODUCER_CHECK_PCC=1;"
# A perf-only leg runs no validators: its one producer process lands on HOSTS' first host, runner rank 0's. It checks
# no PCC but drains every rank's layer acks, which time its chunks, and fails unless all of them arrived.
if [ "${PERF_ONLY}" = 1 ]; then
  # Name that host alone: mpirun fills its own host first, and an RR launch can start on another one.
  HOSTS=${HOSTS%%,*}
  PRODUCER_PLACEMENT=(-np 1 --map-by slot)
  PRODUCER_CHECK_ENV="export PREFILL_PRODUCER_CHECK_PCC=0; export PREFILL_PRODUCER_DRAIN_ACKS=1;"
fi
# Producer rank r must share a host with runner rank r, which --map-by slot over HOSTS gives only
# when each host's ranks are contiguous -- as tt-run binds a host's two 4x4 meshes.
if [ "${PP_RR}" = 1 ] && [ "${PERF_ONLY}" != 1 ]; then
  # A seam stage's second rank sits on the next host, so a host's ranks are not contiguous: place each producer
  # rank with its runner rank from tt-run's rankfile.
  mkdir -p "${TT_METAL_HOME}/generated/ttrun"
  cp "${RANKFILE}" "${TT_METAL_HOME}/generated/ttrun/producer_rankfile"
  PRODUCER_PLACEMENT=(--map-by rankfile:file=generated/ttrun/producer_rankfile --wdir "${TT_METAL_HOME}")
elif [ "${PP_RR}" != 1 ] && [ "${PP_4X4_HOSTS}" -ne 0 ] && [ "$(printf '%s\n' "${RANK_HOSTS}" | uniq | wc -l)" -ne "${PP_4X4_HOSTS}" ]; then
  echo "tt-run discovery interleaved hosts across ranks: ${RANK_HOSTS//$'\n'/ }"; exit 1
fi
if [ "${DFLASH}" = 1 ]; then
  mkdir -p "${TT_METAL_HOME}/generated/ttrun"
  cp "${RANKFILE}" "${TT_METAL_HOME}/generated/ttrun/producer_rankfile"
  PRODUCER_PLACEMENT=(--map-by rankfile:file=generated/ttrun/producer_rankfile --wdir "${TT_METAL_HOME}")
fi

if [ "${DFLASH}" = 1 ]; then
  CHECK_PY="${MR_DIR}/check_table_configs.py"
  cat > "${CHECK_PY}" <<'PY'
import sys, ttnn

table = ttnn.experimental.disaggregation.import_from_protobuf_file(sys.argv[1])
names = [table.config_name(i) for i in range(table.num_configs())]
dflash = [x for x in names if x.startswith("dflash_")]
print(f"[dflash-ci] table configs: {len(names)} total, {len(dflash)} drafter -> {dflash[:4]}...")
if not dflash:
    sys.exit("[dflash-ci] FATAL: merged table carries no dflash_* configs; the drafter half would be skipped")
PY
  "${MPIRUN}" -np 1 --host "${HOSTS%%,*}" --bind-to none --tag-output --allow-run-as-root \
    -x PATH -x LD_LIBRARY_PATH \
    bash -lc "cd '${TT_METAL_HOME}'; export PYTHONPATH=${CHILD_PYTHONPATH}; exec python3 '${CHECK_PY}' '${TABLE_PATH}'"
fi

if [ -f "${CRASH_FLAG}" ]; then
  echo "a rank crashed before the producer launched; tracebacks in: $(tr '\n' ' ' < "${CRASH_FLAG}")" >&2
  exit 1
fi

# A hang that raises nothing -- no traceback for the crash watchdog, no op timeout -- otherwise runs to
# the job timeout, which kills the container before the EXIT trap uploads a single rank log (run
# 41537414509: all 8 GLM 4x4 ranks went silent in the first warmup chunk for two hours). Once the
# request starts, the producer logs a push per chunk and the ranks keep writing, so no log growth for
# PREFILL_STALL_SECS means the run is stuck. Then, before stopping it: every runner and producer prints
# its Python stacks (faulthandler on SIGUSR1) into its rank log, and tt-triage dumps each host's devices
# into TRIAGE_OUTPUT_DIR, which the job uploads. 0 disables it. Keep stall + triage under the leg's timeout.
STALL_SECS="${PREFILL_STALL_SECS:-600}"
STALL_TRIAGE_SECS="${PREFILL_STALL_TRIAGE_SECS:-600}"
if [ "${STALL_SECS}" -gt 0 ]; then
  (
    # find fails until both paths exist, which pipefail and set -e would make fatal here.
    log_bytes() { { find "${RANKLOGS}" "${PRODUCER_LOG}" -type f -printf '%s\n' 2>/dev/null || true; } | awk '{n += $1} END {print n + 0}'; }
    on_hosts() {
      IFS=, read -r -a STALL_HOSTS <<< "${RESOLVED_HOSTS}"
      "${MPIRUN}" -np "${#STALL_HOSTS[@]}" --host "$(printf '%s:1,' "${STALL_HOSTS[@]}" | sed 's/,$//')" \
        --map-by slot --bind-to none --tag-output --allow-run-as-root bash -lc "$1"
    }
    last=$(log_bytes)
    since=$(date +%s)
    while kill -0 "${RUNNER_PID}" 2>/dev/null; do
      sleep 30
      now=$(log_bytes)
      if [ "${now}" != "${last}" ]; then
        last=${now}
        since=$(date +%s)
        continue
      fi
      idle=$(($(date +%s) - since))
      [ "${idle}" -ge "${STALL_SECS}" ] || continue
      echo "STALL: no rank or producer log output for ${idle}s; collecting stacks and tt-triage, then stopping the run" >&2
      echo "no log output for ${idle}s at $(date -u +%FT%TZ)" > "${STALL_FLAG}"
      # Anchored on the interpreter, so the mpirun / bash wrappers whose command lines name the module
      # are not signalled (SIGUSR1 would kill them).
      on_hosts "pkill -USR1 -f '^python3 -m models.demos.common.prefill.runners.prefill_(runner|producer)' || true" \
        || echo "stack dump signal failed (non-fatal)" >&2
      sleep 15
      on_hosts "D='${TRIAGE_OUTPUT_DIR:-${PREFILL_SUMMARIES}/triage}'/\$(hostname); mkdir -p \"\${D}\"; \
        echo '${RUN_NAME}/${CONFIG} stall watchdog' > \"\${D}/job_info.txt\"; \
        timeout ${STALL_TRIAGE_SECS} /opt/venv/bin/python3 '${TT_METAL_HOME}/tools/tt-triage.py' --disable-progress \
          --triage-summary-path=\"\${D}/triage_summary.txt\" > \"\${D}/triage_output.txt\" 2>&1; \
        echo \"tt-triage rc=\$? -> \${D}\"" \
        || echo "tt-triage collection failed (non-fatal)" >&2
      echo "stacks in the rank logs; tt-triage in ${TRIAGE_OUTPUT_DIR:-${PREFILL_SUMMARIES}/triage}" >> "${STALL_FLAG}"
      kill -- "-${RUNNER_PID}" 2>/dev/null || true
      while :; do
        pkill -f -- "--output-filename ${RANKLOGS}/producer" 2>/dev/null || true
        sleep 10
      done
    done
  ) &
  STALL_WATCHDOG_PID=$!
fi

set +e
"${MPIRUN}" \
  --host "${HOSTS}" "${PRODUCER_PLACEMENT[@]}" --bind-to none --tag-output --allow-run-as-root \
  --output-filename "${RANKLOGS}/producer" \
  --mca btl self,tcp --mca btl_tcp_if_include "${TCP_INTERFACE}" --mca mpi_ft_enable 1 \
  -x PATH -x LD_LIBRARY_PATH \
  bash -lc "cd '${TT_METAL_HOME}'; \
    export PYTHONPATH=${CHILD_PYTHONPATH}; \
    export TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES=0; \
    export PYTHONUNBUFFERED=1; \
    export OMP_NUM_THREADS=\$(nproc); \
    export PREFILL_CHUNK_SIZE=${CHUNK_SIZE}; \
    export PREFILL_MAX_SEQ_LEN=${MAX_SEQ_LEN}; \
    export PREFILL_NUM_USERS=${PRODUCER_USERS}; \
    export PREFILL_PRODUCER_CHUNKS=${REAL_CHUNKS}; \
    export PREFILL_PRODUCER_WARMUP_CHUNKS=${WARMUP_CHUNKS}; \
    export PREFILL_MIGRATION_TABLE_PATH='${TABLE_PATH}'; \
    export PREFILL_PCC_SUMMARY_DIR='${PCC_DIR}'; \
    ${PRODUCER_CHECK_ENV} \
    export PREFILL_SEND_SHUTDOWN=1; \
    export PREFILL_STANDALONE_CHUNKED_PCC=${PCC_THRESHOLD}; \
    export PREFILL_H2D_CONNECT_TIMEOUT=120; \
    ${NUM_LAYERS_ENV} \
    ${PRODUCER_ENV} \
    export LOGURU_LEVEL=INFO; \
    exec '${TT_METAL_HOME}/build/tools/scaleout/tt-run-rank' -- python3 -m models.demos.common.prefill.runners.prefill_producer" 2>&1 | tee "${PRODUCER_LOG}"
PROD_RC=${PIPESTATUS[0]}
set -e

if [ -f "${STALL_FLAG}" ]; then
  echo "stopped by the stall watchdog (producer rc=${PROD_RC}): $(tr '\n' ' ' < "${STALL_FLAG}")" >&2
  exit 1
fi
if [ "${PROD_RC}" -ne 0 ] && [ -f "${CRASH_FLAG}" ]; then
  echo "stopped after a rank crashed (producer rc=${PROD_RC}); tracebacks in: $(tr '\n' ' ' < "${CRASH_FLAG}")" >&2
  exit 1
fi

if [ "${DFLASH}" = 1 ] && [ -n "${DFLASH_PCC_THRESHOLD}" ] && [ "${PROD_RC}" -eq 0 ] && ! grep -q "min_dflash_pcc=" "${PRODUCER_LOG}"; then
  echo "no rank reported a drafter KV PCC: the dflash caches were never checked" >&2
  exit 1
fi

RUNNER_RC=0
if [ "${PROD_RC}" -eq 0 ]; then
  # A producer can finish successfully while a runner hangs during shutdown. A perf-only leg's last rank runs its
  # output check inside this wait: under 8 s over the GLM-5.4 SC4 request (test_output_check_time_at_the_sc4_request,
  # 204 chunks on an 8x4 stage, budget 60 s); its verdict line prints the time.
  if timeout 120 tail --pid="${RUNNER_PID}" -f /dev/null; then
    wait "${RUNNER_PID}" || RUNNER_RC=$?
  else
    echo "runner did not shut down within 120 seconds" >&2
    RUNNER_RC=124
  fi
fi

MEDIA_GATE_RC=0
if [ -n "${EXPECTED_MEDIA_REFS}" ] && [ "${PROD_RC}" -eq 0 ]; then
  SPLICED_REFS=$( (grep -rhoE 'splicing [0-9]+ media ref' "${RANKLOGS}" || true) | awk '{n += $2} END {print n + 0}')
  MEDIA_GATE=PASS
  [ "${SPLICED_REFS}" -eq "${EXPECTED_MEDIA_REFS}" ] || { MEDIA_GATE=FAIL; MEDIA_GATE_RC=1; }
  echo "MEDIA GATE ${MEDIA_GATE}: the runner spliced ${SPLICED_REFS} media refs, expected ${EXPECTED_MEDIA_REFS}" | tee -a "${GATE_LOG}"
fi

PERF_GATE_RC=0
if [ "${ACCURACY_ONLY}" = 1 ]; then
  echo "GLM-5.4 accuracy probe, no throughput measurement"
elif [ "${REQUIRE_TPS}" = 1 ] || [ "${REQUIRE_BASELINE}" = 1 ] || [ -n "${EXPECTED_TPS}" ] || [ -f "${PERF_BASELINES}" ]; then
  # The summary normally runs in the EXIT trap, after this point; force it early so the gate has
  # a file to read. The trap's own call is a no-op once this one has run.
  emit_summary
  PERF_POWER=""
  if [ -z "${EXPECTED_TPS}" ] && [ -f "${PERF_BASELINES}" ]; then
    PERF_POWER=$("${MPIRUN}" -np 1 --host "${RESOLVED_HOSTS%%,*}:1" --bind-to none --allow-run-as-root \
      bash -lc "cd '${TT_METAL_HOME}' && PYTHONPATH='${TT_METAL_HOME}' python3 ${PERF_GATE} --print-power" | tail -n 1) || true
    case "${PERF_POWER}" in
      8kw|14kw) ;;
      *) echo "perf baseline WARN: power probe on ${RESOLVED_HOSTS%%,*} returned '${PERF_POWER}'" >&2; PERF_POWER="" ;;
    esac
  fi
  # A crashed producer or runner still leaves a partial perf JSON, and its verdict must not mark the job
  # non-retryable (CI_FAILURE_RECORDS, see models/common/ci_failure.py): only a complete run's verdict repeats.
  GATE_ENV=()
  if [ "${PROD_RC}" -ne 0 ] || [ "${RUNNER_RC}" -ne 0 ]; then
    GATE_ENV=(-u CI_FAILURE_RECORDS)
  fi
  env ${GATE_ENV[@]+"${GATE_ENV[@]}"} python3 "${PERF_GATE}" \
    "${PREFILL_SUMMARIES}/perf_json/${RUN_NAME}_${CONFIG}.json" \
    --table "${PERF_BASELINES}" --model "${MODEL}" --config "${PERF_CONFIG:-${CONFIG}}" --power "${PERF_POWER}" \
    --expected-tps "${EXPECTED_TPS}" --margin "${PREFILL_PERF_MARGIN:-}" \
    --require "${REQUIRE_TPS}" --require-baseline "${REQUIRE_BASELINE}" 2>&1 | tee -a "${GATE_LOG}" || PERF_GATE_RC=$?
fi

PCC_GATE_RC=0
if [ "${PERF_ONLY}" = 1 ]; then
  echo "PCC GATE SKIPPED: ${RUN_NAME} is a perf-only leg (no golden, no KV table)" | tee -a "${GATE_LOG}"
  # Every host of the terminal stage checks its own local cache rows.
  TERMINAL_HOSTS=${GATE_STAGE_HOSTS##*,}
  for ((r=EXPECTED_RANKS-${TERMINAL_HOSTS:-1}; r<EXPECTED_RANKS; ++r)); do
    python3 "${TT_METAL_HOME}/models/demos/common/prefill/runners/ci/summarize_ci_run.py" \
      --ranklogs "${RANKLOGS}" --output-check "${r}" 2>&1 | tee -a "${GATE_LOG}" || PCC_GATE_RC=$?
  done
else
python3 - "${PCC_DIR}" "${EXPECTED_RANKS}" "${PCC_THRESHOLD}" "${PRODUCER_USERS}" "${MTP_PCC_THRESHOLD}" "${GATE_STAGE_HOSTS}" "${KV_ERROR_BARS}" <<'PY' 2>&1 | tee -a "${GATE_LOG}" || PCC_GATE_RC=$?
import glob, json, math, os, sys

pcc_dir, expected, threshold = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
expected_slots = int(sys.argv[4])
mtp_threshold = float(sys.argv[5]) if sys.argv[5] else None
# Hosts per stage (PREFILL_STAGE_HOSTS's form); one each when empty. Its last entry is how many ranks run the last stage.
stage_hosts = [int(h) for h in sys.argv[6].split(",")] if len(sys.argv) > 6 and sys.argv[6] else [1] * expected
# The leg's KV error bar file, if it has one: every rank must have scored against it, and together every layer in it.
kv_bars = sys.argv[7] if len(sys.argv) > 7 and sys.argv[7] else None
kv_bar_layers = {int(layer) for layer in json.load(open(kv_bars))["layers"]} if kv_bars else set()
kv_gated_layers = set()


def floor(cache):
    return mtp_threshold if mtp_threshold is not None and cache.startswith("mtp") else threshold


files = sorted(glob.glob(os.path.join(pcc_dir, "rank*.json")))
if {os.path.basename(f) for f in files} != {f"rank{r}.json" for r in range(expected)}:
    print(f"PCC GATE FAIL: expected exactly ranks 0..{expected - 1}, found {files}", file=sys.stderr)
    sys.exit(1)
bad = 0
mtp_ranks = []
for f in files:
    name = os.path.basename(f)
    try:
        v = json.load(open(f))
    except Exception as e:
        print(f"PCC GATE FAIL: {name} unreadable: {e}", file=sys.stderr)
        bad += 1
        continue
    per_cache = v.get("per_cache") or {}
    if any(c.startswith("mtp") for c in per_cache):
        mtp_ranks.append(name)
    scores = [(v.get("min_pcc"), min([threshold, *map(floor, per_cache)])), *((s, floor(c)) for c, s in per_cache.items())]

    def unusable(s, lo):
        return not isinstance(s, (int, float)) or isinstance(s, bool) or not math.isfinite(s) or not lo <= s <= 1

    kv = v.get("kv_error_bars")
    kv = kv if isinstance(kv, dict) else {}
    kv_gated_layers.update(kv.get("layers") or [])
    # Ahead of "ok": a breach also clears ok, and the reason should name the breach.
    kv_clauses = (
        (kv.get("file") == kv_bars, f"kv_error_bars does not echo {kv_bars}"),
        (not kv.get("failures"), f"KV error bars breached: {kv.get('failures')}"),
    ) if kv_bars else ()
    # A verdict is trusted only if it says so AND proves it did the work. Checked as a list so the
    # log names the clause that tripped -- "unvalidated" and "below threshold" need different fixes.
    reason = next(
        (m for ok, m in (
            *kv_clauses,
            (v.get("ok") is True, "ok is not literally true"),
            (v.get("rank") == int(name[4:-5]), "rank field does not match the filename"),
            (v.get("slots_checked") == expected_slots, f"slots_checked is not the {expected_slots} slots fed"),
            (bool(per_cache), "per_cache is empty, so no cache was compared"),
            (v.get("threshold") == threshold, f"threshold is not the {threshold} this gate demands"),
            (not any(unusable(s, lo) for s, lo in scores), "a score is missing, non-finite, or below its floor"),
        ) if not ok),
        None,
    )
    print(
        f"  {name}: {'ok' if reason is None else 'FAIL'} min_pcc={v.get('min_pcc')} "
        f"threshold={v.get('threshold')} per_cache={per_cache}"
        + (f"  <-- {reason}" if reason else "")
    )
    if reason is not None:
        bad += 1
# The MTP level runs on the last stage: every one of its ranks (two on a [RING,RING] seam stage) and no other must report
# mtp caches, so a missing host or a level on the wrong stage fails.
if mtp_threshold is not None:
    if sum(stage_hosts) != expected:
        print(f"PCC GATE FAIL: stage hosts {stage_hosts} describe {sum(stage_hosts)} ranks, the run has {expected}",
              file=sys.stderr)
        bad += 1
    else:
        last_stage = [f"rank{r}.json" for r in range(expected - stage_hosts[-1], expected)]
        if sorted(mtp_ranks) != sorted(last_stage):
            print(f"PCC GATE FAIL: expected mtp caches on exactly the last stage's ranks {last_stage}, found {mtp_ranks}",
                  file=sys.stderr)
            bad += 1
if kv_bars and kv_gated_layers != kv_bar_layers:
    print(f"PCC GATE FAIL: the ranks scored KV error bars on layers {sorted(kv_gated_layers)}, {kv_bars} holds "
          f"{sorted(kv_bar_layers)}", file=sys.stderr)
    bad += 1
if bad:
    print(f"PCC GATE FAIL: {bad}/{len(files)} rank(s) below threshold or unvalidated", file=sys.stderr)
    sys.exit(1)
print(f"PCC GATE PASS: {len(files)}/{expected} ranks ok, all caches >= threshold"
      + (f", KV error bars met on {len(kv_gated_layers)} layers" if kv_bars else ""))
PY
fi

if [ "${PROD_RC}" -ne 0 ]; then
  exit "${PROD_RC}"
fi
if [ "${RUNNER_RC}" -ne 0 ]; then
  echo "runner exited non-zero after producer success (rc=${RUNNER_RC})" >&2
  exit "${RUNNER_RC}"
fi
if [ "${PCC_GATE_RC}" -ne 0 ]; then
  exit "${PCC_GATE_RC}"
fi
if [ "${MEDIA_GATE_RC}" -ne 0 ]; then
  exit "${MEDIA_GATE_RC}"
fi
if [ "${PERF_GATE_RC}" -ne 0 ]; then
  # A job running several launches sets PREFILL_PERF_MISSES to a file it checks after the last one: a launch whose
  # only failure is a perf gate lists itself there and exits 0, since its devices came through the run cleanly and
  # the next launch can still measure.
  if [ -n "${PREFILL_PERF_MISSES:-}" ]; then
    echo "${RUN_NAME}_${CONFIG}: perf gate rc=${PERF_GATE_RC}" >> "${PREFILL_PERF_MISSES}"
    echo "perf gate missed (rc=${PERF_GATE_RC}); listed in ${PREFILL_PERF_MISSES}, the job fails after its last launch" >&2
    exit 0
  fi
  exit "${PERF_GATE_RC}"
fi
exit 0
