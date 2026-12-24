#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# Sourced by the common launcher: both slots prefill the 10k golden with two stub images, one across the chunk boundary
# and one inside the second chunk, one chunk per forward with D2H layer acks. The golden has no images, so KV PCC covers
# the positions before the first.

[ "${CONFIG}" = sc1 ] || { echo "MiniMax-M3 media supports sc1 only" >&2; exit 2; }
export PIPELINE_DIR="${PREFILL_SUMMARIES}/minimax_m3_prefill_runner_kv"
MANIFEST="${TT_METAL_HOME}/models/demos/minimax_m3/tt/runners/manifests/minimax_m3_media.json"
CHUNK_SIZE=$(manifest_env PREFILL_CHUNK_SIZE)
SC1_MAX_SEQ_LEN=$(manifest_env PREFILL_MAX_SEQ_LEN)
SC1_NUM_USERS=$(manifest_env PREFILL_NUM_USERS)
PRODUCER_USERS=${SC1_NUM_USERS}
WARMUP_CHUNKS=0
PCC_THRESHOLD="${PREFILL_STANDALONE_CHUNKED_PCC:-0.88}"
PROBE_CHUNKS=0
# Runner bring-up took 3.5-6 min warm; below the leg's 40 min timeout so a stalled bring-up still prints its diagnostic.
TABLE_WAIT_DEFAULT=900
MEDIA=$((CHUNK_SIZE - 256)):576,$((CHUNK_SIZE + 1024)):576
# Per prompt, one ref per image per chunk it overlaps: the first image in both chunks, the second in the second.
EXPECTED_MEDIA_REFS=$((3 * SC1_NUM_USERS))
# PREFILL_MEDIA_MAX_REFS is read when the producer is imported, before it applies the manifest.
PRODUCER_ENV="export PREFILL_TRACE_DIR=/mnt/weka/model-cache/scratch/minimax/MiniMax-M3-cache/prefill/golden/longbook_10240; \
    export PREFILL_MEDIA_MAX_REFS=$(manifest_env PREFILL_MEDIA_MAX_REFS); export PREFILL_PRODUCER_MEDIA=${MEDIA}; \
    export PREFILL_PCC_GOLDEN_LEN=${MEDIA%%:*}; \
    export PREFILL_PRODUCER_MAX_REQUESTS=${SC1_NUM_USERS}; export PREFILL_PRODUCER_MULTI_TURN_PROB=0; \
    export PREFILL_PRODUCER_DRAIN_ACKS=1;"
