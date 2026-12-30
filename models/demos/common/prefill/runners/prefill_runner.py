#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.


import contextlib
import json
import math
import os
import secrets
import signal
import threading
import time
import traceback
from dataclasses import dataclass, fields, replace
from typing import Optional

import torch
from loguru import logger
from ttnn._host_rdma_services import HostRdmaServices
from ttnn.stream_hang_detection import StreamHangDetector

import ttnn
from models.common.utility_functions import is_blackhole
from models.demos.common.prefill.adapter import (
    PrefillModelAdapter,
    PrefillRunParams,
    selected_adapter,
    validate_manifest_model,
)
from models.demos.common.prefill.packed_activations import tile_aligned_chunks
from models.demos.common.prefill.prefill_chunk import CHUNK_BYTES, CHUNK_WORDS
from models.demos.common.prefill.prefill_chunk import SHUTDOWN_WORD as SHUTDOWN_METADATA_WORD
from models.demos.common.prefill.prefill_chunk import WARMUP_WORD as WARMUP_METADATA_WORD
from models.demos.common.prefill.prefill_chunk import (
    check_packed_forward_support,
    decode_forward_metadata,
    decode_media_grids,
    decode_media_refs,
    forward_metadata_words,
    media_grid_word_count,
    media_grid_words,
    media_refs_capacity,
    metadata_size_bytes,
    packed_forward_capabilities,
    sentinel_words,
    validate_chunks,
    validate_media_refs,
)
from models.demos.common.prefill.runners import host_return, model_descriptor
from models.demos.common.prefill.runners.hang_detector import arm_hang_detector, watch_visit
from models.demos.common.prefill.runners.layer_completion_layout import layer_completion_layout
from models.demos.common.prefill.runners.layer_completion_ring_reader import scheduler_shm_name
from models.demos.common.prefill.runners.layer_completion_ring_writer import (
    LayerCompletionRingWriter,
    NullLayerCompletionSink,
)
from models.demos.common.prefill.runners.migration import (
    migration_file_export_enabled,
    migration_publish_enabled,
    migration_table_path,
    setup_kv_chunk_table,
)
from models.demos.common.prefill.runners.pass_schedule import RankSlice, builds_kv_chunk_table
from models.demos.common.prefill.runners.runner_utils import (
    MTP_PAD_TOKEN_ID,
    SP_AXIS,
    TP_AXIS,
    activation_global_spec,
    axis_mapper_config,
    build_h2d_service,
    compute_layer_split,
)
from models.demos.common.prefill.runners.runner_utils import d2d_activation_width as d2d_width
from models.demos.common.prefill.runners.runner_utils import (
    exit_rank,
    export_d2d_pipeline_descriptor,
    indexer_indices_global_spec,
    install_crash_diagnostics,
    make_h2d_spec,
    mtp_id_segment_specs,
    num_mtp_tokens,
    open_mesh_device,
    stage_mesh_shape,
)
from models.demos.common.prefill.runners.stage_layout import StageLayout, has_multi_host_stage, single_peer
from models.demos.common.prefill.runners.visit_plan import VisitPlan, configured_plan
from models.demos.deepseek_v3_d_p.tt.mla.utils import mtp_lookahead_positions
from models.demos.deepseek_v3_d_p.tt.moe_impl import moe_block_fabric_payload_size
from models.demos.deepseek_v3_d_p.tt.runners import output_check
from models.demos.deepseek_v3_d_p.utils.chunk_config import prefill_chunk_tokens
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import MlaKvCacheFormat
from models.demos.deepseek_v3_d_p.utils.sub_device_trace import CapturedCall


def _apply_manifest_env():
    manifest_path = os.environ.get("PREFILL_MANIFEST")
    if not manifest_path:
        return

    with open(manifest_path) as mp:
        manifest = json.load(mp)

    def sd(key, val):
        if val is not None:
            os.environ.setdefault(key, str(val))

    validate_manifest_model(manifest)
    sd("PREFILL_MODEL", (manifest.get("model") or {}).get("variant"))
    for key, val in manifest.get("env", {}).items():
        sd(key, val)


_apply_manifest_env()

SYNC_WORKER_CORES = ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))

# Worker grid for the socket copies on both ends of a stage boundary (activation <-> backing tensor).
# Each worker copies its page slice with one NoC round trip per page, so the copy time divides by the
# core count; 64 cores leave a fraction of a millisecond per copy and more would only chase that
# remainder. The H2D token stream and the D2H acks stay on SYNC_WORKER_CORES: they move a page or less
# per transfer, so extra workers would have nothing to do.
D2D_WORKER_GRID_MAX = 8


def d2d_worker_cores(mesh_device) -> ttnn.CoreRange:
    grid = mesh_device.compute_with_storage_grid_size()
    return ttnn.CoreRange(
        ttnn.CoreCoord(0, 0),
        ttnn.CoreCoord(min(D2D_WORKER_GRID_MAX, grid.x) - 1, min(D2D_WORKER_GRID_MAX, grid.y) - 1),
    )


LAYER_ACK_FIFO_SIZE_BYTES = int(os.environ.get("PREFILL_LAYER_ACK_FIFO_BYTES", 4 * 1024))
# One metadata-only D2H socket page: the ack record padded to the PCIe alignment.
LAYER_ACK_RECORD_BYTES = 64


# Importing host helpers without a launch selection must not load a model.
ADAPTER = selected_adapter() if __name__ == "__main__" or os.environ.get("PREFILL_MODEL") else None
_CAPABILITIES = ADAPTER or PrefillModelAdapter
MODEL_CFG = ADAPTER.model_config if ADAPTER else None

_sp = int(os.environ.get("PREFILL_SP", 8))
_tp = int(os.environ.get("PREFILL_TP", 4))
GLOBAL_MESH_SHAPE = stage_mesh_shape(_sp, _tp, SP_AXIS)
# A [RING,RING] seam stage's mesh spans two hosts: this process drives only its host's row block, so host reads of a
# replicated tensor start at the first shard of that block (shards are listed row-major).
_MULTI_HOST_STAGE = has_multi_host_stage()
_LOCAL_FIRST_SHARD = None  # resolved on first use, once the distributed context is up


def _local_first_shard() -> int:
    global _LOCAL_FIRST_SHARD
    if _LOCAL_FIRST_SHARD is None:
        layout = StageLayout.from_env(int(ttnn.distributed_context_get_size()))
        rank = int(ttnn.distributed_context_get_rank())
        _LOCAL_FIRST_SHARD = layout.first_local_shard(rank, GLOBAL_MESH_SHAPE)
    return _LOCAL_FIRST_SHARD


# Token ids shard over SP; the sequence (dim 2) of the D2D activation shards over SP and its embedding
# (dim 3) over TP.
H2D_MAPPER_CONFIG = axis_mapper_config(ttnn.PlacementShard(0), ttnn.PlacementReplicate(), SP_AXIS)
D2D_MAPPER_CONFIG = axis_mapper_config(
    ttnn.PlacementShard(2),
    ttnn.PlacementShard(3) if _CAPABILITIES.pipeline_activation_emb_tp_sharded else ttnn.PlacementReplicate(),
    SP_AXIS,
)
# Indexer indices: rows (dim 2) over SP, top-k (dim 3) over TP.
INDEX_MAPPER_CONFIG = axis_mapper_config(ttnn.PlacementShard(2), ttnn.PlacementShard(3), SP_AXIS)

# (sp placement, its sharded dim or None, tp placement, its sharded dim or None) of each segment mapper above, so a
# D2D service can be rebuilt over a row block of the stage mesh ([RING,RING] seam boundaries). The bindings do not
# expose a MeshMapperConfig's placements, hence the table.
_SEGMENT_PLACEMENTS = {
    id(H2D_MAPPER_CONFIG): (lambda: ttnn.PlacementShard(0), 0, lambda: ttnn.PlacementReplicate(), None),
    id(D2D_MAPPER_CONFIG): (
        lambda: ttnn.PlacementShard(2),
        2,
        (
            (lambda: ttnn.PlacementShard(3))
            if _CAPABILITIES.pipeline_activation_emb_tp_sharded
            else (lambda: ttnn.PlacementReplicate())
        ),
        3 if _CAPABILITIES.pipeline_activation_emb_tp_sharded else None,
    ),
    id(INDEX_MAPPER_CONFIG): (lambda: ttnn.PlacementShard(2), 2, lambda: ttnn.PlacementShard(3), 3),
}


def row_block_segment(mesh_device, spec: ttnn.TensorSpec, cfg, rows: tuple):
    """(global spec, mapper) of one D2D segment restricted to mesh rows [lo, hi) of the stage mesh: the mapper covers
    only those coordinates (mesh_shape_override + mesh_offset_override, coordinates kept), and the global shape is
    cut along whichever dim mesh axis 0 shards, so every covered chip holds the same shard as under ``cfg``."""
    lo, hi = rows
    mesh_rows, mesh_cols = GLOBAL_MESH_SHAPE
    sp_make, sp_dim, tp_make, tp_dim = _SEGMENT_PLACEMENTS[id(cfg)]
    placements = [tp_make(), tp_make()]
    placements[SP_AXIS] = sp_make()
    axis0_dim = sp_dim if SP_AXIS == 0 else tp_dim
    shape = list(spec.shape)
    if axis0_dim is not None:
        assert shape[axis0_dim] % mesh_rows == 0, f"dim {axis0_dim} of {shape} does not split over {mesh_rows} rows"
        shape[axis0_dim] = shape[axis0_dim] // mesh_rows * (hi - lo)
    block_spec = ttnn.TensorSpec(
        shape=ttnn.Shape(shape), dtype=spec.dtype, layout=spec.layout, buffer_type=spec.memory_config.buffer_type
    )
    mapper = ttnn.create_mesh_mapper(
        mesh_device,
        ttnn.MeshMapperConfig(placements, ttnn.MeshShape(hi - lo, mesh_cols), ttnn.MeshCoordinate([lo, 0])),
    )
    return block_spec, mapper


class D2DServiceGroup:
    """One boundary channel made of row-block D2D services, one per peer rank: a stage boundary joining a one-host
    and a two-host [RING,RING] stage. Every member lives on this rank's whole stage mesh and covers its own rows, so
    the activation, metadata and extras stay whole-mesh tensors; the send and drain run once per member on them.
    Reads that are the same for every member (backing specs, the mesh) go to the first."""

    def __init__(self, services: list):
        assert services, "a service group needs at least one service"
        self.services = list(services)

    def __getattr__(self, name):
        return getattr(self.services[0], name)

    def release_fabric_links(self):
        for service in self.services:
            service.release_fabric_links()

    def wait_for_fabric_links(self):
        for service in self.services:
            service.wait_for_fabric_links()


def _members(service) -> list:
    return service.services if isinstance(service, D2DServiceGroup) else [service]


def _send_op(outbound, payload, metadata):
    for service in _members(outbound):
        ttnn.experimental.deepseek_prefill.outbound_socket_service_sync(service, payload, metadata=metadata)


# A looped model (GLM-5.4) is split over its layer PASSES, not its layers (pass_schedule.py): there NUM_LAYERS and
# PREFILL_PP_LAYER_COUNTS count pass positions, and MODEL_POSITIONS is the pass count.
PASS_SCHEDULE = ADAPTER.pipeline_schedule() if ADAPTER else None
MODEL_POSITIONS = len(PASS_SCHEDULE) if PASS_SCHEDULE is not None else (MODEL_CFG.NUM_LAYERS if MODEL_CFG else 0)
NUM_LAYERS = int(os.environ.get("PREFILL_NUM_LAYERS", MODEL_POSITIONS))
# Capacity probes: shift every rank's layers by this many, so a 2-rank run on one Galaxy stands in for two
# later pipeline stages (SC4 4x4 stages 6 and 7: PREFILL_PP_LAYER_OFFSET=72 PREFILL_NUM_LAYERS=21
# PREFILL_PP_LAYER_COUNTS=12,9). Rank 0 still takes the H2D input, so it also holds the embedding. When set,
# only the model's real last layer is built KV-only, not the last layer of the run.
PP_LAYER_OFFSET = os.environ.get("PREFILL_PP_LAYER_OFFSET")
if PP_LAYER_OFFSET is not None and PASS_SCHEDULE is not None:
    # Its ranks would ack under the ids of the positions they do not hold.
    raise RuntimeError(f"{ADAPTER.name}: PREFILL_PP_LAYER_OFFSET is not supported for a looped model")
CHUNK_SIZE = prefill_chunk_tokens()
# Tokens per forward, a multiple of the chunk size: FORWARD_CHUNKS chunks per forward, metadata in prefill_chunk.
FORWARD_TOKENS_BUDGET = int(os.environ.get("PREFILL_FORWARD_TOKENS_BUDGET", CHUNK_SIZE))
assert (
    FORWARD_TOKENS_BUDGET >= CHUNK_SIZE and FORWARD_TOKENS_BUDGET % CHUNK_SIZE == 0
), f"PREFILL_FORWARD_TOKENS_BUDGET={FORWARD_TOKENS_BUDGET} must be a multiple of PREFILL_CHUNK_SIZE={CHUNK_SIZE}"
FORWARD_CHUNKS = FORWARD_TOKENS_BUDGET // CHUNK_SIZE
# Without the adapter's prefill_forward, a forward of several chunks runs prefill_chunk once per chunk.
PER_CHUNK_FORWARDS = FORWARD_CHUNKS > 1 and not _CAPABILITIES.supports_packed_forward
# Each chunk's output is written at a tile-row offset of the forward's activation (ttnn.fill_cache).
assert not PER_CHUNK_FORWARDS or (CHUNK_SIZE // _sp) % 32 == 0, (
    f"PREFILL_CHUNK_SIZE={CHUNK_SIZE} over PREFILL_SP={_sp} is {CHUNK_SIZE // _sp} rows per chip, "
    "not a whole number of 32-row tiles"
)
MAX_SEQ_LEN = int(os.environ.get("PREFILL_MAX_SEQ_LEN", CHUNK_SIZE * 16))
NUM_USERS = int(os.environ.get("PREFILL_NUM_USERS", 2))
CAPACITY_FACTOR = int(os.environ.get("PREFILL_CAPACITY_FACTOR", 8))
_gate_mode_name = os.environ.get("PREFILL_GATE_FALLBACK_MODE", _CAPABILITIES.default_gate_mode)
DFLASH_MODEL = os.environ.get("DFLASH_HF_MODEL") or _CAPABILITIES.dflash_model_default
DFLASH_ENABLED = _CAPABILITIES.supports_dflash and os.environ.get("PREFILL_DFLASH", "0") == "1" and bool(DFLASH_MODEL)

MTP_LEVELS = int(os.environ.get("PREFILL_MTP_LEVELS", 0)) if _CAPABILITIES.supports_mtp else 0
assert MTP_LEVELS >= 0, f"PREFILL_MTP_LEVELS must be >= 0, got {MTP_LEVELS}"
# Decode runs this many MTP levels on ONE shared KV cache, so prefill computes only the first (MTP_LEVELS = 1)
# and the KV table publishes the rest as aliases of its rows, acked with it.
MTP_DECODE_LEVELS = int(os.environ.get("PREFILL_MTP_DECODE_LEVELS", MTP_LEVELS)) if _CAPABILITIES.supports_mtp else 0
assert MTP_DECODE_LEVELS == MTP_LEVELS or (
    MTP_LEVELS == 1 and MTP_DECODE_LEVELS > 1
), f"PREFILL_MTP_DECODE_LEVELS={MTP_DECODE_LEVELS} needs PREFILL_MTP_LEVELS=1 or equal to it, got {MTP_LEVELS}"
# One lookahead block per chunk: a packed forward's H2D row ends in FORWARD_CHUNKS of them, after every chunk's ids.
NUM_MTP_TOKENS_PER_CHUNK = num_mtp_tokens(MTP_LEVELS)
NUM_MTP_TOKENS = FORWARD_CHUNKS * NUM_MTP_TOKENS_PER_CHUNK
TOKEN_ID_BYTES = 4
_MTP_PAD_AS_INT32 = MTP_PAD_TOKEN_ID - (1 << 32)
# Most media items the first rank's H2D metadata lists per forward; the engine must use the same value.
MEDIA_MAX_REFS = int(os.environ.get("PREFILL_MEDIA_MAX_REFS", 0))
assert MEDIA_MAX_REFS >= 0, f"PREFILL_MEDIA_MAX_REFS={MEDIA_MAX_REFS} must be >= 0"
# A model that positions media by M-RoPE takes the engine's offset with every chunk record whenever it takes media.
ROPE_OFFSET = bool(MEDIA_MAX_REFS and _CAPABILITIES.supports_rope_offset)
assert not ROPE_OFFSET or FORWARD_CHUNKS == 1, (
    f"PREFILL_MEDIA_MAX_REFS={MEDIA_MAX_REFS}: {ADAPTER.name!r} positions media by M-RoPE at one chunk per forward, "
    f"not PREFILL_FORWARD_TOKENS_BUDGET={FORWARD_TOKENS_BUDGET}"
)
CHUNK_METADATA_SIZE_BYTES = metadata_size_bytes(FORWARD_CHUNKS, rope_offset=ROPE_OFFSET)
H2D_METADATA_SIZE_BYTES = metadata_size_bytes(FORWARD_CHUNKS, MEDIA_MAX_REFS, ROPE_OFFSET)

# The D2D record: the chunk metadata, one MTP provided-levels word per chunk, then with ROPE_OFFSET the image grids.
MTP_LEVEL_WORDS = FORWARD_CHUNKS if MTP_LEVELS else 0
MEDIA_GRID_WORDS = media_grid_word_count(MEDIA_MAX_REFS) if ROPE_OFFSET else 0
VISIT_PLAN = configured_plan(os.environ, ADAPTER) if ADAPTER else None
REVISITS = VISIT_PLAN is not None
# A visit record also carries its visit, retention lane and status flags.
VISIT_WORDS = 3
_STREAM_END, _STREAM_SHUTDOWN, _STREAM_FAULT, _STREAM_FILLER = 1, 2, 4, 8
_FILLER_WAIT_SECONDS = 0.002  # how long the input must be quiet before a filler takes the next chunk's place
_RETURN_TAG = 0x5254  # MPI tag of the host return's address exchange
D2D_METADATA_SIZE_BYTES = CHUNK_METADATA_SIZE_BYTES + 4 * (
    MTP_LEVEL_WORDS + MEDIA_GRID_WORDS + VISIT_WORDS * REVISITS
)
# The D2D FIFO must hold the L1-aligned metadata: 256 B, grown in 256 B steps for a wide packed forward.
_D2D_FIFO_MIN_BYTES = -(-D2D_METADATA_SIZE_BYTES // 256) * 256
D2D_FIFO_SIZE_BYTES = int(os.environ.get("PREFILL_PP_D2D_FIFO_BYTES", _D2D_FIFO_MIN_BYTES))
if D2D_FIFO_SIZE_BYTES < _D2D_FIFO_MIN_BYTES:
    raise ValueError(
        f"PREFILL_PP_D2D_FIFO_BYTES={D2D_FIFO_SIZE_BYTES} must be >= {_D2D_FIFO_MIN_BYTES} B "
        f"(the {D2D_METADATA_SIZE_BYTES} B D2D record, in 256 B steps)"
    )
TP_SHARD_KV = os.environ.get("PREFILL_TP_SHARD_KV", str(int(_CAPABILITIES.tp_shard_kv_default))) == "1"
assert (
    not TP_SHARD_KV or _CAPABILITIES.supports_tp_shard_kv
), f"PREFILL_TP_SHARD_KV=1: model {ADAPTER.name!r} does not support a TP-deduped KV cache"
CHUNK_TIMEOUT_SECONDS = float(os.environ.get("TT_PREFILL_CHUNK_TIMEOUT_SECONDS", 0))
# Floor on Metal's operation timeout through model build, compile/warm-up and trace capture (_with_warmup_timeout). On a
# mesh two processes co-own (SC4 seam stages), one can wait in a collective while its peer is still building or
# JIT-compiling the same ops, so CI's per-op value (120 s) would kill a healthy job. 0 keeps the armed value.
WARMUP_TIMEOUT_SECONDS = float(os.environ.get("TT_PREFILL_WARMUP_TIMEOUT_SECONDS", 600))
_armed_op_timeout_seconds = 0.0  # Metal's operation timeout at mesh open (main()); 0 = off
# CI's dispatch-timeout hook writes its tt-triage report to TRIAGE_OUTPUT_DIR. tt-run does not forward that name to the
# ranks, so the launcher passes it as TT_TRIAGE_OUTPUT_DIR (run_multirank_pcc.sh); restore it here, before anything can
# time out, so the hook (a child of this process) writes where the job uploads instead of to this rank's /tmp.
if os.environ.get("TT_TRIAGE_OUTPUT_DIR") and not os.environ.get("TRIAGE_OUTPUT_DIR"):
    os.environ["TRIAGE_OUTPUT_DIR"] = os.environ["TT_TRIAGE_OUTPUT_DIR"]
# Env-overridable so re-bisecting does not need a rebuild. #54834's fix removed the AttnRes floor
# that used to make this a narrow band; what is left is MLA's chunked-attention ceiling.
_L1_SMALL_SIZE = int(os.environ.get("PREFILL_L1_SMALL_SIZE", _CAPABILITIES.l1_small_size))
# A model on the MoE block (tt/moe_impl.py) needs a fabric payload of one combine row; its L1_SMALL_SIZE already holds
# the block's persistent words.
_FABRIC_PAYLOAD_SIZE = (
    moe_block_fabric_payload_size(ADAPTER.model_config, ADAPTER.fabric_payload_size()) if ADAPTER else None
)
if MTP_LEVELS:
    _L1_SMALL_SIZE += 512
USE_TRACE = os.environ.get("PREFILL_USE_TRACE", "0") == "1"
# Hybrid page pool v2: the engine finds each rank's D2D receiver from the exported pipeline descriptor.
HYBRID_PAGE_POOL_V2 = os.environ.get("PREFILL_HYBRID_PAGE_POOL_V2", "0") == "1"

# Migration copies native index keys. Configure the same cache format on every rank and on decode.
INDEXER_CACHE_DTYPE = None
if ADAPTER and "PREFILL_INDEXER_CACHE_DTYPE" in os.environ:
    _indexer_dtype_name = os.environ["PREFILL_INDEXER_CACHE_DTYPE"]
    INDEXER_CACHE_DTYPE = ADAPTER.indexer_cache_dtypes.get(_indexer_dtype_name)
    if INDEXER_CACHE_DTYPE is None:
        raise ValueError(
            f"{ADAPTER.name} does not support PREFILL_INDEXER_CACHE_DTYPE={_indexer_dtype_name!r}. "
            f"Supported overrides: {list(ADAPTER.indexer_cache_dtypes)}"
        )

# PREFILL_D2D_TIMING=1: every pipeline rank logs one D2D_TIMING line per chunk (run_request_loop) with the host clock's
# view of three device points: its previous chunk's work done (post), this chunk's receive done (recv), and its
# boundary links free again (free); see _D2DStageClock for what each costs. The CI summary (ci/summarize_ci_run.py)
# turns the lines into stage and boundary-transfer times.
D2D_TIMING = os.environ.get("PREFILL_D2D_TIMING", "0") == "1"


def _sparse_kv_cache_format():
    """A sparse-MLA model's KVPE cache format: scaled FP8 unless PREFILL_SCALED_FP8_KV_CACHE=0 (bf16 row-major; for
    Mistral Large 4 the fallback, exported as stored: test_kv_chunk_table.py). Dense-MLA models get None."""
    if ADAPTER.default_sparse_kv_cache_format is None:
        return None
    scaled_fp8 = os.environ.get("PREFILL_SCALED_FP8_KV_CACHE", "1") == "1"
    return MlaKvCacheFormat.SCALED_FP8 if scaled_fp8 else MlaKvCacheFormat.BF16_RM


_TRACE_REGION_SIZE = int(os.environ.get("PREFILL_TRACE_REGION_SIZE", 256 * 1024 * 1024)) if USE_TRACE else 0

assert not (MTP_LEVELS and DFLASH_ENABLED), "PREFILL_MTP_LEVELS>0 and PREFILL_DFLASH=1 are mutually exclusive"
assert (
    not MEDIA_MAX_REFS or _CAPABILITIES.supports_media
), f"PREFILL_MEDIA_MAX_REFS={MEDIA_MAX_REFS}: model {ADAPTER.name!r} does not take media refs"
# Traced media: a model that splices under trace (supports_traced_media) and D2H acks, as kimi_k3_1_media.json runs.
# Packed, the first rank's traced record takes the chunk metadata without the refs (_ack_metadata); at one chunk per
# forward the runtime copies the received metadata's leading chunk record.
assert not (
    MEDIA_MAX_REFS
    and USE_TRACE
    and not (getattr(ADAPTER, "supports_traced_media", False) and os.environ.get("PREFILL_LAYER_ACK_D2H", "0") == "1")
), (
    f"PREFILL_MEDIA_MAX_REFS>0 with PREFILL_USE_TRACE=1 needs a model that splices under trace "
    f"({ADAPTER.name!r}: {getattr(ADAPTER, 'supports_traced_media', False)}) and PREFILL_LAYER_ACK_D2H=1"
)
# The H2D metadata is its own socket transfer to a fixed L1 address, not part of the token page; it only has to fit
# one page. The service refuses a larger one at construction, and this check names PREFILL_MEDIA_MAX_REFS first.
_H2D_PAGE_BYTES = (
    int(make_h2d_spec(GLOBAL_MESH_SHAPE, FORWARD_TOKENS_BUDGET, MTP_LEVELS, SP_AXIS, FORWARD_CHUNKS).shape[-1])
    * TOKEN_ID_BYTES
)
_H2D_REFS_CAPACITY = media_refs_capacity(FORWARD_CHUNKS, _H2D_PAGE_BYTES, ROPE_OFFSET)
assert MEDIA_MAX_REFS <= _H2D_REFS_CAPACITY, (
    f"PREFILL_MEDIA_MAX_REFS={MEDIA_MAX_REFS}: the H2D metadata must fit one {_H2D_PAGE_BYTES} B socket page, "
    f"which holds at most {_H2D_REFS_CAPACITY} refs"
)

check_packed_forward_support(
    FORWARD_CHUNKS,
    mtp_levels=MTP_LEVELS,
    dflash=DFLASH_ENABLED,
    use_trace=USE_TRACE,
    d2h_acks=os.environ.get("PREFILL_LAYER_ACK_D2H", "0") == "1",
    **packed_forward_capabilities(_CAPABILITIES),
)

# DFlash runs traced, and only traced. The eager drafter path is no longer a supported configuration:
# the tap fires from inside the verifier forward, so trace capture is what the wiring is built and
# validated against, and an untraced drafter is a second path nothing gates. The manifests pin
# PREFILL_USE_TRACE=1; this catches a run that overrides it back to 0 rather than letting it start and
# diverge silently. To re-measure traced-vs-eager equivalence, drop this assert in a scratch tree --
# deliberately not an env escape hatch, so a production run cannot reach the eager path by accident.
assert not (DFLASH_ENABLED and not USE_TRACE), (
    "PREFILL_DFLASH=1 requires PREFILL_USE_TRACE=1: the DFlash drafter is only supported on the "
    "traced path. Unset PREFILL_USE_TRACE (the dflash manifest pins it to 1) or drop PREFILL_DFLASH."
)

if ADAPTER:
    os.environ.setdefault("PREFILL_TTNN_CACHE", ADAPTER.ttnn_cache_default)

_shutdown = False


def _handle_sigterm(signum, frame):
    global _shutdown
    _shutdown = True


def _first_local_shard(t: ttnn.Tensor) -> torch.Tensor:
    """Host copy of a replicated tensor's first shard on a chip this process drives. On a mesh two hosts share (a
    [RING,RING] seam stage) the first coordinates may be the other host's, whose shards cannot be read here.

    The read can wait on a peer for as long as the peer likes. Tensor.cpu lets other Python threads run meanwhile, which
    ttnn.from_device (and so ttnn.to_torch of a device tensor) does not: a host return's threads would stall."""
    if not _MULTI_HOST_STAGE:
        return ttnn.to_torch(ttnn.get_device_tensors(t)[0].cpu())
    for shard in ttnn.get_device_tensors(t)[_local_first_shard() :]:
        return ttnn.to_torch(shard.cpu())
    raise RuntimeError("no local shard to read")


def _meta_from_words(words) -> dict:
    """Chunk 0 as slot_id / actual_start / actual_end (sentinels, MTP, logs), plus all FORWARD_CHUNKS chunks, and with
    ROPE_OFFSET the chunk's rope_offset."""
    chunks = decode_forward_metadata(words, FORWARD_CHUNKS)
    head = chunks[0]
    meta = {"slot_id": head.slot_id, "actual_start": head.actual_start, "actual_end": head.actual_end, "chunks": chunks}
    if ROPE_OFFSET:
        meta["rope_offset"] = int(words[CHUNK_WORDS])
    return meta


def provided_levels_from_words(words) -> object:
    """meta["provided_levels"] from the record's MTP words: an int at one chunk per forward, else one per chunk."""
    levels = tuple(max(0, int(w)) for w in words)
    return levels[0] if FORWARD_CHUNKS == 1 else levels


def provided_levels_words(provided_levels) -> list:
    """The record's MTP words for meta["provided_levels"] (provided_levels_from_words' inverse)."""
    return [int(provided_levels)] if FORWARD_CHUNKS == 1 else [int(p) for p in provided_levels]


def _no_provided_levels():
    return provided_levels_from_words([0] * max(MTP_LEVEL_WORDS, 1))


def _attach_media_failure_sink(runtime, connect):
    """With D2H layer acks, a first rank that takes media refs reports a chunk whose media cannot be served from the
    host, into the ring beside the device's acks. connect() opens a producer on that ring; returns it, or None."""
    if MEDIA_MAX_REFS and runtime.config.is_first_rank and getattr(runtime, "set_chunk_failure_sink", None) is not None:
        producer = connect()
        runtime.set_chunk_failure_sink(LayerCompletionRingWriter(producer, is_shutdown=lambda: _shutdown))
        return producer
    return None


def _decode_metadata(
    metadata_msg: ttnn.Tensor,
    with_provided_levels: bool = False,
    with_media: bool = False,
    with_media_grids: bool = False,
    with_visit: bool = False,
) -> dict:
    """The forward's metadata from one D2H read: the words after the chunk metadata are MTP provided_levels (one per
    chunk), then the image grids, on D2D, the media refs on H2D. A malformed ref is a protocol error and stops the
    runner."""
    m = _first_local_shard(metadata_msg).view(torch.int32).flatten()
    n = CHUNK_METADATA_SIZE_BYTES // 4
    meta = _meta_from_words(m[:n].tolist())
    if with_media and not meta["chunks"][0].is_sentinel:
        meta["media_refs"] = decode_media_refs(m.numpy().tobytes(), FORWARD_CHUNKS, MEDIA_MAX_REFS, ROPE_OFFSET)
        validate_media_refs(meta["media_refs"], meta["chunks"])
    # Mirror _metadata_record_words: those words exist only when MTP is on.
    if with_provided_levels and m.numel() >= n + MTP_LEVEL_WORDS > n:
        meta["provided_levels"] = provided_levels_from_words(m[n : n + MTP_LEVEL_WORDS].tolist())
    if with_media_grids and MEDIA_GRID_WORDS and not meta["chunks"][0].is_sentinel:
        g = n + MTP_LEVEL_WORDS
        meta["media_grids"] = decode_media_grids(m[g : g + MEDIA_GRID_WORDS].tolist())
    if with_visit:
        meta["visit"], meta["lane"], meta["status"] = m[n + MTP_LEVEL_WORDS :][:VISIT_WORDS].tolist()
        meta.setdefault("provided_levels", 0)  # The record has no word for it with MTP off.
    return meta


def _chunks_str(meta: dict) -> str:
    if FORWARD_CHUNKS == 1:
        return ""
    return " chunks=" + ",".join(f"{c.slot_id}:[{c.actual_start},{c.actual_end})" for c in meta["chunks"])


def chunk_provided_levels(chunk, chip_ids, block: int = 0) -> int:
    """How many of ``chunk``'s MTP levels have their lookahead token: the leading real ids of the lookahead block
    on the chip holding the chunk's last position (0 for a partial or empty chunk, whose prompt ends inside it).
    ``chip_ids(chip)`` is that chip's H2D lookahead row as int32 ids; ``block`` is the chunk's position in the
    forward, whose lookahead sits at ``block * NUM_MTP_TOKENS_PER_CHUNK`` of the row."""
    if chunk.actual_end < chunk.actual_start + CHUNK_SIZE:
        return 0
    lookahead = mtp_lookahead_positions(chunk.actual_start, _sp, CHUNK_SIZE // _sp, chunk.actual_end, MTP_LEVELS)
    chips = [c for c, slots in enumerate(lookahead) if slots[0] == chunk.actual_end]
    assert len(chips) == 1, f"expected one chip whose lookahead starts at {chunk.actual_end}, got {chips}"
    ids = chip_ids(chips[0])
    first = block * NUM_MTP_TOKENS_PER_CHUNK
    assert ids.numel() >= first + MTP_LEVELS, f"lookahead row is {ids.numel()} ids, need at least {first + MTP_LEVELS}"
    provided = 0
    for tok in ids[first : first + MTP_LEVELS].tolist():
        if tok == _MTP_PAD_AS_INT32:
            break
        provided += 1
    return provided


def mtp_provided_levels(mtp_tokens, meta: dict):
    """meta["provided_levels"] for a forward that arrived over H2D: chunk_provided_levels per chunk."""
    if not MTP_LEVELS:
        return 0
    if FORWARD_CHUNKS == 1 and meta["actual_end"] < meta["actual_start"] + CHUNK_SIZE:
        return 0
    assert mtp_tokens is not None, "MTP is on but no lookahead tensor arrived with this chunk"
    device_tensors = ttnn.get_device_tensors(mtp_tokens)
    assert len(device_tensors) == _sp * _tp, (
        f"got {len(device_tensors)} device tensors for a {_sp}x{_tp} mesh (lookahead tensor shape "
        f"{list(mtp_tokens.shape)}, allocated={mtp_tokens.is_allocated()})"
    )
    rows = {}

    # H2D_MAPPER_CONFIG shards SP over mesh axis SP_AXIS and device tensors are row-major, so SP chip c
    # is device c * _tp at SP_AXIS=0 and device c at SP_AXIS=1.
    sp_stride = GLOBAL_MESH_SHAPE[1] if SP_AXIS == 0 else 1

    def chip_ids(chip):
        if chip not in rows:
            rows[chip] = ttnn.to_torch(device_tensors[chip * sp_stride]).view(torch.int32).flatten()
        return rows[chip]

    levels = [0 if c.is_empty else chunk_provided_levels(c, chip_ids, k) for k, c in enumerate(meta["chunks"])]
    return provided_levels_from_words(levels)


def _is_shutdown_sentinel(meta: dict) -> bool:
    return (
        meta["slot_id"] == SHUTDOWN_METADATA_WORD
        and meta["actual_start"] == SHUTDOWN_METADATA_WORD
        and meta["actual_end"] == SHUTDOWN_METADATA_WORD
    )


def _is_warmup_sentinel(meta: dict) -> bool:
    return (
        meta["slot_id"] == WARMUP_METADATA_WORD
        and meta["actual_start"] == WARMUP_METADATA_WORD
        and meta["actual_end"] == WARMUP_METADATA_WORD
    )


def _make_socket_metadata_buffer(mesh_device, metadata_size_bytes: int) -> ttnn.Tensor:
    return ttnn.from_torch(
        torch.zeros(1, 1, 1, metadata_size_bytes // 4, dtype=torch.int32),
        device=mesh_device,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )


def _layer_ack_record_bytes(is_first_rank: bool) -> int:
    """The D2H layer-ack record: with more than one chunk per forward, each chunk's own 12 B record (whether
    the runner runs the chunks one by one or the adapter's prefill_forward runs them), else the metadata this
    rank received, without image grids."""
    if FORWARD_CHUNKS > 1:
        return CHUNK_BYTES
    return CHUNK_METADATA_SIZE_BYTES if is_first_rank else D2D_METADATA_SIZE_BYTES - 4 * MEDIA_GRID_WORDS


def _next_power_of_two(n: int) -> int:
    return 1 << (n - 1).bit_length()


def _layer_ack_fifo_bytes(rank_record_count: int, use_trace: bool) -> int:
    """Size of the D2H layer-ack FIFO.

    Without trace, the default size. With trace, the capture's warm pass sends its layer acks before any host
    reader exists, so the FIFO must hold all of them at once: an ack that arrives while the FIFO is full breaks the
    reader kernel's exact-count wait for good. The warm pass acks every chunk of a packed forward, or one chunk
    without packed forwards. (runtime.warmup_ack_count() can't size this: runtimes report it only once the D2H
    service exists.)
    """
    if not use_trace:
        return LAYER_ACK_FIFO_SIZE_BYTES
    warm_pass_chunks = FORWARD_CHUNKS if ADAPTER.supports_packed_forward else 1
    warm_pass_ack_bytes = warm_pass_chunks * rank_record_count * LAYER_ACK_RECORD_BYTES
    # A power of two keeps the FIFO PCIe-aligned whatever the record count.
    return max(LAYER_ACK_FIFO_SIZE_BYTES, _next_power_of_two(warm_pass_ack_bytes))


def _h2d_drain_op(h2d_service, sockets, n_mtp: int):
    return ttnn.experimental.deepseek_prefill.inbound_socket_service_sync(
        h2d_service,
        metadata_size_bytes=H2D_METADATA_SIZE_BYTES,
        overhang_size_bytes=n_mtp * TOKEN_ID_BYTES,
        metadata_out=sockets.persistent_metadata(),
        tokens_out=sockets.tokens,
        overhang_out=sockets.overhang,
    )


def _socket_next(h2d_service, sockets, n_mtp: int = 0, stage_metadata=None, before_read=None) -> tuple:
    """``before_read``: called after the drain is enqueued, right before the blocking host read of its metadata."""
    if sockets.drain_trace is not None:
        sockets.drain_trace.replay()
        if stage_metadata is not None:
            stage_metadata(sockets.metadata)
        if before_read is not None:
            before_read()
        return sockets.tokens, sockets.overhang, _decode_metadata(sockets.metadata, with_media=bool(MEDIA_MAX_REFS))
    outs = _h2d_drain_op(h2d_service, sockets, n_mtp)
    tokens, overhang = (outs[0], outs[1]) if n_mtp else (outs[0], None)
    sockets.metadata = outs[-1]
    if before_read is not None:
        before_read()
    return tokens, overhang, _decode_metadata(sockets.metadata, with_media=bool(MEDIA_MAX_REFS))


# Fabric lease groups (D2DStreamConfig::fabric_link_group). Services in one group take turns on the
# fabric, so they may share routers. An inbound and an outbound service lease independently and can be
# connected at once, so the two groups never share one.
D2D_INBOUND_LINK_GROUP = "d2d-inbound"
D2D_OUTBOUND_LINK_GROUP = "d2d-outbound"

# TT_METAL_FABRIC_DISABLE_INTERMESH_VC=1 puts inter-mesh traffic on VC0 and turns on the D2D relay. The adapter sets the
# default; TT_METAL_FABRIC_DISABLE_INTERMESH_VC=0 turns it off. It must be set before the runtime starts.
if ADAPTER and ADAPTER.d2d_relay_default:
    os.environ.setdefault("TT_METAL_FABRIC_DISABLE_INTERMESH_VC", "0" if REVISITS else "1")
D2D_RELAY = os.environ.get("TT_METAL_FABRIC_DISABLE_INTERMESH_VC", "0") == "1"
if ADAPTER and ADAPTER.d2d_relay_default and not D2D_RELAY and not REVISITS:
    logger.warning(
        f"[prefill] TT_METAL_FABRIC_DISABLE_INTERMESH_VC=0: {ADAPTER.name} runs without the relay, slower than deployed"
    )


@dataclass
class D2DBoundary:
    """The D2D channels across one pipeline-stage boundary, from this rank's side: the receivers
    on its inbound boundary, or the senders on its outbound one.

    Every channel carries the same chunk, so the engine ungates all of an inbound boundary's
    receivers together. A new channel goes here as a field, and channels() picks it up.
    """

    activation: Optional[object] = None

    def channels(self) -> list:
        return [m for f in fields(self) if getattr(self, f.name) is not None for m in _members(getattr(self, f.name))]


def _d2d_packed_chunks() -> int:
    # All packed forwards put the live count first in the metadata and the live
    # chunks first on every SP shard. Only the primary activation is shortened.
    # Indexer, lookahead and other auxiliary segments keep their complete layout.
    return FORWARD_CHUNKS if tile_aligned_chunks(CHUNK_SIZE, _sp) else 1


def build_d2d_pipeline_endpoints(
    mesh_device,
    layout: StageLayout,
    rank: int,
    d2d_rows: int,
    d2d_width: int,
    inbound_planes: int = 1,
    outbound_planes: int = 1,
    extra_specs: tuple = (),
    inbound_tail: tuple = (),
    outbound_tail: tuple = (),
    link: tuple[int, int] | None = None,
):
    # extra_specs: global specs of further segments sent with the activation, sharded like the H2D ids.
    # inbound_tail / outbound_tail: (spec, mapper config) segments after those, in one direction only;
    # the indexer top-k rides there, since only some boundaries carry it. A rank's outbound tail must
    # match the next rank's inbound tail, in order, as the activation planes must.
    # Separate specs per direction: a model whose boundary payload grows with depth (Kimi-K3 carries
    # one AttnRes snapshot per completed block) sends more planes than it received. This rank's
    # outbound_planes must equal the next rank's inbound_planes or the rendezvous rejects the pair.
    # layout names the peer ranks: the stage before and after this rank's stage.
    mesh_rows = GLOBAL_MESH_SHAPE[0]
    if link is None:
        in_pairs = layout.inbound_pairs(rank, mesh_rows)
        out_pairs = layout.outbound_pairs(rank, mesh_rows)
    else:
        pairs = layout.boundary_pairs(link[0], mesh_rows, receiver_stage=link[1])
        in_pairs = [p for p in pairs if p.receiver_rank == rank]
        out_pairs = [p for p in pairs if p.sender_rank == rank]
    workers = d2d_worker_cores(mesh_device)
    whole = lambda pairs: len(pairs) == 1 and tuple(pairs[0].rows) == (0, mesh_rows)  # noqa: E731
    if (in_pairs and not whole(in_pairs)) or (out_pairs and not whole(out_pairs)):
        return _build_row_block_endpoints(
            mesh_device,
            rank,
            in_pairs,
            out_pairs,
            workers,
            d2d_rows,
            d2d_width,
            inbound_planes,
            outbound_planes,
            extra_specs,
            inbound_tail,
            outbound_tail,
            revisits=link is not None,
        )
    sender_rank = single_peer(in_pairs, mesh_rows, "inbound", rank)
    receiver_rank = single_peer(out_pairs, mesh_rows, "outbound", rank)

    def _common(planes, tail):
        extras = [(spec, H2D_MAPPER_CONFIG) for spec in extra_specs] + list(tail)
        return dict(
            global_spec=activation_global_spec(d2d_rows, d2d_width, planes),
            mapper=ttnn.create_mesh_mapper(mesh_device, D2D_MAPPER_CONFIG),
            extra_tensors=[(spec, ttnn.create_mesh_mapper(mesh_device, cfg)) for spec, cfg in extras],
            fifo_size_bytes=D2D_FIFO_SIZE_BYTES,
            sender_worker_cores=workers,
            receiver_worker_cores=workers,
            metadata_size_bytes=D2D_METADATA_SIZE_BYTES,
            packed_chunks=_d2d_packed_chunks(),
            share_fabric_links=True,
            socket_buffer_type=ttnn.BufferType.L1,
        )

    inbound = None
    if sender_rank is not None:
        logger.info(f"[pp rank {rank}] [d2d] creating inbound receiver from rank {sender_rank}")
        inbound = ttnn.D2DStreamService.create_receiver(
            receiver_mesh=mesh_device,
            sender_rank=sender_rank,
            receiver_rank=rank,
            fabric_link_group=D2D_INBOUND_LINK_GROUP,
            # A middle stage builds its outbound sender on this mesh next; the last stage builds none.
            reserve_links_for_later_service=receiver_rank is not None or link is not None,
            **_common(inbound_planes, inbound_tail),
        )
    outbound = None
    if receiver_rank is not None:
        logger.info(f"[pp rank {rank}] [d2d] creating outbound sender to rank {receiver_rank}")
        outbound = ttnn.D2DStreamService.create_sender(
            sender_mesh=mesh_device,
            sender_rank=rank,
            receiver_rank=receiver_rank,
            fabric_link_group=D2D_OUTBOUND_LINK_GROUP,
            **_common(outbound_planes, outbound_tail),
        )
    logger.info(
        f"[pp rank {rank}] [d2d] endpoints up (inbound={'yes' if inbound else 'no'}/{inbound_planes}p "
        f"outbound={'yes' if outbound else 'no'}/{outbound_planes}p, extra segments={len(extra_specs)}"
        f"+{len(inbound_tail)}in/+{len(outbound_tail)}out, workers={workers}, fifo={D2D_FIFO_SIZE_BYTES}B)"
    )
    return inbound, outbound


def _build_row_block_endpoints(
    mesh_device,
    rank,
    in_pairs,
    out_pairs,
    workers,
    d2d_rows,
    d2d_width,
    inbound_planes,
    outbound_planes,
    extra_specs,
    inbound_tail,
    outbound_tail,
    revisits=False,
):
    """A boundary between stages with different host counts: one D2D service per peer, each over the mesh rows this
    rank shares with that peer (StageLayout.boundary_pairs), all on the whole stage mesh (row_block_segment)."""

    def _kwargs(planes, tail, rows):
        segments = [(activation_global_spec(d2d_rows, d2d_width, planes), D2D_MAPPER_CONFIG)]
        segments += [(spec, H2D_MAPPER_CONFIG) for spec in extra_specs] + list(tail)
        blocks = [row_block_segment(mesh_device, spec, cfg, rows) for spec, cfg in segments]
        return dict(
            global_spec=blocks[0][0],
            mapper=blocks[0][1],
            extra_tensors=blocks[1:],
            fifo_size_bytes=D2D_FIFO_SIZE_BYTES,
            sender_worker_cores=workers,
            receiver_worker_cores=workers,
            metadata_size_bytes=D2D_METADATA_SIZE_BYTES,
            packed_chunks=_d2d_packed_chunks(),
            share_fabric_links=True,
            socket_buffer_type=ttnn.BufferType.L1,
        )

    receivers = []
    for pair in in_pairs:
        logger.info(f"[pp rank {rank}] [d2d] inbound row block {pair.rows} from rank {pair.sender_rank}")
        receivers.append(
            ttnn.D2DStreamService.create_receiver(
                receiver_mesh=mesh_device,
                sender_rank=pair.sender_rank,
                receiver_rank=rank,
                fabric_link_group=D2D_INBOUND_LINK_GROUP,
                reserve_links_for_later_service=bool(out_pairs) or revisits,
                **_kwargs(inbound_planes, inbound_tail, tuple(pair.rows)),
            )
        )
    senders = []
    for pair in out_pairs:
        logger.info(f"[pp rank {rank}] [d2d] outbound row block {pair.rows} to rank {pair.receiver_rank}")
        senders.append(
            ttnn.D2DStreamService.create_sender(
                sender_mesh=mesh_device,
                sender_rank=rank,
                receiver_rank=pair.receiver_rank,
                fabric_link_group=D2D_OUTBOUND_LINK_GROUP,
                **_kwargs(outbound_planes, outbound_tail, tuple(pair.rows)),
            )
        )
    group = lambda services: (  # noqa: E731
        None if not services else services[0] if len(services) == 1 else D2DServiceGroup(services)
    )
    logger.info(
        f"[pp rank {rank}] [d2d] row-block endpoints up: inbound {[p.rows for p in in_pairs]} "
        f"outbound {[p.rows for p in out_pairs]}"
    )
    return group(receivers), group(senders)


def _stage_for(t: ttnn.Tensor, backing: ttnn.Tensor) -> ttnn.Tensor:
    cfg = backing.memory_config()
    return t if t.memory_config() == cfg else ttnn.to_memory_config(t, cfg)


def _send_payload(segments: list):
    return segments if len(segments) > 1 else segments[0]


def _d2d_drain_op(inbound, sockets):
    members = _members(inbound)
    if len(members) > 1:
        # Row-block members fill disjoint coordinates of the same whole-mesh destinations, so those must exist.
        assert (
            sockets.tokens is not None and sockets.persistent_metadata() is not None
        ), "a row-block D2D boundary drains into persistent whole-mesh buffers (traced runtime)"
    out = None
    for service in members:
        out = ttnn.experimental.deepseek_prefill.inbound_socket_service_sync(
            service,
            metadata_size_bytes=D2D_METADATA_SIZE_BYTES,
            metadata_out=sockets.persistent_metadata(),
            tokens_out=sockets.tokens,
            extras_out=sockets.extras or [],
        )
    return out


def _d2d_recv(inbound, sockets, stage_metadata=None, before_read=None) -> tuple:
    """Return ``(activation, extra segments, decoded metadata)``. The extras are the persistent
    ``sockets.extras`` when set, freshly allocated otherwise; the list itself is always the caller's.
    ``stage_metadata`` is handed the drained metadata before the blocking host read of it, once the
    drain is traced (the runtime's capture exists by then). ``before_read`` is called right before that read."""
    t0 = time.perf_counter()
    if sockets.drain_trace is not None:
        sockets.drain_trace.replay()
        act, extras = sockets.tokens, list(sockets.extras or [])
    else:
        act, *extras, sockets.metadata = _d2d_drain_op(inbound, sockets)
    if stage_metadata is not None and sockets.drain_trace is not None:
        stage_metadata(sockets.metadata)
    if before_read is not None:
        before_read()
    meta = _decode_metadata(
        sockets.metadata, with_provided_levels=bool(MTP_LEVELS), with_media_grids=True, with_visit=REVISITS
    )
    where = f"[{meta['actual_start']},{meta['actual_end']}) slot={meta['slot_id']}{_chunks_str(meta)}"
    logger.info(f"[pp] RECV-d2d {where} [xfer] sync={(time.perf_counter() - t0) * 1000.0:.2f}ms")
    return act, extras, meta


def _metadata_record_words(meta: dict) -> torch.Tensor:
    words = forward_metadata_words(meta["chunks"], FORWARD_CHUNKS)
    if ROPE_OFFSET:
        words.append(meta["rope_offset"])
    if MTP_LEVELS:
        words += provided_levels_words(meta["provided_levels"])
    if MEDIA_GRID_WORDS:
        words += media_grid_words(meta.get("media_grids", ()), MEDIA_MAX_REFS)
    if REVISITS:
        words += [meta["visit"], meta["lane"], meta.get("status", 0)]
    return torch.tensor(words, dtype=torch.int32).reshape(1, 1, 1, -1)


def _device_record(words: torch.Tensor, dev) -> ttnn.Tensor:
    return ttnn.from_torch(
        words,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=dev,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.create_mesh_mapper(
            dev, ttnn.MeshMapperConfig(placements=[ttnn.PlacementReplicate(), ttnn.PlacementReplicate()])
        ),
    )


def _sends_host_record(is_first_rank: bool) -> bool:
    """Whether the D2D record carries words only the host has: the first rank's MTP provided levels, or image grids."""
    return bool(MTP_LEVELS and is_first_rank or MEDIA_GRID_WORDS)


def _send_metadata_record(outbound, meta: dict) -> ttnn.Tensor:
    return _device_record(_metadata_record_words(meta), outbound.get_backing_tensor().device())


def _ack_metadata(runtime, sockets, meta: dict, d2h_service) -> ttnn.Tensor:
    """The metadata_msg for this forward: the received metadata, or a refilled record without refs and grids where an
    eager D2H ack at one chunk per forward, or a traced packed first rank, reads the record itself."""
    if MEDIA_MAX_REFS and FORWARD_CHUNKS == 1 and USE_TRACE:
        return sockets.metadata
    if MEDIA_MAX_REFS and FORWARD_CHUNKS > 1 and sockets.ack_record is not None and runtime.config.is_first_rank:
        words = torch.tensor(forward_metadata_words(meta["chunks"], FORWARD_CHUNKS), dtype=torch.int32)
        _fill_record(sockets.ack_record, words.reshape(1, 1, 1, -1))
        return sockets.ack_record
    first = runtime.config.is_first_rank
    if not (FORWARD_CHUNKS == 1 and d2h_service is not None and (MEDIA_MAX_REFS and first or MEDIA_GRID_WORDS)):
        return sockets.metadata
    words = _metadata_record_words(meta)[..., : _layer_ack_record_bytes(first) // 4]
    # Refilling in place is safe: _socket_next's blocking metadata read already waited for the previous forward,
    # whose D2H ack read this record.
    if sockets.ack_record is not None and sockets.ack_record.is_allocated():
        _fill_record(sockets.ack_record, words)
    else:
        sockets.ack_record = _device_record(words, runtime.mesh_device)
    return sockets.ack_record


def _fill_record(record: ttnn.Tensor, words: torch.Tensor) -> None:
    src = ttnn.from_torch(
        words,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        mesh_mapper=ttnn.ReplicateTensorToMesh(record.device()),
    )
    ttnn.copy_host_to_device_tensor(src, record)


def _fill_send_record(record: ttnn.Tensor, meta: dict) -> None:
    _fill_record(record, _metadata_record_words(meta))


def _d2d_send(
    outbound,
    segments,
    rank: int,
    meta: Optional[dict],
    *,
    deallocate: bool = True,
    metadata_msg=None,
    trace=None,
) -> None:
    """``segments``: the activation, or a list of it followed by the outbound's extra segments."""
    t0 = time.perf_counter()
    segments = list(segments) if isinstance(segments, (list, tuple)) else [segments]

    if trace is not None:
        trace.replay()
    else:
        md_tensor = metadata_msg if metadata_msg is not None else _send_metadata_record(outbound, meta)
        _send_op(outbound, _send_payload(segments), md_tensor)
    if deallocate:
        for t in segments:
            ttnn.deallocate(t)
    where = f"[{meta['actual_start']},{meta['actual_end']})" if meta is not None else "(on-device)"
    logger.info(f"[pp rank {rank}] SEND-d2d {where} [xfer] push={(time.perf_counter() - t0) * 1000.0:.2f}ms")


def _forward_shutdown(
    outbound: D2DBoundary,
    rank: int,
    d2d_rows: int,
    d2d_width: int,
    planes: int = 1,
) -> None:
    # `planes` must match this rank's OUTBOUND spec, not its inbound one.
    d2d_out = outbound.activation
    dev = d2d_out.get_backing_tensor().device()
    if _MULTI_HOST_STAGE:
        # A host tensor cannot be distributed onto a mesh two hosts share; the sentinel's payload is never read.
        dummy = ttnn.zeros_like(d2d_out.get_backing_tensor())
    else:
        dummy = ttnn.from_torch(
            torch.zeros(1, planes, d2d_rows, d2d_width),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.create_mesh_mapper(dev, D2D_MAPPER_CONFIG),
        )
    extras = [ttnn.zeros_like(b) for b in d2d_out.get_backing_tensors()[1:]]
    sentinel = {
        **_meta_from_words(sentinel_words(SHUTDOWN_METADATA_WORD, FORWARD_CHUNKS, rope_offset=ROPE_OFFSET)),
        "provided_levels": _no_provided_levels(),
    }
    _d2d_send(d2d_out, [dummy, *extras], rank, sentinel)
    d2d_out.release_fabric_links()
    logger.info(f"[pp rank {rank}] forwarded SHUTDOWN sentinel to rank {rank + 1}")


def _forward_send_warmup(runtime, outbound: D2DBoundary, rank: int, send_indices: bool = False) -> None:
    """Compile the traced send before this rank's capture; the next rank drops the record."""
    d2d_out = outbound.activation
    get_inputs = getattr(runtime, "send_warmup_inputs", None)
    words = tuple(sentinel_words(WARMUP_METADATA_WORD, FORWARD_CHUNKS, rope_offset=ROPE_OFFSET))
    words += (0,) * (MTP_LEVEL_WORDS + MEDIA_GRID_WORDS)
    inputs = get_inputs(words) if get_inputs is not None else None
    if inputs is None:
        return
    segments, md_tensor = inputs
    segments = list(segments) if isinstance(segments, (list, tuple)) else [segments]
    idx_src = runtime.outbound_indexer_indices if send_indices else None
    idx_staged = _stage_for(idx_src, d2d_out.get_backing_tensors()[-1]) if send_indices else None
    send_segments = segments + ([idx_staged] if send_indices else [])
    _send_op(d2d_out, _send_payload(send_segments), md_tensor)
    d2d_out.release_fabric_links()
    d2d_out.wait_for_fabric_links()
    for t in segments:
        ttnn.deallocate(t)
    if idx_staged is not idx_src:
        ttnn.deallocate(idx_staged)
    ttnn.deallocate(md_tensor)
    logger.info(f"[pp rank {rank}] forwarded send warm-up record to rank {rank + 1}")


# Fabric-link lease, in the order of test_cross_process_d2d_stream_service.cpp: the inbound grant is
# primed once before the loop, and then per chunk: receive, reclaim every link, forward and send, grant
# the next receive. The outbound service is granted right after its send (_compute_and_send). All calls
# enqueue CQ-ordered kernels, so none needs a host synchronize.
def _lease_reclaim(inbound: D2DBoundary, outbound: D2DBoundary) -> None:
    # Fence the graph's fabric ops: the receivers are done with this chunk's receive and the senders
    # with the previous forward.
    for service in inbound.channels() + outbound.channels():
        service.wait_for_fabric_links()


def _lease_grant_receive(inbound: D2DBoundary) -> None:
    # Grant the next receive. Senders are granted only after a send: an unused grant stays pending,
    # and the next reclaim's wait on it would never return.
    if inbound.activation is not None:
        inbound.activation.release_fabric_links()


class SocketBuffers:
    def __init__(self, metadata, tokens=None, overhang=None, send_record=None, extras=None, ack_record=None):
        self.metadata = metadata
        # Only a buffer handed in here is ours to reuse; `metadata` is rebound per chunk otherwise.
        self._metadata_is_persistent = metadata is not None
        self.tokens = tokens
        self.overhang = overhang
        # Persistent destinations of the inbound D2D extra segments, in segment order, or None.
        self.extras = extras
        self.send_record = send_record
        # The ack record without media refs or image grids (_ack_metadata). Traced packed: allocated here, before the
        # capture.
        self.ack_record = ack_record
        self.per_chunk = PerChunkBuffers()
        self.drain_trace = None
        self.send_trace = None

    def persistent_metadata(self):
        """The metadata destination for the drain, or None when it must allocate its own: outside the
        claim protocol `metadata` holds the previous chunk's tensor, which Gemma4 frees after use."""
        return self.metadata if self._metadata_is_persistent else None

    def release_traces(self) -> None:
        for trace in (self.drain_trace, self.send_trace):
            if trace is not None:
                trace.release()
        self.drain_trace = self.send_trace = None


class _HostReturn:
    """The loop return through host memory: this rank's device copies around host_return's connections.

    A host lane holds every local chip's pages as they lie on the device, so nothing is tiled or converted. Both copies
    are queued in order with the visit's other work, and the event wait of a read is on the sending thread.
    """

    def __init__(self, plan: VisitPlan, layout, rank, mesh, segments):
        self.visit, self.mesh = plan.host_visit, mesh
        source, target = (plan.visits[i].stage for i in (self.visit - 1, self.visit))
        mesh_rows = GLOBAL_MESH_SHAPE[0]
        pairs = layout.boundary_pairs(source, mesh_rows, receiver_stage=target)
        (receiver,) = {p.receiver_rank for p in pairs}  # One host drives the whole receiving stage.
        rows = tuple(layout.host_rows(rank, mesh_rows))
        # This host's chips. It cannot wait for an event on the other host's.
        self.chips = ttnn.MeshCoordinateRange(
            ttnn.MeshCoordinate(rows[0], 0), ttnn.MeshCoordinate(rows[1] - 1, GLOBAL_MESH_SHAPE[1] - 1)
        )
        # The default is shorter than the visit watch's, so a silent peer fails the visit before the watch reports it.
        self.timeout = float(os.environ.get("TT_PREFILL_LOOP_RETURN_TIMEOUT_SECONDS", 8))

        def shard(t):
            # Writing the bytes here maps their pages before a chunk needs them.
            size = math.prod(t.padded_shape) * {ttnn.bfloat16: 2, ttnn.uint32: 4}[t.dtype]
            return torch.ones(size, dtype=torch.uint8).numpy()

        # Per lane and segment, each local shard's bytes.
        chips = [(r, c) for r in range(*rows) for c in range(GLOBAL_MESH_SHAPE[1])]
        raw = [[{at: shard(t) for at in chips} for t in segments] for _ in range(plan.depth)]
        self.hosts = [
            [
                ttnn.from_local_host_shards(
                    {ttnn.MeshCoordinate(*at): ttnn.host_tensor_from_bytes(b, t.spec) for at, b in shards.items()},
                    mesh,
                    t.tensor_topology(),
                )
                for t, shards in zip(segments, lane)
            ]
            for lane in raw
        ]
        self.sender = self.receiver = None
        if rank == receiver:
            token = secrets.token_bytes(host_return.TOKEN_BYTES)
            try:
                server = host_return.listen(host_return.interface_address(os.environ["PREFILL_LOOP_RETURN_INTERFACE"]))
            except Exception:
                # The senders wait for an address without a deadline.
                for p in pairs:
                    ttnn.distributed_context_send_bytes(bytes(host_return.ADDRESS_BYTES), p.sender_rank, _RETURN_TAG)
                raise
            with contextlib.closing(server):
                for p in pairs:
                    packed = host_return.pack_address(server.getsockname(), token)
                    ttnn.distributed_context_send_bytes(packed, p.sender_rank, _RETURN_TAG)
                links = host_return.accept_all(server, token, [tuple(p.rows) for p in pairs], 60)
            lanes = [
                {b: [buf for seg in lane for (r, _), buf in seg.items() if b[0] <= r < b[1]] for b in links}
                for lane in raw
            ]
            self.receiver = host_return.ReturnReceiver(links, lanes)
        else:
            packed = ttnn.distributed_context_recv_bytes(host_return.ADDRESS_BYTES, receiver, _RETURN_TAG)
            if not any(packed):
                raise host_return.HostReturnError(f"rank {receiver} cannot listen for the loop return, see its log")
            link = host_return.connect(*host_return.unpack_address(packed), rows, 60)
            link.settimeout(self.timeout)
            lanes = [[buf for seg in lane for buf in seg.values()] for lane in raw]
            self.sender = host_return.ReturnSender(link, rows, lanes)

    def send(self, record, segments) -> None:
        """Queue the read of a finished visit's outputs. Later device work may overwrite them."""
        if record.status:
            return self.sender.post(record)
        lane = self.sender.acquire(record, self.timeout)
        for src, dst in zip(segments, self.hosts[lane], strict=True):
            ttnn.copy_device_to_host_tensor(src, dst, blocking=False)
        done = ttnn.record_event(self.mesh, device_range=self.chips)
        self.sender.post(record, lambda: ttnn.event_synchronize(done))

    def take(self, chunk, inbox) -> int:
        """Wait for all rows of ``chunk``, queue their write to the visit's inbox and free the lane. Returns its status."""
        status = self.receiver.wait(chunk, self.timeout)
        if not status:
            for src, dst in zip(self.hosts[chunk % len(self.hosts)], inbox, strict=True):
                ttnn.copy_host_to_device_tensor(src, dst)
        self.receiver.release(chunk)
        return status

    def drain(self) -> None:
        if self.sender:
            self.sender.drain(self.timeout)
        else:
            self.receiver.drain()

    def close(self) -> None:
        (self.sender or self.receiver).close()


class _VisitIO:
    """The serving loop of a visit plan (glm54/visits.md): one D2D service per directed link of this stage.

    A link's wire layout is the union of what its visits need. A received chunk waits in its visit's input buffers
    (``inbox``), which its trace reads, while the stage runs its other visit.
    """

    def __init__(self, plan: VisitPlan, layout, rank, runtime, h2d, rows, width):
        self.plan, self.stage, self.rank = plan, layout.stage_of(rank), rank
        self.mesh, self.h2d = runtime.mesh_device, h2d
        self.shared_mesh = layout.hosts_per_stage[self.stage] > 1
        self.rx, self.tx = {}, {}
        # Traced transfers on a visit's own buffers, by visit.
        self.sends, self.drains = {}, {}
        self.host = self.returns = None
        self.epoch = self.taken = 0

        if h2d is not None:
            self.arrived = h2d.get_input_counters(ttnn.MeshCoordinate(0, 0)).arrived
            ids = runtime.visit_inputs(0)
            self.host = SocketBuffers(
                _make_socket_metadata_buffer(self.mesh, H2D_METADATA_SIZE_BYTES),
                tokens=ids[0],
                overhang=ids[1] if MTP_LEVELS else None,
            )
        mtp_specs = mtp_id_segment_specs(GLOBAL_MESH_SHAPE, FORWARD_TOKENS_BUDGET, MTP_LEVELS, SP_AXIS)
        for link in plan.links:
            if self.stage not in link:
                continue
            seed, gate = plan.link_extras(link)
            extras, tail = list(runtime._mtp_zero_ids()) if MTP_LEVELS else [], []
            if seed:
                extras.append(runtime.make_placeholder_indices())
                spec = indexer_indices_global_spec(runtime.indexer_indices_shape(), (_sp, _tp))
                tail.append((spec, INDEX_MAPPER_CONFIG))
            if gate:
                extras.append(runtime.make_placeholder_activation())
                tail.append((activation_global_spec(rows, width, 1), D2D_MAPPER_CONFIG))
            inbound, outbound = build_d2d_pipeline_endpoints(
                self.mesh,
                layout,
                rank,
                rows,
                width,
                link=link,
                extra_specs=mtp_specs,
                inbound_tail=tuple(tail),
                outbound_tail=tuple(tail),
            )
            sock = SocketBuffers(
                _make_socket_metadata_buffer(self.mesh, D2D_METADATA_SIZE_BYTES),
                tokens=runtime.make_placeholder_activation(),
                extras=extras,
            )
            (self.tx if inbound is None else self.rx)[link] = outbound or inbound, sock
        self.inbox = {i: runtime.visit_inputs(i) for i, v in enumerate(plan.visits) if i and v.stage == self.stage}
        if self.stage in {plan.visits[i].stage for i in (plan.host_visit - 1, plan.host_visit)}:
            segments = [runtime.make_placeholder_activation(), *(runtime._mtp_zero_ids() if MTP_LEVELS else ())]
            self.returns = _HostReturn(plan, layout, rank, self.mesh, segments)

    @staticmethod
    def _payload(sock, segments):
        """A visit's segments in the link's layout. The planes its receiver ignores come from the link's buffers."""
        buffers = [sock.tokens, *sock.extras]
        assert all(t.spec == b.spec for t, b in zip(segments, buffers)), "a visit segment does not match its link"
        return [*segments, *buffers[len(segments) :]]

    def _receive(self, index):
        """Drain one transfer into the visit's inbox and return its record."""
        inbound, _ = self.rx[self.plan.visits[index - 1].stage, self.stage]
        *_, meta = _d2d_recv(inbound, self.drains[index])
        return meta

    def _prepare_send(self, i, out, msg):
        """The next send of visit i, for _send: of the visit's own output, or of the link's buffers when ``out`` is
        None and the payload does not matter."""
        service, sock = self.tx[self.stage, self.plan.visits[i + 1].stage]
        trace = sock.send_trace if out is None else self.sends[i]
        _fill_send_record(sock.metadata, msg)
        return service, sock, msg, trace

    def _send(self, service, sock, msg, trace):
        payload = [sock.tokens, *sock.extras]
        _d2d_send(service, payload, self.rank, msg, deallocate=False, metadata_msg=sock.metadata, trace=trace)
        service.release_fabric_links()

    def _capture(self, runtime, caches):
        # A real H2D drain compiled its programs. Warm each D2D pair in the global link order.
        for link in self.plan.links:
            if link in self.tx:
                service, sock = self.tx[link]
                _send_op(service, _send_payload([sock.tokens, *sock.extras]), sock.metadata)
                service.release_fabric_links()
                service.wait_for_fabric_links()
            elif link in self.rx:
                service, sock = self.rx[link]
                service.release_fabric_links()
                _d2d_recv(service, sock)
                service.wait_for_fabric_links()
        ttnn.synchronize_device(self.mesh)
        ttnn.distributed_context_barrier()

        def captured(op, *args):
            call = CapturedCall(self.mesh)
            call.capture(lambda: op(*args))
            return call

        visits = self.plan.visits
        with _with_warmup_timeout(self.mesh):
            runtime.capture_trace(caches)
            if self.host is not None:
                self.host.drain_trace = captured(_h2d_drain_op, self.h2d, self.host, NUM_MTP_TOKENS)
            for service, sock in self.tx.values():
                payload = _send_payload([sock.tokens, *sock.extras])
                sock.send_trace = captured(_send_op, service, payload, sock.metadata)
            for i, (a, b) in enumerate(zip(visits, visits[1:])):
                if (a.stage, b.stage) in self.tx:
                    service, sock = self.tx[a.stage, b.stage]
                    payload = _send_payload(self._payload(sock, runtime.visit_outputs(i)))
                    self.sends[i] = captured(_send_op, service, payload, sock.metadata)
                elif (a.stage, b.stage) in self.rx:
                    service, sock = self.rx[a.stage, b.stage]
                    tokens, *extras = self._payload(sock, self.inbox[i + 1])
                    into = self.drains[i + 1] = SocketBuffers(sock.metadata, tokens=tokens, extras=extras)
                    into.drain_trace = captured(_d2d_drain_op, service, into)

    def _read_stream(self):
        """S0's next chunk. The producer's empty record ends an epoch, its shutdown record ends the service."""
        ids, mtp, meta = _socket_next(self.h2d, self.host, NUM_MTP_TOKENS)
        self.taken += 1
        meta["status"], meta["provided_levels"] = 0, 0
        if _is_shutdown_sentinel(meta):
            meta["status"] = _STREAM_END | _STREAM_SHUTDOWN
        elif meta["chunks"][0].is_empty:
            meta["status"] = _STREAM_END
        elif MTP_LEVELS:
            meta["provided_levels"] = mtp_provided_levels(mtp, meta)
        return meta, [ids, mtp] if MTP_LEVELS else [ids]

    def _input_waiting(self) -> bool:
        """Whether the producer has pushed anything that S0 has not read, on S0's first chip."""
        core, addr, step = self.arrived.core, self.arrived.addr, self.arrived.step
        (pushed,) = ttnn.experimental.reload.read_core_l1(self.mesh, core, addr, 4, ttnn.MeshCoordinate(0, 0))
        return pushed != self.taken * step % 2**32

    def _filler(self):
        """A record for the next chunk's place in the order, or None once input arrives. Without it, the chunks in
        flight would wait for the producer's next one."""
        quiet_at = time.monotonic() + _FILLER_WAIT_SECONDS
        while not self._input_waiting():
            if time.monotonic() >= quiet_at:
                empty = _meta_from_words([0] * (CHUNK_METADATA_SIZE_BYTES // 4))
                return dict(empty, provided_levels=0, status=_STREAM_FILLER), None
        return None

    def _stream_epoch(self, runtime, caches, extents, first=None) -> bool:
        """Run chunks in the plan's fixed order until the end record has crossed every visit. Returns whether to serve on.

        A filler takes a chunk's place in the order without compute, KV or acks. So does the end record, and a stage
        sees it before any step of a later chunk. After a failed visit the ranks compute no more but keep every link
        moving, and all raise once the epoch is drained. Only a stage on one host can start that: a failure on one host
        of a shared mesh ends its process at once.
        """
        visits, lanes = self.plan.visits, self.plan.depth
        own = [i for i, v in enumerate(visits) if v.stage == self.stage]
        ready, end, stop, fault = {}, None, False, None
        newest = -math.inf  # S0's last chunk that is not a filler
        for run, take in self.plan.stream(self.stage):
            if end is not None:
                run = run if run and run[1] <= end else None
                take = take if take and take[1] <= end else None
            send = None
            if run:
                i, chunk = run
                if i == 0:
                    # Outside the watchdog: the producer sets the pace.
                    needed = chunk - newest <= self.plan.followers
                    meta, inputs = first or (needed and self._filler()) or self._read_stream()
                    first = None
                    if not meta["status"]:
                        newest = chunk
                    if meta["status"] & _STREAM_END:
                        end, stop = chunk, bool(meta["status"] & _STREAM_SHUTDOWN)
                else:
                    meta, inputs = ready.pop(run), self.inbox[i]
                with watch_visit(), _with_hang_timeout(self.mesh):
                    try:
                        if i == self.plan.host_visit and self.returns.take(chunk, inputs) & _STREAM_FAULT:
                            fault = fault or f"visit {i} of chunk {chunk} returned marked failed"
                        out = None
                        if not (meta["status"] or fault):
                            key = meta["slot_id"], meta["actual_start"], meta["actual_end"]
                            levels = meta["provided_levels"]
                            out = runtime.run_visit(i, chunk % lanes, inputs, caches, *key, provided_levels=levels)
                            if i + 1 == len(visits):
                                extents[key[0]] = key[2]
                        send = self._forward(i, chunk, meta, out, fault)
                    except Exception as exc:
                        if self.shared_mesh:
                            # The other host may not have failed, and would wait in its next collective for this one.
                            exit_rank()
                        # Keep and log text only. The exception's frames would keep this rank's D2D services alive
                        # past the point where its stage peer frees them, and that shutdown is collective.
                        logger.error(
                            f"[pp rank {self.rank}] visit {i} of chunk {chunk} failed, draining the epoch\n"
                            + traceback.format_exc()
                        )
                        fault = f"visit {i} of chunk {chunk}: {type(exc).__name__}: {exc}"
                        send = self._forward(i, chunk, meta, None, fault)
                    if self.returns and self.returns.receiver and i == own[0]:
                        ready[self.returns.visit, chunk] = meta
            # The first contact with a chunk can wait on the producer. Later visits only wait on peers.
            waits_on_producer = take is not None and take[0] == own[0]
            with contextlib.nullcontext() if waits_on_producer else watch_visit():
                if take:
                    j, chunk = take
                    inbound, _ = self.rx[visits[j - 1].stage, self.stage]
                    inbound.release_fabric_links()
                if send:
                    self._send(*send)
                if take:
                    meta = self._receive(j)
                    if (meta["visit"], meta["lane"]) != (j, chunk % lanes):
                        # The order itself is broken, so no later record can be trusted.
                        raise RuntimeError(f"expected visit {j} lane {chunk % lanes}, got {meta}")
                    if meta["status"] & _STREAM_FAULT:
                        fault = fault or f"visit {j} of chunk {chunk} arrived marked failed"
                    ready[take] = meta
                    if meta["status"] & _STREAM_END:
                        end, stop = chunk, bool(meta["status"] & _STREAM_SHUTDOWN)
                    inbound.wait_for_fabric_links()
                if send:
                    send[0].wait_for_fabric_links()
            if run == (own[-1], end):
                break
        assert not ready
        with watch_visit():
            ttnn.synchronize_device(self.mesh)
            if self.returns:
                try:
                    self.returns.drain()
                except host_return.HostReturnError as exc:
                    fault = fault or str(exc)
            self.epoch += 1
            faults = ttnn.distributed_context_allgather_int(int(fault is not None))
        if any(faults):
            raise RuntimeError(f"a visit failed, rank {self.rank} stopped after a drained epoch ({fault})")
        return not stop

    def _forward(self, i, chunk, meta, out, fault):
        """Stage one send. The payload of an end or failed record is whatever the buffers hold."""
        if i + 1 == len(self.plan.visits):
            return None
        status = meta["status"] | (_STREAM_FAULT if fault else 0)
        if self.returns and i < self.returns.visit:
            key = (meta[k] for k in ("slot_id", "actual_start", "actual_end", "provided_levels"))
            record = host_return.Record(self.epoch, chunk, *key, status)
            if i + 1 == self.returns.visit:
                return self.returns.send(record, out)
            if self.returns.receiver:
                self.returns.receiver.reserve(record)
        msg = dict(meta, visit=i + 1, lane=chunk % self.plan.depth, status=status)
        return self._prepare_send(i, None if status else out, msg)

    def run(self, runtime, caches):
        extents = {}
        first = self._read_stream() if self.host is not None else None
        # A service stopped before its first chunk has nothing to capture.
        idle = first is not None and first[0]["status"] & _STREAM_SHUTDOWN
        if any(ttnn.distributed_context_allgather_int(int(bool(idle)))):
            return extents
        with watch_visit(warmup=True):
            self._capture(runtime, caches)
            # Shorter stages must not start their deadlines while peers still capture.
            ttnn.distributed_context_barrier()
        while not _shutdown and self._stream_epoch(runtime, caches, extents, first):
            first = None
        return extents

    def close(self):
        links = [sock for _, sock in (*self.tx.values(), *self.rx.values())]
        for sock in [*links, *self.drains.values(), *([self.host] if self.host else [])]:
            sock.release_traces()
        for trace in self.sends.values():
            trace.release()
        if self.returns:
            self.returns.close()


def _capture_socket_ops(
    sockets: SocketBuffers, mesh_device, runtime, rank: int, *, h2d_service, d2d_in, d2d_out, send_indices=False
) -> None:
    is_first = runtime.config.is_first_rank
    inbound = h2d_service if is_first else d2d_in
    n_mtp = NUM_MTP_TOKENS if is_first else 0

    if inbound is None:
        drain_skip = "no inbound socket"
    elif sockets.tokens is None or sockets.persistent_metadata() is None:
        drain_skip = "the drain is missing a persistent destination"
    elif n_mtp and sockets.overhang is None:
        drain_skip = "the MTP lookahead overhang has no persistent destination"
    elif not is_first and len(inbound.get_backing_tensors()) > 1 and sockets.extras is None:
        # A captured call drops what it returns, so the extras need destinations of their own.
        drain_skip = "the extra D2D segments have no persistent destination"
    else:
        drain_skip = None
    if drain_skip is None:
        call = CapturedCall(mesh_device)
        if is_first:
            call.capture(lambda: _h2d_drain_op(inbound, sockets, n_mtp))
        else:
            call.capture(lambda: _d2d_drain_op(inbound, sockets))
        sockets.drain_trace = call

    segments = getattr(runtime, "trace_send_segments", None)
    if segments is None:
        activation = getattr(runtime, "trace_output", None)
        segments = [activation] if activation is not None else None
    forward_md = (
        sockets.send_record if sockets.send_record is not None else getattr(runtime, "trace_metadata_msg", None)
    )
    indices = runtime.outbound_indexer_indices if send_indices else None
    if d2d_out is None:
        send_skip = "last rank, nothing to forward"
    elif segments is None or forward_md is None:
        send_skip = "the forward keeps no persistent output/metadata pair"
    elif _sends_host_record(is_first) and sockets.send_record is None:
        send_skip = "the host-filled D2D record has no persistent buffer"
    elif send_indices and (
        indices is None or indices.memory_config() != d2d_out.get_backing_tensors()[-1].memory_config()
    ):
        # A staging copy made inside the capture would be freed once the capture returns.
        send_skip = "the indexer top-k has no persistent buffer in the socket's memory config"
    else:
        send_skip = None
    if send_skip is None:
        payload = _send_payload(segments + ([indices] if send_indices else []))
        call = CapturedCall(mesh_device)
        call.capture(lambda: _send_op(d2d_out, payload, forward_md))
        sockets.send_trace = call

    def _how(trace, skip):
        return "traced" if trace is not None else f"eager ({skip})"

    logger.info(
        f"[pp rank {rank}] socket ops: drain={_how(sockets.drain_trace, drain_skip)} "
        f"send={_how(sockets.send_trace, send_skip)}"
    )


@contextlib.contextmanager
def _with_hang_timeout(mesh_device):
    if not CHUNK_TIMEOUT_SECONDS:
        yield
        return
    saved = ttnn.device.GetOperationTimeoutSeconds(mesh_device)
    ttnn.device.SetOperationTimeoutSeconds(mesh_device, CHUNK_TIMEOUT_SECONDS)
    try:
        yield
    finally:
        ttnn.device.SetOperationTimeoutSeconds(mesh_device, saved)


@contextlib.contextmanager
def _with_warmup_timeout(mesh_device):
    """Metal's operation timeout as armed at mesh open, raised to WARMUP_TIMEOUT_SECONDS, for the scope; never arms
    one that was off."""
    saved = ttnn.device.GetOperationTimeoutSeconds(mesh_device)
    armed = _armed_op_timeout_seconds
    ttnn.device.SetOperationTimeoutSeconds(mesh_device, max(armed, WARMUP_TIMEOUT_SECONDS) if armed else 0)
    try:
        yield
    finally:
        ttnn.device.SetOperationTimeoutSeconds(mesh_device, saved)


def _chunk_rows(inp: ttnn.Tensor, k: int, rows: int) -> ttnn.Tensor:
    """Chunk k's rows; dim 2 is the sequence for both token rows and activations."""
    start = [0] * len(inp.shape)
    end = list(inp.shape)
    start[2], end[2] = k * rows, (k + 1) * rows
    return ttnn.slice(inp, start, end, memory_config=ttnn.DRAM_MEMORY_CONFIG)


class PerChunkBuffers:
    """The device tensors a forward run chunk by chunk reuses across forwards: chunk k's 12 B record and, on a
    non-last rank, the forward-size output each chunk's activation is written into."""

    def __init__(self):
        self.records = {}
        self.out = None
        self.zero_chunk = None
        # Leading chunks of `out` holding the previous forward's activations; later ones are already zero.
        self.written = 0


def _chunk_record(bufs: PerChunkBuffers, k: int, chunk, dev) -> ttnn.Tensor:
    words = torch.tensor(forward_metadata_words([chunk], 1), dtype=torch.int32).reshape(1, 1, 1, -1)
    record = bufs.records.get(k)
    # A runtime may free the record it was handed (Gemma4 does).
    if record is not None and record.is_allocated():
        _fill_record(record, words)
    else:
        record = bufs.records[k] = _device_record(words, dev)
    return record


def _write_chunk(bufs: PerChunkBuffers, act: ttnn.Tensor, k: int, rows: int, forward_rows: int) -> None:
    if bufs.out is None:
        shape = list(act.shape)
        kw = dict(dtype=act.dtype, layout=act.layout, device=act.device(), memory_config=ttnn.DRAM_MEMORY_CONFIG)
        if _d2d_packed_chunks() == 1:
            bufs.zero_chunk = ttnn.zeros(shape, **kw)
        shape[2] = forward_rows
        bufs.out = ttnn.zeros(shape, **kw)
    ttnn.fill_cache(bufs.out, act, batch_idx=0, update_idx=k * rows)


def _prefill_chunks(
    runtime,
    kv_caches,
    inp,
    chunks: list,
    request_id: int,
    bufs: PerChunkBuffers,
    d2h_service=None,
    free_input=True,
    media_refs=(),
):
    """A packed forward run one non-empty chunk at a time through prefill_chunk, chunk k as request_id + k, with
    its own media refs as chunk 0. Returns None on the last rank, else ``bufs.out``: the activation in the packed
    layout. Shortened D2D sends read only live rows. Full sends also require zeroed empty slots.
    ``bufs.out`` is rewritten by the next forward, so the caller must not free it."""
    rows = CHUNK_SIZE // _sp
    dev = inp.device()
    last = runtime.config.is_last_rank
    real = [c for c in chunks if not c.is_empty]
    for k, chunk in enumerate(real):
        refs = [replace(r, chunk_index=0) for r in media_refs if r.chunk_index == k]
        out = runtime.prefill_chunk(
            _chunk_rows(inp, k, rows),
            kv_caches,
            slot_id=chunk.slot_id,
            actual_start=chunk.actual_start,
            actual_end=chunk.actual_end,
            request_id=request_id + k,
            d2h_service=d2h_service,
            metadata_msg=_chunk_record(bufs, k, chunk, dev),
            **({"media_refs": refs} if refs else {}),
        )
        if last:
            assert out is None, f"the last rank's prefill_chunk returned an activation for chunk {k}"
            continue
        assert out is not None, f"prefill_chunk returned no activation for chunk {k} of {len(real)}"
        _write_chunk(bufs, out, k, rows, len(chunks) * rows)
        ttnn.deallocate(out)
    if free_input:
        ttnn.deallocate(inp)
    if last:
        return None
    if bufs.zero_chunk is not None:
        for k in range(len(real), bufs.written):
            ttnn.fill_cache(bufs.out, bufs.zero_chunk, batch_idx=0, update_idx=k * rows)
        bufs.written = len(real)
    return bufs.out


def _compute_and_send(
    runtime,
    kv_caches,
    rank: int,
    c: int,
    inp,
    meta: Optional[dict],
    outbound: D2DBoundary,
    sockets: SocketBuffers,
    d2h_service=None,
    mtp_tokens=None,
    indices=None,
    send_indices: bool = False,
    mtp_id_segments=(),
    loop_handoff=None,
    dflash_partial=None,
) -> float:
    d2d_out = outbound.activation
    t_start = time.time()
    where = f"slot={meta['slot_id']} [{meta['actual_start']},{meta['actual_end']})"
    logger.info(
        f"[pp rank {rank}] CHUNK_START c={c} compute_start={t_start:.6f} {where} "
        f"provided={meta.get('provided_levels')}{_chunks_str(meta)}"
    )

    media_kwargs = {"media_refs": meta["media_refs"]} if meta.get("media_refs") else {}
    if ROPE_OFFSET:
        media_kwargs["rope_offset"] = meta["rope_offset"]
        if "media_grids" in meta:
            media_kwargs["media_grids"] = meta["media_grids"]
    with _with_hang_timeout(runtime.mesh_device):
        if PER_CHUNK_FORWARDS:
            out = _prefill_chunks(
                runtime,
                kv_caches,
                inp,
                meta["chunks"],
                c * FORWARD_CHUNKS,
                sockets.per_chunk,
                d2h_service=d2h_service,
                free_input=sockets.tokens is None,
                media_refs=meta.get("media_refs", ()),
            )
            if sockets.persistent_metadata() is None:
                ttnn.deallocate(sockets.metadata)
        elif FORWARD_CHUNKS > 1:
            mtp_kwargs = (
                {
                    "mtp_tokens": mtp_tokens,
                    "mtp_id_segments": mtp_id_segments,
                    "provided_levels": meta["provided_levels"],
                }
                if MTP_LEVELS
                else {}
            )
            out = runtime.prefill_forward(
                inp,
                kv_caches,
                meta["chunks"],
                request_id=c,
                d2h_service=d2h_service,
                metadata_msg=_ack_metadata(runtime, sockets, meta, d2h_service),
                **mtp_kwargs,
                **media_kwargs,
                **({"dflash_partial": dflash_partial} if dflash_partial is not None else {}),
                **({"indexer_indices": indices} if indices is not None else {}),
            )
        else:
            mtp_kwargs = (
                {
                    "mtp_tokens": mtp_tokens,
                    "mtp_id_segments": mtp_id_segments,
                    "provided_levels": meta["provided_levels"],
                }
                if MTP_LEVELS
                else {}
            )
            out = runtime.prefill_chunk(
                inp,
                kv_caches,
                slot_id=meta["slot_id"],
                actual_start=meta["actual_start"],
                actual_end=meta["actual_end"],
                request_id=c,
                d2h_service=d2h_service,
                metadata_msg=_ack_metadata(runtime, sockets, meta, d2h_service),
                **mtp_kwargs,
                **media_kwargs,
                **({"indexer_indices": indices} if indices is not None else {}),
                **({"loop_handoff": loop_handoff} if loop_handoff is not None else {}),
                **({"dflash_partial": dflash_partial} if dflash_partial is not None else {}),
            )
    if MEDIA_GRID_WORDS and runtime.config.is_first_rank:
        meta["media_grids"] = runtime.media_grids
    forward_md = None
    if not runtime.config.is_last_rank:
        if sockets.send_trace is None:
            if runtime.config.use_trace and not _sends_host_record(runtime.config.is_first_rank):
                persistent_md = getattr(runtime, "trace_metadata_msg", None)
                forward_md = persistent_md if persistent_md is not None else sockets.metadata
        elif sockets.send_record is not None:
            _fill_send_record(sockets.send_record, meta)
        segments = list(out) if isinstance(out, (list, tuple)) else [out]
        # The captured send already carries the persistent top-k.
        stage = send_indices and sockets.send_trace is None
        idx_src = runtime.outbound_indexer_indices if stage else None
        idx_staged = _stage_for(idx_src, d2d_out.get_backing_tensors()[-1]) if stage else None
        _d2d_send(
            d2d_out,
            segments + ([idx_staged] if stage else []),
            rank,
            meta,
            deallocate=False,
            metadata_msg=forward_md,
            trace=sockets.send_trace,
        )
        # Both a traced runtime's outputs and the per-chunk output buffer are reused by the next forward.
        if not (runtime.config.use_trace or PER_CHUNK_FORWARDS):
            for t in segments:
                ttnn.deallocate(t)
        if idx_staged is not idx_src:
            ttnn.deallocate(idx_staged)
    if d2d_out is not None:
        d2d_out.release_fabric_links()
    return t_start


class _D2DStageClock:
    """PREFILL_D2D_TIMING's stamps for one chunk on this rank: host time.perf_counter() seconds at which the host saw
    the device reach each point. Waiting for post costs nothing: the host blocks on the metadata read right after.
    Waiting for free holds the forward's dispatch until the fence passes, where it would otherwise already sit
    queued behind the fence: one trace replay's dispatch latency added per chunk.

    post: this rank's previous chunk done -- its forward, its send handed to the outbound service with the link
          granted, and the next receive granted. A sender's transfer and a receiver's wait start here.
    recv: this chunk's inbound drain done (the host read of its metadata returned).
    free: the lease fence passed: every inbound and outbound service is off its links, so the previous chunk's
          outbound transfer has landed. The forward starts here.
    """

    def __init__(self, mesh_device):
        self._mesh_device = mesh_device
        self._post_event = None
        self.post = self.recv = self.free = None

    def mark_post(self) -> None:
        self._post_event = ttnn.record_event(self._mesh_device)

    def wait_post(self) -> None:
        ttnn.event_synchronize(self._post_event)
        self.post = time.perf_counter()

    def mark_recv(self) -> None:
        self.recv = time.perf_counter()

    def wait_free(self) -> None:
        ttnn.event_synchronize(ttnn.record_event(self._mesh_device))
        self.free = time.perf_counter()

    def log(self, rank: int, c: int, meta: Optional[dict] = None) -> None:
        """One line per chunk; ``meta`` None marks the shutdown sentinel, whose post ends the last chunk."""
        where = f"slot={meta['slot_id']} start={meta['actual_start']}" if meta is not None else "slot=- start=-"
        logger.info(
            f"[pp rank {rank}] D2D_TIMING c={c} {where} "
            f"post={self.post:.6f} recv={self.recv:.6f} free={self.free:.6f}"
        )


def _drain_and_log_e2e(runtime, rank: int, outbound: D2DBoundary, first_compute_start, n_done: int, t0: float) -> None:
    for service in outbound.channels():
        service.wait_for_fabric_links()
    ttnn.synchronize_device(runtime.mesh_device)
    fcs = f"{first_compute_start:.6f}" if first_compute_start is not None else "n/a"
    logger.info(f"[pp rank {rank}] E2E_CLOCK first_compute_start={fcs} last_compute_end={time.time():.6f}")
    logger.info(f"[pp rank {rank}] processed {n_done} forwards in {(time.perf_counter() - t0) * 1000.0:.2f} ms")


def run_request_loop(
    runtime,
    kv_caches,
    rank: int,
    num_ranks: int,
    *,
    d2d_rows: int,
    d2d_width: int,
    outbound_planes: int = 1,
    h2d_service=None,
    inbound: Optional[D2DBoundary] = None,
    outbound: Optional[D2DBoundary] = None,
    d2h_service=None,
    layer_ack_service=None,
    before_first_chunk=None,
    sockets=None,
    recv_indices: bool = False,
    send_indices: bool = False,
    recv_handoff: bool = False,
    recv_dflash_partial: bool = False,
    hang_detector: Optional[StreamHangDetector] = None,
    visit_io: Optional[_VisitIO] = None,
) -> dict:
    """Serve forwards until the shutdown sentinel. Returns each slot's served extent (largest actual_end)."""
    if visit_io is not None:
        return visit_io.run(runtime, kv_caches)
    inbound = inbound or D2DBoundary()
    outbound = outbound or D2DBoundary()
    cfg = runtime.config
    if cfg.is_first_rank and h2d_service is None:
        raise ValueError("request mode requires the H2D service on the first rank for input")
    if sockets is None:
        raise ValueError("request mode requires the SocketBuffers holding this rank's socket destinations")
    logger.info(
        f"[pp rank {rank}/{num_ranks}] request (unbounded) loop start "
        f"(is_first={cfg.is_first_rank} is_last={cfg.is_last_rank} input={'h2d' if cfg.is_first_rank else 'd2d'})"
    )
    t0 = time.perf_counter()
    c = 0
    first = None
    extents = {}
    # Staging the traced runtime's metadata ahead of the host read puts its dispatch in the wait for
    # the upstream rank instead of between the read and the replay.
    stage_metadata = getattr(runtime, "stage_metadata", None) if FORWARD_CHUNKS == 1 else None

    def forward_shutdown():
        if outbound.activation is not None:
            _forward_shutdown(outbound, rank, d2d_rows, d2d_width, outbound_planes)

    clock = _D2DStageClock(runtime.mesh_device) if D2D_TIMING and num_ranks > 1 else None
    _lease_grant_receive(inbound)  # fill: grant the first receive
    while not _shutdown:
        inp = mtp_tokens = None
        mtp_id_segments = []
        if clock is not None:
            clock.mark_post()
        before_read = clock.wait_post if clock is not None else None
        try:
            if cfg.is_first_rank:
                inp, mtp_tokens, meta = _socket_next(
                    h2d_service, sockets, NUM_MTP_TOKENS, stage_metadata, before_read=before_read
                )
                meta["provided_levels"] = (
                    _no_provided_levels() if _is_shutdown_sentinel(meta) else mtp_provided_levels(mtp_tokens, meta)
                )
                if FORWARD_CHUNKS > 1 and not meta["chunks"][0].is_sentinel:
                    validate_chunks(
                        meta["chunks"],
                        chunk_size=CHUNK_SIZE,
                        forward_chunks=FORWARD_CHUNKS,
                        num_users=NUM_USERS,
                        max_seq_len=MAX_SEQ_LEN,
                    )
            else:
                inp, mtp_id_segments, meta = _d2d_recv(
                    inbound.activation, sockets, stage_metadata, before_read=before_read
                )
                mtp_tokens = None
            if clock is not None:
                clock.mark_recv()
        except BaseException:
            # Release the downstream ranks before failing, whatever stopped this one.
            if inp is not None:
                if sockets.tokens is None:
                    ttnn.deallocate(inp)
                if sockets.persistent_metadata() is None:
                    ttnn.deallocate(sockets.metadata)
                if mtp_tokens is not None and sockets.overhang is None:
                    ttnn.deallocate(mtp_tokens)
            # The sentinel send needs the senders' links back from the previous forward.
            _lease_reclaim(D2DBoundary(), outbound)
            forward_shutdown()
            raise
        # Tail segments in reverse pop order: loop handoff, indexer top-k, separate-segment DFlash partial;
        # what is left are the MTP ids.
        loop_handoff = None
        if recv_handoff:
            n_handoff = len(runtime.loop_handoff_segments())
            loop_handoff, mtp_id_segments = mtp_id_segments[-n_handoff:], mtp_id_segments[:-n_handoff]
        indices = mtp_id_segments.pop() if recv_indices else None
        dflash_partial = mtp_id_segments.pop() if recv_dflash_partial else None
        _lease_reclaim(inbound, outbound)
        if clock is not None:
            clock.wait_free()
        warmup = _is_warmup_sentinel(meta)
        if stage_metadata is not None and (warmup or _is_shutdown_sentinel(meta)):
            runtime.discard_staged_metadata()
        if _is_shutdown_sentinel(meta):
            # Drain: no inbound grant, as nothing follows the sentinel.
            if hang_detector is not None:
                hang_detector.stop()
            logger.info(f"[pp rank {rank}] SHUTDOWN sentinel received after {c} forwards; exiting request loop")
            if clock is not None:
                clock.log(rank, c)  # the last chunk's end (post) for the summary
            if sockets.tokens is None:
                ttnn.deallocate(inp)
            # A sentinel chunk runs no prefill_chunk, so a drain-allocated record has no other owner.
            if sockets.persistent_metadata() is None:
                ttnn.deallocate(sockets.metadata)
            if mtp_tokens is not None and sockets.overhang is None:
                ttnn.deallocate(mtp_tokens)
            if sockets.extras is None:
                for t in (
                    mtp_id_segments
                    + ([dflash_partial] if dflash_partial is not None else [])
                    + ([indices] if indices is not None else [])
                    + (loop_handoff or [])
                ):
                    ttnn.deallocate(t)
            forward_shutdown()
            break
        if warmup:
            if sockets.tokens is None:
                ttnn.deallocate(inp)
            if sockets.persistent_metadata() is None:
                ttnn.deallocate(sockets.metadata)
            if sockets.extras is None:
                for t in (
                    mtp_id_segments
                    + ([dflash_partial] if dflash_partial is not None else [])
                    + ([indices] if indices is not None else [])
                    + (loop_handoff or [])
                ):
                    ttnn.deallocate(t)
        if before_first_chunk is not None:
            before_first_chunk()
            before_first_chunk = None
        if warmup:
            _lease_grant_receive(inbound)  # nothing was sent, so only the next receive is granted
            continue
        try:
            t = _compute_and_send(
                runtime,
                kv_caches,
                rank,
                c,
                inp,
                meta,
                outbound,
                sockets,
                d2h_service=d2h_service,
                mtp_tokens=mtp_tokens,
                indices=indices,
                send_indices=send_indices,
                mtp_id_segments=mtp_id_segments,
                loop_handoff=loop_handoff,
                dflash_partial=dflash_partial,
            )
        except BaseException:
            # The next rank waits in _d2d_recv for this forward; the shutdown sentinel releases it. The
            # input may already be freed here, so this frees nothing. _compute_and_send may have granted the
            # activation sender before it raised (e.g. in the index send), so take the senders' links back
            # before the sentinel goes out, as the receive-failure path does.
            _lease_reclaim(D2DBoundary(), outbound)
            forward_shutdown()
            raise
        _lease_grant_receive(inbound)
        for chunk in meta["chunks"]:
            if not chunk.is_empty:
                extents[chunk.slot_id] = max(extents.get(chunk.slot_id, 0), chunk.actual_end)
        if clock is not None:
            clock.log(rank, c, meta)
        if first is None:
            first = t
        c += 1
        if layer_ack_service is not None:
            layer_ack_service.check()  # a lost D2H record is fatal for the run; surface it here, not at exit
    _drain_and_log_e2e(runtime, rank, outbound, first, c, t0)
    return extents


def _print_config() -> None:
    rows = [
        ("PREFILL_MODEL", ADAPTER.name),
        ("resolved checkpoint", ADAPTER.hf_model_path),
        ("PREFILL_TTNN_CACHE", os.environ.get("PREFILL_TTNN_CACHE", ADAPTER.ttnn_cache_default)),
        ("resolved weight_cache_path", str(ADAPTER.weight_cache_path(GLOBAL_MESH_SHAPE, sp_axis=SP_AXIS))),
        ("PREFILL_SP", str(_sp)),
        ("PREFILL_TP", str(_tp)),
        ("mesh shape", f"{GLOBAL_MESH_SHAPE} (SP on axis {SP_AXIS})"),
        ("PREFILL_NUM_LAYERS", str(NUM_LAYERS)),
        ("PREFILL_VISIT_PLAN", os.environ.get("PREFILL_VISIT_PLAN", "<unset>")),
        (
            "PREFILL_PP_LAYER_COUNTS",
            os.environ.get("PREFILL_PP_LAYER_COUNTS", "<visits>" if REVISITS else "<even split>"),
        ),
        ("PREFILL_PP_LAYER_OFFSET", os.environ.get("PREFILL_PP_LAYER_OFFSET", "<unset>")),
        (
            "DFLASH_ENABLED",
            f"{DFLASH_ENABLED} (adapter.supports_dflash={ADAPTER.supports_dflash}, "
            f"drafter={DFLASH_MODEL or '<unset>'})",
        ),
        ("PREFILL_MTP_LEVELS", f"{MTP_LEVELS} (adapter.supports_mtp={ADAPTER.supports_mtp})"),
        ("PREFILL_MTP_DECODE_LEVELS", str(MTP_DECODE_LEVELS)),
        ("PREFILL_MEDIA_MAX_REFS", f"{MEDIA_MAX_REFS} (H2D metadata {H2D_METADATA_SIZE_BYTES} B)"),
        ("ROPE_OFFSET", f"{ROPE_OFFSET} (D2D metadata {D2D_METADATA_SIZE_BYTES} B)"),
        ("PREFILL_USE_TRACE", f"{USE_TRACE} (trace_region={_TRACE_REGION_SIZE >> 20} MB)"),
        ("PREFILL_TP_SHARD_KV", str(TP_SHARD_KV)),
        ("PREFILL_INDEXER_CACHE_DTYPE", str(INDEXER_CACHE_DTYPE) if INDEXER_CACHE_DTYPE is not None else "default"),
        ("PREFILL_HYBRID_PAGE_POOL_V2", str(int(HYBRID_PAGE_POOL_V2))),
        ("PREFILL_LAYER_ACK_D2H", os.environ.get("PREFILL_LAYER_ACK_D2H", "0")),
        ("PREFILL_D2D_TIMING", str(int(D2D_TIMING))),
        ("PREFILL_CHUNK_SIZE", str(CHUNK_SIZE)),
        (
            "PREFILL_FORWARD_TOKENS_BUDGET",
            f"{FORWARD_TOKENS_BUDGET} (forward_chunks={FORWARD_CHUNKS}, "
            f"adapter.supports_packed_forward={ADAPTER.supports_packed_forward})",
        ),
        ("PREFILL_MAX_SEQ_LEN", str(MAX_SEQ_LEN)),
        ("PREFILL_NUM_USERS", str(NUM_USERS)),
        ("PREFILL_CAPACITY_FACTOR", str(CAPACITY_FACTOR)),
        ("PREFILL_GATE_FALLBACK_MODE", _gate_mode_name),
        (
            "PREFILL_FABRIC_MODE",
            os.environ.get("PREFILL_FABRIC_MODE", "<unset: the mesh graph descriptor's RING axes>"),
        ),
        ("PREFILL_PP_D2D_FIFO_BYTES", str(D2D_FIFO_SIZE_BYTES)),
        (
            "TT_METAL_FABRIC_DISABLE_INTERMESH_VC",
            f"{int(D2D_RELAY)} (relay; adapter.d2d_relay_default={ADAPTER.d2d_relay_default})",
        ),
        ("PREFILL_H2D_SERVICE_ID", os.environ.get("PREFILL_H2D_SERVICE_ID", "ds_prefill")),
        ("PREFILL_TRACE_DIR", os.environ.get("PREFILL_TRACE_DIR", ADAPTER.prefill_trace_default)),
        ("PREFILL_ENABLE_MIGRATION", str(int(migration_publish_enabled()))),
        ("PREFILL_MIGRATION_TABLE_PATH", migration_table_path()),
        ("PREFILL_MIGRATION_WAIT_READY_MS", os.environ.get("PREFILL_MIGRATION_WAIT_READY_MS", "120000")),
        ("PREFILL_MIGRATION_EXPORT_TO_FILE", os.environ.get("PREFILL_MIGRATION_EXPORT_TO_FILE", "0")),
        (
            "PREFILL_MIGRATION_DEVICE_MAP_PATH",
            os.environ.get("PREFILL_MIGRATION_DEVICE_MAP_PATH", "<transport-dependent default>"),
        ),
    ]
    sep = "=" * 70
    lines = [sep, "prefill_runner configuration", sep]
    lines += [f"  {label:<35} = {val}" for label, val in rows]
    lines.append(sep)
    logger.info("\n" + "\n".join(lines))


def _check_media_first_stage_hosts(layout: StageLayout) -> None:
    """Each host of the first stage decides on its own which chunks' media failed, so the hosts of one shared mesh
    could disagree (#68209)."""
    if MEDIA_MAX_REFS and layout.hosts_per_stage[0] > 1:
        raise RuntimeError(
            f"PREFILL_MEDIA_MAX_REFS={MEDIA_MAX_REFS} needs the first stage on one host, not "
            f"{layout.hosts_per_stage[0]} (PREFILL_STAGE_HOSTS); see #68209"
        )


def _assert_ranks_agree_on_config(rank: int, num_ranks: int) -> None:
    if num_ranks <= 1:
        return
    import zlib

    fields = {
        "PREFILL_VISIT_PLAN": os.environ.get("PREFILL_VISIT_PLAN"),
        "PREFILL_MODEL": os.environ.get("PREFILL_MODEL"),
        "adapter": ADAPTER.name,
        "num_layers": NUM_LAYERS,
        "chunk_size": CHUNK_SIZE,
        "forward_chunks": FORWARD_CHUNKS,
        "max_seq_len": MAX_SEQ_LEN,
        "num_users": NUM_USERS,
        "mesh_shape": GLOBAL_MESH_SHAPE,
        "sp_axis": SP_AXIS,
        "mtp_levels": MTP_LEVELS,
        "mtp_decode_levels": MTP_DECODE_LEVELS,
        "sparse_kv_cache_format": _sparse_kv_cache_format(),
        "indexer_cache_dtype": INDEXER_CACHE_DTYPE,
        "PREFILL_ENABLE_MIGRATION": migration_publish_enabled(),
        "PREFILL_MIGRATION_EXPORT_TO_FILE": migration_file_export_enabled(),
        "PREFILL_HYBRID_PAGE_POOL_V2": HYBRID_PAGE_POOL_V2,
        "PREFILL_MEDIA_MAX_REFS": MEDIA_MAX_REFS,
        "PREFILL_MASTER_RANK": int(os.environ.get("PREFILL_MASTER_RANK", "0")),
        # Only the master rank writes it, and a rank started without it would skip the write unnoticed.
        model_descriptor.PATH_ENV: os.environ.get(model_descriptor.PATH_ENV, ""),
    }
    # A host RDMA source uses its own completion coordinates for every destination in its domain.
    # Compare placement settings in the existing rank agreement, keeping service startup noncollective.
    if os.environ.get("TT_METAL_HOST_RDMA_MAP_DIR"):
        fields["TT_METAL_HOST_RDMA_DOMAIN"] = os.environ.get("TT_METAL_HOST_RDMA_DOMAIN", "0")
        fields["TT_METAL_DRAM_KERNEL_SEATS"] = os.environ.get("TT_METAL_DRAM_KERNEL_SEATS", "")
        fields["TT_METAL_ENABLE_FABRIC_HOST_RDMA"] = os.environ.get("TT_METAL_ENABLE_FABRIC_HOST_RDMA", "0")
    fingerprint = "|".join(f"{k}={v}" for k, v in fields.items())
    digest = zlib.crc32(fingerprint.encode()) & 0x7FFFFFFF
    all_digests = ttnn.distributed_context_allgather_int(digest)
    if len(set(all_digests)) == 1:
        logger.info(f"[pp rank {rank}/{num_ranks}] config fingerprint {digest} agrees across all ranks ({fingerprint})")
        return
    disagreeing = [i for i, d in enumerate(all_digests) if d != all_digests[0]]
    raise RuntimeError(
        f"Pipeline ranks resolved DIFFERENT prefill configs: fingerprints {all_digests} "
        f"(ranks {disagreeing} differ from rank 0). This rank ({rank}) has {fingerprint}. "
        f"Each rank prints its own values above — compare PREFILL_MODEL first. "
        f"Fix: pin PREFILL_MODEL (and any other PREFILL_* the run depends on) in the rank binding's "
        f"global_env, which tt-run applies to EVERY rank. Exporting PREFILL_MANIFEST in the shell only "
        f"reaches rank 0."
    )


def _serve_then_release(runtime, kv_caches, mesh_device, hf_config, layout, rank: int, is_first_rank: bool) -> None:
    """Serve requests, then call the runtime's release_trace hook, also when serving raises. After a failed serve, a
    failing hook is logged, so the serve error is the one raised."""

    def release_trace():
        getattr(runtime, "release_trace", lambda: None)()

    try:
        _serve_request(runtime, kv_caches, mesh_device, hf_config, layout, rank, is_first_rank)
    except BaseException:
        try:
            release_trace()
        except Exception:
            logger.exception("[prefill] release_trace after a failed serve")
        raise
    release_trace()


@contextlib.contextmanager
def _runner_mesh(rank: int, num_ranks: int):
    """Keep the host RDMA services inside the mesh lifetime, including failed model startup."""
    mesh_device = open_mesh_device(
        GLOBAL_MESH_SHAPE,
        _FABRIC_PAYLOAD_SIZE,
        l1_small_size=_L1_SMALL_SIZE,
        trace_region_size=_TRACE_REGION_SIZE,
    )
    with HostRdmaServices(mesh_device, rank=rank if num_ranks > 1 else None):
        yield mesh_device

    # Mesh close is collective. On failure, let the rank report its exception without waiting for peers.
    ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
    ttnn.close_mesh_device(mesh_device)


def _rank_layer_fields(first_pos: int, num_pos: int, rank_slice: RankSlice | None, visits: tuple = ()) -> str:
    """Rank log fields used by the CI summary to associate completions with stages."""
    ranges = [(v.start, v.stop) for v in visits] or [(first_pos, first_pos + num_pos)]
    positions = "+".join(f"[{lo}, {hi})" for lo, hi in ranges)
    if rank_slice is None:
        return f"layers={positions}"
    first = rank_slice.first_layer
    return (
        f"passes={positions} loop_passes={rank_slice.loop_passes} "
        f"layers=[{first}, {first + rank_slice.num_layers}) acks={positions}"
    )


def _pipeline_split(num_stages: int) -> list:
    if VISIT_PLAN is not None:
        if VISIT_PLAN.num_stages != num_stages:
            raise ValueError(f"visit plan needs {VISIT_PLAN.num_stages} stages, got {num_stages}")
        if FORWARD_CHUNKS != 1 or MEDIA_MAX_REFS or DFLASH_ENABLED or HYBRID_PAGE_POOL_V2 or D2D_RELAY or not USE_TRACE:
            raise ValueError("loop visits require tracing, single chunks, direct D2D, no media, DFlash or page pool")
        # Counts are executed passes. The first position alone cannot describe a revisiting owner.
        return [(VISIT_PLAN.local(s)[0].start, len(VISIT_PLAN.ack_ids(s))) for s in range(num_stages)]
    return compute_layer_split(
        NUM_LAYERS, num_stages, ADAPTER.layer_split_boundaries(NUM_LAYERS), MTP_LEVELS + int(DFLASH_ENABLED)
    )


def main() -> None:
    if ADAPTER is None:
        raise ValueError("Set PREFILL_MODEL or PREFILL_MANIFEST before loading the runner")
    signal.signal(signal.SIGTERM, _handle_sigterm)
    signal.signal(signal.SIGINT, _handle_sigterm)
    # Stacks on SIGUSR1 and an uncaught-exception marker for run_multirank_pcc.sh's watchdogs.
    install_crash_diagnostics()

    _print_config()

    if not ttnn.distributed_context_is_initialized():
        ttnn.init_distributed_context()
    rank = int(ttnn.distributed_context_get_rank())
    num_ranks = int(ttnn.distributed_context_get_size())
    layout = StageLayout.from_env(num_ranks)
    stage = layout.stage_of(rank)
    num_stages = layout.num_stages
    _assert_ranks_agree_on_config(rank, num_ranks)
    if os.environ.get(model_descriptor.PATH_ENV) and rank == int(os.environ.get("PREFILL_MASTER_RANK", "0")):
        model_descriptor.remove(os.environ[model_descriptor.PATH_ENV])
    _check_media_first_stage_hosts(layout)
    check_packed_forward_support(
        FORWARD_CHUNKS,
        indexer_indices=num_stages > 1 and ADAPTER.passes_indexer_indices,
        **packed_forward_capabilities(ADAPTER),
    )

    layer_split = _pipeline_split(num_stages)
    exports_kv = migration_publish_enabled() or migration_file_export_enabled()
    if exports_kv and PASS_SCHEDULE is not None and VISIT_PLAN is None:
        ADAPTER.validate_migration_placement(layer_split, layout, GLOBAL_MESH_SHAPE)
    first_layer_idx, num_my_layers = layer_split[stage]
    is_first_rank = stage == 0
    is_last_rank = stage == num_stages - 1
    kv_only_last_layer = is_last_rank and not MTP_LEVELS
    if PP_LAYER_OFFSET is not None:
        first_layer_idx += int(PP_LAYER_OFFSET)
        assert (
            first_layer_idx + num_my_layers <= MODEL_POSITIONS
        ), f"PREFILL_PP_LAYER_OFFSET={PP_LAYER_OFFSET} puts rank {rank} past layer {MODEL_POSITIONS}"
        kv_only_last_layer = kv_only_last_layer and first_layer_idx + num_my_layers == MODEL_POSITIONS
    loop_passes = None
    first_pos, num_pos = first_layer_idx, num_my_layers
    rank_visits = VISIT_PLAN.local(stage) if REVISITS else ()
    rank_slice = None
    if PASS_SCHEDULE is not None:
        rank_slice = VISIT_PLAN.rank_slice(stage) if REVISITS else PASS_SCHEDULE.rank_slice(first_pos, num_pos)
    if rank_slice is not None:
        first_layer_idx, num_my_layers, loop_passes = (
            rank_slice.first_layer,
            rank_slice.num_layers,
            rank_slice.loop_passes,
        )
    print(
        f"[pp rank {rank}/{num_ranks}] stage={stage}/{num_stages} host_rank={layout.host_rank_of(rank)} "
        f"mesh={GLOBAL_MESH_SHAPE} {_rank_layer_fields(first_pos, num_pos, rank_slice, rank_visits)} "
        f"is_first={is_first_rank} is_last={is_last_rank} "
        f"chunk_size={CHUNK_SIZE} forward_chunks={FORWARD_CHUNKS} max_seq_len={MAX_SEQ_LEN} num_users={NUM_USERS} "
        f"sp={_sp} tp={_tp} sp_axis={SP_AXIS} traced={int(USE_TRACE)}",
        flush=True,
    )

    with _runner_mesh(rank, num_ranks) as mesh_device:
        hf_config = ADAPTER.load_hf_config()
        hf_config.max_seq_len = MAX_SEQ_LEN

        params = PrefillRunParams(
            mesh_shape=GLOBAL_MESH_SHAPE,
            num_layers=num_my_layers,
            first_layer_idx=first_layer_idx,
            is_first_rank=is_first_rank,
            is_last_rank=is_last_rank,
            max_seq_len=MAX_SEQ_LEN,
            chunk_size=CHUNK_SIZE,
            num_users=NUM_USERS,
            capacity_factor=CAPACITY_FACTOR,
            num_links=2 if is_blackhole() else 1,
            gate_mode_name=_gate_mode_name,
            # is_last_rank, not True: TtPrefillTransformer asserts kv_only_last_layer -> is_last_rank, since a
            kv_only_last_layer=kv_only_last_layer,
            dflash_enabled=DFLASH_ENABLED,
            dflash_checkpoint_path=DFLASH_MODEL,
            mtp_levels=MTP_LEVELS,
            mtp_decode_levels=MTP_DECODE_LEVELS,
            forward_chunks=FORWARD_CHUNKS,
            media_max_refs=MEDIA_MAX_REFS,
            rope_offset=ROPE_OFFSET,
            weight_cache_path=ADAPTER.weight_cache_path(GLOBAL_MESH_SHAPE, sp_axis=SP_AXIS),
            tp_shard_kv=TP_SHARD_KV,
            sp_axis=SP_AXIS,
            tp_axis=TP_AXIS,
            sparse_kv_cache_format=_sparse_kv_cache_format(),
            indexer_cache_dtype=INDEXER_CACHE_DTYPE,
            use_trace=USE_TRACE,
            overlap_shared_expert_with_dispatch=os.environ.get("PREFILL_OVERLAP_SHARED_EXPERT", "1") == "1",
            loop_passes=loop_passes,
            visit_plan=VISIT_PLAN,
        )

        # Model build and compile/warm-up run under the warm-up timeout: see WARMUP_TIMEOUT_SECONDS.
        global _armed_op_timeout_seconds
        _armed_op_timeout_seconds = ttnn.device.GetOperationTimeoutSeconds(mesh_device)
        with _with_warmup_timeout(mesh_device):
            runtime = ADAPTER.build_runtime(mesh_device=mesh_device, hf_config=hf_config, params=params)
            if USE_TRACE and getattr(runtime, "capture_trace", None) is None:
                raise RuntimeError(
                    f"PREFILL_USE_TRACE=1 but runtime {type(runtime).__name__} does not implement "
                    "capture_trace(kv_caches); run with PREFILL_USE_TRACE=0."
                )
            if FORWARD_CHUNKS > 1 and hasattr(runtime, "prefill_forward") != ADAPTER.supports_packed_forward:
                raise RuntimeError(
                    f"PREFILL_FORWARD_TOKENS_BUDGET of {FORWARD_CHUNKS} chunks: adapter {ADAPTER.name!r} sets "
                    f"supports_packed_forward={ADAPTER.supports_packed_forward}, but runtime {type(runtime).__name__} "
                    f"{'implements' if hasattr(runtime, 'prefill_forward') else 'does not implement'} prefill_forward."
                )
            kv_caches = ADAPTER.allocate_kv_cache(mesh_device=mesh_device, hf_config=hf_config, params=params)
            # Every rank has built its model, and with it the cross-chip state its modules make at construction
            # (global semaphores, exchange buffers peers write by address, e.g. AttnRes's), each reset or filled by a
            # blocking write on this rank's own chips only. On a mesh several ranks drive, nothing else orders one
            # rank's construction before another rank's first op that writes into it; a late rank's reset would erase
            # what an early one already sent.
            ttnn.distributed_context_barrier()
            runtime.compile(kv_caches)

        _serve_then_release(runtime, kv_caches, mesh_device, hf_config, layout, rank, is_first_rank)
    logger.info(f"[pp rank {rank}] shutdown complete")


def _write_model_descriptor(service_id: str, ack_shm_name: str) -> None:
    path = os.environ[model_descriptor.PATH_ENV]
    doc = model_descriptor.prefill_descriptor(
        model_id=ADAPTER.hf_model_path,
        max_slots=NUM_USERS,
        kv_depth=MAX_SEQ_LEN,
        num_layers=NUM_LAYERS,
        page_tokens=ttnn.TILE_SIZE,
        chunk_size=CHUNK_SIZE,
        sp_factor=_sp,
        max_chunks_per_batch=FORWARD_CHUNKS,
        num_mtp_tokens=MTP_LEVELS,
        service_id=service_id,
        ack_shm_name=ack_shm_name,
    )
    model_descriptor.write(path, doc)
    logger.info(f"[prefill] model descriptor -> {path}")


def _serve_request(
    runtime, kv_caches, mesh_device, hf_config, layout: StageLayout, rank: int, is_first_rank: bool
) -> None:
    stage = layout.stage_of(rank)
    num_stages = layout.num_stages
    reports = layout.is_leader(rank)
    d2d_activation_rows = FORWARD_TOKENS_BUDGET
    # The drafter partial rides beside the hidden: either as a dedicated D2D segment (multi-plane AttnRes
    # models, zero-copy) or concatenated to 2H width on single-plane models (GQA K2.7).
    dflash_separate = DFLASH_ENABLED and ADAPTER.dflash_partial_separate_plane
    d2d_activation_width = d2d_width(hf_config.hidden_size, dflash=DFLASH_ENABLED and not dflash_separate)
    # Planes on dim 1 of the D2D payload, evaluated at BOTH edges of this rank's slice: what it
    # receives and what it sends on. Read off the runtime's own config rather than recomputing the
    # split, so the socket cannot be sized for a range the model was not built with.
    d2d_in_planes = ADAPTER.pipeline_activation_planes(runtime.config.first_layer_idx)
    d2d_out_planes = ADAPTER.pipeline_activation_planes(runtime.config.first_layer_idx + runtime.config.num_layers)

    ttnn.distributed_context_barrier()

    # Metal's operation timeout (CI arms it, with tt-triage as the hook) stays on through model build and
    # compile/warm-up (raised to the warm-up timeout), where nothing waits on a request. Turn it off only now: from
    # here a rank can sit in a device op waiting for input (the stream services' socket ops), which that timer would
    # take for a hang. A chunk's compute re-arms it as TT_PREFILL_CHUNK_TIMEOUT_SECONDS (_with_hang_timeout), and the
    # deferred trace capture before the first chunk as the warm-up timeout (_capture_trace).
    if CHUNK_TIMEOUT_SECONDS:
        ttnn.device.SetOperationTimeoutSeconds(mesh_device, 0)

    h2d_service = None
    if is_first_rank:
        mesh_device.clear_loaded_sub_device_manager()

        def _open_h2d(global_spec, name: str):
            service = build_h2d_service(
                mesh_device,
                global_spec=global_spec,
                mapper_config=H2D_MAPPER_CONFIG,
                worker_cores=SYNC_WORKER_CORES,
                metadata_size_bytes=H2D_METADATA_SIZE_BYTES,
            )
            path = service.export_descriptor(name)
            logger.info(
                f"[pp rank {rank}] [h2d] descriptor service_id={name!r} -> {path}; "
                f"drive it with prefill_producer.py / the scheduler."
            )
            return service

        service_id = os.environ.get("PREFILL_H2D_SERVICE_ID", "ds_prefill")
        h2d_service = _open_h2d(
            make_h2d_spec(GLOBAL_MESH_SHAPE, FORWARD_TOKENS_BUDGET, MTP_LEVELS, SP_AXIS, FORWARD_CHUNKS), service_id
        )

    inbound, outbound = D2DBoundary(), D2DBoundary()
    socket_receivers_file = None
    recv_indices = send_indices = recv_handoff = False
    visit_io = None
    if REVISITS:
        mesh_device.clear_loaded_sub_device_manager()
        visit_io = _VisitIO(VISIT_PLAN, layout, rank, runtime, h2d_service, d2d_activation_rows, d2d_activation_width)
        ttnn.distributed_context_barrier()
    elif num_stages > 1:
        recv_indices = getattr(runtime, "receives_indexer_indices", False)
        send_indices = getattr(runtime, "forwards_indexer_indices", False)
        check_packed_forward_support(
            FORWARD_CHUNKS,
            indexer_indices=recv_indices or send_indices,
            **packed_forward_capabilities(ADAPTER),
        )
        dflash_tail = ()
        if dflash_separate:
            dflash_spec = activation_global_spec(d2d_activation_rows, hf_config.hidden_size, 1)
            dflash_tail = ((dflash_spec, D2D_MAPPER_CONFIG),)
        idx_tail = ()
        if recv_indices or send_indices:
            idx_spec = indexer_indices_global_spec(runtime.indexer_indices_shape(), (_sp, _tp))
            idx_tail = ((idx_spec, INDEX_MAPPER_CONFIG),)
        # GLM-5.4 loop handoff (pass 1 -> pass 2): KVPE rows + the top-k sets ride after the activation.
        recv_handoff = getattr(runtime, "receives_loop_handoff", False)
        send_handoff = getattr(runtime, "sends_loop_handoff", False)
        handoff_tail = tuple(runtime.loop_handoff_segments()) if recv_handoff or send_handoff else ()
        assert not (
            handoff_tail and FORWARD_CHUNKS > 1
        ), "the GLM-5.4 loop handoff is sent per chunk: one chunk per forward"
        mesh_device.clear_loaded_sub_device_manager()
        inbound.activation, outbound.activation = build_d2d_pipeline_endpoints(
            mesh_device,
            layout,
            rank,
            d2d_activation_rows,
            d2d_activation_width,
            d2d_in_planes,
            d2d_out_planes,
            # A packed forward's lookahead segment holds one block per chunk.
            extra_specs=mtp_id_segment_specs(
                GLOBAL_MESH_SHAPE, FORWARD_TOKENS_BUDGET, MTP_LEVELS, SP_AXIS, forward_chunks=FORWARD_CHUNKS
            ),
            inbound_tail=(dflash_tail if dflash_separate else ())
            + (idx_tail if recv_indices else ())
            + (handoff_tail if recv_handoff else ()),
            outbound_tail=(dflash_tail if dflash_separate else ())
            + (idx_tail if send_indices else ())
            + (handoff_tail if send_handoff else ()),
        )
        ttnn.distributed_context_barrier()

    service_id = os.environ.get("PREFILL_H2D_SERVICE_ID", "ds_prefill")
    ack_shm_name = scheduler_shm_name(service_id)
    master_rank = int(os.environ.get("PREFILL_MASTER_RANK", "0"))
    if not layout.is_leader(master_rank):
        raise ValueError(f"PREFILL_MASTER_RANK={master_rank} must be the first rank of its stage")
    master_stage = layout.stage_of(master_rank)
    if HYBRID_PAGE_POOL_V2:
        # Published even on a single rank, so the engine always finds the file.
        boundaries = [inbound.channels()] if inbound.channels() else []
        socket_receivers_file = export_d2d_pipeline_descriptor(boundaries, rank, service_id, master_rank)
    router = None
    d2h_service = None
    layer_ack_service = None
    producer = None

    def _unlink_stale_shm(name: str) -> None:
        path = f"/dev/shm/{name.lstrip('/')}"
        if os.path.exists(path):
            logger.warning(f"[migration] removing stale shm {path} from a prior run")
            os.remove(path)

    # The layer-ack channel goes up before the migration table is published: the source-side dgen
    # worker attaches to it during its pipeline bring-up and only then issues the KV-manager connect
    # that the migration layer needs before it can report WORKER_READY to wait_ready() below.
    use_d2h = os.environ.get("PREFILL_LAYER_ACK_D2H", "0") == "1"
    if use_d2h and REVISITS:
        raise RuntimeError("PREFILL_LAYER_ACK_D2H=1 does not support a visit plan: its records interleave chunks")
    if use_d2h and getattr(runtime, "set_d2h_ack_service", None) is None:
        raise RuntimeError(
            f"PREFILL_LAYER_ACK_D2H=1 but runtime {type(runtime).__name__} does not implement "
            "set_d2h_ack_service(service); it reports layer completion through set_layer_completion_sink "
            "only, so run with PREFILL_LAYER_ACK_D2H=0."
        )

    from ttnn._experimental.layer_completion import LayerCompletionQueue, LayerCompletionRouter

    ring_base = os.environ.get("PREFILL_LAYER_COMPLETION_RING", "/tt_prefill_layer_completion_ring")
    ring_shm_name = f"{ring_base}_{stage}"
    # Record layout (layer_completion_layout.py); the migration block below uses layer space.
    layer_split = _pipeline_split(num_stages)
    first_layer_idx, num_my_layers = layer_split[stage]
    extra_layers = runtime.layer_ack_layers(0, 0)[0] if getattr(runtime, "layer_ack_layers", None) else 0
    ack_layout = layer_completion_layout(
        layer_split,
        stage,
        extra_layers=extra_layers,
        pass_schedule=PASS_SCHEDULE,
        visit_plan=VISIT_PLAN,
    )
    # Target layers acknowledge all chunks per layer. DFlash then acknowledges all draft layers per chunk.
    open_chunks = FORWARD_CHUNKS if ADAPTER.supports_packed_forward else 1
    if reports:
        _unlink_stale_shm(ring_shm_name)
        if stage == master_stage:
            _unlink_stale_shm(ack_shm_name)
        router = LayerCompletionRouter(
            rank=rank,
            world_size=layout.num_ranks,
            master_rank=master_rank,
            participant_ranks=layout.leader_ranks(),
            ring_shm_name=ring_shm_name,
            scheduler_shm_name=ack_shm_name if stage == master_stage else "",
            completions_per_chunk=ack_layout.completions_per_chunk,
            teardown_timeout_ms=30000,
        )
        if use_d2h:
            fifo_size_bytes = _layer_ack_fifo_bytes(ack_layout.rank_record_count, runtime.config.use_trace)
            d2h_service = ttnn.D2HStreamService(
                mesh_device,
                global_spec=None,
                fifo_size_bytes=fifo_size_bytes,
                worker_cores=SYNC_WORKER_CORES,
                metadata_size_bytes=_layer_ack_record_bytes(runtime.config.is_first_rank),
                metadata_ring=True,
            )
            # The D2H record is the chunk's metadata {slot_id, actual_start, actual_end}; LayerAckService labels it
            # and detects a dropped record from it.
            layer_ack_service = ttnn.LayerAckService(
                d2h_service,
                ring_shm_name,
                first_record=ack_layout.rank_first_record,
                record_count=ack_layout.rank_record_count,
                layer_ids=ack_layout.rank_layer_ids,
                open_chunks=open_chunks,
            )
            if runtime.config.use_trace:
                runtime.set_d2h_ack_service(d2h_service)
            else:
                layer_ack_service.start()
            producer = _attach_media_failure_sink(
                runtime, lambda: LayerCompletionQueue.connect(ring_shm_name, connect_timeout_ms=30000)
            )
            source_desc = "D2H device records"
        else:
            # Host-callback transport (PREFILL_LAYER_ACK_D2H=0).
            if getattr(runtime, "set_layer_completion_sink", None) is None:
                raise RuntimeError(
                    f"runtime {type(runtime).__name__} does not implement set_layer_completion_sink(sink), "
                    "which the layer-ack path requires at every rank count "
                    "(see docs/ADDING_A_PREFILL_MODEL.md)."
                )
            producer = LayerCompletionQueue.connect(ring_shm_name, connect_timeout_ms=30000)
            sink = LayerCompletionRingWriter(producer, is_shutdown=lambda: _shutdown)
            runtime.set_layer_completion_sink(sink)
            source_desc = "host on_layer_complete callback"
    elif use_d2h:
        # A stage's other hosts run the same model code, so only the leader reports the stage's layers. With D2H acks
        # they still build the same D2H service and ack records, so both hosts of the shared mesh allocate the same
        # lockstep buffers and capture the same ops (an asymmetric allocation shifts every later address on one host
        # and deadlocks the cross-host collectives). Their records go to a private local ring that a thread empties.
        mirror_name = f"{ring_shm_name}_mirror_r{rank}"
        _unlink_stale_shm(mirror_name)
        mirror_queue = LayerCompletionQueue.create(mirror_name, completions_per_chunk=ack_layout.completions_per_chunk)
        fifo_size_bytes = _layer_ack_fifo_bytes(ack_layout.rank_record_count, runtime.config.use_trace)
        d2h_service = ttnn.D2HStreamService(
            mesh_device,
            global_spec=None,
            fifo_size_bytes=fifo_size_bytes,
            worker_cores=SYNC_WORKER_CORES,
            metadata_size_bytes=_layer_ack_record_bytes(runtime.config.is_first_rank),
            metadata_ring=True,
        )
        layer_ack_service = ttnn.LayerAckService(
            d2h_service,
            mirror_name,
            first_record=ack_layout.rank_first_record,
            record_count=ack_layout.rank_record_count,
            layer_ids=ack_layout.rank_layer_ids,
            open_chunks=open_chunks,
        )
        if runtime.config.use_trace:
            runtime.set_d2h_ack_service(d2h_service)
        else:
            layer_ack_service.start()

        def _discard_mirror_records():
            while not _shutdown:
                if mirror_queue.try_pop() is None:
                    time.sleep(0.001)

        threading.Thread(target=_discard_mirror_records, name="d2h-ack-mirror-drain", daemon=True).start()
        source_desc = "D2H records mirrored and discarded (non-leader host of a multi-host stage)"
    else:
        # A stage's other hosts run the same model code, so only the leader reports the stage's layers.
        if getattr(runtime, "set_layer_completion_sink", None) is not None:
            runtime.set_layer_completion_sink(NullLayerCompletionSink())
        source_desc = "none (non-leader host of a multi-host stage)"
    logger.info(
        f"[migration] layer-completion routing up: "
        f"rank={rank}/{layout.num_ranks} stage={stage}/{num_stages} master_stage={master_stage} "
        f"ring={ring_shm_name} source={source_desc} "
        + (f"(owns scheduler shm {ack_shm_name})" if stage == master_stage else "(subordinate -> master)")
    )

    if not builds_kv_chunk_table(
        PASS_SCHEDULE,
        migration_requested=migration_publish_enabled() or migration_file_export_enabled(),
    ):
        logger.info(f"[migration] rank {rank}: looped model, no KV chunk table")
        migration_endpoint = None
    else:
        migration_endpoint = setup_kv_chunk_table(
            runtime,
            kv_caches,
            mesh_device,
            GLOBAL_MESH_SHAPE,
            rank=rank,
            num_ranks=layout.num_ranks,
            stage_layout=layout,
            # The table's layer space, from 0. Under PREFILL_PP_LAYER_OFFSET no table is built (setup_kv_chunk_table).
            first_layer_idx=first_layer_idx,
            num_my_layers=num_my_layers,
        )

    traced = not REVISITS and bool(getattr(runtime, "capture_trace", None)) and runtime.config.use_trace

    _claim_input = getattr(runtime, "claim_persistent_input", None) if traced else None
    _claim_overhang = getattr(runtime, "claim_persistent_overhang", None) if traced and NUM_MTP_TOKENS else None
    tokens = _claim_input() if _claim_input is not None else None
    sockets = SocketBuffers(
        # Keyed on the runtime having the claim protocol, not on what it claimed: a claiming runtime
        # never frees the metadata message, so a drain-allocated one would outlive the capture and be
        # live across the replay.
        metadata=(
            _make_socket_metadata_buffer(
                mesh_device, H2D_METADATA_SIZE_BYTES if is_first_rank else D2D_METADATA_SIZE_BYTES
            )
            if _claim_input is not None
            else None
        ),
        tokens=tokens,
        overhang=_claim_overhang() if _claim_overhang is not None else None,
        extras=(
            runtime.claim_persistent_extras(inbound.activation.get_backing_tensors()[1:])
            if traced
            and inbound.activation is not None
            and len(inbound.activation.get_backing_tensors()) > 1
            and hasattr(runtime, "claim_persistent_extras")
            else None
        ),
        send_record=(
            _make_socket_metadata_buffer(mesh_device, D2D_METADATA_SIZE_BYTES)
            if traced and _sends_host_record(is_first_rank) and outbound.activation is not None
            else None
        ),
        # A traced packed first rank's media-free chunk record (_ack_metadata), allocated before the capture.
        ack_record=(
            _make_socket_metadata_buffer(mesh_device, CHUNK_METADATA_SIZE_BYTES)
            if traced and MEDIA_MAX_REFS and is_first_rank and FORWARD_CHUNKS > 1
            else None
        ),
    )
    logger.info(
        f"[pp rank {rank}] input destination = "
        + ("runtime traced input (persistent, no per-chunk copy)" if sockets.tokens is not None else "per-chunk alloc")
    )

    def _capture_trace() -> None:
        # Runs after the first record was drained into the persistent buffers, which is safe: capture_trace()
        # only reads _trace_input (via _forward_traced) and _forward_send_warmup works on its own
        # send_warmup_inputs() tensors. The writers are _prepare_trace(), back in compile(), and prefill_chunk().
        if outbound.activation is not None:
            _forward_send_warmup(runtime, outbound, rank, send_indices)
        # The capture's warm forwards and collectives are device work like compile()'s, so they run under the warm-up
        # timeout; the send warm-up above and the socket-op captures below wait on peer stages and stay outside it.
        with _with_warmup_timeout(mesh_device):
            runtime.capture_trace(kv_caches)
        # DRAM headroom per bank once caches, weights and the trace are resident: compared across ranks at the
        # same num_users, it shows which stage limits the slot count. print, as the ranks may log at ERROR.
        dram = ttnn.get_memory_view(mesh_device, ttnn.BufferType.DRAM)
        mib = 1 << 20
        print(
            f"[pp rank {rank}/{layout.num_ranks}] DRAM after trace capture, num_users={NUM_USERS}: "
            f"free {dram.total_bytes_free_per_bank / mib:.1f} MiB/bank, "
            f"largest free block {dram.largest_contiguous_bytes_free_per_bank / mib:.1f} MiB/bank, "
            f"bank {dram.total_bytes_per_bank / mib:.1f} MiB",
            flush=True,
        )
        _capture_socket_ops(
            sockets,
            mesh_device,
            runtime,
            rank,
            h2d_service=h2d_service,
            d2d_in=inbound.activation,
            d2d_out=outbound.activation,
            send_indices=send_indices,
        )
        if DFLASH_ENABLED and FORWARD_CHUNKS > 1:
            trace = ttnn.get_memory_view(mesh_device, ttnn.BufferType.TRACE)
            print(
                f"[pp rank {rank}/{layout.num_ranks}] packed DFlash trace after socket capture: "
                f"{trace.total_bytes_free_per_bank * trace.num_banks / mib:.1f} MiB free, "
                f"{trace.largest_contiguous_bytes_free_per_bank * trace.num_banks / mib:.1f} MiB contiguous, "
                f"{_TRACE_REGION_SIZE / mib:.1f} MiB configured",
                flush=True,
            )
        if use_d2h and layer_ack_service is not None:
            n_warm = getattr(runtime, "warmup_ack_count", lambda: 0)()
            for _ in range(n_warm):
                d2h_service.read_metadata()
            if n_warm:
                logger.info(f"[migration] drained {n_warm} D2H warm-up ack records from the trace capture")
            layer_ack_service.start()

    if rank == master_rank and os.environ.get(model_descriptor.PATH_ENV):
        _write_model_descriptor(service_id, ack_shm_name)

    logger.info(f"[pp rank {rank}] setup complete, entering request loop")

    hang_detector = arm_hang_detector(
        mesh_device,
        rank,
        h2d=h2d_service,
        d2d_in=inbound.activation,
        d2d_out=outbound.activation,
        d2h=d2h_service,
        acks_per_chunk=ack_layout.rank_record_count,
        # What _capture_trace will do before the first real chunk.
        sends_warmup=traced and hasattr(runtime, "send_warmup_inputs"),
        warmup_acks=getattr(runtime, "warmup_ack_count", lambda: 0)(),
        layers=f"{first_layer_idx}-{first_layer_idx + num_my_layers - 1}",
    )
    try:
        extents = run_request_loop(
            runtime,
            kv_caches,
            stage,
            num_stages,
            d2d_rows=d2d_activation_rows,
            d2d_width=d2d_activation_width,
            outbound_planes=d2d_out_planes,
            h2d_service=h2d_service,
            inbound=inbound,
            outbound=outbound,
            d2h_service=d2h_service,
            layer_ack_service=layer_ack_service,
            before_first_chunk=_capture_trace if traced else None,
            sockets=sockets,
            recv_indices=recv_indices,
            send_indices=send_indices,
            recv_handoff=recv_handoff,
            recv_dflash_partial=dflash_separate and not is_first_rank,
            hang_detector=hang_detector,
            visit_io=visit_io,
        )
    finally:
        if hang_detector is not None:
            hang_detector.stop()
        import gc

        sockets.release_traces()
        if visit_io is not None:
            visit_io.close()
            visit_io = None
        if layer_ack_service is not None:
            layer_ack_service.stop()
            layer_ack_service = None
        socket_receivers_file = h2d_service = inbound = outbound = d2h_service = None
        gc.collect()
        if producer is not None:
            producer.shutdown()
        if router is not None:
            router.stop()

    # Stop the local router before scanning so a long read cannot delay its shutdown sentinel.
    if output_check.enabled() and runtime.config.is_last_rank:
        kv = kv_caches.kvpe
        num_cache_layers = kv.storage.shape[0] // runtime.config.cache_num_users
        output_check.check_output_finite(
            rank,
            kv,
            mesh_device,
            layer=num_cache_layers - 1,
            num_layers=num_cache_layers,
            host_rows=layout.host_rows(rank, GLOBAL_MESH_SHAPE[0]),
            slot_extents=extents,
            chunk_size=CHUNK_SIZE,
            sp_axis=SP_AXIS,
            tp_axis=TP_AXIS,
        )


if __name__ == "__main__":
    try:
        import resource

        _, hard = resource.getrlimit(resource.RLIMIT_NPROC)
        resource.setrlimit(resource.RLIMIT_NPROC, (hard, hard))
    except (OSError, ValueError) as e:
        logger.warning(f"[prefill] could not raise RLIMIT_NPROC to the hard limit: {e}")

    main()
