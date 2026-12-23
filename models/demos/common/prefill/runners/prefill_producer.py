#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.


import argparse
import functools
import json
import math
import os
import queue
import random
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import torch
from loguru import logger

import ttnn
from models.demos.common.prefill.adapter import selected_adapter, validate_manifest_model
from models.demos.common.prefill.chunk_layout import pack_forward_tokens, rotate_chunk_tokens
from models.demos.common.prefill.media.stub_keys import stub_media_key
from models.demos.common.prefill.prefill_chunk import (
    SHUTDOWN_WORD,
    MediaRef,
    PrefillChunk,
    check_packed_forward_support,
    metadata_size_bytes,
    pack_forward_metadata,
    packed_forward_capabilities,
    pad_chunks,
    sentinel_metadata,
    validate_media_refs,
)
from models.demos.common.prefill.runners.continuous_batch import ChunkPush, ContinuousBatch
from models.demos.common.prefill.runners.kv_error_bars import KvErrorBars
from models.demos.common.prefill.runners.layer_completion_ring_reader import (
    chunk_key,
    connect_layer_completion_channel,
    start_layer_completion_drain,
    wait_for_layer_completions,
)
from models.demos.common.prefill.runners.migration import (
    _host_tag_int,
    is_per_host_storage,
    migration_table_path,
    rank_scoped_device_map_path,
)
from models.demos.common.prefill.runners.runner_utils import (
    MTP_PAD_TOKEN_ID,
    h2d_row_len,
    install_crash_diagnostics,
    load_trace_token_ids,
    num_mtp_tokens,
    resolve_trace_dir,
)
from models.demos.common.prefill.runners.stage_layout import has_multi_host_stage, host_name_of_tag
from models.demos.deepseek_v3_d_p.tt.mla.utils import mtp_lookahead_positions
from models.demos.deepseek_v3_d_p.utils.chunk_config import prefill_chunk_tokens


def _apply_manifest_env(manifest_path: str) -> dict:
    import yaml

    with open(manifest_path) as f:
        manifest = yaml.safe_load(f) or {}

    validate_manifest_model(manifest)

    def sd(key, val):
        if val is not None:
            os.environ.setdefault(key, str(val))

    def sd_bool(key, val):
        if val is not None:
            os.environ.setdefault(key, "1" if val else "0")

    for key, val in (manifest.get("env") or {}).items():
        sd(key, val)

    model = manifest.get("model") or {}
    sd("PREFILL_MODEL", model.get("variant"))
    sd("PREFILL_NUM_LAYERS", model.get("num_layers"))
    sd("PREFILL_MAX_SEQ_LEN", model.get("max_seq_len"))
    sd("PREFILL_CHUNK_SIZE", model.get("chunk_size"))
    sd("PREFILL_FORWARD_TOKENS_BUDGET", model.get("forward_tokens_budget"))

    transport = manifest.get("transport") or {}
    sd("PREFILL_SP", transport.get("sp"))
    sd("PREFILL_TP", transport.get("tp"))
    sd("PREFILL_H2D_SERVICE_ID", transport.get("h2d_service_id"))
    sd("PREFILL_H2D_CONNECT_TIMEOUT", transport.get("connect_timeout_s"))

    workload = manifest.get("workload") or {}
    sd("PREFILL_NUM_USERS", workload.get("num_users"))
    sd("PREFILL_PRODUCER_CHUNKS", workload.get("chunks"))
    sd("PREFILL_PRODUCER_MAX_REQUESTS", workload.get("max_requests"))
    sd("PREFILL_PRODUCER_DURATION_S", workload.get("duration_s"))
    sd("PREFILL_PRODUCER_INTERLEAVE", workload.get("interleave"))
    sd("PREFILL_PRODUCER_P_GAP", workload.get("p_gap"))
    sd("PREFILL_PRODUCER_P_BURST", workload.get("p_burst"))
    sd("PREFILL_PRODUCER_MID_END_PROB", workload.get("mid_end_prob"))
    sd("PREFILL_PRODUCER_MULTI_TURN_PROB", workload.get("multi_turn_prob"))
    sd("PREFILL_PRODUCER_SEED", workload.get("seed"))
    sd_bool("PREFILL_PRODUCER_CHECK_PCC", workload.get("check_pcc"))
    sd("PREFILL_TRACE_DIR", workload.get("trace_dir"))
    slot_prompts = workload.get("slot_prompts")
    if slot_prompts is not None:
        sd("PREFILL_PRODUCER_SLOT_TRACES", slot_prompts if isinstance(slot_prompts, str) else ",".join(slot_prompts))
    gap_ms = workload.get("gap_ms")
    if gap_ms is not None:
        sd("PREFILL_PRODUCER_GAP_MS", gap_ms if isinstance(gap_ms, str) else ",".join(str(x) for x in gap_ms))

    logger.info(f"[producer] applied manifest {manifest_path}")
    return manifest


def _parse_media(spec: str) -> list:
    """PREFILL_PRODUCER_MEDIA "start:num_tokens,...": images sorted by position, not overlapping, within
    PREFILL_MAX_SEQ_LEN."""
    media = []
    for item in filter(None, spec.split(",")):
        start, sep, n = item.partition(":")
        assert (
            sep and start.isdigit() and n.isdigit() and int(n) > 0
        ), f"PREFILL_PRODUCER_MEDIA item {item!r}: want start:num_tokens with num_tokens > 0"
        media.append((int(start), int(n)))
    for (s0, n0), (s1, _) in zip(media, media[1:]):
        assert s1 >= s0 + n0, f"PREFILL_PRODUCER_MEDIA={spec!r}: images must be sorted and not overlap"
    assert (
        not media or sum(media[-1]) <= MAX_SEQ_LEN
    ), f"PREFILL_PRODUCER_MEDIA={spec!r}: the last image ends past PREFILL_MAX_SEQ_LEN={MAX_SEQ_LEN}"
    return media


def _load_env_config(check_budget: bool = True) -> None:
    global SP_FACTOR, CHUNK_SIZE, MAX_SEQ_LEN, NUM_LAYERS, ADAPTER, NUM_ACK_LAYERS, MTP_LEVELS
    global MTP_DECODE_LEVELS, FORWARD_CHUNKS, H2D_METADATA_SIZE_BYTES, MEDIA_MAX_REFS, MEDIA, PASS_SCHEDULE
    # The host payload is one row per SP chip, in SP order, whichever mesh axis SP runs on; the
    # runner's H2D mapper places the rows, so the producer needs only the factor.
    SP_FACTOR = int(os.environ.get("PREFILL_SP", 8))
    CHUNK_SIZE = prefill_chunk_tokens()
    # Tokens per forward, a multiple of the chunk size; must match the runner's.
    forward_tokens_budget = int(os.environ.get("PREFILL_FORWARD_TOKENS_BUDGET", CHUNK_SIZE))
    assert not check_budget or (
        forward_tokens_budget >= CHUNK_SIZE and forward_tokens_budget % CHUNK_SIZE == 0
    ), f"PREFILL_FORWARD_TOKENS_BUDGET={forward_tokens_budget} must be a multiple of PREFILL_CHUNK_SIZE={CHUNK_SIZE}"
    FORWARD_CHUNKS = max(forward_tokens_budget // CHUNK_SIZE, 1)
    MAX_SEQ_LEN = int(os.environ.get("PREFILL_MAX_SEQ_LEN", CHUNK_SIZE * 16))
    # Must match the runner's. PREFILL_PRODUCER_MEDIA="start:num_tokens,..." places synthetic images at those prompt
    # positions of every request; the runner reads them from the metadata as the engine would send them.
    MEDIA_MAX_REFS = int(os.environ.get("PREFILL_MEDIA_MAX_REFS", 0))
    assert MEDIA_MAX_REFS >= 0, f"PREFILL_MEDIA_MAX_REFS={MEDIA_MAX_REFS} must be >= 0"
    H2D_METADATA_SIZE_BYTES = metadata_size_bytes(FORWARD_CHUNKS, MEDIA_MAX_REFS)
    MEDIA = _parse_media(os.environ.get("PREFILL_PRODUCER_MEDIA", ""))
    assert not MEDIA or MEDIA_MAX_REFS, "PREFILL_PRODUCER_MEDIA needs PREFILL_MEDIA_MAX_REFS > 0"
    # Every chunk of a forward may sit at the same positions (one per slot), so size K for the busiest window.
    most = max(
        (sum(s < e - 1 + CHUNK_SIZE and s + n > e - 1 for s, n in MEDIA) for e in (s + n for s, n in MEDIA)), default=0
    )
    assert FORWARD_CHUNKS * most <= MEDIA_MAX_REFS, (
        f"PREFILL_PRODUCER_MEDIA: a chunk can overlap {most} images, so a forward of {FORWARD_CHUNKS} chunks needs "
        f"PREFILL_MEDIA_MAX_REFS >= {FORWARD_CHUNKS * most}, not {MEDIA_MAX_REFS}"
    )
    MTP_LEVELS = int(os.environ.get("PREFILL_MTP_LEVELS", 0))
    # Decode's level count: the levels past MTP_LEVELS are table aliases of level 0's rows, acked with it.
    MTP_DECODE_LEVELS = int(os.environ.get("PREFILL_MTP_DECODE_LEVELS", MTP_LEVELS))
    if not check_budget and not os.environ.get("PREFILL_MODEL"):
        # Importing payload helpers does not launch a producer. main() applies the manifest first.
        ADAPTER = PASS_SCHEDULE = None
        NUM_LAYERS = NUM_ACK_LAYERS = 0
        return
    ADAPTER = selected_adapter()
    # Default from the adapter's own depth (see prefill_runner.py's MODEL_CFG.NUM_LAYERS
    # pattern) rather than a literal -- a hardcoded default silently under-covers any model
    # deeper than that literal when a manifest omits PREFILL_NUM_LAYERS.
    # A looped model (GLM-5.4) counts layer PASSES, as the runner does (prefill_runner.MODEL_POSITIONS).
    PASS_SCHEDULE = ADAPTER.pipeline_schedule()
    model_depth = len(PASS_SCHEDULE) if PASS_SCHEDULE is not None else ADAPTER.model_config.NUM_LAYERS
    NUM_LAYERS = int(os.environ.get("PREFILL_NUM_LAYERS", model_depth))
    NUM_ACK_LAYERS = NUM_LAYERS


# At import the manifest may still set the chunk size; the entry points reload and check after applying it.
_load_env_config(check_budget=False)


def _media_refs(chunks, prompt_lens) -> list:
    """A ref for each image (MEDIA) a chunk overlaps, if its request holds the image: like the engine's admit, an
    image must end before the prompt's last position. ``prompt_lens`` lists the non-empty chunks' prompt lengths."""
    return [
        MediaRef(k, start, start + n, stub_media_key(n, i))
        for k, (c, prompt_len) in enumerate(zip(chunks, prompt_lens))
        for i, (start, n) in enumerate(MEDIA)
        if start + n < prompt_len and start < c.actual_end and start + n > c.actual_start
    ]


def _pack_metadata(chunks, refs=()) -> bytes:
    validate_media_refs(refs, chunks)
    return pack_forward_metadata(chunks, FORWARD_CHUNKS, refs, MEDIA_MAX_REFS)


def _push(service, expect_bytes: int, tokens, mtp_tokens, metadata: bytes) -> None:
    payload = tokens if mtp_tokens is None else np.concatenate([tokens, mtp_tokens], axis=-1)
    assert payload.nbytes == expect_bytes, f"payload {payload.nbytes}B != service-expected {expect_bytes}B"
    service.forward_to_tensor_bytes(payload, metadata=metadata)


def _to_host_array(rows) -> "np.ndarray":
    return rows.to(torch.uint32).contiguous().numpy()


def _pool_slice(pool, start: int, count: int, actual_isl=None):
    ids = list(pool[start : start + count])
    ids = ids + [1] * (count - len(ids))
    if actual_isl is not None:
        ids = [MTP_PAD_TOKEN_ID if start + i >= actual_isl else v for i, v in enumerate(ids)]
    return ids


def _chunk_slice(pool, actual_start: int, actual_isl=None):
    return _pool_slice(pool, actual_start, CHUNK_SIZE, actual_isl)


def _h2d_rows(tokens, actual_start: int = 0):
    # Same host-side reshuffle as the engine's H2D prefill connector: a chunk starting mid-slab (multi-turn
    # resume) is rotated so each SP chip receives the tokens the KV writer places on it (identity when the
    # start is chunk-aligned).
    sp = SP_FACTOR
    stride = h2d_row_len(CHUNK_SIZE, sp)
    assert len(tokens) == CHUNK_SIZE, f"expected {CHUNK_SIZE} tokens, got {len(tokens)}"
    tokens = rotate_chunk_tokens(list(tokens), actual_start, sp)
    return _to_host_array(torch.tensor(tokens, dtype=torch.int64).view(sp, 1, stride))


def _h2d_forward_rows(chunks, starts):
    """``[sp, 1, FORWARD_CHUNKS * CHUNK_SIZE / sp]`` rows of one packed forward: chip c gets slice c of every
    chunk's rotated tokens, in chunk order (pack_forward_tokens). One chunk gives _h2d_rows."""
    sp = SP_FACTOR
    assert all(len(t) == CHUNK_SIZE for t in chunks), f"every chunk is {CHUNK_SIZE} tokens"
    tokens = pack_forward_tokens(chunks, starts, sp)
    return _to_host_array(torch.tensor(tokens, dtype=torch.int64).view(sp, 1, len(tokens) // sp))


def _forward_payload(pushes: list, pool_of) -> tuple:
    """(token rows, MTP rows, metadata) of one forward of ``pushes`` (at most FORWARD_CHUNKS chunks; the rest are
    empty chunks). ``pool_of(slot_id)`` is that slot's token pool."""
    if FORWARD_CHUNKS == 1:
        (p,) = pushes
        pool = pool_of(p.slot_id)
        chunks = [PrefillChunk(p.slot_id, p.actual_start, p.actual_end)]
        return (
            _h2d_rows(_chunk_slice(pool, p.actual_start, p.actual_isl), p.actual_start),
            _mtp_rows(pool, p.actual_start, p.actual_isl, actual_end=p.actual_end),
            _pack_metadata(chunks, _media_refs(chunks, [p.actual_isl])),
        )
    pushes = _partial_runs_last(pushes)
    chunks = pad_chunks([PrefillChunk(p.slot_id, p.actual_start, p.actual_end) for p in pushes], FORWARD_CHUNKS)
    tokens = [_chunk_slice(pool_of(p.slot_id), p.actual_start, p.actual_isl) for p in pushes]
    tokens += [[1] * CHUNK_SIZE] * (FORWARD_CHUNKS - len(pushes))
    rows = _h2d_forward_rows(tokens, [c.actual_start for c in chunks])
    refs = _media_refs(chunks, [p.actual_isl for p in pushes])
    return rows, _forward_mtp_rows(pushes, pool_of), _pack_metadata(chunks, refs)


def _partial_runs_last(pushes: list) -> list:
    """``pushes`` with the slot runs that end in a partial chunk after the others. Trailing padding shortens the dispatch loop on models that use packed_real_rows. Whole runs
    move, so each slot's chunks stay one run in order (validate_chunks); only a run's last chunk can be partial."""
    runs = []
    for p in pushes:
        if runs and runs[-1][-1].slot_id == p.slot_id:
            runs[-1].append(p)
        else:
            runs.append([p])
    runs.sort(key=lambda run: run[-1].actual_end - run[-1].actual_start < CHUNK_SIZE)
    return [p for run in runs for p in run]


def _forward_mtp_rows(pushes: list, pool_of):
    """``[sp, 1, FORWARD_CHUNKS * num_mtp_tokens]`` lookahead ids of a packed forward, sent after every chunk's ids:
    chunk k's block (_mtp_rows) at ``k * num_mtp_tokens``, an empty chunk's all MTP_PAD_TOKEN_ID. None without MTP."""
    n_mtp = num_mtp_tokens(MTP_LEVELS)
    if not n_mtp:
        return None
    sp = SP_FACTOR
    blocks = [_mtp_rows(pool_of(p.slot_id), p.actual_start, p.actual_isl, actual_end=p.actual_end) for p in pushes]
    blocks += [np.full((sp, 1, n_mtp), MTP_PAD_TOKEN_ID, dtype=np.uint32)] * (FORWARD_CHUNKS - len(pushes))
    return np.concatenate(blocks, axis=-1)


def _shutdown_payload() -> tuple:
    """(token rows, MTP rows, metadata) of the SHUTDOWN sentinel: every metadata word is SHUTDOWN_WORD."""
    rows = _h2d_forward_rows([[1] * CHUNK_SIZE] * FORWARD_CHUNKS, [0] * FORWARD_CHUNKS)
    mtp = _mtp_rows([], 0)
    if mtp is not None:
        mtp = np.concatenate([mtp] * FORWARD_CHUNKS, axis=-1)  # one block per chunk position
    return rows, mtp, sentinel_metadata(SHUTDOWN_WORD, FORWARD_CHUNKS, MEDIA_MAX_REFS)


def _mtp_rows(pool, actual_start: int, actual_isl=None, actual_end=None):
    """``[sp, 1, num_mtp_tokens]`` lookahead ids sent after each chip's chunk ids: the ``MTP_LEVELS`` ids after the
    chip's last position, then pad; a split chip whose second run lies at or past ``actual_end`` takes the next
    chip's first ids."""
    n_mtp = num_mtp_tokens(MTP_LEVELS)
    if not n_mtp:
        return None
    sp = SP_FACTOR
    stride = h2d_row_len(CHUNK_SIZE, sp)
    actual_end = actual_start + CHUNK_SIZE if actual_end is None else actual_end
    slots = mtp_lookahead_positions(actual_start, sp, stride, actual_end, MTP_LEVELS)
    align_pad = [MTP_PAD_TOKEN_ID] * (n_mtp - MTP_LEVELS)
    rows = [_pool_slice(pool, chip_slots[0], MTP_LEVELS, actual_isl) + align_pad for chip_slots in slots]
    return _to_host_array(torch.tensor(rows, dtype=torch.int64).unsqueeze(1))


def _require_shared_table_path(world_size: int) -> None:
    if world_size <= 1:
        return
    table_path = os.path.abspath(migration_table_path())
    if is_per_host_storage(table_path):
        logger.error(
            f"[producer] KV chunk table {table_path!r} is on per-host storage; multi-rank "
            f"(world_size={world_size}) validators on other hosts cannot read rank 0's table. Point it at "
            "shared/NFS storage (e.g. /data/...)."
        )
        sys.exit(1)


def _read_kv_chunk_table(timeout_s: int):
    table_path = migration_table_path()
    deadline = time.perf_counter() + timeout_s
    while not os.path.exists(table_path):
        if time.perf_counter() > deadline:
            logger.warning(f"[producer] KV chunk table {table_path} not found after {timeout_s}s; skipping table read.")
            return None
        time.sleep(0.1)

    import_from_protobuf_file = getattr(ttnn.experimental.disaggregation, "import_from_protobuf_file", None)
    if import_from_protobuf_file is None:
        logger.error("[producer] ttnn import_from_protobuf_file missing — rebuild ttnn; skipping table read.")
        return None

    table = import_from_protobuf_file(table_path)
    table_cfg = table.config()
    logger.info(
        f"[producer] read KV chunk table {table_path}: entries={table.total_entries()} "
        f"num_layers={table_cfg.num_layers} num_slots={table_cfg.num_slots} "
        f"max_seq_len={table_cfg.max_sequence_length} chunk_n_tokens={table_cfg.chunk_n_tokens}"
    )
    return table


def _read_device_map(timeout_s: int, rank: int | None = None, num_ranks: int = 1) -> dict:
    import glob as _glob
    import json

    def _parse(raw: str) -> dict:
        try:
            return {tuple(int(x) for x in key.split(":")): int(unique_id) for key, unique_id in json.loads(raw).items()}
        except json.JSONDecodeError:
            parsed = {}
            for line in raw.splitlines():
                if not line.strip():
                    continue
                mesh_id, chip_id, unique_id = line.split()
                parsed[(int(mesh_id), int(chip_id))] = int(unique_id)
            return parsed

    path = os.environ.get("PREFILL_MIGRATION_DEVICE_MAP_PATH", "/tmp/prefill_kv_device_map.json")
    stem, ext = os.path.splitext(path)

    # A KV read is UMD-local: read_dram_umd only reaches chips visible to THIS process. Under
    # pipeline parallelism every rank exports its own map, and merging them all makes the caller
    # believe it can resolve another galaxy's chips -- such a layer then clears the visibility guard
    # and dies inside the read with "no visible chip with ASIC unique_id".
    def _own():
        # This rank's own map: the only chips this process can actually reach. Resolve the name
        # with the same helper the runner writes it with -- at num_ranks <= 1 that is the
        # unsuffixed base path, and hardcoding the _r<rank> form here made the single-rank SC1
        # leg wait out its timeout for a file nothing ever writes.
        own = rank_scoped_device_map_path(path, rank, num_ranks)
        return [own] if os.path.exists(own) else []

    def _any():
        return ([path] if os.path.exists(path) else []) + sorted(_glob.glob(f"{stem}_r*{ext}"))

    # Waiting on _any() under pipeline parallelism is a race, not a fallback: the ranks write to a
    # shared path at different times, so a rank whose own map is not out yet would see a PEER's and
    # stop waiting immediately, picking up exactly the cross-galaxy map the rank-scoping exists to
    # avoid. Wait for our own, or for nothing.
    _wanted = _own if rank is not None else _any

    deadline = time.perf_counter() + timeout_s
    files = _wanted()
    while not files:
        if time.perf_counter() > deadline:
            if rank is not None and _any():
                logger.warning(
                    f"[producer] rank {rank}'s own device map {stem}_r{rank}{ext} never appeared, though "
                    f"other ranks' maps are present. Not merging them -- they describe chips this "
                    f"process cannot reach. Skipping KV read."
                )
            else:
                logger.warning(
                    f"[producer] device map {path} (or {stem}_r*{ext}) not found after {timeout_s}s; skipping KV read."
                )
            return {}
        time.sleep(0.1)
        files = _wanted()

    device_map = {}
    for f_path in files:
        with open(f_path) as f:
            parsed = _parse(f.read())
        device_map.update(parsed)
        logger.info(f"[producer] read device map {f_path}: {len(parsed)} chips")
    if len(files) > 1:
        logger.info(f"[producer] merged {len(files)} device maps: {len(device_map)} chips total")
    return device_map


def _completion_layers_per_chunk(kv_table) -> int:
    """Layer completions one chunk produces across all ranks.

    NUM_ACK_LAYERS counts only what the model's own layers emit; DFlash acks the drafter's context K/V
    past the verifier's last layer, so the runner emits more. The drafter config's rows continue the model's
    layer axis, so its depth is the config's extent past NUM_LAYERS -- read off the published table, the only
    thing this device-less process and the runner both see.
    """
    base = NUM_ACK_LAYERS + MTP_DECODE_LEVELS
    if kv_table is None:
        return base
    dflash = [name for name in _config_names(kv_table) if name.startswith("dflash_")]
    if not dflash:
        return base
    return base + kv_table.config(kv_table.config_id_of(dflash[0])).num_layers - NUM_LAYERS


def _completion_layer_bound(chunk_layers: int) -> int:
    """Global ack-layer axis per chunk: the model's layers plus the rows acked past them (MTP, DFlash). A looped
    model's later passes ack under ids past its layers (pass_schedule.loop_ack_id), which the axis also covers."""
    bound = NUM_LAYERS + (chunk_layers - NUM_ACK_LAYERS)
    return bound if PASS_SCHEDULE is None else max(bound, PASS_SCHEDULE.ack_id_bound)


def _decode_bfp8_chunk(raw: bytes, head_dim: int) -> torch.Tensor:
    TILE = 32
    n_tiles = head_dim // TILE
    raw_u8 = np.frombuffer(raw, dtype=np.uint8).reshape(n_tiles, 1088)

    exponents = raw_u8[:, :64].astype(np.int32).reshape(n_tiles, 4, 16)
    mantissas = raw_u8[:, 64:].reshape(n_tiles, 4, 16, 16)
    signs = (mantissas >> 7).astype(np.int32)
    magnitude = (mantissas & 0x7F).astype(np.float32)
    scale = np.exp2((exponents - 133).astype(np.float32))[..., None]
    values = np.where(signs > 0, -(magnitude * scale), magnitude * scale)

    by_face = values.reshape(n_tiles, 2, 2, 16, 16).transpose(0, 1, 3, 2, 4).reshape(n_tiles, TILE, TILE)
    decoded = by_face.transpose(1, 0, 2).reshape(TILE, n_tiles * TILE)
    return torch.from_numpy(np.ascontiguousarray(decoded))


def _decode_bfp4_chunk(raw: bytes, head_dim: int) -> torch.Tensor:
    # BFP4 index keys have the same exponent groups as BFP8. Align each sign/magnitude
    # nibble with the top four bits of a BFP8 mantissa, low nibble first.
    packed = np.frombuffer(raw, dtype=np.uint8).reshape(-1, _BFP4_TILE_BYTES)
    expanded = np.empty((len(packed), _BFP8_TILE_BYTES), dtype=np.uint8)
    expanded[:, :64] = packed[:, :64]
    expanded[:, 64::2] = packed[:, 64:] << 4
    expanded[:, 65::2] = packed[:, 64:] & 0xF0
    return _decode_bfp8_chunk(expanded.tobytes(), head_dim)


def _decode_bf16_chunk(raw: bytes, head_dim: int) -> torch.Tensor:
    TILE = 32
    n_tiles = head_dim // TILE
    u16 = np.frombuffer(raw, dtype="<u2").reshape(n_tiles, 4, 16, 16)
    f32 = (u16.astype(np.uint32) << 16).view(np.float32)
    by_face = f32.reshape(n_tiles, 2, 2, 16, 16).transpose(0, 1, 3, 2, 4).reshape(n_tiles, TILE, TILE)
    decoded = by_face.transpose(1, 0, 2).reshape(TILE, n_tiles * TILE)
    return torch.from_numpy(np.ascontiguousarray(decoded))


def _decode_row_major_chunk(raw: bytes, head_dim: int, dtype: torch.dtype) -> torch.Tensor:
    element_size = torch.empty((), dtype=dtype).element_size()
    if len(raw) % _KV_CHUNK_TOKENS != 0:
        raise ValueError(f"row-major KV chunk has {len(raw)} bytes, not a multiple of {_KV_CHUNK_TOKENS} rows")
    row_size_bytes = len(raw) // _KV_CHUNK_TOKENS
    logical_row_size_bytes = head_dim * element_size
    if row_size_bytes < logical_row_size_bytes:
        raise ValueError(f"row-major KV row has {row_size_bytes} bytes, smaller than {head_dim} x {element_size} bytes")

    rows = torch.frombuffer(bytearray(raw), dtype=torch.uint8).reshape(_KV_CHUNK_TOKENS, row_size_bytes)
    logical = rows[:, :logical_row_size_bytes].contiguous()
    return logical.view(dtype).reshape(_KV_CHUNK_TOKENS, head_dim).float()


_KV_CHUNK_TOKENS = 32
_BFP4_TILE_BYTES = 576
_BFP8_TILE_BYTES = 1088
_SCALED_FP8_LATENT_DIM = 512
_SCALED_FP8_SCALE_BLOCK = 128
_SCALED_FP8_NUM_SCALES = _SCALED_FP8_LATENT_DIM // _SCALED_FP8_SCALE_BLOCK
_SCALED_FP8_ROPE_DIM = 64
_SCALED_FP8_SCALE_OFFSET = _SCALED_FP8_LATENT_DIM
_SCALED_FP8_ROPE_OFFSET = _SCALED_FP8_SCALE_OFFSET + _SCALED_FP8_NUM_SCALES * 4
_SCALED_FP8_ROW_BYTES = _SCALED_FP8_ROPE_OFFSET + _SCALED_FP8_ROPE_DIM * 2


def _decode_scaled_fp8_kv_rows(rows: torch.Tensor, head_dim: int) -> torch.Tensor:
    if head_dim != _SCALED_FP8_LATENT_DIM + _SCALED_FP8_ROPE_DIM:
        raise ValueError(f"packed scaled-FP8 KV requires head_dim 576, got {head_dim}")

    latent = rows[:, :_SCALED_FP8_SCALE_OFFSET].contiguous().view(torch.float8_e4m3fn).float()
    scales = (
        rows[:, _SCALED_FP8_SCALE_OFFSET:_SCALED_FP8_ROPE_OFFSET]
        .contiguous()
        .view(torch.float32)
        .reshape(_KV_CHUNK_TOKENS, _SCALED_FP8_NUM_SCALES)
    )
    rope = (
        rows[:, _SCALED_FP8_ROPE_OFFSET:_SCALED_FP8_ROW_BYTES]
        .contiguous()
        .view(torch.bfloat16)
        .reshape(_KV_CHUNK_TOKENS, _SCALED_FP8_ROPE_DIM)
        .float()
    )
    latent = latent * scales.repeat_interleave(_SCALED_FP8_SCALE_BLOCK, dim=-1)
    return torch.cat((latent, rope), dim=-1)


def _decode_kv_chunk(raw: bytes, head_dim: int) -> torch.Tensor:
    if head_dim % 32 == 0 and len(raw) == (head_dim // 32) * _BFP4_TILE_BYTES:
        return _decode_bfp4_chunk(raw, head_dim)
    if head_dim % 32 == 0 and len(raw) == (head_dim // 32) * _BFP8_TILE_BYTES:
        return _decode_bfp8_chunk(raw, head_dim)

    if len(raw) % _KV_CHUNK_TOKENS != 0:
        raise ValueError(f"unsupported KV chunk size {len(raw)} for head_dim {head_dim}")
    row_size_bytes = len(raw) // _KV_CHUNK_TOKENS
    rows = torch.frombuffer(bytearray(raw), dtype=torch.uint8).reshape(_KV_CHUNK_TOKENS, row_size_bytes)
    if head_dim == 576 and _SCALED_FP8_ROW_BYTES <= row_size_bytes < 2 * head_dim:
        return _decode_scaled_fp8_kv_rows(rows, head_dim)
    fp8_fits = row_size_bytes >= head_dim
    bf16_fits = row_size_bytes >= 2 * head_dim
    if fp8_fits and not bf16_fits:
        return _decode_row_major_chunk(raw, head_dim, torch.float8_e4m3fn)
    if bf16_fits and row_size_bytes == 2 * head_dim:
        return _decode_row_major_chunk(raw, head_dim, torch.bfloat16)
    raise ValueError(f"ambiguous or unsupported row-major KV row size {row_size_bytes} bytes for head_dim {head_dim}")


def _resolve_unique_id(fabric_node_ids, device_map: dict) -> int:
    for node in fabric_node_ids:
        key = (int(node.mesh_id), int(node.chip_id))
        if key in device_map:
            return device_map[key]
    tried = [(int(n.mesh_id), int(n.chip_id)) for n in fabric_node_ids]
    raise KeyError(f"no fabric node {tried} in device map ({len(device_map)} chips; single-rank/one-galaxy only)")


@dataclass
class ProducerConfig:
    num_users: int
    chunks_min: int
    chunks_max: int
    max_requests: int
    duration_s: float
    p_gap: float
    p_burst: float
    gap_ms: tuple
    mid_chunk_end_prob: float
    seed: int
    verify: bool
    pcc_threshold: float
    # A single producer without verification (a perf-only leg) still drains every rank's layer acks, which time its
    # chunks (CHUNK_RETIRE lines), and fails unless one ack per layer per chunk arrived.
    drain_acks: bool = False
    interleave: str = "random"
    slot_lengths: dict = None
    multi_turn_prob: float = 0.0
    forward_chunks: int = 1


def _config_from_env() -> ProducerConfig:
    max_chunks = MAX_SEQ_LEN // CHUNK_SIZE
    chunk_bounds = [int(x) for x in os.environ.get("PREFILL_PRODUCER_CHUNKS", "11").split(",")]
    chunks_max = min(chunk_bounds[-1], max_chunks)
    chunks_min = min(chunk_bounds[0], chunks_max)
    gap_lo, gap_hi = (float(x) for x in os.environ.get("PREFILL_PRODUCER_GAP_MS", "200,2000").split(","))

    interleave = os.environ.get("PREFILL_PRODUCER_INTERLEAVE", "random")
    if interleave not in ("random", "round_robin"):
        raise ValueError(f"PREFILL_PRODUCER_INTERLEAVE must be 'random' or 'round_robin', got {interleave!r}")
    p_burst = float(os.environ.get("PREFILL_PRODUCER_P_BURST", "0.0"))
    check_packed_forward_support(FORWARD_CHUNKS, mtp_levels=MTP_LEVELS, **packed_forward_capabilities(ADAPTER))
    if FORWARD_CHUNKS > 1 and p_burst > 0:
        raise ValueError(
            "PREFILL_PRODUCER_P_BURST must be 0 with more than one chunk per forward (packing already bursts)"
        )

    num_users = int(os.environ.get("PREFILL_NUM_USERS", "1"))
    return ProducerConfig(
        num_users=num_users,
        chunks_min=chunks_min,
        chunks_max=chunks_max,
        max_requests=int(os.environ.get("PREFILL_PRODUCER_MAX_REQUESTS", "1")),
        duration_s=float(os.environ.get("PREFILL_PRODUCER_DURATION_S", "inf")),
        p_gap=float(os.environ.get("PREFILL_PRODUCER_P_GAP", "0.0")),
        p_burst=p_burst,
        gap_ms=(gap_lo, gap_hi),
        mid_chunk_end_prob=float(os.environ.get("PREFILL_PRODUCER_MID_END_PROB", "0.0")),
        seed=int(os.environ.get("PREFILL_PRODUCER_SEED", "1234")),
        verify=os.environ.get("PREFILL_PRODUCER_CHECK_PCC", "0") == "1",
        drain_acks=os.environ.get("PREFILL_PRODUCER_DRAIN_ACKS", "0") == "1",
        pcc_threshold=float(os.environ.get("PREFILL_STANDALONE_CHUNKED_PCC", "0.93")),
        interleave=interleave,
        multi_turn_prob=float(os.environ.get("PREFILL_PRODUCER_MULTI_TURN_PROB", "0.0")),
        slot_lengths=_slot_lengths_from_env(num_users, max_chunks),
        forward_chunks=FORWARD_CHUNKS,
    )


def _slot_lengths_from_env(num_users: int, max_chunks: int):
    """PREFILL_PRODUCER_SLOT_LENGTHS=n0,n1,...: slot s's prompts are n_s tokens (one shared trace), else None.
    Slots past the list keep random lengths."""
    spec = os.environ.get("PREFILL_PRODUCER_SLOT_LENGTHS", "").strip()
    if not spec:
        return None
    entries = spec.split(",")
    try:
        lengths = [int(e) for e in entries]
    except ValueError:
        lengths = None
    # The last chunk is padded to CHUNK_SIZE, so a prompt must fit in whole chunks: a padded chunk past
    # MAX_SEQ_LEN would reach the runner, whose validation stops the device-owning process.
    max_len = max_chunks * CHUNK_SIZE
    if len(entries) > num_users or lengths is None or not all(0 < n <= max_len for n in lengths):
        raise ValueError(
            f"PREFILL_PRODUCER_SLOT_LENGTHS={spec!r}: want at most {num_users} token counts in [1, {max_len}]"
            " (whole PREFILL_CHUNK_SIZE chunks within PREFILL_MAX_SEQ_LEN), comma-separated"
        )
    return dict(enumerate(lengths))


class _Slot:
    def __init__(self, slot_id: int):
        self.slot_id = slot_id
        self.req_id = -1
        self.target_chunks = 0
        self.next_chunk = 0
        self.actual_isl = 0
        self.prefix_len = 0
        self.turn_idx = 0

    @property
    def done(self) -> bool:
        return self.next_chunk >= self.target_chunks


class _SlotFill(NamedTuple):
    real_len: int


def _new_request(
    slot: _Slot, req_id: int, cfg: ProducerConfig, rng: random.Random, *, prefix_len: int = 0, turn_idx: int = 0
) -> None:
    slot.req_id = req_id
    slot.next_chunk = 0
    slot.prefix_len = prefix_len
    slot.turn_idx = turn_idx
    if cfg.slot_lengths is not None and slot.slot_id in cfg.slot_lengths:
        real_len = cfg.slot_lengths[slot.slot_id]
        slot.target_chunks = (real_len + CHUNK_SIZE - 1) // CHUNK_SIZE
        # The last chunk is padded, so the turn needs whole chunks of room past its prefix.
        if prefix_len + slot.target_chunks * CHUNK_SIZE > MAX_SEQ_LEN:
            prefix_len = slot.prefix_len = 0
            slot.turn_idx = 0
        slot.actual_isl = prefix_len + real_len
        return
    remaining_chunks = (MAX_SEQ_LEN - prefix_len) // CHUNK_SIZE
    chunks_max = min(cfg.chunks_max, remaining_chunks)
    chunks_min = min(cfg.chunks_min, chunks_max)
    slot.target_chunks = rng.randint(chunks_min, chunks_max)
    full_tokens = prefix_len + slot.target_chunks * CHUNK_SIZE
    if cfg.mid_chunk_end_prob > 0 and rng.random() < cfg.mid_chunk_end_prob and slot.target_chunks >= 1:
        slot.actual_isl = full_tokens - rng.randint(1, CHUNK_SIZE - 1)
    else:
        slot.actual_isl = full_tokens


@dataclass
class RunStats:
    resident: dict
    total_pushes: int
    push_ms: list
    completed: int
    wall_s: float
    total_chunks: int = 0
    valid_tokens: int = 0


class _ChunkRetireClock:
    """Producer-clock span of each chunk: the drain seeing its first layer ack to seeing its last.

    Every stamp is time.perf_counter() on this process, so chunk time and retire cadence need no cross-host clock
    and no per-chunk device sync. One CHUNK_RETIRE line per chunk feeds the summarizer; its layers= field
    (layer span @ ms after the first ack) feeds the pipeline gantt.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._pushed = {}
        self._first_ack = {}
        self._acks = {}
        self._layer_acks = {}
        self.warmup = False

    def on_push(self, key: tuple) -> None:
        with self._lock:
            self._pushed.setdefault(key, deque()).append(self.warmup)

    def on_ack(self, c, *, require_push: bool = False) -> None:
        key = chunk_key(c)
        with self._lock:
            if require_push and not self._pushed.get(key):
                raise ValueError(f"completion for an unpublished or retired chunk {key}")
            now = time.perf_counter()
            self._first_ack.setdefault(key, now)
            self._acks[key] = self._acks.get(key, 0) + 1
            self._layer_acks.setdefault(key, []).append((c.layer_start, c.layer_end, now))

    def on_retire(self, key: tuple, retire_ts: float) -> None:
        with self._lock:
            queued = self._pushed.get(key)
            warmup = queued.popleft() if queued else None
            if queued is not None and not queued:
                del self._pushed[key]
            first_ts = self._first_ack.pop(key, None)
            acks = self._acks.pop(key, 0)
            layer_acks = self._layer_acks.pop(key, [])
        if warmup is None or first_ts is None:
            logger.warning(f"[producer] CHUNK_RETIRE for unpushed chunk {key}")
            return
        slot_id, pos_start, pos_end = key
        logger.info(
            f"[producer] CHUNK_RETIRE slot={slot_id} start={pos_start} end={pos_end} first={first_ts:.6f} "
            f"retire={retire_ts:.6f} warmup={int(warmup)} acks={acks} "
            f"layers={','.join(f'{a}-{b}@{(t - first_ts) * 1000.0:.1f}' for a, b, t in layer_acks)}"
        )


class _ForwardRetireMeter:
    """Time complete forwards on the reader's clock, counting only their valid tokens."""

    def __init__(self):
        self._groups = {}
        self._first = None
        self._tokens = 0
        self._intervals = 0
        self._last = None

    def issue(self, pushes: list[ChunkPush]) -> None:
        group = {(p.slot_id, p.actual_start, p.actual_end) for p in pushes}
        for key in group:
            self._groups[key] = group

    def retire(self, key: tuple, timestamp: float) -> None:
        group = self._groups.pop(key)
        # A sibling can have retired and its slot already have been reused with
        # the same range. Only members of this particular forward count here.
        if any(self._groups.get(k) is group for k in group):
            return
        if self._first is None:
            self._first = timestamp
        else:
            self._tokens += sum(end - start for _, start, end in group)
            self._intervals += 1
        self._last = timestamp

    def sample(self) -> tuple[int, int, float] | None:
        if self._first is None or self._last <= self._first:
            return None
        return self._intervals, self._tokens, self._last - self._first


def _run_continuous(cfg, batch, pool_of, push_fn, retired, drain) -> RunStats:
    """Feed fresh trace requests through the same admission and packed payload path as live inputs."""
    start = time.perf_counter()
    stats = RunStats({}, 0, [], 0, 0.0)
    rng = random.Random(cfg.seed)
    submitted = 0
    admitted = {}
    latency_ms = []
    meter = _ForwardRetireMeter()
    before_drain = None
    deadline = start + cfg.duration_s
    last_progress = start
    while True:
        # An exhausted request still owns its slot until its last outstanding range retires.
        while not retired.empty():
            key, failed, retire_ts = retired.get_nowait()
            result = batch.retire(key, failed)
            meter.retire(key, retire_ts)
            last_progress = time.perf_counter()
            if result:
                _, entered = admitted.pop(key[0])
                elapsed = retire_ts - entered
                logger.info(
                    f"[producer] REQUEST_DONE id={result.request_id} slot={key[0]} status={result.status} "
                    f"tokens={result.length} elapsed_ms={elapsed * 1000:.3f}"
                )
                if result.status == "completed":
                    stats.completed += 1
                    latency_ms.append(elapsed * 1000)
        drain.check()
        while batch.free_slot is not None and submitted < cfg.max_requests and time.perf_counter() < deadline:
            slot = _Slot(batch.free_slot)
            _new_request(slot, submitted, cfg, rng)
            tokens = pool_of(slot.slot_id)
            if len(tokens) < slot.actual_isl:
                raise ValueError(f"slot {slot.slot_id} has too few prompt tokens")
            admitted[slot.slot_id] = (submitted, time.perf_counter())
            batch.submit(submitted, tokens[: slot.actual_isl])
            submitted += 1
        if not batch.active:
            break
        pushes = batch.issue(rng if cfg.interleave == "random" else None)
        if pushes:
            # Snapshot only while there is still another forward to submit.
            before_drain = meter.sample()
            meter.issue(pushes)
            if cfg.p_gap and rng.random() < cfg.p_gap:
                time.sleep(rng.uniform(*cfg.gap_ms) / 1000.0)
            for p in pushes:
                if p.actual_start == 0:
                    request_id, entered = admitted[p.slot_id]
                    elapsed_ms = (time.perf_counter() - entered) * 1000
                    logger.info(f"[producer] FIRST_PUSH id={request_id} slot={p.slot_id} elapsed_ms={elapsed_ms:.3f}")
            stats.push_ms.append(push_fn(pushes))
            stats.total_pushes += 1
            stats.total_chunks += len(pushes)
            stats.valid_tokens += sum(p.actual_end - p.actual_start for p in pushes)
            last_progress = time.perf_counter()
        else:
            if time.perf_counter() - last_progress > 600:
                raise TimeoutError(f"no completions for live slots {list(admitted)}")
            time.sleep(0.001)
    stats.wall_s = time.perf_counter() - start
    if before_drain and stats.completed == submitted:
        intervals, tokens, seconds = before_drain
        logger.info(
            f"[producer] PRE_DRAIN intervals={intervals} valid_tokens={tokens} "
            f"seconds={seconds:.6f} valid_tok_s={tokens / seconds:.3f}"
        )
    if latency_ms:
        logger.info(
            f"[producer] REQUEST_LATENCY_MS p95={_percentile(sorted(latency_ms), 0.95):.3f} n={len(latency_ms)}"
        )
    return stats


def run_schedule(cfg: ProducerConfig, *, push_fn, now_fn=time.perf_counter, sleep_fn=time.sleep, rng=None):
    """Push cfg's requests as forwards: ``push_fn(pushes) -> ms`` gets one forward's ChunkPush list, a single chunk
    at forward_chunks == 1. Above that, each forward takes one run of consecutive chunks per slot (round-robin or
    shuffled slot order) until it is full or no slot has chunks left; runs ending in a full chunk come first."""
    rng = rng if rng is not None else random.Random(cfg.seed)
    forward_chunks = cfg.forward_chunks
    assert forward_chunks >= 1, f"forward_chunks must be >= 1, got {forward_chunks}"
    assert forward_chunks == 1 or cfg.p_burst == 0, "p_burst must be 0 with forward_chunks > 1"
    slots = [_Slot(i) for i in range(cfg.num_users)]
    resident: dict = {}

    next_req_id = 0
    for slot in slots:
        _new_request(slot, next_req_id, cfg, rng)
        next_req_id += 1

    push_ms: list = []
    total_pushes = 0
    total_chunks = 0
    valid_tokens = 0
    completed = 0
    round_robin_cursor = -1
    start = now_fn()

    def chunk_of(slot: _Slot, ahead: int = 0) -> ChunkPush:
        chunk_idx = slot.next_chunk + ahead
        actual_start = slot.prefix_len + chunk_idx * CHUNK_SIZE
        actual_end = min(actual_start + CHUNK_SIZE, slot.actual_isl)
        return ChunkPush(slot.slot_id, chunk_idx, actual_start, actual_end, slot.actual_isl)

    def advance(slot: _Slot, push: ChunkPush) -> None:
        nonlocal completed, next_req_id
        slot.next_chunk += 1
        resident[slot.slot_id] = _SlotFill(real_len=push.actual_end)
        if slot.done:
            completed += 1
            if next_req_id < cfg.max_requests:
                prefix = (slot.actual_isl // _KV_CHUNK_TOKENS) * _KV_CHUNK_TOKENS
                if (
                    cfg.multi_turn_prob > 0
                    and prefix + CHUNK_SIZE <= MAX_SEQ_LEN
                    and rng.random() < cfg.multi_turn_prob
                ):
                    _new_request(slot, next_req_id, cfg, rng, prefix_len=prefix, turn_idx=slot.turn_idx + 1)
                    # A partial final KV stripe is replayed on the next turn. The GLM-5.4
                    # history only retains the last W rows, of which the next query needs W-1.
                    if slot.prefix_len and ADAPTER is not None and ADAPTER.name == "glm_5_4":
                        window = ADAPTER.model_config.LOOP_WINDOW_SIZE
                        if push.actual_end > window and push.actual_end - slot.prefix_len > 1:
                            raise ValueError(
                                f"GLM-5.4 cannot resume at {slot.prefix_len} after {push.actual_end} tokens "
                                "without a window snapshot. Use 32-token aligned turns."
                            )
                else:
                    _new_request(slot, next_req_id, cfg, rng)
                next_req_id += 1

    def send(runs: list) -> None:
        nonlocal total_pushes, total_chunks, valid_tokens
        pushes = [push for _, run in runs for push in run]
        push_ms.append(push_fn(pushes))
        total_pushes += 1
        total_chunks += len(pushes)
        valid_tokens += sum(p.actual_end - p.actual_start for p in pushes)
        for slot, run in runs:
            for push in run:
                advance(slot, push)

    def send_chunk(slot: _Slot) -> None:
        send([(slot, [chunk_of(slot)])])

    def packed_runs(active_slots: list) -> list:
        nonlocal round_robin_cursor
        if cfg.interleave == "round_robin":
            order = [slots[(round_robin_cursor + 1 + i) % len(slots)] for i in range(len(slots))]
            order = [s for s in order if not s.done]
        else:
            order = list(active_slots)
            rng.shuffle(order)
        # A forward can finish several requests; past max_requests the slots' initial requests stay unsent.
        order = [s for s in order if s.req_id < cfg.max_requests]
        runs = []
        filled = 0
        for slot in order:
            if filled == forward_chunks:
                break
            take = min(slot.target_chunks - slot.next_chunk, forward_chunks - filled)
            runs.append((slot, [chunk_of(slot, k) for k in range(take)]))
            filled += take
        if cfg.interleave == "round_robin":
            round_robin_cursor = runs[-1][0].slot_id
        runs.sort(key=lambda run: run[1][-1].actual_end < run[1][-1].actual_start + CHUNK_SIZE)
        return runs

    while (now_fn() - start) < cfg.duration_s and completed < cfg.max_requests:
        active_slots = [s for s in slots if not s.done]
        if not active_slots:
            break

        roll = rng.random()
        if roll < cfg.p_gap:
            sleep_fn(rng.uniform(*cfg.gap_ms) / 1000.0)
            continue

        if forward_chunks > 1:
            send(packed_runs(active_slots))
            continue

        if cfg.interleave == "round_robin":
            for _ in range(len(slots)):
                round_robin_cursor = (round_robin_cursor + 1) % len(slots)
                if not slots[round_robin_cursor].done:
                    break
            slot = slots[round_robin_cursor]
        else:
            slot = rng.choice(active_slots)

        if roll < cfg.p_gap + cfg.p_burst:
            for _ in range(rng.randint(2, 3)):
                if slot.done:
                    break
                send_chunk(slot)
        else:
            send_chunk(slot)

    return RunStats(
        resident=resident,
        total_pushes=total_pushes,
        push_ms=push_ms,
        completed=completed,
        wall_s=now_fn() - start,
        total_chunks=total_chunks,
        valid_tokens=valid_tokens,
    )


def _read_slot_kv_and_check_pcc(
    table, device_map: dict, slot_id: int, real_len: int, trace_dir, num_ranks: int | None = None, error_bars=None
):
    """Per-cache minimum PCC of one slot. ``error_bars`` (a ``KvErrorBars``) also scores each KVPE layer's halves (PCC
    and NRMSE gated) into it; only the MLA path has those bars, so any other model rejects them."""
    golden_cap = int(os.environ.get("PREFILL_PCC_GOLDEN_LEN", "0"))
    if golden_cap:
        real_len = min(real_len, golden_cap)
    if ADAPTER.name == "minimax_m3":
        check = _read_slot_kv_and_check_pcc_m3
    elif ADAPTER.name == "llama_3p1_8b":
        check = _read_slot_kv_and_check_pcc_llama
    elif ADAPTER.name == "gpt_oss_d_p":
        check = functools.partial(_read_slot_kv_and_check_pcc_gpt_oss, num_ranks=num_ranks)
    else:
        return _read_slot_kv_and_check_pcc_mla(table, device_map, slot_id, real_len, trace_dir, error_bars)
    if error_bars is not None:
        raise ValueError(f"{error_bars.path}: KV error bars are scored only on the MLA KVPE cache, not {ADAPTER.name}")
    return check(table, device_map, slot_id, real_len, trace_dir)


def _config_names(table) -> list:
    return [table.config_name(i) for i in range(table.num_configs())]


def _num_model_configs(table) -> int:
    return sum(1 for name in _config_names(table) if name.isdigit())


def _has_index_config(table) -> bool:
    """Whether config 1 is a DSA indexer key cache. Asked of the adapter, not inferred from the count:
    Kimi-K3 publishes three decimal configs (kvpe + two KDA state configs) and none is an index."""
    return _num_model_configs(table) > 1 and ADAPTER.cache_kind(1) == "index"


# A [RING,RING] seam stage spans two hosts, so each layer's KV lies on chips of both: a validator reads the chunks
# on its own host's chips and scores those positions (the other host's validator scores the rest). The table records
# the host of every chip (``chip_host_tags``, see stage_layout.collapse_to_stages), which says whose chip it is.
_MULTI_HOST_STAGES = has_multi_host_stage()


def _local_host_name(multi_host_stages: bool):
    """This process's host name as the table records it; None when no stage spans hosts (every chip is local)."""
    return host_name_of_tag(_host_tag_int()) if multi_host_stages else None


def _local_group_nodes(table, group_index, local_host):
    """A seam rank's device map can include the peer's chips. Use the same host filter for probes and reads."""
    nodes = table.get_device_group(group_index).fabric_node_ids
    return [node for node in nodes if local_host is None or table.get_host(node) == local_host]


def _read_chunks(table, device_map, config_id, layer, slot_id, positions, local_host=None) -> list:
    """Raw bytes of the chunk at each position of one layer, from a single batched read. ``local_host``: the
    table's name for this host; a chunk whose chips the table places on another host comes back as None, and
    every chunk on this host is read (a failing read raises)."""
    locs = [table.lookup(layer, pos, slot_id, config_id) for pos in positions]
    unique_ids = {}
    for loc in locs:
        if loc.device_group_index in unique_ids:
            continue
        nodes = _local_group_nodes(table, loc.device_group_index, local_host)
        unique_ids[loc.device_group_index] = _resolve_unique_id(nodes, device_map) if nodes else None
    present = [loc for loc in locs if unique_ids[loc.device_group_index] is not None]
    sizes = [loc.size_bytes for loc in present]
    blob = (
        memoryview(
            ttnn.experimental.disaggregation.read_dram_umd_batch(
                [unique_ids[loc.device_group_index] for loc in present], [loc.noc_addr for loc in present], sizes
            )
        )
        if present
        else memoryview(b"")
    )
    chunks, offset = [], 0
    for loc in locs:
        if unique_ids[loc.device_group_index] is None:
            chunks.append(None)
            continue
        chunks.append(blob[offset : offset + loc.size_bytes])
        offset += loc.size_bytes
    return chunks


def _prefetched(items, load):
    """Yield (item, load(item)) with the next item's load already running. The batched DRAM read
    releases the GIL, so one layer's read overlaps the previous layer's decode and PCC."""
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(load, items[0]) if items else None
        for i, item in enumerate(items):
            loaded = pending.result()
            pending = pool.submit(load, items[i + 1]) if i + 1 < len(items) else None
            yield item, loaded


def _read_kv_slice_masked(table, device_map, config_id, layer, slot_id, read_len, head_dim, decode, *, start=0):
    """Rows of one cache slice and a bool mask of the rows this process could read. Rows on another host's chips
    are NaN placeholders with ``available`` False; availability comes from the read path, never from the data."""
    from models.demos.minimax_m3.tt.attention.kv_cache import NUM_CONTIGUOUS_TOKENS_IN_DRAM_BANK

    positions = range(start, read_len, NUM_CONTIGUOUS_TOKENS_IN_DRAM_BANK)
    raws = _read_chunks(
        table, device_map, config_id, layer, slot_id, positions, local_host=_local_host_name(_MULTI_HOST_STAGES)
    )
    rows = [None if raw is None else decode(raw, head_dim) for raw in raws]
    available = torch.tensor([r is not None for r in rows]).repeat_interleave(NUM_CONTIGUOUS_TOKENS_IN_DRAM_BANK)
    dtype = next((r.dtype for r in rows if r is not None), torch.float32)
    rows = [
        torch.full((NUM_CONTIGUOUS_TOKENS_IN_DRAM_BANK, head_dim), float("nan"), dtype=dtype) if r is None else r
        for r in rows
    ]
    return torch.cat(rows, dim=0)[: read_len - start], available[: read_len - start]


def _read_kv_slice(table, device_map, config_id, layer, slot_id, read_len, head_dim, decode, *, start=0):
    """Rows of one cache slice, all of which must be readable from this host's chips. A two-host stage has rows
    that are not; callers that can score a subset use _read_kv_slice_masked."""
    rows, available = _read_kv_slice_masked(
        table, device_map, config_id, layer, slot_id, read_len, head_dim, decode, start=start
    )
    if not bool(available.all()):
        raise RuntimeError(
            f"_read_kv_slice: config {config_id} layer {layer} slot {slot_id}: "
            f"{int((~available).sum())} of {available.numel()} rows lie on another host's chips; "
            "use _read_kv_slice_masked to score the rows this host can read"
        )
    return rows


def _visible_mask(device_rows: torch.Tensor, available: torch.Tensor, what: str) -> torch.Tensor:
    """The rows to score: those ``available`` (read from this host's chips, see _read_kv_slice_masked). A host that
    scores no row has not validated its share, and a NaN in a row that was read is corrupt data; both raise
    instead of passing an empty or NaN-dropping comparison."""
    if not bool(available.any()):
        raise RuntimeError(f"{what}: none of the {available.numel()} rows lie on this host's chips, nothing to score")
    bad = torch.isnan(device_rows[available].float()).any(dim=-1)
    if bool(bad.any()):
        raise RuntimeError(f"{what}: {int(bad.sum())} of the {int(available.sum())} rows read from the device are NaN")
    if not bool(available.all()):
        logger.info(
            f"[producer]   {what}: scoring the {int(available.sum())}/{available.numel()} rows on this host's chips"
        )
    return available


def _visible_rows(device_rows: torch.Tensor, available: torch.Tensor, golden: torch.Tensor, what: str):
    """Drop the rows a seam-stage validator could not read from both sides."""
    mask = _visible_mask(device_rows, available, what)
    return device_rows[mask], golden[mask]


def _golden_pe_as_device(golden_pe, layout: str):
    if layout == "interleaved":
        return golden_pe
    if layout != "half_split":
        raise ValueError(f"unknown golden pe layout {layout!r} (expected 'half_split' or 'interleaved')")
    pe_dim = golden_pe.shape[-1]
    return torch.stack([golden_pe[:, : pe_dim // 2], golden_pe[:, pe_dim // 2 :]], dim=-1).reshape(-1, pe_dim)


def _kvpe_pcc_vs_golden(golden, device_kv, kv_lora: int, golden_pe_layout: str = "half_split"):
    from tt_py_test_utils_common.utils_for_testing import comp_pcc

    _, pcc_nope = comp_pcc(golden[:, :kv_lora], device_kv[:, :kv_lora])
    _, pcc_pe = comp_pcc(_golden_pe_as_device(golden[:, kv_lora:], golden_pe_layout), device_kv[:, kv_lora:])
    return pcc_nope, pcc_pe


def _mtp_golden_source(trunk_trace_dir):
    spec = os.environ.get("PREFILL_MTP_TRACE_DIR", "").strip()
    mtp_dir = resolve_trace_dir(spec) if spec else trunk_trace_dir
    return (
        mtp_dir,
        os.environ.get("PREFILL_MTP_GOLDEN_PE_LAYOUT", "").strip() or "half_split",
        os.environ.get("PREFILL_MTP_GOLDEN_INDEX_ROPE_LAYOUT", "").strip() or "half_split",
    )


def _check_mtp_kv_slots(
    table, device_map: dict, slot_id: int, window, read_end: int, head_dim: int, kv_lora: int, trace_dir
):
    first_pos, skip_rows, cmp_len, golden_offset = window
    span = f"[{first_pos + skip_rows},{first_pos + skip_rows + cmp_len})"
    from models.demos.deepseek_v3_d_p.tt.runners.prefill_kv_validation import _load_golden_kv_post, kvpe_golden_present

    declared = table.config(0).num_layers
    assert declared == NUM_LAYERS + MTP_DECODE_LEVELS, (
        f"PREFILL_MTP_DECODE_LEVELS={MTP_DECODE_LEVELS} but config 0 declares {declared} layers, not "
        f"{NUM_LAYERS}+{MTP_DECODE_LEVELS}. The runner sized its KV cache / migration stage without the MTP "
        f"tail, so every slot but 0 addresses the wrong region."
    )
    # Decode levels past the computed ones share level 0's cache, so their rows must be its addresses.
    for k in range(MTP_LEVELS, MTP_DECODE_LEVELS):
        for pos in range(first_pos, read_end, table.config(0).chunk_n_tokens):
            alias, source = table.lookup(NUM_LAYERS + k, pos, slot_id), table.lookup(NUM_LAYERS, pos, slot_id)
            assert (alias.noc_addr, alias.size_bytes, alias.device_group_index) == (
                source.noc_addr,
                source.size_bytes,
                source.device_group_index,
            ), f"MTP decode level {k} (layer {NUM_LAYERS + k}) is not an alias of level 0's row at position {pos}"
    if MTP_DECODE_LEVELS > MTP_LEVELS:
        logger.info(
            f"[producer] slot {slot_id} MTP: decode levels {MTP_LEVELS}..{MTP_DECODE_LEVELS - 1} alias level 0's rows"
        )
    per_level = []
    for k in range(MTP_LEVELS):
        layer = NUM_LAYERS + k
        loc0 = table.lookup(layer, 0, slot_id)
        try:
            _resolve_unique_id(table.get_device_group(loc0.device_group_index).fabric_node_ids, device_map)
        except KeyError:
            continue
        kv, available = _read_kv_slice_masked(
            table, device_map, 0, layer, slot_id, read_end, head_dim, _decode_kv_chunk, start=first_pos
        )
        kv, available = kv[skip_rows : skip_rows + cmp_len], available[skip_rows : skip_rows + cmp_len]
        # A two-host stage: the rows on the other host's chips belong to its validator.
        local_kv = kv[_visible_mask(kv, available, f"MTP level {k} KV (layer {layer})")]
        assert torch.isfinite(local_kv).all(), f"MTP level {k} KV (layer {layer}) has non-finite entries"
        assert local_kv.abs().max() > 0, (
            f"MTP level {k} KV slot (layer {layer}) is all zeros over {span}: the level never "
            f"wrote it (cache slot never reached, or the level did not run)."
        )
        logger.info(f"[producer] slot {slot_id} MTP level {k} (layer {layer:>2}) KV max|.|={local_kv.abs().max():.4f}")
        per_level.append((k, kv, available))
    for i in range(len(per_level)):
        for j in range(i + 1, len(per_level)):
            (a, ka, avail_a), (b, kb, avail_b) = per_level[i], per_level[j]
            both = avail_a & avail_b
            assert not both.any() or not torch.equal(ka[both], kb[both]), (
                f"MTP levels {a} and {b} wrote IDENTICAL KV over {span}: they are sharing one "
                f"cache slot (level k must write slot NUM_LAYERS+k)."
            )
    logger.info(
        f"[producer] slot {slot_id} MTP: {len(per_level)}/{MTP_LEVELS} local level slots written and "
        f"pairwise distinct"
    )
    # Decode reads its later levels through their own rows, so read them that way too: they must return
    # level 0's KV bit for bit, which is what the golden scores below.
    level0 = next(((kv, available) for k, kv, available in per_level if k == 0), None)
    if level0 is not None and MTP_DECODE_LEVELS > MTP_LEVELS:
        for k in range(MTP_LEVELS, MTP_DECODE_LEVELS):
            layer = NUM_LAYERS + k
            level0_kv, on_host = level0
            alias_kv, alias_available = _read_kv_slice_masked(
                table, device_map, 0, layer, slot_id, read_end, head_dim, _decode_kv_chunk, start=first_pos
            )
            alias_kv, alias_available = (
                alias_kv[skip_rows : skip_rows + cmp_len],
                alias_available[skip_rows : skip_rows + cmp_len],
            )
            assert torch.equal(alias_available, on_host) and torch.equal(alias_kv[on_host], level0_kv[on_host]), (
                f"MTP decode level {k} (layer {layer}) reads back different KV than level 0's row over {span}, "
                f"though the table gives both the same addresses: something wrote that memory between the reads."
            )
        logger.info(
            f"[producer] slot {slot_id} MTP: decode levels {MTP_LEVELS}..{MTP_DECODE_LEVELS - 1} read back "
            f"through their own rows bit-identical to level 0's KV over {span}"
        )

    if not per_level:
        return None

    golden_dir, pe_layout, _ = _mtp_golden_source(trace_dir)
    missing = [NUM_LAYERS + k for k, _, _ in per_level if not kvpe_golden_present(golden_dir, NUM_LAYERS + k)]
    if missing:
        logger.info(
            f"[producer] slot {slot_id} MTP: golden KV comparison SKIPPED -- {golden_dir} carries no "
            f"kv_post_transform for layer(s) {missing}. The plumbing checks above are the only MTP gate; "
            f"MTP numerics are covered by tests/mtp_prefill/."
        )
        return None
    logger.info(f"[producer] slot {slot_id} MTP: golden KV from {golden_dir} (pe columns: {pe_layout})")

    from tt_py_test_utils_common.utils_for_testing import comp_pcc

    rejected = "half_split" if pe_layout == "interleaved" else "interleaved"
    min_pcc = 1.0
    for k, kv, available in per_level:
        layer = NUM_LAYERS + k
        golden = _load_golden_kv_post(golden_dir, layer, cmp_len, start=golden_offset)
        kv, golden = _visible_rows(kv, available, golden, f"MTP level {k} (layer {layer}) KV")
        pcc_nope, pcc_pe = _kvpe_pcc_vs_golden(golden, kv, kv_lora, pe_layout)
        min_pcc = min(min_pcc, pcc_nope, pcc_pe)
        _, pe_rejected = comp_pcc(_golden_pe_as_device(golden[:, kv_lora:], rejected), kv[:, kv_lora:])
        logger.info(
            f"[producer] slot {slot_id} MTP level {k} (layer {layer:>2}) KV PCC: "
            f"nope={pcc_nope:.5f} pe={pcc_pe:.5f} (pe as {rejected}: {pe_rejected:.5f})"
        )
    logger.info(
        f"[producer] slot {slot_id} MTP KV PCC over {span} across {len(per_level)}/{MTP_LEVELS} "
        f"levels -> {min_pcc:.6f}"
    )
    return min_pcc


def _read_slot_kv_and_check_pcc_gpt_oss(
    table, device_map: dict, slot_id: int, real_len: int, trace_dir, num_ranks: int | None = None
):
    from pathlib import Path

    from safetensors import safe_open

    from models.demos.gpt_oss_d_p.tt.attention.kv_cache import NUM_CONTIGUOUS_TOKENS_IN_DRAM_BANK
    from models.demos.gpt_oss_d_p.tt.runners.acceptance import validate_kv_for_pcc
    from tt_py_test_utils_common.utils_for_testing import comp_pcc

    mc = ADAPTER.model_config
    n_kv, head_dim = mc.NUM_KEY_VALUE_HEADS, mc.HEAD_DIM
    rotary_dim = getattr(mc, "ROTARY_DIM", head_dim)
    half = rotary_dim // 2
    perm = list(range(head_dim))
    for m in range(rotary_dim):
        perm[m] = half * (m % 2) + (m // 2)
    perm = torch.tensor(perm, dtype=torch.long)

    read_len = ((real_len + NUM_CONTIGUOUS_TOKENS_IN_DRAM_BANK - 1) // NUM_CONTIGUOUS_TOKENS_IN_DRAM_BANK) * (
        NUM_CONTIGUOUS_TOKENS_IN_DRAM_BANK
    )
    kv_dir = Path(trace_dir) / "kv_cache"
    mins = {"k": 1.0, "v": 1.0}
    checked = 0
    for layer in range(NUM_LAYERS):
        loc0 = table.lookup(layer, 0, slot_id, 0)
        try:
            _resolve_unique_id(table.get_device_group(loc0.device_group_index).fabric_node_ids, device_map)
        except KeyError:
            continue
        checked += 1
        dev_k = torch.stack(
            [
                _read_kv_slice(table, device_map, h, layer, slot_id, read_len, head_dim, _decode_bfp8_chunk)
                for h in range(n_kv)
            ],
            dim=0,
        )[:, :real_len]
        dev_v = torch.stack(
            [
                _read_kv_slice(table, device_map, n_kv + h, layer, slot_id, read_len, head_dim, _decode_bfp8_chunk)
                for h in range(n_kv)
            ],
            dim=0,
        )[:, :real_len]

        with safe_open(str(kv_dir / f"layer_{layer}.safetensors"), framework="pt") as h:
            g_k = h.get_tensor(f"key_cache_layer_{layer}").float()[0, :, :real_len, :][..., perm]
            g_v = h.get_tensor(f"value_cache_layer_{layer}").float()[0, :, :real_len, :]

        validate_kv_for_pcc(g_k, dev_k)
        validate_kv_for_pcc(g_v, dev_v)
        pcc_k = float(comp_pcc(g_k, dev_k, 0.0)[1])
        pcc_v = float(comp_pcc(g_v, dev_v, 0.0)[1])
        mins["k"], mins["v"] = min(mins["k"], pcc_k), min(mins["v"], pcc_v)
        logger.info(f"  layer {layer:>2}: K={pcc_k:.5f} V={pcc_v:.5f}")

    min_pcc = min(mins.values())
    logger.info(
        f"[producer] slot {slot_id} GPT-OSS KV PCC over [0,{real_len}) across {checked}/{NUM_LAYERS} local layers -> "
        f"K={mins['k']:.5f} V={mins['v']:.5f} (min {min_pcc:.6f})"
    )
    if checked == 0:
        raise RuntimeError(f"slot {slot_id}: no local layers resolved against the device map (nothing verified)")
    # A single rank holds every layer, so a layer missing from its device map is a broken map, not another rank's.
    if num_ranks == 1 and checked != NUM_LAYERS:
        raise RuntimeError(f"slot {slot_id}: only {checked}/{NUM_LAYERS} layers resolved against the device map")
    return mins


def _read_llama_kv_slice(table, device_map, config_id, layer, slot_id, read_len, head_dim):
    rows = []
    expected_bytes = (head_dim // 32) * _BFP8_TILE_BYTES
    for position in range(0, read_len, _KV_CHUNK_TOKENS):
        location = table.lookup(layer, position, slot_id, config_id)
        nodes = table.get_device_group(location.device_group_index).fabric_node_ids
        if len(nodes) != 1 or location.size_bytes != expected_bytes:
            raise ValueError(
                f"invalid Llama GQA page ownership or size: config={config_id}, " f"layer={layer}, position={position}"
            )
        unique_id = _resolve_unique_id(nodes, device_map)
        raw = ttnn.experimental.disaggregation.read_dram_umd(unique_id, location.noc_addr, location.size_bytes)
        if len(raw) != location.size_bytes:
            raise ValueError(f"incomplete KV page read: expected {location.size_bytes} bytes, got {len(raw)}")
        rows.append(_decode_bfp8_chunk(raw, head_dim))
    return torch.cat(rows, dim=0)[:read_len]


def _read_slot_kv_and_check_pcc_llama(table, device_map: dict, slot_id: int, real_len: int, trace_dir):
    """Read every Llama layer/head from the published table and compare against its HF trace."""
    from pathlib import Path

    from safetensors import safe_open

    from tt_py_test_utils_common.utils_for_testing import comp_pcc

    mc = ADAPTER.model_config
    n_kv, head_dim = mc.NUM_KEY_VALUE_HEADS, mc.HEAD_DIM
    if real_len <= 0 or (NUM_LAYERS, n_kv, head_dim) != (32, 8, 128):
        raise ValueError(
            "Llama GQA verification requires a nonempty prefix, 32 layers, 8 KV heads and head dimension 128"
        )

    expected_names = [f"{kind}_h{head}" for kind in ("k", "v") for head in range(n_kv)]
    if _config_names(table) != expected_names:
        raise ValueError(f"Llama GQA table requires config order {expected_names}")
    expected_bytes = (head_dim // 32) * _BFP8_TILE_BYTES
    for config_id in range(2 * n_kv):
        config = table.config(config_id)
        geometry = (config.num_layers, config.num_slots, config.chunk_n_tokens, config.chunk_size_bytes)
        if geometry != (NUM_LAYERS, 2, _KV_CHUNK_TOKENS, expected_bytes):
            raise ValueError(f"Llama GQA config {config_id} has unsupported layer/slot/page geometry")
        if not 0 <= slot_id < config.num_slots or real_len > config.max_sequence_length:
            raise ValueError(f"Llama GQA request exceeds config {config_id} slot or sequence capacity")

    from models.demos.common.prefill.runners.trace_utils import golden_key_frame

    # HF uses a half split; Meta goldens already have the device's adjacent-pair order.
    key_frame = golden_key_frame(trace_dir)
    half = head_dim // 2
    perm = torch.tensor([half * (index % 2) + index // 2 for index in range(head_dim)], dtype=torch.long)
    read_len = math.ceil(real_len / _KV_CHUNK_TOKENS) * _KV_CHUNK_TOKENS
    kv_dir = Path(trace_dir) / "kv_cache"
    mins = {"k": 1.0, "v": 1.0}
    for layer in range(NUM_LAYERS):
        dev_k = torch.stack(
            [_read_llama_kv_slice(table, device_map, head, layer, slot_id, read_len, head_dim) for head in range(n_kv)],
            dim=0,
        )[:, :real_len]
        dev_v = torch.stack(
            [
                _read_llama_kv_slice(table, device_map, n_kv + head, layer, slot_id, read_len, head_dim)
                for head in range(n_kv)
            ],
            dim=0,
        )[:, :real_len]

        with safe_open(str(kv_dir / f"layer_{layer}.safetensors"), framework="pt") as handle:
            golden = [
                handle.get_slice(f"{kind}_cache_layer_{layer}")[:, :, :real_len, :].float() for kind in ("key", "value")
            ]
        for tensor in golden:
            if (
                tensor.ndim != 4
                or tuple(tensor.shape[:2]) != (1, n_kv)
                or tensor.shape[2] < real_len
                or tensor.shape[3] != head_dim
            ):
                raise ValueError(f"layer {layer}: golden GQA cache must have shape [1,{n_kv},>={real_len},{head_dim}]")
        g_k = golden[0][0, :, :real_len, :]
        if key_frame == "hf":
            g_k = g_k[..., perm]
        g_v = golden[1][0, :, :real_len, :]
        if any(not torch.isfinite(tensor).all() for tensor in (g_k, g_v, dev_k, dev_v)):
            raise ValueError(f"layer {layer}: GQA cache comparison contains nonfinite values")
        pcc_k = float(comp_pcc(g_k, dev_k, 0.0)[1])
        pcc_v = float(comp_pcc(g_v, dev_v, 0.0)[1])
        if not math.isfinite(pcc_k) or not math.isfinite(pcc_v):
            raise ValueError(f"layer {layer}: GQA cache comparison produced nonfinite PCC")
        mins["k"], mins["v"] = min(mins["k"], pcc_k), min(mins["v"], pcc_v)
        logger.info(f"  layer {layer:>2}: K={pcc_k:.5f} V={pcc_v:.5f}")

    logger.info(
        f"[producer] slot {slot_id} Llama KV PCC over [0,{real_len}) across {NUM_LAYERS}/{NUM_LAYERS} layers -> "
        f"K={mins['k']:.5f} V={mins['v']:.5f} (min {min(mins.values()):.6f})"
    )
    return mins


def _read_slot_kv_and_check_pcc_m3(table, device_map: dict, slot_id: int, real_len: int, trace_dir):
    from pathlib import Path

    from safetensors import safe_open

    from models.demos.minimax_m3.tt.attention.kv_cache import NUM_CONTIGUOUS_TOKENS_IN_DRAM_BANK
    from models.demos.minimax_m3.tt.runners.prefill_kv_validation import _hf_to_meta_rotary_perm
    from tt_py_test_utils_common.utils_for_testing import comp_pcc

    mc = ADAPTER.model_config
    n_kv, head_dim, rotary_dim = mc.NUM_KEY_VALUE_HEADS, mc.HEAD_DIM, mc.ROTARY_DIM
    perm = _hf_to_meta_rotary_perm(head_dim, rotary_dim)
    ik_cfg = 2 * n_kv
    ik_bf16 = table.config(ik_cfg).chunk_size_bytes == (head_dim // 32) * 2048
    ik_decode = _decode_bf16_chunk if ik_bf16 else _decode_bfp8_chunk

    read_len = ((real_len + NUM_CONTIGUOUS_TOKENS_IN_DRAM_BANK - 1) // NUM_CONTIGUOUS_TOKENS_IN_DRAM_BANK) * (
        NUM_CONTIGUOUS_TOKENS_IN_DRAM_BANK
    )
    kv_dir = Path(trace_dir) / "kv_cache"
    mins = {"k": 1.0, "v": 1.0, "index_k": 1.0}
    checked = 0
    ik_checked = 0
    for layer in range(NUM_LAYERS):
        loc0 = table.lookup(layer, 0, slot_id, 0)
        try:
            _resolve_unique_id(table.get_device_group(loc0.device_group_index).fabric_node_ids, device_map)
        except KeyError:
            continue
        checked += 1
        dev_k = torch.stack(
            [
                _read_kv_slice(table, device_map, h, layer, slot_id, read_len, head_dim, _decode_bfp8_chunk)
                for h in range(n_kv)
            ],
            dim=0,
        )[:, :real_len]
        dev_v = torch.stack(
            [
                _read_kv_slice(table, device_map, n_kv + h, layer, slot_id, read_len, head_dim, _decode_bfp8_chunk)
                for h in range(n_kv)
            ],
            dim=0,
        )[:, :real_len]

        with safe_open(str(kv_dir / f"layer_{layer}.safetensors"), framework="pt") as h:
            keys = set(h.keys())
            g_k = h.get_tensor(f"key_cache_layer_{layer}").float()[0, :, :real_len, :][..., perm]
            g_v = h.get_tensor(f"value_cache_layer_{layer}").float()[0, :, :real_len, :]
            has_ik = f"index_k_cache_layer_{layer}" in keys
            g_ik = (
                h.get_tensor(f"index_k_cache_layer_{layer}").float()[0, 0, :real_len, :][..., perm] if has_ik else None
            )

        pcc_k = float(comp_pcc(g_k, dev_k, 0.0)[1])
        pcc_v = float(comp_pcc(g_v, dev_v, 0.0)[1])
        mins["k"], mins["v"] = min(mins["k"], pcc_k), min(mins["v"], pcc_v)
        line = f"  layer {layer:>2}: K={pcc_k:.5f} V={pcc_v:.5f}"
        if has_ik:
            dev_ik = _read_kv_slice(table, device_map, ik_cfg, layer, slot_id, read_len, head_dim, ik_decode)[:real_len]
            pcc_ik = float(comp_pcc(g_ik, dev_ik, 0.0)[1])
            mins["index_k"] = min(mins["index_k"], pcc_ik)
            ik_checked += 1
            line += f" index_k={pcc_ik:.5f}"
        logger.info(line)

    min_pcc = min(mins.values())
    logger.info(
        f"[producer] slot {slot_id} M3 KV PCC over [0,{real_len}) across {checked}/{NUM_LAYERS} local layers -> "
        f"K={mins['k']:.5f} V={mins['v']:.5f} index_k={mins['index_k']:.5f} (min {min_pcc:.6f})"
    )
    if checked == 0:
        raise RuntimeError(f"slot {slot_id}: no local layers resolved against the device map (nothing verified)")
    if not ik_checked:
        del mins["index_k"]
    return mins


def _full_indexer_layer_indices(num_layers: int):
    from models.demos.deepseek_v3_d_p.tt.mla.indexer import indexer_layer_is_reused

    hf_config = ADAPTER.load_hf_config()
    if not getattr(hf_config, "indexer_types", None):
        return None
    return [layer for layer in range(num_layers) if not indexer_layer_is_reused(hf_config, layer)]


def _resolve_pcc_window(trace_dir, real_len: int, tokens_per_block: int) -> tuple:
    from models.demos.common.prefill.runners.runner_utils import load_trace_golden_span

    tail_window = int(os.environ.get("PREFILL_PCC_TAIL_WINDOW", "0"))
    win_start = int(os.environ.get("PREFILL_PCC_WINDOW_START", "0"))
    win_end = int(os.environ.get("PREFILL_PCC_WINDOW_END", "0"))
    if (win_end or tail_window) and "PREFILL_PCC_GOLDEN_OFFSET" not in os.environ:
        raise ValueError(
            "a PCC window is set (PREFILL_PCC_WINDOW_END or PREFILL_PCC_TAIL_WINDOW) but "
            "PREFILL_PCC_GOLDEN_OFFSET is not; set it to the golden row the window starts at "
            "(0 is valid and must be passed explicitly)."
        )
    golden_offset = int(os.environ.get("PREFILL_PCC_GOLDEN_OFFSET", "0"))
    if win_end:
        for name, value in (("PREFILL_PCC_WINDOW_START", win_start), ("PREFILL_PCC_WINDOW_END", win_end)):
            if value % tokens_per_block:
                raise ValueError(f"{name}={value} must be a multiple of {tokens_per_block} (the DRAM block)")
        return win_start, 0, min(win_end, real_len) - win_start, golden_offset
    if tail_window:
        cmp_len = min(tail_window, real_len)
        first_pos = ((real_len - cmp_len) // tokens_per_block) * tokens_per_block
        return first_pos, (real_len - cmp_len) - first_pos, cmp_len, golden_offset

    gold_start, gold_end = load_trace_golden_span(trace_dir)
    if not gold_start:
        return 0, 0, min(gold_end, real_len), golden_offset
    if os.environ.get("PREFILL_PCC_GOLDEN_LEN"):
        raise ValueError(
            f"PREFILL_PCC_GOLDEN_LEN caps the compare at a length, but {trace_dir} is a windowed "
            f"golden covering positions [{gold_start},{gold_end}); a length means nothing against it. "
            f"Drop the cap, or state the window with PREFILL_PCC_WINDOW_START/END + "
            f"PREFILL_PCC_GOLDEN_OFFSET."
        )
    if real_len <= gold_start:
        raise ValueError(
            f"{trace_dir} covers positions [{gold_start},{gold_end}) but this slot holds only "
            f"{real_len}; the prompt never reaches the captured window. Push the full prompt the "
            f"trace was captured from, or point PREFILL_TRACE_DIR at a golden that starts at 0."
        )
    first_pos = (gold_start // tokens_per_block) * tokens_per_block
    return first_pos, gold_start - first_pos, min(gold_end, real_len) - gold_start, 0


def _read_slot_kv_and_check_pcc_mla(table, device_map: dict, slot_id: int, real_len: int, trace_dir, error_bars=None):
    from models.demos.deepseek_v3_d_p.tt.mla.indexer import rotate_index_keys
    from models.demos.deepseek_v3_d_p.tt.runners.prefill_kv_validation import (
        _load_golden_index_k,
        _load_golden_kv_post,
        index_golden_present,
        kvpe_golden_present,
    )
    from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import NUM_CONTIGUOUS_TOKENS_IN_DRAM_BANK
    from models.demos.deepseek_v3_d_p.utils.kv_sharing import kv_source
    from models.demos.deepseek_v3_d_p.utils.test_utils import cache_half_pccs, cache_halves
    from tt_py_test_utils_common.utils_for_testing import comp_pcc

    # The pe half needs re-basing only if the model rotates it. The adapter's own declaration wins:
    # `cache_half_pccs` names a second case (a natively interleaved indexer RoPE) where the answer
    # is False with no USE_NOPE flag to derive it from, and the chunked test already reads the
    # attribute, so deriving it a second way here is how the two drift. Absent both, the usual
    # rotated convention.
    _KVPE_INTERLEAVE = getattr(ADAPTER, "kv_pe_interleave", not bool(getattr(ADAPTER.model_config, "USE_NOPE", False)))

    KV_LORA = ADAPTER.model_config.KV_LORA_RANK
    HEAD_DIM = KV_LORA + ADAPTER.model_config.QK_ROPE_HEAD_DIM
    tokens_per_block = NUM_CONTIGUOUS_TOKENS_IN_DRAM_BANK
    first_pos, skip_rows, cmp_len, golden_offset = _resolve_pcc_window(trace_dir, real_len, tokens_per_block)
    read_end = ((first_pos + skip_rows + cmp_len + tokens_per_block - 1) // tokens_per_block) * tokens_per_block
    # The bars hold on the window they were derived on, whatever the request length; refused before any read when the
    # scored span does not cover it. The whole-cache PCC below still scores the full span.
    bar_rows = None if error_bars is None else error_bars.rows_of(first_pos + skip_rows, cmp_len)

    # Which layers own a KV slab according to the MODEL, not according to what happens to be on
    # disk. A hybrid stack legitimately has goldens for only some layers, but a mispointed or partial
    # PREFILL_TRACE_DIR looks exactly the same from a file-presence check, and skipping both leaves a
    # gate that passes on whatever subset survived. None (every dense model) means every layer.
    slab_layers = getattr(ADAPTER, "kv_slot_layer_ids", lambda n: None)(NUM_LAYERS)
    expected_slabs = set(range(NUM_LAYERS)) if slab_layers is None else set(slab_layers)

    min_pcc = 1.0
    checked = 0
    unreferenced = []
    missing_golden = []
    local_layers = []
    # A KV-sharing consumer's slot holds its source's record, which the trace stores under the source only.
    golden_layers = {layer: kv_source(ADAPTER.model_config, layer) for layer in range(NUM_LAYERS)}
    for layer in range(NUM_LAYERS):
        # A hybrid attention stack writes a KV slab on only some layers, so the table publishes rows
        # for only those. Decide from the MODEL, not from what is on disk: a shared or dense-variant
        # trace dir can carry a golden for a slab-less layer, and `table.lookup` on its unpublished
        # row would score whatever sits at the default address and fold that into the gate.
        if layer not in expected_slabs:
            unreferenced.append(layer)
            continue
        if not kvpe_golden_present(trace_dir, golden_layers[layer]):
            missing_golden.append(layer)
            continue
        loc0 = table.lookup(layer, 0, slot_id)
        try:
            _resolve_unique_id(table.get_device_group(loc0.device_group_index).fabric_node_ids, device_map)
        except KeyError:
            continue
        local_layers.append(layer)

    def read_kvpe(layer):
        kv, available = _read_kv_slice_masked(
            table, device_map, 0, layer, slot_id, read_end, HEAD_DIM, _decode_kv_chunk, start=first_pos
        )
        return kv[skip_rows : skip_rows + cmp_len], available[skip_rows : skip_rows + cmp_len]

    logger.info(f"[producer] slot {slot_id} KV check: torch threads={torch.get_num_threads()}")
    for layer, (device_kv, available) in _prefetched(local_layers, read_kvpe):
        # A single PCC scalar per half per layer cannot separate a static per-column error from one
        # that accumulates per token, which is the question the depth curve actually poses. The
        # tensor is already in host memory here, so dumping it costs no device time. bfloat16 is
        # lossless for a bfp8_b-sourced value (7 mantissa bits into 8) and halves the file.
        dump_dir = os.environ.get("PREFILL_DUMP_KV_DIR")
        if dump_dir:
            try:
                os.makedirs(dump_dir, exist_ok=True)
                torch.save(
                    device_kv.to(torch.bfloat16),
                    os.path.join(dump_dir, f"device_kv_layer{layer}_slot{slot_id}.pt"),
                )
            except Exception as exc:  # diagnostics must never fail the gate
                logger.warning(f"[producer] KV dump for layer {layer} failed: {exc}")

        golden_layer = golden_layers[layer]
        golden = _load_golden_kv_post(trace_dir, golden_layer, cmp_len, start=golden_offset)
        if bar_rows is not None:
            bar_kv, bar_golden = _visible_rows(
                device_kv[bar_rows], available[bar_rows], golden[bar_rows], f"layer {layer} KVPE bar window"
            )
        device_kv, golden = _visible_rows(device_kv, available, golden, f"layer {layer} KVPE")
        # Re-base the pe half only if the model rotates it. Kimi-K3 is NoPE (`mla_use_nope`): its 64
        # rope dims pass through unrotated, so applying the half-split re-interleave scores the
        # transform instead of the cache -- 0.02 against a nope half of 0.998.
        pcc_nope, pcc_pe = cache_half_pccs(golden, device_kv, KV_LORA, pe_interleave=_KVPE_INTERLEAVE)

        min_pcc = min(min_pcc, pcc_nope, pcc_pe)
        checked += 1
        scale_note = ""
        if error_bars is not None:
            errors = error_bars.check(layer, cache_halves(bar_golden, bar_kv, KV_LORA, pe_interleave=_KVPE_INTERLEAVE))
            scale_note = " " + " ".join(f"{half}: {e}" for half, e in errors.items())
        logger.info(
            f"[producer] slot {slot_id} layer {layer:>2} KV PCC: nope={pcc_nope:.5f} pe={pcc_pe:.5f}"
            + scale_note
            + (f" (vs its KV source {golden_layer}'s golden)" if golden_layer != layer else "")
        )

    logger.info(
        f"[producer] slot {slot_id} KV PCC over "
        f"[{first_pos + skip_rows},{first_pos + skip_rows + cmp_len}) vs golden "
        f"[{golden_offset},{golden_offset + cmp_len}) "
        f"across {checked}/{len(expected_slabs)} "
        f"slab-owning layers -> {min_pcc:.6f}"
        + (f"; {len(unreferenced)} layers own no KV slab (hybrid stack): {unreferenced}" if unreferenced else "")
    )
    if missing_golden:
        # These layers DO own a slab, so the golden must have covered them. Warning and scoring the
        # rest is exactly the gate quietly narrowing itself: a partial or mispointed trace then
        # reports a passing min PCC over whichever layers happened to be present, and the layers
        # that go missing are the deep ones that carry the minimum. Fail instead.
        raise RuntimeError(
            f"slot {slot_id}: {len(missing_golden)} slab-owning layer(s) have no KV golden under "
            f"{trace_dir} and cannot be scored: {missing_golden}. The trace is partial or "
            f"PREFILL_TRACE_DIR is wrong."
        )
    if checked == 0:
        raise RuntimeError(f"slot {slot_id}: no local layers resolved against the device map (nothing verified)")

    mtp_min = (
        _check_mtp_kv_slots(
            table,
            device_map,
            slot_id,
            (first_pos, skip_rows, cmp_len, golden_offset),
            read_end,
            HEAD_DIM,
            KV_LORA,
            trace_dir,
        )
        if MTP_LEVELS
        else None
    )

    mins = {"kvpe": min_pcc}
    if mtp_min is not None:
        mins["mtp"] = mtp_min
    if _has_index_config(table):
        index_head_dim = ADAPTER.model_config.INDEX_HEAD_DIM
        hf_config = ADAPTER.load_hf_config()
        n_index_layers = table.config(1).num_layers
        full_layers = _full_indexer_layer_indices(NUM_LAYERS)
        index_rows = []
        if index_golden_present(trace_dir):
            # Without an `indexer_types` map every layer that owns a KV slab runs its own indexer: all of a
            # dense DSA stack, only the DSA layers of a hybrid one (Kimi-K3.1's other rows hold KDA state).
            index_layers = sorted(expected_slabs) if full_layers is None else full_layers
            index_rows = [(layer, trace_dir) for layer in index_layers]
            assert max(index_layers) < n_index_layers, (
                f"config 1 has {n_index_layers} rows but layers [0,{NUM_LAYERS}) put a full indexer at layer "
                f"{max(index_layers)}. On the layer axis the extent must cover the deepest full-indexer "
                f"layer; a compacted (rank-axis) table reaching here would read another layer's keys."
            )
        else:
            logger.warning(
                f"[producer] slot {slot_id}: table has an index config but {trace_dir} carries no "
                f"indexer-key golden; the trunk index cache is NOT checked."
            )
        n_trunk_rows = len(index_rows)
        mtp_index_layer = None
        mtp_index_layout = "interleaved"
        if MTP_LEVELS and full_layers is not None:
            mtp_dir, _, mtp_index_layout = _mtp_golden_source(trace_dir)
            if index_golden_present(mtp_dir, NUM_LAYERS):
                assert NUM_LAYERS < n_index_layers, (
                    f"config 1 has {n_index_layers} rows, so the MTP indexer slot at layer {NUM_LAYERS} "
                    f"is off its layer axis: the table was built compacted and this lookup would read "
                    f"another layer's keys."
                )
                mtp_index_layer = NUM_LAYERS
                index_rows.append((mtp_index_layer, mtp_dir))
            else:
                logger.warning(
                    f"[producer] slot {slot_id}: {mtp_dir} carries no indexer-key golden for layer "
                    f"{NUM_LAYERS}; the MTP index cache is NOT checked."
                )

        min_index = 1.0
        checked_index = 0
        mtp_index_pcc = None
        local_index_rows = []
        for layer, golden_dir in index_rows:
            loc0 = table.lookup(layer, 0, slot_id, 1)
            try:
                _resolve_unique_id(table.get_device_group(loc0.device_group_index).fabric_node_ids, device_map)
            except KeyError:
                continue
            local_index_rows.append((layer, golden_dir))

        def read_index(row):
            ik, available = _read_kv_slice_masked(
                table, device_map, 1, row[0], slot_id, read_end, index_head_dim, _decode_kv_chunk, start=first_pos
            )
            return ik[skip_rows : skip_rows + cmp_len], available[skip_rows : skip_rows + cmp_len]

        for (layer, golden_dir), (dev_ik, available) in _prefetched(local_index_rows, read_index):
            is_mtp_row = layer == mtp_index_layer
            golden_ik = _load_golden_index_k(
                golden_dir,
                layer,
                cmp_len,
                start=golden_offset,
                rope_layout=mtp_index_layout if is_mtp_row else "interleaved",
                position0=first_pos + skip_rows,
            )
            dev_ik = rotate_index_keys(hf_config, dev_ik.float()).to(torch.bfloat16)  # the golden's natural basis
            visible = _visible_mask(dev_ik, available, f"layer {layer} index")
            dev_ik, golden_ik = dev_ik[visible], golden_ik[visible]
            _, pcc_index = comp_pcc(golden_ik, dev_ik)
            if is_mtp_row:
                mtp_index_pcc = pcc_index
                if mtp_index_layout != "interleaved":
                    stored_ik = _load_golden_index_k(golden_dir, layer, cmp_len, start=golden_offset)
                    _, pcc_stored = comp_pcc(stored_ik[visible], dev_ik)
                    logger.info(
                        f"[producer]   mtp_index golden as-stored ({mtp_index_layout}) {pcc_stored:.6f} -> "
                        f"re-based onto the device's rope pairing {pcc_index:.6f}"
                    )
            else:
                min_index = min(min_index, pcc_index)
                checked_index += 1
            logger.info(f"[producer] slot {slot_id} layer {layer:>2} index PCC: {pcc_index:.5f}")

        if checked_index:
            logger.info(
                f"[producer] slot {slot_id} index PCC over "
                f"[{first_pos + skip_rows},{first_pos + skip_rows + cmp_len}) vs golden "
                f"[{golden_offset},{golden_offset + cmp_len}) across "
                f"{checked_index}/{n_trunk_rows} local layers -> {min_index:.6f}"
            )
            mins["index"] = min_index
        if mtp_index_pcc is not None:
            logger.info(f"[producer] slot {slot_id} MTP layer {mtp_index_layer} index PCC -> {mtp_index_pcc:.6f}")
            mins["mtp_index"] = mtp_index_pcc

    return mins


def _write_pcc_verdict(
    rank: int,
    ok: bool,
    min_pcc: float,
    checked: int,
    threshold: float,
    per_cache: dict | None = None,
    kv_error_bars: dict | None = None,
) -> None:
    summary_dir = os.environ.get("PREFILL_PCC_SUMMARY_DIR")
    if not summary_dir:
        return
    os.makedirs(summary_dir, exist_ok=True)
    verdict = {
        "rank": rank,
        "ok": bool(ok),
        "min_pcc": min_pcc,
        "per_cache": per_cache or {},
        "slots_checked": checked,
        "threshold": threshold,
    }
    if kv_error_bars is not None:
        verdict["kv_error_bars"] = kv_error_bars
    with open(os.path.join(summary_dir, f"rank{rank}.json"), "w") as f:
        json.dump(verdict, f)


def _dflash_caches_are_local(kv_table, device_map: dict, *, slot_id: int) -> bool:
    """Whether this host owns the DFlash drafter caches the table describes.

    The KV tail may span two hosts. Sharded caches can publish rows on both hosts, while a snapshot
    publishes a single replica. ``read_dram_umd`` is local-PCIe only, so a rank elsewhere
    would resolve a chip it cannot read and abort inside umd_dram_reader
    (``TT_FATAL: it != uid_to_chip.end()``) rather than skip. Probing one config is enough: all of them
    describe the drafter's caches (K and V, or the one MLA latent) on the same stage.

    The KVPE reader has the equivalent behaviour inline (``except KeyError: continue`` per layer); the
    drafter needs it hoisted because its reader checks every (layer, head) as one unit.
    """
    # Any drafter config will do: GQA's dflash_k_h00 or MLA's single dflash_latent.
    names = sorted(name for name in _config_names(kv_table) if name.startswith("dflash_"))
    if not names:
        return False
    config_id = kv_table.config_id_of(names[0])
    cfg = kv_table.config(config_id)
    last_layer = cfg.num_layers - 1
    # Probe across the first chunk's positions: on a two-host seam stage (sc4_rr), each host holds a
    # subset of the stage's chips (and thus a subset of positions within each chunk).
    step = max(int(cfg.chunk_n_tokens), 1)
    probe_end = min(int(cfg.max_sequence_length), max(CHUNK_SIZE, step))
    local_host = _local_host_name(_MULTI_HOST_STAGES)
    for pos in range(0, probe_end, step):
        try:
            loc = kv_table.lookup(last_layer, pos, slot_id, config_id)
            nodes = _local_group_nodes(kv_table, loc.device_group_index, local_host)
            if not nodes:
                continue
            _resolve_unique_id(nodes, device_map)
            return True
        except KeyError:
            continue
    return False


def _dflash_snapshot_probe(table) -> tuple[int, int] | None:
    """Optional untimed prompt for CI. Its slot must survive the measured request until all ranks read it."""
    tokens = int(os.environ.get("PREFILL_DFLASH_PCC_TOKENS", "0"))
    if not tokens or table is None:
        return None
    cfg = table.config(table.config_id_of("dflash_latent"))
    if cfg.tensor_type != ttnn.experimental.disaggregation.KvChunkTensorType.Snapshot:
        return None
    if not 0 < tokens <= MAX_SEQ_LEN:
        raise ValueError(f"Invalid PREFILL_DFLASH_PCC_TOKENS={tokens} for max sequence length {MAX_SEQ_LEN}")
    return int(cfg.num_slots) - 1, tokens


def _warmup_pushes(cfg, kv_table, slot_traces, pools_by_trace) -> list[ChunkPush]:
    """Preserve a snapshot in a spare slot when the timed request will evict the golden rows."""
    warmup_chunks = int(os.environ.get("PREFILL_PRODUCER_WARMUP_CHUNKS", "0"))
    warmup = [
        ChunkPush(0, cidx, cidx * CHUNK_SIZE, (cidx + 1) * CHUNK_SIZE, warmup_chunks * CHUNK_SIZE)
        for cidx in range(warmup_chunks)
    ]
    probe = _dflash_snapshot_probe(kv_table)
    if probe is not None:
        slot, tokens = probe
        if slot < cfg.num_users or FORWARD_CHUNKS != 1:
            raise ValueError("DFlash snapshot PCC requires a spare slot and one chunk per forward")
        slot_traces[slot] = slot_traces[0]
        if len(pools_by_trace[slot_traces[slot]]) < tokens:
            raise ValueError("DFlash snapshot PCC prompt exceeds the loaded token pool")
        logger.info(f"[producer] preserving DFlash snapshot for {tokens} tokens on slot {slot}")
        warmup.extend(
            ChunkPush(slot, idx, start, min(start + CHUNK_SIZE, tokens), tokens)
            for idx, start in enumerate(range(0, tokens, CHUNK_SIZE))
        )
    return warmup


def _verify_resident_slots(
    kv_table, stats: RunStats, threshold: float, slot_traces: dict, rank: int = 0, num_ranks: int = 1
) -> bool:
    device_map = _read_device_map(
        int(os.environ.get("PREFILL_H2D_CONNECT_TIMEOUT", "60")), rank=rank, num_ranks=num_ranks
    )
    if not device_map:
        logger.error("[producer] no device map available; skipping KV read/PCC.")
        _write_pcc_verdict(rank, ok=False, min_pcc=0.0, checked=0, threshold=threshold, per_cache={})
        return False

    dflash_threshold = float(os.environ.get("PREFILL_DFLASH_PCC", "0.88"))
    # MTP-level caches (mtp, mtp_index) get their own floor, defaulting to the trunk one so no other
    # model changes behaviour. An MTP level is a decoder block chained on the trunk output, so its KV
    # inherits the trunk error and adds one block's worth per level -- GLM-5.3 measures ~0.03/level
    # against its own CPU reference. Relaxing the shared threshold instead would weaken the trunk gate.
    mtp_threshold = float(os.environ.get("PREFILL_MTP_PCC", threshold))
    error_bars = KvErrorBars.from_env()
    check_dflash = any(name.startswith("dflash_") for name in _config_names(kv_table))
    if check_dflash and not _dflash_caches_are_local(kv_table, device_map, slot_id=min(stats.resident, default=0)):
        logger.info(
            "[producer] drafter caches are not on this host; leaving the drafter PCC to the rank that "
            "owns them (the KV-tail rank)."
        )
        check_dflash = False
    if check_dflash:
        from models.demos.deepseek_v3_d_p.tt.dflash_prefill.dflash_kv_validation import dflash_kv_table_pcc_check

        def read_dflash_slice(config_id, layer, slot_id, read_len, head_dim):
            return _read_kv_slice(
                kv_table, device_map, config_id, layer, slot_id, read_len, head_dim, _decode_bfp8_chunk
            )

        def read_dflash_slice_masked(config_id, layer, slot_id, read_len, head_dim):
            return _read_kv_slice_masked(
                kv_table, device_map, config_id, layer, slot_id, read_len, head_dim, _decode_bfp8_chunk
            )

    min_pcc_overall = 1.0
    per_cache = {}
    min_dflash_overall = None
    probe = _dflash_snapshot_probe(kv_table) if check_dflash else None
    checked = 0
    failures = []
    dflash_failures = []
    for slot_id, res in sorted(stats.resident.items()):
        real_len = res.real_len
        if real_len <= 0:
            continue
        slot_mins = _read_slot_kv_and_check_pcc(
            kv_table, device_map, slot_id, real_len, slot_traces[slot_id], num_ranks=num_ranks, error_bars=error_bars
        )
        for cache, value in slot_mins.items():
            per_cache[cache] = value if cache not in per_cache else min(per_cache[cache], value)
        pcc = min(slot_mins.values())
        min_pcc_overall = min(min_pcc_overall, pcc)
        checked += 1
        below = {
            cache: value
            for cache, value in slot_mins.items()
            if value < (mtp_threshold if cache.startswith("mtp") else threshold)
        }
        if below:
            failures.append((slot_id, real_len, min(below.values())))
        if check_dflash and (probe is None or slot_id == 0):
            draft_slot, draft_len = probe or (slot_id, real_len)
            dflash_pcc = dflash_kv_table_pcc_check(
                kv_table,
                draft_slot,
                draft_len,
                read_config_slice=read_dflash_slice,
                read_config_slice_masked=read_dflash_slice_masked,
                golden_dir=os.environ.get("PREFILL_DFLASH_GOLDEN_KV_DIR") or ADAPTER.dflash_golden_default,
                threshold=dflash_threshold,
                rope_convention=ADAPTER.dflash_rope_convention,
            )
            if dflash_pcc is not None:
                min_dflash_overall = dflash_pcc if min_dflash_overall is None else min(min_dflash_overall, dflash_pcc)
                if dflash_pcc < dflash_threshold:
                    dflash_failures.append((draft_slot, draft_len, dflash_pcc))

    dflash_field = "" if min_dflash_overall is None else f" min_dflash_pcc={min_dflash_overall:.6f}"
    per_cache_field = "".join(f" {cache}_pcc={value:.6f}" for cache, value in per_cache.items())
    print(
        f"[producer] kv_cache_pcc_complete slots_checked={checked} min_pcc={min_pcc_overall:.6f}"
        f"{dflash_field}{per_cache_field}"
    )
    bar_failures = error_bars.failures if error_bars is not None else []
    ok = bool(checked) and not failures and not dflash_failures and not bar_failures
    _write_pcc_verdict(
        rank,
        ok=ok,
        min_pcc=min_pcc_overall,
        checked=checked,
        threshold=threshold,
        per_cache=per_cache,
        kv_error_bars=error_bars.verdict() if error_bars is not None else None,
    )
    if failures:
        logger.error(
            f"[producer] KV cache PCC below {threshold} (MTP caches: {mtp_threshold}) "
            f"for (slot, real_len, pcc): {failures}"
        )
    if dflash_failures:
        logger.error(f"[producer] drafter KV PCC below {dflash_threshold} for (slot, real_len, pcc): {dflash_failures}")
    if bar_failures:
        logger.error(f"[producer] KV error bars ({error_bars.path}) breached: {'; '.join(bar_failures)}")
    if failures or dflash_failures or bar_failures:
        return False
    if not checked:
        logger.error("[producer] verify requested but no resident slots had data to check.")
        return False
    per_cache_note = ", ".join(f"{cache}={value:.6f}" for cache, value in per_cache.items())
    logger.success(
        f"[producer] KV cache PCC PASSED (min {min_pcc_overall:.6f} >= {threshold} across {checked} slots"
        f"{f'; per cache: {per_cache_note}' if per_cache_note else ''})"
    )
    if error_bars is not None:
        logger.success(
            f"[producer] KV error bars (PCC, NRMSE) PASSED on layers {error_bars.layers_checked} over positions"
            f" [{error_bars.window[0]},{error_bars.window[1]}) ({error_bars.path})"
        )
    if min_dflash_overall is not None:
        logger.success(
            f"[producer] drafter KV PCC PASSED (min {min_dflash_overall:.6f} >= {dflash_threshold} "
            f"across {checked} slots)"
        )
    return True


def _percentile(sorted_values: list, p: float) -> float:
    if not sorted_values:
        return 0.0
    return sorted_values[min(len(sorted_values) - 1, int(p * len(sorted_values)))]


def _load_token_pool(trace_dir, num_tokens: int) -> list:
    pool = load_trace_token_ids(trace_dir, num_tokens)
    if not pool:
        raise ValueError(f"trace {trace_dir} carries no token_ids; cannot build a token pool")
    if len(pool) < num_tokens:
        pool = pool * -(-num_tokens // len(pool))
    return pool[:num_tokens]


def _resolve_slot_prompts(cfg: ProducerConfig):
    default = os.environ.get("PREFILL_TRACE_DIR", ADAPTER.prefill_trace_default)
    spec = os.environ.get("PREFILL_PRODUCER_SLOT_TRACES", "").strip()
    if spec and cfg.multi_turn_prob > 0:
        raise ValueError(
            "PREFILL_PRODUCER_SLOT_TRACES is incompatible with multi-turn "
            "(PREFILL_PRODUCER_MULTI_TURN_PROB>0): each slot's per-trace pool is loaded only one turn deep "
            "and its golden defines a single turn, so a resumed turn would read past its pool and mismatch "
            "the golden. Use one shared trace (unset SLOT_TRACES) for multi-turn runs."
        )
    if spec and cfg.slot_lengths:
        raise ValueError(
            "PREFILL_PRODUCER_SLOT_LENGTHS cuts each slot's prompt from the one shared trace, so it can't be combined "
            "with PREFILL_PRODUCER_SLOT_TRACES, whose traces set each slot's length. Unset one of them."
        )
    max_chunks = MAX_SEQ_LEN // CHUNK_SIZE

    if not spec:
        trace = resolve_trace_dir(default)
        slot_traces = {s: trace for s in range(cfg.num_users)}
        pool_tokens = MAX_SEQ_LEN if cfg.multi_turn_prob > 0 else cfg.chunks_max * CHUNK_SIZE
        if cfg.slot_lengths:
            longest, trace_tokens = max(cfg.slot_lengths.values()), len(load_trace_token_ids(trace))
            # Past the trace the pool repeats it, and the golden has nothing to check those tokens against.
            if longest > trace_tokens:
                raise ValueError(
                    f"PREFILL_PRODUCER_SLOT_LENGTHS asks for {longest} tokens, but the trace {trace} has {trace_tokens}"
                )
            pool_tokens = max(pool_tokens, longest)
        return slot_traces, cfg.slot_lengths, {trace: _load_token_pool(trace, pool_tokens)}

    entries = [e.strip() for e in spec.split(",") if e.strip()]
    resolved = [resolve_trace_dir(e) for e in entries]
    if len(entries) not in (1, cfg.num_users):
        logger.warning(
            f"[producer] {len(entries)} slot prompt(s) for {cfg.num_users} user(s); assigning by slot % {len(entries)}"
        )
    slot_traces = {s: resolved[s % len(resolved)] for s in range(cfg.num_users)}

    len_by_trace = {}
    pools_by_trace = {}
    for trace in set(slot_traces.values()):
        real_len = len(load_trace_token_ids(trace))
        chunks = (real_len + CHUNK_SIZE - 1) // CHUNK_SIZE
        if chunks > max_chunks:
            logger.warning(
                f"[producer] prompt {trace} is {real_len} tok ({chunks} chunks) > per-user cache "
                f"{max_chunks} chunks (MAX_SEQ_LEN={MAX_SEQ_LEN}); clamping to {max_chunks} chunks."
            )
            chunks = max_chunks
            real_len = min(real_len, max_chunks * CHUNK_SIZE)
        len_by_trace[trace] = real_len
        pools_by_trace[trace] = _load_token_pool(trace, chunks * CHUNK_SIZE)

    slot_lengths = {s: len_by_trace[t] for s, t in slot_traces.items()}
    logger.info(
        "[producer] per-slot prompts: "
        + ", ".join(f"slot {s}<-{slot_traces[s].name} ({slot_lengths[s]} tok)" for s in sorted(slot_traces))
    )
    return slot_traces, slot_lengths, pools_by_trace


def _mr_config():
    if int(os.environ.get("OMPI_COMM_WORLD_SIZE", "1")) <= 1:
        return (0, 1)
    if not ttnn.distributed_context_is_initialized():
        ttnn.init_distributed_context()
    rank = int(ttnn.distributed_context_get_rank())
    size = int(ttnn.distributed_context_get_size())
    return (rank, size)


def _mr_bcast_resident(rank: int, resident: dict) -> dict:
    items = sorted(resident.items()) if rank == 0 else []
    n = ttnn.distributed_context_allgather_int(len(items) if rank == 0 else 0)[0]
    out: dict = {}
    for k in range(n):
        slot_id, real_len = (items[k][0], items[k][1].real_len) if rank == 0 else (0, 0)
        slot_id = ttnn.distributed_context_allgather_int(slot_id)[0]
        real_len = ttnn.distributed_context_allgather_int(real_len)[0]
        out[slot_id] = _SlotFill(real_len=real_len)
    return out


def _mr_allgather_verdict(ok: bool) -> list:
    return [bool(v) for v in ttnn.distributed_context_allgather_int(1 if ok else 0)]


def _run_validator(rank: int, world_size: int) -> None:
    cfg = _config_from_env()
    if not cfg.verify:
        logger.error("[producer] multi-rank requires PREFILL_PRODUCER_CHECK_PCC=1 (validators only verify).")
        sys.exit(1)
    _require_shared_table_path(world_size)
    timeout_s = int(os.environ.get("PREFILL_H2D_CONNECT_TIMEOUT", "60"))
    logger.info(f"[producer] validator rank={rank}/{world_size}: read-back only (no H2D feed)")

    resident = _mr_bcast_resident(rank, {})
    logger.info(f"[producer] validator rank={rank}: GO received, {len(resident)} resident slots")

    try:
        kv_table = _read_kv_chunk_table(timeout_s)
    except Exception as e:
        logger.error(f"[producer] validator: KV table read raised: {type(e).__name__}: {e}")
        kv_table = None

    stats = RunStats(resident=resident, total_pushes=0, push_ms=[], completed=0, wall_s=0.0)
    ok = True
    if kv_table is None:
        logger.error("[producer] validator: no KV table available; cannot validate.")
        ok = False
    else:
        try:
            slot_traces, _slot_lengths, _pools = _resolve_slot_prompts(cfg)
            ok = _verify_resident_slots(
                kv_table, stats, cfg.pcc_threshold, slot_traces, rank=rank, num_ranks=world_size
            )
        except Exception as e:
            logger.error(f"[producer] validator KV read/PCC failed: {type(e).__name__}: {e}")
            ok = False

    _mr_allgather_verdict(ok)
    logger.info(f"[producer] validator rank={rank}: DONE ok={ok}")
    if not ok:
        sys.exit(1)


def main() -> None:
    # Stacks on SIGUSR1 and an uncaught-exception marker for run_multirank_pcc.sh's watchdogs.
    install_crash_diagnostics()
    parser = argparse.ArgumentParser(
        prog="prefill_producer",
        description="H2D producer for the prefill runner. Config comes from a YAML manifest "
        "(--manifest / PREFILL_PRODUCER_MANIFEST) mapped to PREFILL_* env vars, with any explicitly "
        "exported PREFILL_* env var overriding the manifest.",
    )
    parser.add_argument(
        "--manifest",
        "-m",
        default=os.environ.get("PREFILL_PRODUCER_MANIFEST"),
        help="Path to the producer YAML manifest (applied at startup; exported env vars override it).",
    )
    args = parser.parse_args()

    if args.manifest:
        _apply_manifest_env(args.manifest)
    _load_env_config()

    mr_rank, world_size = _mr_config()
    if mr_rank != 0:
        _run_validator(mr_rank, world_size)
        return

    cfg = _config_from_env()
    if world_size > 1 and not cfg.verify:
        logger.error("[producer] multi-rank requires PREFILL_PRODUCER_CHECK_PCC=1 (all ranks verify).")
        sys.exit(1)
    _require_shared_table_path(world_size)
    service_id = os.environ.get("PREFILL_H2D_SERVICE_ID", "ds_prefill")
    timeout_s = int(os.environ.get("PREFILL_H2D_CONNECT_TIMEOUT", "60"))
    logger.info(
        f"[producer] service_id={service_id!r} users={cfg.num_users} chunks=[{cfg.chunks_min},{cfg.chunks_max}] "
        f"max_requests={cfg.max_requests} duration={cfg.duration_s}s p_gap={cfg.p_gap} p_burst={cfg.p_burst} "
        f"mid_end={cfg.mid_chunk_end_prob} interleave={cfg.interleave} verify={cfg.verify} drain_acks={cfg.drain_acks} "
        f"seed={cfg.seed}"
    )

    service = ttnn.H2DStreamService.connect(service_id, timeout_ms=timeout_s * 1000)
    payload_bytes = service.payload_size_bytes()
    logger.info(f"[producer] attached; payload={payload_bytes}B")

    kv_table = _read_kv_chunk_table(timeout_s) if cfg.verify else None

    # Without verification or PREFILL_PRODUCER_DRAIN_ACKS the completions are left to whatever consumer owns the
    # channel.
    consume_acks = cfg.verify or cfg.drain_acks
    completion_channel = connect_layer_completion_channel(timeout_s) if consume_acks else None
    if consume_acks and completion_channel is None:
        logger.error(
            "[producer] CHECK_PCC=1 or DRAIN_ACKS=1 but LayerAck channel missing — the UMD read would race the "
            "runner's prefill (H2D push return ≠ layers done), and no chunk can be timed. The master rank always owns "
            "this channel, so either the runner is not up yet or it died before wiring acks."
        )
        sys.exit(1)
    if not consume_acks:
        logger.info(
            "[producer] CHECK_PCC off — skipping the KV table read and not consuming the completion "
            "channel (pure token feeder; the real consumer owns it). Some consumer must be attached, or "
            "the runner waits on its full completion ring."
        )

    chunk_layers = _completion_layers_per_chunk(kv_table)
    layer_bound = _completion_layer_bound(chunk_layers)
    slot_traces, slot_lengths, pools_by_trace = _resolve_slot_prompts(cfg)
    cfg.slot_lengths = slot_lengths

    retire_clock = _ChunkRetireClock()
    # Loop requests share an ordered, forward-only pipeline. A fresh request may reuse a slot
    # only once the reader has consumed every old range, including any remote MTP records.
    continuous = PASS_SCHEDULE is not None and not cfg.multi_turn_prob and cfg.max_requests > 1
    if continuous and not cfg.drain_acks:
        raise ValueError("fresh loop requests require PREFILL_PRODUCER_DRAIN_ACKS=1 for safe slot reuse")
    batch = ContinuousBatch(cfg.num_users, CHUNK_SIZE, MAX_SEQ_LEN, FORWARD_CHUNKS) if continuous else None
    retired = queue.SimpleQueue()
    if continuous:
        if cfg.p_burst or cfg.verify:
            raise ValueError("continuous loop prefill needs a draining producer without burst or migration")
        expected_ids = set(PASS_SCHEDULE.ack_ids(0, NUM_LAYERS))
        expected_ids.update(range(PASS_SCHEDULE.num_layers, PASS_SCHEDULE.num_layers + MTP_DECODE_LEVELS))

    def trace_tokens(slot_id):
        return pools_by_trace[slot_traces[slot_id]]

    def on_retired(key, cov):
        retire_ts = time.perf_counter()
        retire_clock.on_retire(key, retire_ts)
        if continuous:
            actual_ids = {i for lo, hi in cov.intervals for i in range(lo, hi)}
            if actual_ids != expected_ids:
                raise ValueError(f"unexpected completion IDs for {key}: {actual_ids ^ expected_ids}")
            if not retire_clock.warmup:
                retired.put((key, cov.failed, retire_ts))
            elif cov.failed:
                raise RuntimeError(f"warmup failed for {key}")

    def push_forward(pushes: list) -> float:
        for p in pushes:
            logger.info(
                f"[producer] push slot={p.slot_id} cidx={p.chunk_idx} start={p.actual_start} end={p.actual_end}"
            )
        for p in pushes:
            retire_clock.on_push((p.slot_id, p.actual_start, p.actual_end))
        push_start = time.perf_counter()
        tokens = batch.tokens if continuous and not retire_clock.warmup else trace_tokens
        _push(service, payload_bytes, *_forward_payload(pushes, tokens))
        return (time.perf_counter() - push_start) * 1000.0

    # Drains from the first push to the last barrier: the completion rings are bounded, so a drain that waited
    # for the barrier would leave the runner blocked on a full ring and the barrier waiting on the runner.
    drain = start_layer_completion_drain(
        completion_channel,
        num_layers=layer_bound,
        chunk_layers=chunk_layers,
        on_completion=functools.partial(retire_clock.on_ack, require_push=continuous),
        on_chunk_complete=on_retired,
    )
    try:
        warmup = _warmup_pushes(cfg, kv_table, slot_traces, pools_by_trace)
        if warmup:
            logger.info(f"[producer] warmup: {len(warmup)} untimed chunk(s)")
            retire_clock.warmup = True
            for i in range(0, len(warmup), FORWARD_CHUNKS):
                push_forward(warmup[i : i + FORWARD_CHUNKS])
            service.barrier()
            if continuous:
                drain.wait_for(chunk_layers * len(warmup))
            else:
                wait_for_layer_completions(drain, chunk_layers * len(warmup))
            retire_clock.warmup = False
            logger.info("[producer] warmup complete; starting the measured request")

        if continuous:
            stats = _run_continuous(cfg, batch, trace_tokens, push_forward, retired, drain)
        else:
            stats = run_schedule(cfg, push_fn=push_forward)
        service.barrier()
        # One completion per layer per chunk; chunk_layers is what the runner emits (KV-writing layers plus
        # MTP/DFlash extras), not NUM_LAYERS. The count is cumulative, so it includes the warm-up.
        expected_completions = chunk_layers * (len(warmup) + stats.total_chunks)
        received_completions = wait_for_layer_completions(drain, expected_completions)
    finally:
        if drain is not None:
            drain.stop()

    sorted_ms = sorted(stats.push_ms)
    total_tokens = stats.valid_tokens
    packing = ""
    if FORWARD_CHUNKS > 1:
        fill = stats.total_chunks / (stats.total_pushes * FORWARD_CHUNKS) if stats.total_pushes else 0.0
        packing = f"chunks={stats.total_chunks} forward_chunks={FORWARD_CHUNKS} fill={fill:.2f} "
    logger.info(
        f"[producer] DONE wall={stats.wall_s:.1f}s pushes={stats.total_pushes} requests={stats.completed} "
        f"{packing}tokens={total_tokens} throughput={total_tokens / stats.wall_s if stats.wall_s else 0:.0f} tok/s "
        f"push_ms p50={_percentile(sorted_ms, 0.5):.1f} p90={_percentile(sorted_ms, 0.9):.1f} "
        f"p99={_percentile(sorted_ms, 0.99):.1f}"
    )

    if world_size > 1:
        _mr_bcast_resident(mr_rank, stats.resident)

    verify_ok = True
    if cfg.verify and kv_table is not None:
        try:
            verify_ok = _verify_resident_slots(
                kv_table, stats, cfg.pcc_threshold, slot_traces, rank=mr_rank, num_ranks=world_size
            )
        except Exception as e:
            logger.error(f"[producer] KV read/PCC failed: {type(e).__name__}: {e}")
            verify_ok = False
    elif cfg.verify:
        logger.error("[producer] PREFILL_PRODUCER_CHECK_PCC=1 but no KV chunk table available; skipping PCC.")
        verify_ok = False
    if (cfg.drain_acks or (cfg.verify and ADAPTER.verify_layer_completions)) and (
        received_completions != expected_completions
    ):
        logger.error(f"[producer] layer completions: received {received_completions}/{expected_completions}")
        verify_ok = False
    if drain is not None and drain.reader.failed_chunks:
        logger.error(f"[producer] {drain.reader.failed_chunks} chunk(s) failed")
        verify_ok = False

    if world_size > 1:
        verdicts = _mr_allgather_verdict(verify_ok)
        for r, v in enumerate(verdicts):
            logger.info(f"[producer] rank={r}: ok={v}")
        verify_ok = all(verdicts)

    if os.environ.get("PREFILL_SEND_SHUTDOWN", "0") == "1":
        rows, mtp_rows, sentinel = _shutdown_payload()
        assert len(sentinel) == H2D_METADATA_SIZE_BYTES
        logger.info("[producer] sending SHUTDOWN sentinel (metadata=-1,-1,-1)")
        _push(service, payload_bytes, rows, mtp_rows, sentinel)
        service.barrier()
        logger.info("[producer] exiting; SHUTDOWN sentinel sent — runner will drain and shut down.")
    else:
        logger.info("[producer] exiting (the runner keeps its sync-op loop running).")

    if not verify_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
