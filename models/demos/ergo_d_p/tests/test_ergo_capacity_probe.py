# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Scratch probe: release-2 Ergo prefill DRAM capacity at long depths, and a real ~1M-token prefill.

For each depth the runtime is built as the Ergo adapter builds it (weights, RoPE table, chunk metadata; the CCL
topology follows the fabric), then the largest user count whose caches allocate is found by calling the adapter's
allocate_kv_cache for n = 1, 2, ... (global layers at full depth, local layers' slabs and window rings) until n + 1
fails. Then, for 1, 2, ... up to that n, the caches are allocated, warmed up as the runner does, and one chunk of real
tokens runs at the deepest position on the last slot, so weights, caches and a chunk's activations are all resident.
The count climbs because a chunk that runs out of memory leaves the command queue unusable, so the first failure ends
the search; a count whose caches no longer allocate after a chunk has run (the runtime's buffers stay resident) also
ends it. Each depth runs untraced and with the tests' trace region reserved, as a traced runner opens the mesh.

At 1,049,600, if ERGO_DOC_1M names a prompt, it then prefills chunk by chunk into the last slot, timed per chunk;
the last chunk's layer inputs and outputs of one local and one global layer are saved, the next-token top-5 is
logged with a 32-token greedy continuation (one-token chunks resumed mid-chunk, as a multi-turn follow-up runs), and
if ERGO_KV_DUMP names a directory every chip's raw K and V cache shards are dumped there: the global layers' full-depth
caches and the local layers' slabs.
"""

import hashlib
import json
import os
import time
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.common.prefill.adapter import PrefillRunParams, get_adapter
from models.demos.common.prefill.chunk_layout import rotate_chunk_tokens, rotated_chunk_positions
from models.demos.common.prefill.prefill_chunk import CHUNK_START_ALIGN
from models.demos.ergo_d_p.tests.common import (
    CHUNK_SIZE,
    DEVICE_PARAMS,
    MESH_SHAPE,
    MODEL_DIR,
    TOPOLOGY,
    TRACE_DEVICE_PARAMS,
    TTFT_DOC,
)
from models.demos.ergo_d_p.tt.tt_prefill_runtime import ErgoPrefillRuntime
from models.demos.gpt_oss_d_p.tt.tt_prefill_runtime import TtPrefillRuntimeConfig

DEPTHS = (419_840, 1_049_600)
DOC_DEPTH = 1_049_600
# Serving's position limit: a last chunk past it moves back.
MAX_POSITIONS = 1 << 20
MAX_USERS = 24
CAPTURED_LAYERS = (2, 3)
CONTINUATION_TOKENS = 32
MIB = 1 << 20
RESULTS = Path(os.environ.get("ERGO_RESULTS_DIR", "/tmp"))
DOC = os.environ.get("ERGO_DOC_1M")
KV_DUMP = os.environ.get("ERGO_KV_DUMP")


def _dram(mesh_device) -> dict:
    view = ttnn.get_memory_view(mesh_device, ttnn.BufferType.DRAM)
    return {
        "banks": view.num_banks,
        "bank_mib": round(view.total_bytes_per_bank / MIB, 1),
        "allocated_mib": round(view.total_bytes_allocated_per_bank / MIB, 1),
        "free_mib": round(view.total_bytes_free_per_bank / MIB, 1),
        "largest_free_mib": round(view.largest_contiguous_bytes_free_per_bank / MIB, 1),
    }


def _host_rows(mesh_device, t: ttnn.Tensor, tp_sharded: bool = False) -> torch.Tensor:
    """Chip-major rows ``[chunk, H]`` of an SP-sharded tensor; columns concatenated if TP-sharded."""
    rows, cols = tuple(mesh_device.shape)
    shards = ttnn.get_device_tensors(t)
    return torch.cat(
        [
            torch.cat([ttnn.to_torch(shards[r * cols + c]) for c in range(cols if tp_sharded else 1)], dim=-1).reshape(
                -1, t.shape[-1] * (cols if tp_sharded else 1)
            )
            for r in range(rows)
        ]
    )


def _logit_row(mesh_device, logits: ttnn.Tensor, start: int, position: int, vocab_size: int) -> torch.Tensor:
    """The logits of ``position`` from a chunk that started at ``start``, read from its SP row only."""
    rows, cols = tuple(mesh_device.shape)
    positions = torch.tensor(rotated_chunk_positions(start, rows, CHUNK_SIZE // rows))
    row, index = (int(i) for i in torch.nonzero(positions == position)[0])
    shards = ttnn.get_device_tensors(logits)
    vocab = torch.cat([ttnn.to_torch(shards[row * cols + c]).reshape(-1, logits.shape[-1])[index] for c in range(cols)])
    return vocab[:vocab_size].float()


def _runtime(mesh_device, adapter, params, online_expert_swaps=True, expert_replicas=1):
    """ErgoPrefillAdapter.build_runtime's runtime, on the fabric's CCL topology."""
    hf_config = adapter.load_hf_config()
    hf_config.max_seq_len = params.max_seq_len
    config = TtPrefillRuntimeConfig(
        num_layers=params.num_layers,
        max_seq_len=params.max_seq_len,
        mesh_shape=params.mesh_shape,
        default_chunk_size=params.chunk_size,
        num_users=params.num_users,
        sp_axis=params.sp_axis,
        tp_axis=params.tp_axis,
        weight_cache_path=params.weight_cache_path,
        expert_weight_dtype=ttnn.bfloat4_b,
        owns_kv_cache=False,
        topology=TOPOLOGY,
        is_first_rank=params.is_first_rank,
        is_last_rank=params.is_last_rank,
        first_layer_idx=params.first_layer_idx,
    )
    return hf_config, ErgoPrefillRuntime(
        mesh_device=mesh_device,
        hf_config=hf_config,
        state_dict={},
        config=config,
        online_expert_swaps=online_expert_swaps,
        expert_replicas=expert_replicas,
    )


def _free(kv) -> None:
    """Deallocate every KV tensor: each cache's K/V and sliding slabs, and the window rings."""
    rings = getattr(kv, "rings", None)
    held = [t for cache in kv.caches for t in (cache.k, cache.v, cache.k_sliding, cache.v_sliding)]
    held += [rings.k, rings.v, rings.index, rings.mask] if rings is not None else []
    for t in held:
        if t is not None:
            t.deallocate(True)


def _chunk(runtime, window, start, end, slot, kv, skip_lm_head=True):
    """One chunk of ``window`` (natural order, padded to the chunk) at ``start``, rotated as the H2D connector does."""
    window = window + [0] * (CHUNK_SIZE - len(window))
    inp = runtime.make_chunk_input(rotate_chunk_tokens(window, start, MESH_SHAPE[0]))
    return runtime.prefill_chunk(inp, kv, slot_id=slot, actual_start=start, actual_end=end, skip_lm_head=skip_lm_head)


def _scan(mesh_device, adapter, hf_config, params) -> tuple[int, list]:
    """Largest n whose adapter KV caches (full-depth, slabs, rings) allocate, and per-n DRAM."""
    rows = []
    for n in range(1, MAX_USERS + 1):
        try:
            kv = adapter.allocate_kv_cache(
                mesh_device=mesh_device, hf_config=hf_config, params=replace(params, num_users=n)
            )
        except RuntimeError as error:
            rows.append({"users": n, "fits": False, "error": str(error).splitlines()[0][:200], **_dram(mesh_device)})
        else:
            rows.append({"users": n, "fits": True, **_dram(mesh_device)})
            _free(kv)
        logger.info(f"[ergo-cap] depth={params.max_seq_len} scan {rows[-1]}")
        if not rows[-1]["fits"]:
            return n - 1, rows
    return MAX_USERS, rows


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS, TRACE_DEVICE_PARAMS], indirect=True)
@pytest.mark.parametrize("depth", DEPTHS, ids=[f"depth-{d}" for d in DEPTHS])
@pytest.mark.timeout(5400)
def test_prefill_capacity(mesh_device, device_params, depth):
    adapter = get_adapter("ergo_d_p")
    params = PrefillRunParams(
        mesh_shape=MESH_SHAPE,
        num_layers=64,
        first_layer_idx=0,
        is_first_rank=True,
        is_last_rank=True,
        max_seq_len=depth,
        chunk_size=CHUNK_SIZE,
        num_users=1,
        capacity_factor=8,
        num_links=2,
        gate_mode_name=adapter.default_gate_mode,
        kv_only_last_layer=True,
        weight_cache_path=adapter.weight_cache_path(MESH_SHAPE),
    )
    trace_mib = device_params.get("trace_region_size", 0) // MIB
    result = {"depth": depth, "chunk": CHUNK_SIZE, "trace_region_mib": trace_mib, "empty": _dram(mesh_device)}
    t = time.perf_counter()
    hf_config, runtime = _runtime(mesh_device, adapter, params)
    assert hf_config.num_hidden_layers == params.num_layers
    result["build_s"] = round(time.perf_counter() - t, 1)
    result["after_weights"] = _dram(mesh_device)
    logger.info(f"[ergo-cap] depth={depth} empty {result['empty']} after weights {result['after_weights']}")

    n_static, result["scan"] = _scan(mesh_device, adapter, hf_config, params)
    one = result["scan"][0]
    result["kv_per_user_mib_per_bank"] = (
        round(result["after_weights"]["free_mib"] - one["free_mib"], 1) if one["fits"] else None
    )
    tokens = json.loads(TTFT_DOC.read_text())["ids"][:CHUNK_SIZE]
    fit, kv = None, None
    for n in range(1, n_static + 1):
        logger.info(f"[ergo-cap] depth={depth} allocating {n} users with the adapter")
        if kv is not None:
            _free(kv)
            kv = None
        t = time.perf_counter()
        try:
            kv = adapter.allocate_kv_cache(
                mesh_device=mesh_device, hf_config=hf_config, params=replace(params, num_users=n)
            )
        except RuntimeError as error:
            logger.info(f"[ergo-cap] depth={depth} users={n} caches FAILED: {str(error).splitlines()[0][:300]}")
            result["alloc_failure"] = {"users": n, "error": str(error).splitlines()[0][:300], **_dram(mesh_device)}
            break
        alloc_s = time.perf_counter() - t
        after_kv = _dram(mesh_device)
        try:
            runtime.compile(kv)
            _chunk(runtime, tokens, depth - CHUNK_SIZE, depth, n - 1, kv)
            ttnn.synchronize_device(mesh_device)
        except RuntimeError as error:
            logger.info(f"[ergo-cap] depth={depth} users={n} chunk FAILED: {str(error).splitlines()[0][:300]}")
            result["chunk_failure"] = {"users": n, "error": str(error).splitlines()[0][:300]}
            break
        fit = {"users": n, "alloc_s": round(alloc_s, 1), "after_kv": after_kv, "after_chunk": _dram(mesh_device)}
    result["fit"] = fit
    logger.info(
        f"[ergo-cap] depth={depth} trace={trace_mib} MiB RESULT max users {fit and fit['users']} "
        f"(n+1={n_static + 1} fails to allocate) {fit}"
    )
    (RESULTS / f"capacity-{depth}-trace-{trace_mib}.json").write_text(json.dumps(result, indent=1))
    assert fit is not None, "no user count fits a chunk at the deepest position"
    if depth == DOC_DEPTH and DOC and not trace_mib and "chunk_failure" not in result:
        if kv is None:
            kv = adapter.allocate_kv_cache(
                mesh_device=mesh_device, hf_config=hf_config, params=replace(params, num_users=fit["users"])
            )
            runtime.compile(kv)
        _document(mesh_device, runtime, kv, fit["users"] - 1, depth)


def _document(mesh_device, runtime, kv, slot, depth):
    doc = json.loads(Path(DOC).read_text())
    ids = doc["ids"]
    n_tok = len(ids)
    assert n_tok + 1 <= depth, f"prompt of {n_tok} tokens does not fit {depth}"
    rows = MESH_SHAPE[0]
    last_start = MAX_POSITIONS - CHUNK_SIZE
    starts = [min(start, last_start) for start in range(0, n_tok, CHUNK_SIZE)]
    captured = {}
    layers = runtime.model.layers

    def capture(i, layer):
        def run(x, *args):
            if i in CAPTURED_LAYERS and capture.last:
                captured[i] = {"input": _host_rows(mesh_device, x, tp_sharded=True)}
            out = layer(x, *args)
            if i in CAPTURED_LAYERS and capture.last:
                captured[i]["output"] = _host_rows(mesh_device, out, tp_sharded=True)
            return out

        return run

    capture.last = False
    runtime.model.layers = [capture(i, layer) for i, layer in enumerate(layers)]
    times, logits = [], None
    t0 = time.perf_counter()
    for start in starts:
        end = min(start + CHUNK_SIZE, n_tok)
        capture.last = end == n_tok
        t = time.perf_counter()
        logits = _chunk(runtime, ids[start:end], start, end, slot, kv, skip_lm_head=not capture.last)
        ttnn.synchronize_device(mesh_device)
        times.append(time.perf_counter() - t)
        if len(times) % 20 == 0 or capture.last:
            logger.info(
                f"[ergo-doc] chunk {len(times)}/{len(starts)} at {start}: {times[-1] * 1e3:.1f} ms, "
                f"{end / (time.perf_counter() - t0):.1f} tok/s so far"
            )
    total = time.perf_counter() - t0
    runtime.model.layers = layers
    vocab_size = runtime.hf_config.vocab_size
    top5 = _logit_row(mesh_device, logits, starts[-1], n_tok - 1, vocab_size).topk(5).indices.tolist()
    logits.deallocate(True)
    continuation, step_ms = [top5[0]], []
    for position in range(n_tok, n_tok + CONTINUATION_TOKENS - 1):
        start = min(position - position % CHUNK_START_ALIGN, last_start)
        t = time.perf_counter()
        logits = _chunk(runtime, (ids + continuation)[start : position + 1], start, position + 1, slot, kv, False)
        continuation.append(int(_logit_row(mesh_device, logits, start, position, vocab_size).argmax()))
        logits.deallocate(True)
        step_ms.append((time.perf_counter() - t) * 1e3)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    summary = {
        "tokens": n_tok,
        "ids_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
        "source": doc.get("source"),
        "slot": slot,
        "depth": depth,
        "chunks": len(times),
        "e2e_s": round(total, 3),
        "tok_per_s": round(n_tok / total, 1),
        "chunk_ms": [round(x * 1e3, 1) for x in times],
        "top5": top5,
        "top5_text": [tokenizer.decode([t]) for t in top5],
        "continuation_ids": continuation,
        "continuation_text": tokenizer.decode(continuation),
        "continuation_step_ms": [round(x, 1) for x in step_ms],
        "after_document": _dram(mesh_device),
    }
    logger.info(
        f"[ergo-doc] RESULT {n_tok} tokens in {total:.2f} s = {n_tok / total:.1f} tok/s over {len(times)} chunks; "
        f"first chunk {times[0] * 1e3:.1f} ms, last {times[-1] * 1e3:.1f} ms; next-token top5 {summary['top5_text']}; "
        f"continuation {summary['continuation_text']!r}"
    )
    (RESULTS / "document-1m.json").write_text(json.dumps(summary, indent=1))
    last_positions = torch.tensor(rotated_chunk_positions(starts[-1], rows, CHUNK_SIZE // rows)).flatten()
    torch.save(
        {i: {"positions": last_positions, **rows_io} for i, rows_io in captured.items()},
        RESULTS / "document-1m-layers.pt",
    )
    if KV_DUMP:
        out = Path(KV_DUMP)
        out.mkdir(parents=True, exist_ok=True)
        cache = runtime._resolve_kv(kv)
        t = time.perf_counter()
        tensors = (("k", cache.k), ("v", cache.v), ("k_sliding", cache.k_sliding), ("v_sliding", cache.v_sliding))
        for name, tensor in tensors:
            for i, shard in enumerate(ttnn.get_device_tensors(tensor)):
                ttnn.dump_tensor(out / f"{name}-chip{i:02d}.tensorbin", ttnn.from_device(shard))
                logger.info(f"[ergo-doc] dumped {name} chip {i} at {time.perf_counter() - t:.1f} s")
        meta = {
            **{k: summary[k] for k in ("tokens", "ids_sha256", "source", "slot", "depth")},
            "num_users": cache.num_users,
            "num_layers": cache.num_layers,
            "sliding_capacity": cache.sliding_capacity,
            "layer_map": cache.layer_map,
            "mesh": list(MESH_SHAPE),
            "chunk": CHUNK_SIZE,
            "layout": "prefill: chip r*cols+c holds kv head c, rows block-cyclic over SP rows in chunk/SP blocks, "
            "batch index slot*n_type+ordinal from layer_map (global: k/v, local: k_sliding/v_sliding slabs)",
        }
        (out / "meta.json").write_text(json.dumps(meta, indent=1))
        logger.info(f"[ergo-doc] KV dumped to {out} in {time.perf_counter() - t:.1f} s")
