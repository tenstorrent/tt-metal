# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Golden trace and mesh helpers for Mistral Large 4 tests."""

import importlib.util
import json
import os
import sys
from contextlib import contextmanager
from functools import cache
from pathlib import Path

import pytest
import torch

import ttnn
from models.demos.common.prefill.chunk_layout import rotated_chunk_positions
from models.demos.common.prefill.prefill_chunk import PrefillChunk
from models.demos.common.prefill.runners.runner_utils import SP_AXIS, TP_AXIS
from models.demos.deepseek_v3_d_p.reference.mistral_large_4.checkpoint import INDEX_FILE
from models.demos.deepseek_v3_d_p.tt.runners.adapters.mistral_large_4 import MistralLarge4Adapter

ADAPTER = MistralLarge4Adapter()
CHECKPOINT_DIR = Path(ADAPTER.hf_model_path)
# The adapter's golden trace (PREFILL_TRACE_DIR overrides); its reader, debug_trace_io.py, sits one level up.
TRACE_DIR = Path(os.environ.get("PREFILL_TRACE_DIR") or ADAPTER.test_prefill_trace_default)
TRACE_ROOT = TRACE_DIR.parent
MOCK = bool(os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH"))

NUM_LINKS = 1  # the prefill runtime's default

needs_checkpoint = pytest.mark.skipif(
    not (CHECKPOINT_DIR / INDEX_FILE).is_file(),
    reason=f"no Mistral Large 4 checkpoint at {CHECKPOINT_DIR}",
)
needs_trace = pytest.mark.skipif(not (TRACE_DIR / "index.json").is_file(), reason=f"no golden trace at {TRACE_DIR}")


@cache
def trace_reader():
    """The trace's own reader (debug_trace_io.py next to the traces), loaded without touching sys.path."""
    spec = importlib.util.spec_from_file_location("ml4_debug_trace_io", TRACE_ROOT / "debug_trace_io.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # its dataclasses look their module up there
    spec.loader.exec_module(module)
    return module.ChunkedTraceReader(TRACE_DIR)


def rows_to_mesh(mesh_device, rows: torch.Tensor):
    """Host rows ``[chunk, hidden]`` as the block's input: rows over SP, hidden over TP, bf16 tiles in DRAM."""
    dims = [None, None]
    dims[SP_AXIS], dims[TP_AXIS] = -2, -1
    return ttnn.from_torch(
        rows.to(torch.bfloat16).reshape(1, 1, *rows.shape),
        device=mesh_device,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=tuple(dims)),
    )


# Shift only the resumed suffix. Stale KV left by the first request must fail the comparison.
_CHUNKS = [(0, 2560, 0), (2560, 5120, 0), (5120, 7680, 0), (3616, 6176, 1), (6176, 6487, 1)]


def _trace_inputs(rt, first):
    tokens = max(end + shift for _, end, shift in _CHUNKS)
    if first == 0:
        md = json.loads((TRACE_DIR / "metadata.json").read_text())
        token_ids = (md["token_ids"] + md["completion_token_ids"])[:tokens]
        assert len(token_ids) == tokens
    else:
        hidden = trace_reader().get_decoder_input(first, rows=slice(0, tokens)).float()

    def inputs(i, chunks):
        (c,) = chunks
        start, end, shift = _CHUNKS[i]
        assert (c.actual_start, c.actual_end) == (start, end)
        sp = rt.config.sp_factor
        positions = torch.tensor(rotated_chunk_positions(start, sp, rt.config.chunk_size // sp)).flatten()
        if first == 0:
            ids = [token_ids[p + shift] if p < end else 0 for p in positions.tolist()]
            return lambda: rt.make_chunk_input(ids)
        rows = torch.zeros(rt.config.chunk_size, hidden.shape[-1])
        rows[positions < end] = hidden[positions[positions < end] + shift]
        return lambda: rows_to_mesh(rt.mesh_device, rows)

    return inputs


def _slot_reader(rt, caches):
    """After all four passes, read each user-major cache once, including every chip and layer."""
    slots = rt.config.cache_num_users
    pages = {}

    def read(slot, start, end):
        if not pages:
            for name, storage in (("kvpe", caches.kvpe.storage), ("index", caches.index)):
                if storage is not None:
                    host = ttnn.to_torch(storage, mesh_composer=ttnn.ConcatMeshToTensor(rt.mesh_device, dim=1))
                    assert host.shape[0] % slots == 0
                    pages[name] = host.unflatten(0, (slots, -1))
        result = {}
        for name, cache in pages.items():
            for layer, data in enumerate(cache[slot]):
                raw = data.contiguous().reshape(-1).view(torch.uint8)
                assert raw.any(), f"Empty {name} slot {slot} layer {layer}"
                result[name, layer] = raw
        return result

    return read


@contextmanager
def trace_stage(mesh, request, *, first, count, cache_format):
    from models.demos.deepseek_v3_d_p.reference.mistral_large_4_config import mistral_large_4_hf_config
    from models.demos.deepseek_v3_d_p.tests.prefill_cases.execution import TraceSchedule, TraceSequence
    from models.demos.deepseek_v3_d_p.tests.prefill_cases.mistral_large_4 import stage_params
    from models.demos.deepseek_v3_d_p.tt.runners import mistral_large_4_weights as W
    from models.demos.deepseek_v3_d_p.tt.runners.adapters import mistral_large_4

    # Test slices of the two real stages, keeping the same SP/TP and user geometry.
    patch = request.getfixturevalue("monkeypatch")
    patch.setattr(mistral_large_4, "is_galaxy_stage", lambda first, count, model_layers: True)
    if not (TRACE_DIR / "metadata.json").is_file():
        pytest.skip(f"no golden trace at {TRACE_DIR}")
    # This window starts each TP-deduplicated slot on bank zero.
    hf = mistral_large_4_hf_config(max_seq=20480)
    cache = request.getfixturevalue("ml4_prepared_cache")
    for layer in range(first, first + count):
        if not W.layer_cache_complete(cache, layer, mesh, hf):
            pytest.skip(f"layer {layer} is not in the weight cache {cache}")
    params = stage_params(
        first,
        count,
        num_links=NUM_LINKS,
        max_seq_len=20480,
        weight_cache_path=cache,
        sparse_kv_cache_format=cache_format,
    )
    rt = ADAPTER.build_runtime(mesh_device=mesh, hf_config=hf, params=params)
    caches = ADAPTER.allocate_kv_cache(mesh_device=mesh, hf_config=hf, params=params)
    try:
        rt.compile(caches)
        # Slot zero belongs to warm-up. Repeat the whole request twice in each mode.
        batches = [[PrefillChunk(0, start, end)] for start, end, _ in _CHUNKS]
        passes = (("trace", 1), ("trace", 2), ("eager", 3), ("eager", 4))
        yield rt, caches, _trace_inputs(rt, first), _slot_reader(rt, caches), TraceSchedule(
            [TraceSequence(batches, passes)]
        )
    finally:
        rt.release_trace()
        ttnn.deallocate(caches.kvpe.storage)
        if caches.index is not None:
            ttnn.deallocate(caches.index)
