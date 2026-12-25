# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.4 sliding window cache layout, storage ownership and traced writes."""

from types import SimpleNamespace

import pytest
import torch

import ttnn
from models.common.utility_functions import is_blackhole
from models.demos.deepseek_v3_d_p.reference.glm_5_4_config import GLM54Config
from models.demos.deepseek_v3_d_p.tests.glm54.sliding_window_cache_test_utils import (
    CHUNK,
    LIMIT,
    ROWS,
    STRIPE,
    active_kv_rows,
    allocate_kv,
    cache_bytes,
    make_sliding_window_cache,
    replicated_uint32_scalar,
    window_config,
    window_mesh_params,
)
from models.demos.deepseek_v3_d_p.tests.glm54.two_bank_sparse_sdpa_perf_case import two_bank_mesh_params
from models.demos.deepseek_v3_d_p.tt.glm54.sliding_window_cache import SlidingWindowCache, SlidingWindowLayout
from models.demos.deepseek_v3_d_p.tt.glm54.two_bank_index import TwoBankIndex
from models.demos.deepseek_v3_d_p.tt.runners.output_check import _window_rows
from models.demos.deepseek_v3_d_p.tt.tt_ccl import TT_CCL, get_tt_ccl
from models.demos.deepseek_v3_d_p.utils import kv_cache_utils
from tt_py_test_utils_common.measure.accuracy import assert_equal
from tt_py_test_utils_common.measure.trace import TracedStep


def test_sliding_window_cache_layout(expect_error):
    half = SlidingWindowLayout(33, 28, 2560, chips=16)
    assert half.saved_rows == 16896
    assert half.entry(0, 15) == (15, 0)
    assert half.entry(0, 16) == (0, 256)
    assert half.entry(1, 27) == (11, 768)

    layout = SlidingWindowLayout(33, 28, CHUNK)
    assert layout.saved_rows == 8448
    for slot in range(layout.slots):
        for layer in range(layout.layers):
            assert layout.entry(slot, layer) == (layer, slot * 256)
    for slot, layer in [(-1, 0), (33, 0), (0, -1), (0, 28)]:
        with expect_error(IndexError, str(layer)):
            layout.entry(slot, layer)
    for args in [(0, 28, CHUNK), (1, 0, CHUNK), (1, 28, CHUNK, 8), (1, 28, CHUNK, 32, 64)]:
        with expect_error(ValueError, "Unsupported sliding window cache geometry"):
            SlidingWindowLayout(*args)
    for chunk in (1024, CHUNK - 32):
        with expect_error(ValueError, "whole 32-row stripes"):
            SlidingWindowLayout(1, 28, chunk)
    for rows in (96, 144):
        with expect_error(ValueError, "storage covering the window"):
            SlidingWindowLayout(1, 28, CHUNK, rows=rows)

    for dims in ((2, 8), (8, 2), (32,), (2, 4, 4)):
        shape = ttnn.MeshShape(list(dims))
        mesh = SimpleNamespace(shape=shape, get_num_devices=shape.mesh_size)
        mla = SimpleNamespace(config=window_config("scaled_fp8"), mesh_device=mesh, slot_num=1, active_seq_len=CHUNK)
        with expect_error(ValueError, "requires a 4x4 or 2D 32-chip mesh"):
            SlidingWindowCache(mla)


def test_window_read_does_not_depend_on_storage_rows(monkeypatch, expect_error):
    """The 127 rows before a chunk match for 128- and 256-row rings, and a rewind keeps them up to rows - 127 tokens."""
    span, width = GLM54Config.LOOP_WINDOW_SIZE, 4
    monkeypatch.setattr(kv_cache_utils, "striped_cache_to_host", lambda storage, *_: storage)

    def ring(rows):
        layout = SlidingWindowLayout(2, 28, CHUNK, rows=rows)
        saved = torch.full((layout.chips, layout.saved_rows, width), -1)
        return SimpleNamespace(layout=layout, saved_kv=_HostStorage(saved), sp_axis=0)

    def save(cache, start, end):
        owner, base = cache.layout.entry(1, 27)
        tail = torch.arange(max(start, end - cache.layout.rows), end)
        cache.saved_kv.rows[owner, base + tail % cache.layout.rows] = tail[:, None].expand(-1, width)

    def read(cache, start):
        lo = max(0, start - span + 1)
        return torch.arange(lo, start), _window_rows(cache, 27, 1, lo, start)[:, 0]

    caches = [ring(span), ring(ROWS)]
    start = 0
    for end in (96, 100, 227, 230, CHUNK + 230, CHUNK + 485, 2 * CHUNK + 485):
        for cache in caches:
            if start:
                expected, actual = read(cache, start)
                assert_equal(expected, actual, name=f"{cache.layout.rows}-row window before {start}")
            save(cache, start, end)
        start = end
    for cache, limit in zip(caches, (1, GLM54Config.max_loop_rewind())):
        for rewind, kept in ((limit, True), (limit + 1, False)):
            expected, actual = read(cache, end - rewind)
            assert torch.equal(expected, actual) == kept, (cache.layout.rows, rewind)
    with expect_error(ValueError, "keeps 256 positions"):
        _window_rows(caches[1], 27, 1, 0, ROWS + 1)


class _HostStorage:
    """Saved rows on the host, [chip, row, width]."""

    def __init__(self, rows):
        self.rows = rows

    def device(self):
        return None

    def reshape(self, *shape):
        return self.rows.reshape(*shape)


@pytest.mark.parametrize("cache_first", [False, True])
def test_attention_semaphore_ownership(monkeypatch, cache_first):
    owner = object.__new__(TT_CCL)
    owner.mesh_device = owner.sub_device_crs = None
    owner.layer_shared = {}
    reserved = [object(), object()]
    owner._unclaimed_attention_semaphores = reserved.copy()
    extra = object()
    monkeypatch.setattr(ttnn, "create_global_semaphore", lambda *args: extra)
    monkeypatch.setattr(ttnn, "synchronize_device", lambda mesh: None)
    if cache_first:
        assert owner.get_sliding_window_semaphore() is reserved[0]
    dense = owner.get_ring_attention_semaphores()
    cache_semaphore = owner.get_sliding_window_semaphore()
    assert {cache_semaphore, *dense} == {extra, *reserved}
    assert owner.get_sliding_window_semaphore() is cache_semaphore
    assert owner.get_ring_attention_semaphores() is dense


@pytest.mark.parametrize("mesh_device, device_params", window_mesh_params(rows=(8, 4)), indirect=True)
@pytest.mark.skipif(not is_blackhole(), reason="Blackhole mesh")
@pytest.mark.timeout(300)
def test_sliding_window_cache_traced_write_matches_scalar_write(mesh_device, expect_error):
    mesh = mesh_device
    cache = make_sliding_window_cache(mesh)
    chunk = cache.layout.chunk
    index = TwoBankIndex(
        mesh,
        active_kv_base=LIMIT,
        window=128,
        chunk_global=chunk,
        query_rows=STRIPE,
        topk=2048,
        sp_axis=0,
        tp_sequence_sharded=True,
    )
    gen = torch.Generator().manual_seed(54)
    mapper = ttnn.ShardTensor2dMesh(mesh, mesh_shape=tuple(mesh.shape), dims=(2, None))
    values = tuple(
        ttnn.from_torch(
            torch.randn(1, 1, chunk, d, generator=gen, dtype=torch.bfloat16),
            device=mesh,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=mapper,
        )
        for d in (512, 64)
    )
    meta = [replicated_uint32_scalar(mesh, v) for v in (32, 0, chunk)]

    def write():
        cache.write(values, index.active_kv_metadata(meta), 1)

    ref = allocate_kv(mesh, 2 * chunk)
    with expect_error(IndexError, "28"):
        cache.save(meta, 27, prepare_next=True)
    with TracedStep(mesh, write) as traced:
        traced.capture()
        for s, n in [(0, chunk), (chunk + 96, chunk), (2 * chunk - 32, 129), (LIMIT - chunk, 127), (LIMIT - 32, 32)]:
            for x, v in zip(meta, (1, s, s + n)):
                ttnn.copy(replicated_uint32_scalar(mesh, v), x)
            traced.replay()
            actual = cache_bytes(cache.active_kv)
            # Same inputs and rotation, independent host scalar bindings and slot.
            ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
                ref,
                values[0],
                slot_idx=0,
                layer_idx=0,
                num_layers=1,
                kv_actual_global=s % chunk,
                valid_global=s % chunk + n,
                rope=values[1],
                cluster_axis=0,
                tp_axis=1,
            )
            expected = cache_bytes(ref)
            assert_equal(expected, actual, name=f"traced write start={s} count={n}")
            if s == 0:
                # The last layer of slot 1 exercises the padded 32-entry stride on 4x4.
                cache.save([*meta, None], 27)  # Production metadata also carries a RoPE field.
                chip, row = cache.layout.entry(1, 27)
                saved = cache_bytes(cache.saved_kv)[chip, row : row + ROWS]
                tail = torch.arange(chunk - ROWS, chunk)
                assert_equal(
                    expected[active_kv_rows(0, tail, chunk)], saved[tail % ROWS], name="saved KV slot 1 layer 27"
                )


def _usage(mesh):
    ttnn.synchronize_device(mesh)
    return {
        name: ttnn.get_memory_view(mesh, getattr(ttnn.BufferType, name)).total_bytes_allocated_per_bank
        for name in ("DRAM", "L1", "L1_SMALL")
    }


@pytest.mark.parametrize("mesh_device, device_params", two_bank_mesh_params(), indirect=True)
@pytest.mark.skipif(not is_blackhole(), reason="Blackhole mesh")
@pytest.mark.timeout(600)
def test_sliding_window_cache_reduces_dram_without_increasing_l1(mesh_device):
    mesh = mesh_device
    # Both stages own the same communication buffers before choosing a layout.
    get_tt_ccl(mesh)
    cache = allocate_kv(mesh, LIMIT + 4 * CHUNK, layers=28, slots=33)
    baseline = _usage(mesh)
    stride = cache.buffer_aligned_page_size()
    ttnn.deallocate(cache)
    cache = allocate_kv(mesh, LIMIT, layers=28, slots=33)
    state = make_sliding_window_cache(mesh)
    candidate = _usage(mesh)
    assert (
        stride
        == cache.buffer_aligned_page_size()
        == state.active_kv.buffer_aligned_page_size()
        == state.saved_kv.buffer_aligned_page_size()
    )
    assert candidate["DRAM"] < baseline["DRAM"]
    assert candidate["L1"] == baseline["L1"] and candidate["L1_SMALL"] == baseline["L1_SMALL"]
