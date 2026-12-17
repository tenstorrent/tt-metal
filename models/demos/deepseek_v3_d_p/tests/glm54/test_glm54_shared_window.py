# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Shared-window layout, exact encoded transfers and traced packed writer checks."""

from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import ttnn
from models.common.utility_functions import is_blackhole
from models.demos.deepseek_v3_d_p.tests.glm54.test_glm54_two_bank import (
    CHUNK,
    _config,
    _mesh_params,
    _scalar,
    ring_writes_model,
)
from models.demos.deepseek_v3_d_p.tt.glm54.shared_window import SharedWindow, WindowLayout
from models.demos.deepseek_v3_d_p.tt.mla.two_bank import WINDOW_FORMATS, TwoBankIndex
from models.demos.deepseek_v3_d_p.tt.tt_ccl import get_tt_ccl
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import init_mla_kv_cache, striped_cache_to_host

LIMIT = 1064960
LAYOUT = WindowLayout(33, 28, CHUNK)


@pytest.mark.parametrize("banks", [7, 8])
def test_fixed_sources(banks):
    seen = set()
    counts = Counter()
    for slot in range(33):
        for layer in range(28):
            owner, base = LAYOUT.entry(slot, layer)
            assert (owner, base) == ((28 * slot + layer) % 32, (28 * slot + layer) // 32 * 128)
            counts[owner] += 1
            shards = list(LAYOUT.shards(slot, layer, banks=banks, address=4096, stride=704))
            assert [p for p, *_ in shards] == [0, 32, 64, 96]
            for p, chip, bank, addr, length in shards:
                assert chip == owner and length == 22528
                assert ((addr - 4096) // length * banks + bank) * 32 == base + p
                assert (chip, bank, addr) not in seen
                seen.add((chip, bank, addr))
    assert Counter(counts.values()) == {29: 28, 28: 4}
    assert LAYOUT.history_rows == 3712


@pytest.mark.parametrize("history_first", [False, True])
def test_attention_semaphore_ownership(monkeypatch, history_first):
    from models.demos.deepseek_v3_d_p.tt.tt_ccl import TT_CCL

    owner = object.__new__(TT_CCL)
    owner.mesh_device = owner.sub_device_crs = None
    owner.layer_shared = {}
    reserved = [object(), object()]
    owner._unclaimed_attention_semaphores = reserved.copy()
    extra = object()
    monkeypatch.setattr(ttnn, "create_global_semaphore", lambda *args: extra)
    monkeypatch.setattr(ttnn, "synchronize_device", lambda mesh: None)
    if history_first:
        assert owner.get_window_history_semaphore() is reserved[0]
    dense = owner.get_ring_attention_semaphores()
    history = owner.get_window_history_semaphore()
    assert {history, *dense} == {extra, *reserved}
    assert owner.get_window_history_semaphore() is history
    assert owner.get_ring_attention_semaphores() is dense


def test_window_addressing():
    # A query's keys form a contiguous slice of the live span. Compare the
    # whole span with the four-chunk writer and check every query's endpoints.
    ring = np.full(4 * CHUNK, -1)
    scratch = np.full(2 * CHUNK, -1)
    for offset in range(0, CHUNK, 32):
        for start in (offset, LIMIT - 2 * CHUNK + offset if offset else LIMIT - CHUNK):
            for length in (1, 31, 32, 64, 127, 128, 129, CHUNK - 1, CHUNK):
                end = start + length
                prev = np.arange(max(0, start - 127), start)
                new = np.arange(start, end)
                ring.fill(-1)
                for lo, hi in ((max(0, start - CHUNK), start), (start, end)):
                    for a, b in ring_writes_model(lo, hi):
                        ring[a:b] = lo + np.arange(b - a)
                scratch.fill(-1)
                scratch[(offset + prev - start) % (2 * CHUNK)] = prev
                scratch[offset : offset + length] = new
                live = np.arange(max(0, start - 127), end)
                rows = (offset + live - start) % (2 * CHUNK)
                np.testing.assert_array_equal(rows % CHUNK, live % CHUNK)
                np.testing.assert_array_equal(scratch[rows], ring[2 * CHUNK + live % (2 * CHUNK)])
                np.testing.assert_array_equal(scratch[rows], live)
                left = np.maximum(0, new - 127)
                np.testing.assert_array_equal(scratch[(offset + left - start) % (2 * CHUNK)], left)
                np.testing.assert_array_equal(scratch[offset + new - start], new)


def test_snapshot_reuse():
    history = np.full((32, LAYOUT.history_rows), -1)
    for epoch in (0, 1):
        for start, end in ((0, 32), (32, 96), (96, 5216), (5216, 5280), (5280, 5409)):
            for slot in (0, 1, 32):
                for layer in (0, 1, 27):
                    chip, base = LAYOUT.entry(slot, layer)
                    h = history[chip, base : base + 128]
                    if start == 0:
                        h.fill(-1)
                    tag = (epoch * 1000 + slot * 28 + layer) * LIMIT
                    old = np.arange(max(0, start - 127), start)
                    np.testing.assert_array_equal(h[old % 128], tag + old)
                    fresh = np.arange(max(start, end - 128), end)
                    h[fresh % 128] = tag + fresh
                    retained = np.arange(max(0, end - 128), end)
                    np.testing.assert_array_equal(h[retained % 128], tag + retained)
                    assert np.all(h[end:] == -1)


def _state(mesh, fmt="scaled_fp8", slots=33, layers=28):
    config = _config(fmt)
    config.loop_first_layer, config.loop_last_layer = 26, 26 + layers - 1
    return SharedWindow(
        SimpleNamespace(
            config=config,
            mesh_device=mesh,
            slot_num=slots,
            active_seq_len=CHUNK,
            sp_axis=0,
            tp_shard_kv_axis=1,
            sparse_kv_cache_format=WINDOW_FORMATS[fmt],
            tt_ccl=get_tt_ccl(mesh),
        )
    )


def _bytes(t, mesh):
    return striped_cache_to_host(t, mesh, 0).contiguous().view(torch.uint8).reshape(32, t.shape[2], -1)


def _rows(start, positions):
    r = (start % CHUNK + positions - start) % (2 * CHUNK)
    return r // 160 % 32, r // CHUNK * 160 + r % 160


def _poison_workspace(state, mesh, gen):
    bf16 = state.workspace.dtype == ttnn.bfloat16
    row_bytes = 1152 if bf16 else 656
    for a in (0, CHUNK):
        pattern = torch.randint(256, (1, 1, 32 * 160, row_bytes), generator=gen, dtype=torch.uint8)
        rows = ttnn.from_torch(
            pattern.view(torch.bfloat16) if bf16 else pattern,
            dtype=ttnn.bfloat16 if bf16 else ttnn.uint8,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=2),
        )
        rows.update_tensor_topology(state.workspace.tensor_topology())
        ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
            state.workspace, rows, slot_idx=0, layer_idx=0, num_layers=1, kv_actual_global=a, cluster_axis=None
        )
    return _bytes(state.workspace, mesh)


@pytest.mark.parametrize("mesh_device, device_params", _mesh_params(), indirect=True)
@pytest.mark.skipif(not is_blackhole(), reason="Blackhole mesh")
@pytest.mark.timeout(300)
def test_history_placement_cache_identity(mesh_device, monkeypatch, expect_error):
    """One entry gives both placements the same tensor geometry but different owners."""
    mesh = mesh_device
    monkeypatch.delenv("TT_GLM54_WINDOW_LOCAL_HISTORY", raising=False)
    fixed = _state(mesh, slots=1, layers=1)
    monkeypatch.setenv("TT_GLM54_WINDOW_LOCAL_HISTORY", "1")
    local = _state(mesh, slots=1, layers=1)
    assert fixed.workspace is local.workspace
    assert fixed.history.shape == local.history.shape
    assert fixed.semaphore is not None and local.semaphore is None
    with expect_error(ValueError, "no single source"):
        list(local.shards(0, 0))

    meta = [_scalar(mesh, v) for v in (0, 0, 2048)]
    gen = torch.Generator().manual_seed(543)
    for state, owner in ((fixed, 0), (local, 12), (fixed, 0), (local, 12)):
        source = _poison_workspace(state, mesh, gen)
        state.transfer(meta, 0, ttnn.experimental.WindowTransfer.SAVE)
        result = _bytes(state.history, mesh)
        expected = torch.zeros_like(result)
        expected[owner] = source[12, :128]
        assert torch.equal(result, expected)


@pytest.mark.parametrize("window_format", ["scaled_fp8", "bf16"])
@pytest.mark.parametrize("mesh_device, device_params", _mesh_params(), indirect=True)
@pytest.mark.skipif(not is_blackhole(), reason="Blackhole mesh")
@pytest.mark.timeout(600)
def test_local_history_transfer(mesh_device, monkeypatch, window_format):
    """Check all physical rows, including unowned rows on chips with stale histories."""
    monkeypatch.setenv("TT_GLM54_WINDOW_LOCAL_HISTORY", "1")
    mesh = mesh_device
    state = _state(mesh, window_format, slots=2, layers=2)
    assert state.layout.local_history and state.semaphore is None
    mode = ttnn.experimental.WindowTransfer
    gen = torch.Generator().manual_seed(542)
    expected = _bytes(state.history, mesh)
    assert expected.shape[:2] == (32, 4 * 128) and not expected.any()
    meta = [_scalar(mesh, 0) for _ in range(3)]

    def check(slot, start, end, layer, op, replay=None):
        for dst, value in zip(meta, (slot, start, end), strict=True):
            ttnn.copy(_scalar(mesh, value), dst)
        scratch = _poison_workspace(state, mesh, gen)
        if replay is None:
            state.transfer(meta, layer, op)
        else:
            ttnn.execute_trace(mesh, replay, cq_id=0, blocking=True)
        if slot < 2 and start <= end <= start + CHUNK:
            base = (slot * 2 + layer) * 128
            if op != mode.RESTORE:
                q = torch.arange(max(start, end - 128), end)
                expected[q // 160 % 32, base + q % 128] = scratch[_rows(start, q)]
            if op != mode.SAVE:
                if op == mode.SAVE_RESTORE:
                    base += 128
                if not start:
                    expected[:, base : base + 128].zero_()
                q = torch.arange(max(0, start - 127), start)
                scratch[_rows(start, q)] = expected[q // 160 % 32, base + q % 128]
        label = (slot, start, end, layer, op)
        assert torch.equal(_bytes(state.history, mesh), expected), ("history", label)
        assert torch.equal(_bytes(state.workspace, mesh), scratch), ("workspace", label)

    # Warm up and capture a single producer/consumer boundary. The first two
    # chunks end on two chips (48+80 rows) and one chip (128 rows), respectively.
    check(0, 0, 0, 0, mode.SAVE_RESTORE)
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    state.transfer(meta, 0, mode.SAVE_RESTORE)
    ttnn.end_trace_capture(mesh, tid, cq_id=0)
    try:
        for slot, start, end in [
            (0, 0, 2000),
            (1, 0, 2048),
            (0, 2000, 2048),
            (1, 2048, 2049),
            (0, 2048, 5152),
            (1, 2049, 5120),
            (0, 5152, 10272),
            (1, 5120, 10240),
            (0, 0, 1),
        ]:
            check(slot, start, end, 0, mode.RESTORE)
            check(slot, start, end, 0, mode.SAVE_RESTORE, tid)
            check(slot, start, end, 1, mode.SAVE)
        for args in [(2, 0, 32), (0, 32, 0), (0, 0, CHUNK + 1)]:
            check(*args, 0, mode.SAVE_RESTORE, tid)
    finally:
        ttnn.release_trace(mesh, tid)


@pytest.mark.parametrize("mesh_device, device_params", _mesh_params(), indirect=True)
@pytest.mark.skipif(not is_blackhole(), reason="Blackhole mesh")
@pytest.mark.timeout(300)
def test_history_transfer(mesh_device, monkeypatch):
    monkeypatch.delenv("TT_GLM54_WINDOW_LOCAL_HISTORY", raising=False)
    mesh = mesh_device
    state = _state(mesh)
    mode = ttnn.experimental.WindowTransfer
    h = state.history
    print("History", h.shape, h.buffer_aligned_page_size(), list(state.shards(32, 27)))
    expected = _bytes(h, mesh)
    assert not expected.any()
    gen = torch.Generator().manual_seed(542)

    def poison():
        return _poison_workspace(state, mesh, gen)

    # The production runtime includes a fourth, unrelated RoPE field.
    for slot, layer, s, e in [
        (0, 0, 0, 96),
        (1, 0, 0, CHUNK),
        (32, 27, 0, CHUNK),
        (0, 0, 96, 5216),
        (1, 0, CHUNK, 5184),
        (32, 27, CHUNK, 5247),
        (0, 0, 5216, 5345),
        (0, 0, 0, 1),
        (1, 0, 5184, 5344),  # two remote senders to owner 28
        (1, 0, 5344, 5472),
    ]:
        meta = [_scalar(mesh, v) for v in (slot, s, e)] + [None]
        owner, base = state.layout.entry(slot, layer)
        before = poison()
        state.transfer(meta, layer, mode.RESTORE)
        if not s:
            expected[owner, base : base + 128].zero_()
        prev = torch.arange(max(0, s - 127), s)
        before[_rows(s, prev)] = expected[owner, base + prev % 128]
        assert torch.equal(before, _bytes(state.workspace, mesh)), ("restore", slot, layer, s)
        state.transfer(meta, layer, mode.SAVE)
        fresh = torch.arange(max(s, e - 128), e)
        expected[owner, base + fresh % 128] = before[_rows(s, fresh)]
        assert torch.equal(expected, _bytes(h, mesh)), ("save", slot, layer, s)
        assert torch.equal(before, _bytes(state.workspace, mesh))

    # Queue alternating updates on different owners without any host drains.
    # The next restore must see all of the previous save, including both senders.
    s, e = CHUNK, CHUNK + 224
    fresh = torch.arange(e - 128, e)
    prev = fresh[1:]
    save = [_scalar(mesh, v) for v in (1, s, e)]
    restore = [_scalar(mesh, v) for v in (1, e, e + 32)]
    patterns = torch.randint(256, (9, 32, 160, 656), generator=gen, dtype=torch.uint8)
    tensors = []
    for pattern in patterns:
        rows = ttnn.from_torch(
            pattern.view(1, 1, CHUNK, 656),
            device=mesh,
            dtype=ttnn.uint8,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=2),
        )
        rows.update_tensor_topology(state.workspace.tensor_topology())
        tensors.append(rows)
    for layer in range(8):
        owner, base = state.layout.entry(1, layer)
        for tag in (layer, 8):
            ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
                state.workspace,
                tensors[tag],
                slot_idx=0,
                layer_idx=0,
                num_layers=1,
                kv_actual_global=0,
                cluster_axis=None,
            )
            before[:, :160] = patterns[tag]
            if tag == layer:
                state.transfer(save, layer, mode.SAVE)
                expected[owner, base + fresh % 128] = before[_rows(s, fresh)]
        state.transfer(restore, layer, mode.RESTORE)
        before[_rows(e, prev)] = expected[owner, base + prev % 128]
    assert torch.equal(expected, _bytes(h, mesh))
    assert torch.equal(before, _bytes(state.workspace, mesh))

    # Capture the paired call once and vary device scalars. Save owner 31
    # wraps to restore owner 0 for (slot 1, layer 3). With start=5120 both
    # directions can land at chip 31. Check the entire allocation on every
    # replay, including padding and all unselected entries.
    for layer in (0, 3, 26):
        meta = [_scalar(mesh, v) for v in (0, 0, 0)]
        state.transfer(meta, layer, mode.SAVE_RESTORE)
        owner, base = state.layout.entry(0, layer + 1)
        expected[owner, base : base + 128].zero_()
        ttnn.synchronize_device(mesh)
        tid = ttnn.begin_trace_capture(mesh, cq_id=0)
        state.transfer(meta, layer, mode.SAVE_RESTORE)
        ttnn.end_trace_capture(mesh, tid, cq_id=0)
        try:
            for slot, s, e in [(1, 5120, 5344), (32, 5216, 10336), (0, 96, 97), (1, 0, 32), (32, 10208, 10337)]:
                # Seed the successor from a different poisoned workspace.
                seed = poison()
                src, pos = state.layout.entry(slot, layer + 1)
                prev = torch.arange(max(0, s - 127), s)
                if s:
                    start = max(0, s - 128)
                    state.transfer([_scalar(mesh, v) for v in (slot, start, s)], layer + 1, mode.SAVE)
                    rows = torch.arange(start, s)
                    expected[src, pos + rows % 128] = seed[_rows(start, rows)]
                else:
                    expected[src, pos : pos + 128].zero_()
                before = poison()
                for x, v in zip(meta, (slot, s, e)):
                    ttnn.copy(_scalar(mesh, v), x)
                ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
                dst, off = state.layout.entry(slot, layer)
                fresh = torch.arange(max(s, e - 128), e)
                expected[dst, off + fresh % 128] = before[_rows(s, fresh)]
                before[_rows(s, prev)] = expected[src, pos + prev % 128]
                assert torch.equal(expected, _bytes(h, mesh)), (slot, layer, s, "paired history")
                assert torch.equal(before, _bytes(state.workspace, mesh)), (slot, layer, s, "paired workspace")
        finally:
            ttnn.release_trace(mesh, tid)

    # Slot 33 starts in the unused final entry of owner 28. A missing
    # boundary check would modify observable padding rather than another allocation.
    for invalid in [(33, 0, 32), (0, 32, 0), (0, 0, CHUNK + 1)]:
        meta = [_scalar(mesh, v) for v in invalid]
        for transfer in (mode.RESTORE, mode.SAVE, mode.SAVE_RESTORE):
            state.transfer(meta, 0, transfer)
            assert torch.equal(expected, _bytes(h, mesh))
            assert torch.equal(before, _bytes(state.workspace, mesh))


@pytest.mark.parametrize("mesh_device, device_params", _mesh_params(), indirect=True)
@pytest.mark.skipif(not is_blackhole(), reason="Blackhole mesh")
@pytest.mark.timeout(300)
def test_workspace_writer(mesh_device, monkeypatch):
    monkeypatch.setenv("TT_GLM54_EXPERIMENTAL_SHARED_WINDOW", "1")
    mesh = mesh_device
    state = _state(mesh)
    index = TwoBankIndex(
        mesh,
        ring_base=LIMIT,
        window=128,
        chunk_global=CHUNK,
        query_rows=160,
        topk=2048,
        sp_axis=0,
        tp_sequence_sharded=True,
    )
    gen = torch.Generator().manual_seed(54)
    mapper = ttnn.ShardTensor2dMesh(mesh, mesh_shape=(8, 4), dims=(2, None))
    values = tuple(
        ttnn.from_torch(
            torch.randn(1, 1, CHUNK, d, generator=gen, dtype=torch.bfloat16),
            device=mesh,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=mapper,
        )
        for d in (512, 64)
    )
    meta = [_scalar(mesh, v) for v in (32, 0, CHUNK)]

    def write():
        state.write(values, index.workspace_metadata(meta), 1)

    ref = init_mla_kv_cache(
        cache_format=WINDOW_FORMATS["scaled_fp8"],
        hf_config=_config("scaled_fp8"),
        mesh_device=mesh,
        seq_len=2 * CHUNK,
        mesh_shape=list(mesh.shape),
        sp_axis=0,
        num_kvpe_cache_layers=1,
        num_users=1,
        tp_axis=1,
    ).storage
    write()
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    write()
    ttnn.end_trace_capture(mesh, tid, cq_id=0)
    try:
        for s, n in [(0, CHUNK), (5216, CHUNK), (10208, 129), (LIMIT - CHUNK, 127), (LIMIT - 32, 32)]:
            for x, v in zip(meta, (1, s, s + n)):
                ttnn.copy(_scalar(mesh, v), x)
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
            actual = _bytes(state.workspace, mesh)
            # Same inputs and rotation, independent host scalar bindings and slot.
            ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
                ref,
                values[0],
                slot_idx=0,
                layer_idx=0,
                num_layers=1,
                kv_actual_global=s % CHUNK,
                valid_global=s % CHUNK + n,
                rope=values[1],
                cluster_axis=0,
                tp_axis=1,
            )
            assert torch.equal(actual, _bytes(ref, mesh)), (s, n)
    finally:
        ttnn.release_trace(mesh, tid)


@pytest.mark.parametrize("mesh_device, device_params", _mesh_params(), indirect=True)
@pytest.mark.skipif(not is_blackhole(), reason="Blackhole mesh")
@pytest.mark.timeout(300)
def test_sdpa_history_cache_hit(mesh_device, monkeypatch):
    """Rebind both halves of a cached program, including the history layer and all addresses."""
    from models.demos.deepseek_v3_d_p.tt.mla.sparse_kv_dispatch import dispatch_grids

    mesh = mesh_device
    monkeypatch.setenv("TT_GLM54_WINDOW_LOCAL_HISTORY", "1")
    grid, _ = dispatch_grids(mesh.compute_with_storage_grid_size(), 160)
    gen = torch.Generator().manual_seed(54)

    def upload(x, dtype=ttnn.bfloat16):
        return ttnn.from_torch(
            x, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)
        )

    # Keep both sets live so the allocator cannot hand the second call the first call's addresses.
    live = []
    for layer, (slot, start, end) in enumerate(((0, 0, 2048), (1, CHUNK, 2 * CHUNK))):
        state = _state(mesh, "bf16", slots=2, layers=3)
        if layer:
            source = state.workspace
            state.workspace = ttnn.allocate_tensor_on_device(source.spec, mesh)
            state.workspace.update_tensor_topology(source.tensor_topology())
        scratch = _poison_workspace(state, mesh, gen)
        history = _bytes(state.history, mesh)
        meta = [_scalar(mesh, value) for value in (slot, start, end)]
        q = upload(torch.randn(1, 32, 160, 576, generator=gen))
        kv = upload(torch.randn(1, 1, 64, 576, generator=gen))
        idx = upload(torch.arange(32 * layer, 32 * layer + 32).repeat(1, 1, 160, 1).int(), ttnn.uint32)
        kwargs = dict(v_dim=512, kv_format=WINDOW_FORMATS["bf16"].sparse_sdpa_format, scale=0.04, k_chunk_size=32)
        expected = ttnn.transformer.sparse_sdpa(q, kv, idx, sub_core_grids=grid, **kwargs)
        entries = mesh.num_program_cache_entries()
        got = ttnn.experimental.sparse_sdpa_with_history(
            q,
            kv,
            idx,
            **kwargs,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            attention_grid=grid,
            history_core=ttnn.CoreCoord(8, 9),
            workspace=state.workspace,
            history=state.history,
            slot=meta[0],
            start=meta[1],
            end=meta[2],
            layer=layer,
            layers=3,
            slots=2,
            sp_axis=0,
        )
        ttnn.synchronize_device(mesh)
        assert mesh.num_program_cache_entries() == entries + (1 if layer == 0 else 0)
        buffers = (state.workspace, state.history, *meta, q, kv, idx, got)
        if live:
            assert all(a.buffer_address() != b.buffer_address() for a, b in zip(buffers, live[0], strict=True))
        live.append(buffers)
        for a, b in zip(ttnn.get_device_tensors(got), ttnn.get_device_tensors(expected), strict=True):
            assert torch.equal(ttnn.to_torch(a), ttnn.to_torch(b))
        if layer == 0:
            history[12, :128] = scratch[12, :128]
        else:
            # Slot 1, layer 1 is entry 4. The previous 127 rows come from the zeroed successor.
            history[31, 512:640] = scratch[31, 32:160]
            scratch[31, 193:320] = 0
        assert torch.equal(_bytes(state.history, mesh), history)
        assert torch.equal(_bytes(state.workspace, mesh), scratch)
