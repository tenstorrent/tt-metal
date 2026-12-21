# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Shared-window layout, exact encoded transfers and traced packed writer checks."""

from itertools import count

import pytest
import torch

import ttnn
from models.common.utility_functions import is_blackhole
from models.demos.deepseek_v3_d_p.tests.glm54.window_test_utils import (
    CHUNK,
    LIMIT,
    cache_bytes,
    replicated_uint32_scalar,
    reset_rows,
    seeded_rows,
    window_config,
    window_mesh_params,
    window_state,
    workspace_rows,
)
from models.demos.deepseek_v3_d_p.tests.measure.accuracy import assert_equal
from models.demos.deepseek_v3_d_p.tests.measure.determinism import check_determinism
from models.demos.deepseek_v3_d_p.tests.measure.trace import TracedStep
from models.demos.deepseek_v3_d_p.tt.glm54.shared_window import WindowLayout
from models.demos.deepseek_v3_d_p.tt.mla.two_bank import WINDOW_FORMATS, TwoBankIndex
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import init_mla_kv_cache


def test_window_layout(expect_error):
    layout = WindowLayout(33, 28, 5120)
    half = WindowLayout(33, 28, CHUNK, 16)
    assert half.history_rows == 8448
    assert half.entry(0, 15) == (15, 0)
    assert half.entry(0, 16) == (0, 128)
    assert half.entry(1, 27) == (11, 384)
    assert layout.history_rows == 4224
    for slot in range(layout.slots):
        for layer in range(layout.layers):
            assert layout.entry(slot, layer) == (layer, slot * 128)
    for slot, layer in [(-1, 0), (33, 0), (0, -1), (0, 28)]:
        with expect_error(IndexError, str(layer)):
            layout.entry(slot, layer)
    for args in [(0, 28, CHUNK), (1, 0, CHUNK), (1, 28, CHUNK, 8), (1, 28, CHUNK, 32, 64)]:
        with expect_error(ValueError, "Unsupported history geometry"):
            WindowLayout(*args)
    for chunk in (1024, CHUNK - 32):
        with expect_error(ValueError, "whole 32-row stripes"):
            WindowLayout(1, 28, chunk)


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


@pytest.mark.parametrize("mesh_device, device_params", window_mesh_params(), indirect=True)
@pytest.mark.skipif(not is_blackhole(), reason="Blackhole mesh")
@pytest.mark.timeout(300)
def test_history_transfer(mesh_device, expect_error):
    mesh = mesh_device
    state = window_state(mesh)
    mode = ttnn.experimental.WindowTransfer
    h = state.history
    expected = cache_bytes(h, mesh)
    assert not expected.any()
    seeds = count(542)

    def poison():
        reset_rows(state.workspace, seeded_rows(state.workspace, next(seeds)))
        return cache_bytes(state.workspace, mesh)

    # The production runtime includes a fourth, unrelated RoPE field.
    for slot, layer, s, e in [
        (0, 0, 0, 96),
        (1, 0, 0, CHUNK),
        (32, 27, 0, CHUNK),
        (0, 0, 96, 2656),
        (1, 0, CHUNK, 2624),
        (32, 27, CHUNK, 2687),
        (0, 0, 2656, 2785),
        (0, 0, 0, 1),  # Reuse after wrap and clear all stale rows.
        (0, 0, 0, 2016),
        (0, 0, 2016, 4576),
        (0, 0, 4576, 5088),
        (0, 0, 5088, 7648),
        (0, 0, 7648, 7679),
        (1, 27, 2624, 2784),  # two remote senders to owner 11
        (1, 0, 2784, 2912),
    ]:
        meta = [replicated_uint32_scalar(mesh, v) for v in (slot, s, e)] + [None]
        owner, base = state.layout.entry(slot, layer)
        before = poison()
        state.transfer(meta, layer, mode.RESTORE)
        if not s:
            expected[owner, base : base + 128].zero_()
        prev = torch.arange(max(0, s - 127), s)
        before[workspace_rows(s, prev)] = expected[owner, base + prev % 128]
        assert torch.equal(before, cache_bytes(state.workspace, mesh)), ("restore", slot, layer, s)
        state.transfer(meta, layer, mode.SAVE)
        fresh = torch.arange(max(s, e - 128), e)
        expected[owner, base + fresh % 128] = before[workspace_rows(s, fresh)]
        assert torch.equal(expected, cache_bytes(h, mesh)), ("save", slot, layer, s)
        assert torch.equal(before, cache_bytes(state.workspace, mesh))

    # Queue alternating updates on different owners without any host drains.
    # The next restore must see all of the previous save, including both senders.
    s, e = CHUNK, CHUNK + 224
    fresh = torch.arange(e - 128, e)
    prev = fresh[1:]
    save = [replicated_uint32_scalar(mesh, v) for v in (1, s, e)]
    restore = [replicated_uint32_scalar(mesh, v) for v in (1, e, e + 32)]
    patterns = torch.randint(256, (9, 16, 160, 656), generator=torch.Generator().manual_seed(54321), dtype=torch.uint8)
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
            reset_rows(state.workspace, tensors[tag])
            before[:, :160] = patterns[tag]
            if tag == layer:
                state.transfer(save, layer, mode.SAVE)
                expected[owner, base + fresh % 128] = before[workspace_rows(s, fresh)]
        state.transfer(restore, layer, mode.RESTORE)
        before[workspace_rows(e, prev)] = expected[owner, base + prev % 128]
    assert torch.equal(expected, cache_bytes(h, mesh))
    assert torch.equal(before, cache_bytes(state.workspace, mesh))

    # Capture once. Vary slots on the same owner and check every unselected entry, including padding.
    with expect_error(IndexError, "28"):
        state.transfer(save, 27, mode.SAVE_RESTORE)
    for layer in (0, 15, 26):
        meta = [replicated_uint32_scalar(mesh, v) for v in (0, 0, 0)]
        owner, base = state.layout.entry(0, layer + 1)
        expected[owner, base : base + 128].zero_()
        with TracedStep(mesh, lambda: state.save(meta, layer, prepare_next=True)) as traced:
            traced.capture()
            for slot, s, e in [(1, 2560, 2784), (32, 2656, 5216), (0, 96, 97), (1, 0, 32), (32, 5088, 5217)]:
                # Seed the successor from a different poisoned workspace.
                seed = poison()
                src, pos = state.layout.entry(slot, layer + 1)
                prev = torch.arange(max(0, s - 127), s)
                if s:
                    start = max(0, s - 128)
                    state.transfer([replicated_uint32_scalar(mesh, v) for v in (slot, start, s)], layer + 1, mode.SAVE)
                    rows = torch.arange(start, s)
                    expected[src, pos + rows % 128] = seed[workspace_rows(start, rows)]
                else:
                    expected[src, pos : pos + 128].zero_()
                before = poison()
                for x, v in zip(meta, (slot, s, e)):
                    ttnn.copy(replicated_uint32_scalar(mesh, v), x)
                traced.replay()
                dst, off = state.layout.entry(slot, layer)
                fresh = torch.arange(max(s, e - 128), e)
                expected[dst, off + fresh % 128] = before[workspace_rows(s, fresh)]
                before[workspace_rows(s, prev)] = expected[src, pos + prev % 128]
                assert torch.equal(expected, cache_bytes(h, mesh)), (slot, layer, s, "paired history")
                assert torch.equal(before, cache_bytes(state.workspace, mesh)), (slot, layer, s, "paired workspace")

    # Reject invalid device metadata before accessing either allocation.
    for invalid in [(33, 0, 32), (0, 32, 0), (0, 0, CHUNK + 1)]:
        meta = [replicated_uint32_scalar(mesh, v) for v in invalid]
        for transfer in (mode.RESTORE, mode.SAVE, mode.SAVE_RESTORE):
            state.transfer(meta, 0, transfer)
            assert torch.equal(expected, cache_bytes(h, mesh))
            assert torch.equal(before, cache_bytes(state.workspace, mesh))


@pytest.mark.parametrize("mesh_device, device_params", window_mesh_params(), indirect=True)
@pytest.mark.skipif(not is_blackhole(), reason="Blackhole mesh")
@pytest.mark.timeout(300)
def test_workspace_writer(mesh_device):
    mesh = mesh_device
    state = window_state(mesh)
    index = TwoBankIndex(
        mesh,
        workspace_base=LIMIT,
        window=128,
        chunk_global=CHUNK,
        query_rows=160,
        topk=2048,
        sp_axis=0,
        tp_sequence_sharded=True,
    )
    gen = torch.Generator().manual_seed(54)
    mapper = ttnn.ShardTensor2dMesh(mesh, mesh_shape=(4, 4), dims=(2, None))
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
    meta = [replicated_uint32_scalar(mesh, v) for v in (32, 0, CHUNK)]

    def write():
        state.write(values, index.workspace_metadata(meta), 1)

    ref = init_mla_kv_cache(
        cache_format=WINDOW_FORMATS["scaled_fp8"],
        hf_config=window_config("scaled_fp8"),
        mesh_device=mesh,
        seq_len=2 * CHUNK,
        mesh_shape=list(mesh.shape),
        sp_axis=0,
        num_kvpe_cache_layers=1,
        num_users=1,
        tp_axis=1,
    ).storage
    with TracedStep(mesh, write) as traced:
        traced.capture()
        for s, n in [(0, CHUNK), (5216, CHUNK), (10208, 129), (LIMIT - CHUNK, 127), (LIMIT - 32, 32)]:
            for x, v in zip(meta, (1, s, s + n)):
                ttnn.copy(replicated_uint32_scalar(mesh, v), x)
            traced.replay()
            actual = cache_bytes(state.workspace, mesh)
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
            assert torch.equal(actual, cache_bytes(ref, mesh)), (s, n)


@pytest.mark.parametrize("mesh_device, device_params", window_mesh_params(), indirect=True)
@pytest.mark.skipif(not is_blackhole(), reason="Blackhole mesh")
@pytest.mark.timeout(300)
def test_history_rejects(mesh_device, expect_error):
    mesh = mesh_device
    state = window_state(mesh, slots=1)
    args = dict(
        workspace=state.workspace,
        history=state.history,
        slot=replicated_uint32_scalar(mesh, 0),
        start=replicated_uint32_scalar(mesh, 32),
        end=replicated_uint32_scalar(mesh, 160),
        mode=ttnn.experimental.WindowTransfer.SAVE_RESTORE,
        layer=0,
        layers=32,
        slots=1,
        sp_axis=0,
        semaphore=state.semaphore,
    )
    transfer = ttnn.experimental.window_history_transfer
    transfer(**args)  # Layer, semaphore and metadata checks also apply on cache hits.
    core = ttnn.CoreCoord(1, 0)
    other = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])
    sharded = ttnn.from_torch(
        torch.zeros((1, 1, 32, 1), dtype=torch.int32),
        device=mesh,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=2),
    )
    wrong = window_state(mesh, "bf16", slots=1)

    def invalid_workspace(dtype):
        return ttnn.allocate_tensor_on_device(
            state.workspace.shape, dtype, ttnn.ROW_MAJOR_LAYOUT, mesh, state.workspace.memory_config()
        )

    replicated = invalid_workspace(state.workspace.dtype)
    bad_format = invalid_workspace(ttnn.bfloat16)
    bad_format.update_tensor_topology(state.workspace.tensor_topology())
    for message, change in [
        ("Invalid history layer", dict(layer=32)),
        ("Missing successor history", dict(layer=31)),
        ("persistent history semaphore", dict(semaphore=ttnn.create_global_semaphore(mesh, other, 0))),
        ("row-major DRAM", dict(start=ttnn.to_memory_config(args["start"], ttnn.L1_MEMORY_CONFIG))),
        ("Overlapping history buffers", dict(history=state.workspace)),
        ("full-width 32-row DRAM shards", dict(history=args["end"])),
        ("full-mesh", dict(workspace=replicated)),
        ("Expected GLM scaled FP8 or BF16 rows", dict(workspace=bad_format)),
        ("metadata replicated", dict(end=sharded)),
        (
            "uint32 scalar",
            dict(
                start=ttnn.from_torch(
                    torch.zeros(2, dtype=torch.int32),
                    dtype=ttnn.uint32,
                    device=mesh,
                    mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
                )
            ),
        ),
        ("32 chips on a 2D fabric", dict(sp_axis=2)),
        ("Invalid packed history", dict(slots=0)),
        ("Invalid packed history", dict(slots=2)),
        ("Invalid packed history", dict(slots=2**31)),
        ("matching history and workspace rows", dict(history=wrong.history)),
    ]:
        with expect_error(RuntimeError, message):
            transfer(**(args | change))


@pytest.mark.parametrize("fmt", list(WINDOW_FORMATS))
@pytest.mark.parametrize("mesh_device, device_params", window_mesh_params(), indirect=True)
@pytest.mark.skipif(not is_blackhole(), reason="Blackhole mesh")
@pytest.mark.timeout(300)
def test_history_determinism(mesh_device, fmt):
    """Rewind both allocations for each paired transfer. Check the two destinations independently."""
    mesh = mesh_device
    state = window_state(mesh, fmt, slots=1)
    history, workspace = state.history, state.workspace
    h, w = seeded_rows(history, 41), seeded_rows(workspace, 42)
    start, end = CHUNK + 224, CHUNK + 448
    meta = [replicated_uint32_scalar(mesh, v) for v in (0, start, end)]

    def reset():
        reset_rows(history, h)
        reset_rows(workspace, w)

    reset()
    expected_history, expected_workspace = cache_bytes(history, mesh), cache_bytes(workspace, mesh)
    fresh, prev = torch.arange(end - 128, end), torch.arange(start - 127, start)
    expected_history[0, fresh % 128] = expected_workspace[workspace_rows(start, fresh)]
    expected_workspace[workspace_rows(start, prev)] = expected_history[1, prev % 128]
    zero = meta[0]

    def step():
        reset()
        state.save(meta, 0, prepare_next=True)

        # Return owned, interleaved snapshots. The shared collector frees them after comparison.
        def snapshot(cache):
            rows = ttnn.experimental.deepseek_prefill.read_padded_kv_cache(
                cache,
                zero,
                zero,
                first_layer=0,
                num_read_layers=1,
                num_layers=1,
                chunk_size_global=16 * cache.shape[2],
                cluster_axis=0,
                tp_axis=1,
            )
            if fmt == "bf16":
                return ttnn.bitcast(rows, ttnn.uint16)
            return ttnn.typecast(rows, ttnn.bfloat16)  # exact conversion of the encoded uint8 bytes

        return snapshot(history), snapshot(workspace)

    failure = check_determinism(mesh, step, lambda: TracedStep(mesh, step))
    assert failure is None, failure
    assert_equal(expected_history, cache_bytes(history, mesh), name=f"{fmt} paired history")
    assert_equal(expected_workspace, cache_bytes(workspace, mesh), name=f"{fmt} paired workspace")


@pytest.mark.parametrize("mesh_device, device_params", window_mesh_params(), indirect=True)
@pytest.mark.skipif(not is_blackhole(), reason="Blackhole mesh")
@pytest.mark.timeout(300)
def test_history_scatter(mesh_device, monkeypatch):
    """One trace, including a split sender, partial eight-row groups, a wrap and a reused slot."""
    monkeypatch.setenv("TT_GLM54_HISTORY", "sharded")
    state = window_state(mesh_device, slots=2)
    reset_rows(state.history, seeded_rows(state.history, 201))
    expected = cache_bytes(state.history, mesh_device)
    meta = [replicated_uint32_scalar(mesh_device, v) for v in (0, 0, 0)]
    layer = 27
    with TracedStep(mesh_device, lambda: state.save(meta, layer, False)) as trace:
        trace.capture()
        expected[:, 216:224] = 0
        for seed, (slot, start, end) in enumerate(
            [
                (0, 0, 2560),
                (1, 0, 96),
                (0, 2560, 2624),
                (0, 2624, 2784),
                (1, 96, 2656),
                (0, 2784, 2911),
                (1, 2656, 2785),
                (0, 0, 1),
                (1, 0, 128),
                (1, 128, 259),
            ]
        ):
            reset_rows(state.workspace, seeded_rows(state.workspace, seed))
            before = cache_bytes(state.workspace, mesh_device)
            for target, v in zip(meta, (slot, start, end), strict=True):
                ttnn.copy(replicated_uint32_scalar(mesh_device, v), target)
            trace.replay()
            base = slot * 224 + layer * 8
            if not start:
                expected[:, base : base + 8] = 0
            pos = torch.arange(max(start, end - 128), end)
            expected[pos % 128 // 8, base + pos % 8] = before[workspace_rows(start, pos)]
            assert torch.equal(expected, cache_bytes(state.history, mesh_device)), (slot, start, end)
            assert torch.equal(before, cache_bytes(state.workspace, mesh_device))
