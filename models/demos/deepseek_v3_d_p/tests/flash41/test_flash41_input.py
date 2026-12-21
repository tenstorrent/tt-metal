# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Flash prefill boundary, using the runner wire format and one capture for all requests."""

import pytest
import torch

import ttnn
from models.demos.common.prefill.prefill_chunk import PrefillChunk
from models.demos.deepseek_v3_d_p.tests.flash41.payload import CAPACITY, CHUNK, PAD, build_payload, read_shards
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.input import FlashInput
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.slot_storage import SlotStorage


def _check(stage, chunk, tokens, history):
    start, end = chunk.actual_start, chunk.actual_end
    valid = end - start
    current = history[chunk.slot_id]
    current[start:end] = tokens
    expected = torch.zeros(CHUNK, dtype=torch.long)
    expected[:valid] = tokens
    positions = torch.full_like(expected, PAD)
    positions[:valid] = torch.arange(start, end)
    tails = torch.full((32, 3), PAD)
    for chip in range(32):
        begin = start + chip * 160
        if 0 < begin < end:
            tails[chip] = current[begin - 3 : begin]
    assert torch.equal(read_shards(stage.tokens), expected.view(32, 160))
    assert torch.equal(read_shards(stage.positions), positions.view(32, 160))
    context = read_shards(stage.preceding)
    assert torch.equal(context[:, :3], tails)
    assert torch.equal(context[:, 3], (positions.view(32, 160) != PAD).sum(dim=1))
    # Full replicas catch writes into the next slot, a partial page or an old prefix.
    assert torch.equal(read_shards(stage.history), history.reshape(1, -1).expand(32, -1))


@pytest.mark.parametrize("mesh_device", [(8, 4)], indirect=True)
@pytest.mark.parametrize(
    "device_params",
    [dict(l1_small_size=24576, trace_region_size=32 << 20, fabric_config=ttnn.FabricConfig.FABRIC_2D_TORUS_XY)],
    indirect=True,
)
def test_flash41_input(mesh_device):
    mesh = mesh_device
    stage = FlashInput(SlotStorage(mesh, 2, CAPACITY))
    history = torch.zeros(2, CAPACITY, dtype=torch.long)
    first = PrefillChunk(0, 0, CHUNK)
    ids, meta, tokens = build_payload(mesh, first, 0)
    ids, meta = ttnn.to_device(ids, mesh), ttnn.to_device(meta, mesh)
    for _ in range(2):
        stage(ids, meta)
        _check(stage, first, tokens, history)
    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
    try:
        stage(ids, meta)
    finally:
        ttnn.end_trace_capture(mesh, trace, cq_id=0)

    def replay(chunk, seed):
        new_ids, new_meta, values = build_payload(mesh, chunk, seed)
        ttnn.copy_host_to_device_tensor(new_ids, ids)
        ttnn.copy_host_to_device_tensor(new_meta, meta)
        ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
        _check(stage, chunk, values, history)

    try:
        for k, bounds in enumerate(
            ((0, 0, 32), (1, 0, CHUNK), (0, 32, 79), (1, CHUNK, CHUNK + 1), (0, 32, 80), (1, 32, 80))
        ):
            replay(PrefillChunk(*bounds), k + 1)
        # Every 32-aligned start residue modulo the chunk, including a split
        # physical group and a wrapped last group. The prefix is populated.
        replay(first, 0)
        for start in range(0, CHUNK, 32):
            replay(PrefillChunk(0, start, start + CHUNK), start)
        replay(PrefillChunk(0, CHUNK, 2 * CHUNK), 7)
        replay(PrefillChunk(0, 2 * CHUNK, CAPACITY), 8)
        for _ in range(10):
            replay(first, 0)
    finally:
        ttnn.release_trace(mesh, trace)


@pytest.mark.parametrize("mesh_device", [(8, 4)], indirect=True)
@pytest.mark.parametrize(
    "device_params",
    [dict(l1_small_size=24576, trace_region_size=32 << 20, fabric_config=ttnn.FabricConfig.FABRIC_2D_TORUS_XY)],
    indirect=True,
)
def test_flash41_retained_page(mesh_device):
    """One replay graph joins a pending half-block without changing the wire record."""
    from models.demos.deepseek_v3_d_p.reference.deepseek_v41.schedule import SlotState

    mesh = mesh_device
    stage = FlashInput(SlotStorage(mesh, 2, CAPACITY), serving=True)
    ids, meta, _ = build_payload(mesh, PrefillChunk(0, 0, CHUNK), 0)
    ids, meta = ttnn.to_device(ids, mesh), ttnn.to_device(meta, mesh)
    for _ in range(2):
        stage(ids, meta)
    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
    try:
        stage(ids, meta)
    finally:
        ttnn.end_trace_capture(mesh, trace, cq_id=0)
    try:
        state = SlotState(2, CAPACITY)
        history = torch.zeros((2, CAPACITY), dtype=torch.long)
        plan = [
            (0, 0, CHUNK),
            (0, 0, 32),
            (1, 0, CHUNK),
            (0, 32, 79),
            (1, CHUNK, CHUNK + 1),
            (0, 32, 80),
            (1, 32, 80),
            (0, 0, 32),
            (0, 32, 32 + CHUNK),
            (1, 0, 96),
            (0, 5152, 5279),
            (1, 96, 192),
            (0, 0, 31),
            (0, 0, CHUNK),
        ]
        for seed, (slot, start, end) in enumerate(plan):
            c = PrefillChunk(slot, start, end)
            state.validate(c)
            new_ids, new_meta, values = build_payload(mesh, c, seed)
            ttnn.copy_host_to_device_tensor(new_ids, ids)
            ttnn.copy_host_to_device_tensor(new_meta, meta)
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
            begin = min(start, state.ends[slot])
            state.commit(c)
            assert torch.equal(read_shards(stage.committed)[:, ::16], torch.tensor(state.ends).expand(32, -1))
            stop = state.retained[slot]
            history[slot, start:stop] = values[: stop - start]
            live = max(begin, state.ends[slot])
            _check(stage, PrefillChunk(slot, begin, live), history[slot, begin:live].clone(), history)
            assert torch.equal(read_shards(meta), torch.tensor([slot, start, end]).expand(32, -1))
            assert torch.equal(read_shards(stage.compute_record), torch.tensor([slot, begin, end]).expand(32, -1))
            assert torch.equal(read_shards(stage.expert_span), torch.tensor([slot, 0, live - begin]).expand(32, -1))
    finally:
        ttnn.release_trace(mesh, trace)
