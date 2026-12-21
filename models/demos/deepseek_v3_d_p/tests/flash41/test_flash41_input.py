# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Flash prefill boundary, using the runner wire format and one capture for all requests."""

import pytest
import torch

import ttnn
from models.demos.common.prefill.prefill_chunk import PrefillChunk
from models.demos.deepseek_v3_d_p.tests.flash41.payload import (
    CAPACITY,
    CHUNK,
    PAD,
    ServingInput,
    build_payload,
    read_shards,
)
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.input import FlashInput
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.slot_storage import SlotStorage


def _check(stage, meta, chunk, values, reference):
    slot, start, end = chunk.slot_id, chunk.actual_start, chunk.actual_end
    begin, current = reference.append(chunk, values)
    tokens = current[begin:]
    valid = len(tokens)
    assert torch.equal(read_shards(stage.committed)[:, ::16], torch.tensor(reference.state.ends).expand(32, -1))
    assert torch.equal(read_shards(meta), torch.tensor([slot, start, end]).expand(32, -1))
    assert torch.equal(read_shards(stage.compute_record), torch.tensor([slot, begin, end]).expand(32, -1))
    assert torch.equal(read_shards(stage.expert_span), torch.tensor([slot, 0, valid]).expand(32, -1))
    expected = torch.zeros(CHUNK, dtype=torch.long)
    expected[:valid] = tokens
    positions = torch.full_like(expected, PAD)
    positions[:valid] = torch.arange(begin, begin + valid)
    tails = torch.full((32, 3), PAD)
    for chip in range(32):
        pos = begin + chip * 160
        if 0 < pos < len(current):
            tails[chip] = current[pos - 3 : pos]
    assert torch.equal(read_shards(stage.tokens), expected.view(32, 160))
    assert torch.equal(read_shards(stage.positions), positions.view(32, 160))
    context = read_shards(stage.preceding)
    assert torch.equal(context[:, :3], tails)
    assert torch.equal(context[:, 3], (positions.view(32, 160) != PAD).sum(dim=1))
    # Full replicas catch writes into the next slot, a partial page or an old prefix.
    assert torch.equal(read_shards(stage.history), reference.history.reshape(1, -1).expand(32, -1))


def _exercise(mesh, requests):
    stage = FlashInput(SlotStorage(mesh, 2, CAPACITY))
    reference = ServingInput()
    first = PrefillChunk(0, 0, CHUNK)
    ids, meta, tokens = build_payload(mesh, first, 0)
    ids, meta = ttnn.to_device(ids, mesh), ttnn.to_device(meta, mesh)
    for _ in range(2):
        stage(ids, meta)
        _check(stage, meta, first, tokens, reference)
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
        _check(stage, meta, chunk, values, reference)

    try:
        for seed, chunk in enumerate(requests):
            replay(chunk, seed)
    finally:
        ttnn.release_trace(mesh, trace)


@pytest.mark.parametrize("mesh_device", [(8, 4)], indirect=True)
@pytest.mark.parametrize(
    "device_params",
    [dict(l1_small_size=24576, trace_region_size=32 << 20, fabric_config=ttnn.FabricConfig.FABRIC_2D_TORUS_XY)],
    indirect=True,
)
def test_flash41_input(mesh_device):
    # Every start residue, including split and wrapped groups. The previous
    # request covers each prefix. Check both history pages and live rows.
    requests = [PrefillChunk(0, start, start + CHUNK) for start in range(0, CHUNK, 32)]
    requests.extend([PrefillChunk(0, CHUNK, 2 * CHUNK), PrefillChunk(0, 2 * CHUNK, CAPACITY)])
    requests.extend([PrefillChunk(0, 0, CHUNK)] * 10)
    _exercise(mesh_device, requests)


@pytest.mark.parametrize("mesh_device", [(8, 4)], indirect=True)
@pytest.mark.parametrize(
    "device_params",
    [dict(l1_small_size=24576, trace_region_size=32 << 20, fabric_config=ttnn.FabricConfig.FABRIC_2D_TORUS_XY)],
    indirect=True,
)
def test_flash41_retained_page(mesh_device):
    """One replay graph joins a pending half-block without changing the wire record."""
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
    _exercise(mesh_device, [PrefillChunk(*bounds) for bounds in plan])
