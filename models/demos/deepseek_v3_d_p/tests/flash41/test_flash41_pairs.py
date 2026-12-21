# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Trace Flash pair writes, slot selection and causal attention indices on Galaxy."""

import pytest
import torch

import ttnn
from models.demos.deepseek_v3_d_p.tests.flash41.payload import read_shards
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.history import History, select_pairs
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.slot_storage import DEPTH, SlotStorage


@pytest.mark.parametrize("mesh_device", [(8, 4)], indirect=True)
@pytest.mark.parametrize(
    "device_params",
    [dict(trace_region_size=64 << 20, fabric_config=ttnn.FabricConfig.FABRIC_2D_TORUS_XY)],
    indirect=True,
)
def test_pair_history(mesh_device):
    mesh = mesh_device
    cache = History(SlotStorage(mesh, 2, 10240), 2)

    def record(slot, start, end):
        return ttnn.from_torch(
            torch.tensor([slot, start, end]).reshape(1, 1, 1, 3),
            dtype=ttnn.uint32,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )

    def addresses(start, end):
        rows = torch.arange(start, start + 5120).reshape(1, -1)
        rows[rows >= end // 64 * 64] = 2**32 - 1
        return ttnn.from_torch(rows, dtype=ttnn.uint32, mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=1))

    meta = ttnn.to_device(record(0, 0, 5120), mesh)
    positions = ttnn.to_device(addresses(0, 5120), mesh)

    def payload(seed):
        x = torch.randn(1, 1, 2560, 512, generator=torch.Generator().manual_seed(seed)).bfloat16()
        return x, ttnn.from_torch(x, layout=ttnn.TILE_LAYOUT, mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=2))

    _, host = payload(0)
    x = ttnn.to_device(host, mesh)
    scores = ttnn.zeros((1, 1, 160, 10240), device=mesh, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
    indices = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, 160, 640]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )

    def run():
        cache.write(x, x[..., :128], meta)
        select_pairs(meta, scores, positions, indices, 2)

    for _ in range(2):
        run()
    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
    try:
        run()
    finally:
        ttnn.end_trace_capture(mesh, trace, cq_id=0)
    try:
        expected = torch.zeros((2, 5120, 512), dtype=torch.bfloat16)
        plan = ((0, 0, 5120), (1, 0, 2536), (1, 2496, 6072), (0, 5120, 10240), (1, 0, 31))
        for seed, (slot, start, end) in enumerate(plan):
            values, host = payload(seed + 1)
            ttnn.copy_host_to_device_tensor(host, x)
            ttnn.copy_host_to_device_tensor(record(slot, start, end), meta)
            ttnn.copy_host_to_device_tensor(addresses(start, end), positions)
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
            cap = end // 64 * 64
            n = max(0, (cap - start) // 2)
            expected[slot, start // 2 : start // 2 + n] = values[0, 0, :n]
            for dst, w in ((cache.kv, 512), (cache.keys, 128)):
                for chip in ttnn.get_device_tensors(ttnn.from_device(dst)):
                    assert torch.equal(ttnn.to_torch(chip).reshape(2, 5120, w), expected[:, :, :w])
            got = read_shards(indices).reshape(5120, 640)
            p = torch.arange(start, start + 5120)[:, None]
            col = torch.arange(640)
            count = (p + 1).clamp(max=128)
            pair = col - count
            window = slot * DEPTH + (p + 1 - count + col) % DEPTH
            valid = pair < ((p + 1) // 2).clamp(max=512)
            live = torch.where(pair < 0, window, torch.where(valid, 2 * DEPTH + pair, 2**32 - 1))
            pad = torch.where(col == 0, slot * DEPTH + start % DEPTH, 2**32 - 1)
            assert torch.equal(got, torch.where(p < cap, live, pad))
    finally:
        ttnn.release_trace(mesh, trace)

    # Reuse the compiled selector with new buffers and signed scores. For
    # query 5119 exactly 2560 pairs are visible. Ties must prefer earlier rows.
    row = (torch.arange(10240) % 11 - 5).bfloat16()
    values = row.expand(1, 1, 160, -1).contiguous()
    # Shared top-k treats both signs of BF16 zero and subnormals alike.
    values[0, 0, -2] = torch.tensor([0, -32768, 1, -32767], dtype=torch.int16).view(torch.bfloat16).repeat(2560)
    fresh_scores = ttnn.from_torch(values, device=mesh)
    fresh_indices = ttnn.zeros((1, 1, 160, 640), device=mesh, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
    fresh_meta = ttnn.to_device(record(1, 0, 5120), mesh)
    fresh_positions = ttnn.to_device(addresses(0, 5120), mesh)
    entries = mesh.num_program_cache_entries()
    select_pairs(fresh_meta, fresh_scores, fresh_positions, fresh_indices, 2)
    assert entries > 0 and mesh.num_program_cache_entries() == entries
    rows = read_shards(fresh_indices).reshape(5120, 640)
    assert torch.equal(rows[-2, 128:], 2 * DEPTH + torch.arange(512))
    selected = rows[-1]
    expected = row[:2560].argsort(descending=True, stable=True)[:512].sort().values
    assert selected[0] == DEPTH + 5120 - 128
    assert torch.equal(selected[128:], 2 * DEPTH + expected)


@pytest.mark.parametrize("mesh_device", [(8, 4)], indirect=True)
@pytest.mark.parametrize(
    "device_params",
    [dict(trace_region_size=64 << 20, fabric_config=ttnn.FabricConfig.FABRIC_2D_TORUS_XY)],
    indirect=True,
)
def test_two_level_pair_ids(mesh_device):
    """Compare complete Flash lists across a traced cutover, including partial blocks and padding."""
    mesh = mesh_device
    width = 133120
    values = torch.randn(1, 1, 160, width, generator=torch.Generator().manual_seed(41)).bfloat16()
    values[0, 0, 0].fill_(-5)  # The tie is clipped by both candidate counts.
    values[0, 0, 1] = (torch.arange(width) % 11 - 5).bfloat16()
    values[0, 0, 2] = torch.tensor([0, -32768, 1, -32767], dtype=torch.int16).view(torch.bfloat16).repeat(width // 4)
    # For chip zero at start 131072, row 3 sees 65538 pairs. The next key is stale.
    values[0, 0, 3, 65537:65539] = torch.tensor([100, 200])
    scores = ttnn.from_torch(values, device=mesh)
    maxima = ttnn.from_torch(values.view(1, 1, 160, -1, 32).amax(-1), device=mesh)
    control, trial = [
        ttnn.zeros((1, 1, 160, 640), device=mesh, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT) for _ in range(2)
    ]

    def inputs(start, end):
        record = ttnn.from_torch(
            torch.tensor([1, start, end]).reshape(1, 1, 1, 3),
            dtype=ttnn.uint32,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        rows = torch.arange(start, start + 5120).reshape(1, -1)
        rows[rows >= end // 64 * 64] = 2**32 - 1
        return record, ttnn.from_torch(rows, dtype=ttnn.uint32, mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=1))

    meta, positions = [ttnn.to_device(x, mesh) for x in inputs(0, 5120)]

    def run():
        select_pairs(meta, scores, positions, control, 2)
        select_pairs(meta, scores, positions, trial, 2, block_max=maxima, two_level_cutover=65537)

    for _ in range(2):
        run()
    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
    try:
        run()
    finally:
        ttnn.end_trace_capture(mesh, trace, cq_id=0)
    try:
        for start, end in ((0, 5120), (131072, 136192), (260096, 265119), (0, 31)):
            record, rows = inputs(start, end)
            ttnn.copy_host_to_device_tensor(record, meta)
            ttnn.copy_host_to_device_tensor(rows, positions)
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
            got = read_shards(trial).reshape(5120, 640)
            assert torch.equal(got, read_shards(control).reshape_as(got))
            if start:
                for row in (0, 1, 2, 3, 159):
                    visible = (start + row + 1) // 2
                    x = values[0, 0, row, :visible].float()
                    x[x.abs() < torch.finfo(torch.bfloat16).tiny] = 0
                    expected = x.argsort(descending=True, stable=True)[:512].sort().values
                    assert torch.equal(got[row, 128:], 2 * DEPTH + expected)
            padding = got[end // 64 * 64 - start :]
            assert (padding[:, 0] == DEPTH + start % DEPTH).all()
            assert (padding[:, 1:] == 2**32 - 1).all()
    finally:
        ttnn.release_trace(mesh, trace)
