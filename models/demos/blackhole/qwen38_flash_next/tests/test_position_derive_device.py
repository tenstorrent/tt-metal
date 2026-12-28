# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The fused position derive on one die at every resident allocated context, in its single form and its lane form:
its outputs against the torch oracle and its staging inside the circular buffer it declares (an L1 tensor placed
right above that buffer, on every core the program runs on, stays unchanged)."""

import os

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.ttnn import qsa
from models.demos.blackhole.qwen38_flash_next.ttnn.builder import RESIDENT_QSA_CACHE_CAPACITIES
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import position_derive as pd
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

pytestmark = pytest.mark.skipif(os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires a held device")

TABLE_ROWS = 64
ROW_BYTES = 1024  # a row of the L1 tensors: 256 uint32
NEIGHBOUR_ROWS = 32  # the L1 tensor above the stage: 32 KB on each core
LANES = 8
U32, BF16, RM = ttnn.uint32, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT
CORE = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
LANE_CORES = ttnn.CoreRangeSet(
    [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(pd.LANE_COLUMNS - 1, pd.TILE // pd.LANE_COLUMNS - 1))]
)


def _upload(mesh, host, dtype):
    return ttnn.from_torch(host, dtype=dtype, layout=RM, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def _bits(tensor) -> torch.Tensor:
    return ttnn.to_torch(tensor).to(torch.int64) & 0xFFFFFFFF


def _tables(mesh, seed):
    generator = torch.Generator().manual_seed(seed)
    hosts = [torch.randn(TABLE_ROWS, qsa.ROPE_DIM, generator=generator).bfloat16() for _ in range(2)]
    return hosts, [_upload(mesh, t.reshape(1, 1, TABLE_ROWS, qsa.ROPE_DIM), BF16) for t in hosts]


def _derive(mesh, tables, position, shift, blocks):
    position_t = _upload(mesh, torch.tensor([[[[position]]]], dtype=torch.int32), U32)
    shift_t = _upload(mesh, torch.tensor([[[[shift]]]], dtype=torch.int32), U32)
    outs = pd.position_derive(position_t, *tables, blocks=blocks, rope_shift=shift_t)
    ttnn.deallocate(position_t)
    ttnn.deallocate(shift_t)
    return outs


def _derive_lanes(mesh, tables, positions, shifts, blocks):
    offsets = qsa.lane_kv_offsets(LANES, blocks * qsa.COMPRESS_RATIO)
    rows = [
        _upload(mesh, torch.tensor(values, dtype=torch.int32).reshape(1, 1, 1, pd.TILE), U32)
        for values in (positions, offsets, shifts)
    ]
    outs = pd.position_derive_lanes(rows[0], rows[1], *tables, blocks=blocks, lanes=LANES, rope_shift_row=rows[2])
    for row in rows:
        ttnn.deallocate(row)
    return outs


def _declared_stage(monkeypatch, derive) -> int:
    """The bytes of the one CB ``derive()`` declares (its outputs are freed)."""

    declared = []
    cb_descriptor = fp.cb_descriptor

    def recording_cb_descriptor(index, dtype, page_bytes, pages, cores, **kwargs):
        declared.append(page_bytes * pages)
        return cb_descriptor(index, dtype, page_bytes, pages, cores, **kwargs)

    monkeypatch.setattr(fp, "cb_descriptor", recording_cb_descriptor)
    for tensor in derive().values():
        ttnn.deallocate(tensor)
    monkeypatch.setattr(fp, "cb_descriptor", cb_descriptor)
    assert len(declared) == 1, declared
    return declared[0]


def _l1_tensor_above(mesh, cores, stage_bytes):
    """A uint32 L1 tensor of NEIGHBOUR_ROWS rows on each of ``cores`` whose bottom is the first row boundary at or above
    ``stage_bytes`` from the L1 allocator base (where the program's circular buffers start).  L1 tensors are allocated
    from the top down, so a filler takes the space above it first and is freed after."""

    base = ttnn.device.get_allocator_base_address(mesh, ttnn.BufferType.L1)
    free = ttnn.device.get_memory_view(mesh, ttnn.BufferType.L1).largest_contiguous_bytes_free_per_bank
    count = cores.num_cores()

    def sharded(rows):
        spec = ttnn.ShardSpec(cores, [rows, ROW_BYTES // 4], ttnn.ShardOrientation.ROW_MAJOR)
        return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)

    filler_rows = (free - stage_bytes) // ROW_BYTES - NEIGHBOUR_ROWS
    filler = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, count * filler_rows, ROW_BYTES // 4]), U32, RM, mesh, sharded(filler_rows)
    )
    shape = (1, 1, count * NEIGHBOUR_ROWS, ROW_BYTES // 4)
    host = torch.randint(0, 2**31 - 1, shape, generator=torch.Generator().manual_seed(stage_bytes))
    tensor = ttnn.from_torch(
        host.to(torch.int32), dtype=U32, layout=RM, device=mesh, memory_config=sharded(NEIGHBOUR_ROWS)
    )
    ttnn.deallocate(filler)
    assert base + stage_bytes <= tensor.buffer_address() < base + stage_bytes + ROW_BYTES
    return tensor, host.to(torch.int64)


@pytest.mark.parametrize("allocated_context", RESIDENT_QSA_CACHE_CAPACITIES)
@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
def test_position_derive_stays_in_its_stage(mesh_device, allocated_context, monkeypatch):
    blocks = allocated_context // qsa.COMPRESS_RATIO
    (cos_host, sin_host), tables = _tables(mesh_device, blocks)
    declared = _declared_stage(monkeypatch, lambda: _derive(mesh_device, tables, 0, 0, blocks))

    neighbour, neighbour_host = _l1_tensor_above(mesh_device, CORE, declared)
    position = allocated_context - 1
    shift = (position & ~3) - TABLE_ROWS // 2  # both RoPE table rows inside the small table
    outs = _derive(mesh_device, tables, position, shift, blocks)
    changed = int((_bits(neighbour) != neighbour_host).sum())
    assert changed == 0, f"{changed} words of the L1 tensor above the {declared}-byte stage were overwritten"

    expected = qsa.emulate_qsa_position_inputs(position, allocated_compressed_blocks=blocks)
    for name in ("kv_block_start", "row_keep_bits", "row_fill"):
        assert torch.equal(_bits(outs[name]), expected[name]), name
    mask = ttnn.to_torch(outs["indexer_neg_mask"])
    assert torch.equal(mask.view(torch.int16), expected["indexer_neg_mask"].view(torch.int16))
    for name in ("kv_row_hit", "kv_row_keep", "ring_hit", "ring_keep"):
        assert torch.equal(ttnn.to_torch(outs[name]).float(), expected[name].float()), name
    for name, table, row in (
        ("cos", cos_host, position - shift),
        ("sin", sin_host, position - shift),
        ("block_start_cos", cos_host, (position & ~3) - shift),
        ("block_start_sin", sin_host, (position & ~3) - shift),
    ):
        got = ttnn.to_torch(outs[name]).reshape(-1)[: qsa.ROPE_DIM]
        assert torch.equal(got.view(torch.int16), table[row].view(torch.int16)), name
    for tensor in [*outs.values(), neighbour, *tables]:
        ttnn.deallocate(tensor)


@pytest.mark.parametrize("allocated_context", RESIDENT_QSA_CACHE_CAPACITIES)
@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
def test_position_derive_lanes_stays_in_its_stage(mesh_device, allocated_context, monkeypatch):
    blocks = allocated_context // qsa.COMPRESS_RATIO
    (cos_host, sin_host), tables = _tables(mesh_device, blocks + 1)
    # lane u: its own position (0 to the last position of the context) and its own RoPE table rows, k_u + (P_u & 3)
    # and k_u (or P_u and P_u & ~3 while P_u is below k_u)
    positions = [u * (allocated_context - 1) // (pd.TILE - 1) for u in range(pd.TILE)]
    shifts = [max(0, (p & ~3) - 13 * u % (TABLE_ROWS - 3)) for u, p in enumerate(positions)]
    declared = _declared_stage(monkeypatch, lambda: _derive_lanes(mesh_device, tables, positions, shifts, blocks))

    neighbour, neighbour_host = _l1_tensor_above(mesh_device, LANE_CORES, declared)
    outs = _derive_lanes(mesh_device, tables, positions, shifts, blocks)
    changed = int((_bits(neighbour) != neighbour_host).sum())
    assert changed == 0, f"{changed} words of the L1 tensor above the {declared}-byte stage were overwritten"

    expected = qsa.emulate_qsa_lane_inputs(positions, allocated_compressed_blocks=blocks, lanes=LANES)
    for name in ("kv_block_start", "row_keep_bits", "row_fill"):
        assert torch.equal(_bits(outs[name]), expected[name]), name
    mask = ttnn.to_torch(outs["indexer_neg_mask"])
    assert torch.equal(mask.view(torch.int16), expected["indexer_neg_mask"].view(torch.int16))
    assert torch.equal(ttnn.to_torch(outs["kv_row_hit"]).float(), expected["kv_row_hit"].float())
    position_row = torch.tensor(positions, dtype=torch.int64).reshape(1, 1, 1, pd.TILE)
    assert torch.equal(_bits(outs["index_row"]), position_row)
    assert torch.equal(_bits(outs["block_start_row"]), position_row & ~3)
    rows = [p - s for p, s in zip(positions, shifts)]
    block_rows = [(p & ~3) - s for p, s in zip(positions, shifts)]
    for name, table, table_rows in (
        ("cos", cos_host, rows),
        ("sin", sin_host, rows),
        ("block_start_cos", cos_host, block_rows),
        ("block_start_sin", sin_host, block_rows),
    ):
        got = ttnn.to_torch(outs[name]).reshape(pd.TILE, qsa.ROPE_DIM)
        assert torch.equal(got.view(torch.int16), table[table_rows].view(torch.int16)), name
    for tensor in [*outs.values(), neighbour, *tables]:
        ttnn.deallocate(tensor)
