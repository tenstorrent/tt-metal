# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Blackhole MoE dispatch transport selection and replay on ring × ring meshes."""

import pytest
import torch

import ttnn
from models.demos.deepseek_v3_d_p.tests.moe_block import test_moe_block_models as bench
from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block_ffn import TtMoEBlockFfn


def _mesh(mesh_device, t, dtype, *, host=False):
    a = ttnn.from_torch(
        t,
        dtype=dtype,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=None if host else mesh_device,
        memory_config=None if host else ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.shard_tensor_to_mesh_mapper(mesh_device, dim=0),
    )
    return ttnn.reshape(a, list(a.shape)[1:])


def _replay_codec(mesh_device, candidate, route, block, arena, x, rows):
    trace = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    ttnn.experimental.moe_block.sparse_dispatch_2d(candidate, route, block.resources, arena=arena, expert_bfp8=True)
    ttnn.end_trace_capture(mesh_device, trace, cq_id=0)
    try:
        # Replace the first owner's rows between replays. A stale landing page
        # would send the previous nonzero values instead of zeros.
        ttnn.execute_trace(mesh_device, trace, cq_id=0, blocking=False)
        x[0, 0, 0, :rows] = 0
        ttnn.copy_host_to_device_tensor(_mesh(mesh_device, x, ttnn.bfloat16, host=True), candidate)
        ttnn.execute_trace(mesh_device, trace, cq_id=0, blocking=False)
    finally:
        ttnn.release_trace(mesh_device, trace)


@pytest.mark.skipif(not ttnn.device.is_blackhole(), reason="Blackhole codec")
@pytest.mark.parametrize(
    "case, mesh_device, device_params",
    bench._params([bench.BlockCase("kimi_k3_1", "xy4", 10240)]),
    indirect=["mesh_device", "device_params"],
)
def test_completion(case, mesh_device, device_params):
    # Nine waves exercise both columns of readiness counters.
    rows, width = case.chunk // 16, 3584
    ffn = TtMoEBlockFfn(mesh_device, bench.MODELS[case.model].cfg, layer_idx=1)
    block = ffn._block(case.chunk, 4)
    arena = ttnn.allocate_tensor_on_device(block.arena_spec, mesh_device)
    x = torch.arange(1, 17, dtype=torch.bfloat16)[:, None, None, None, None].expand(16, 1, 1, case.chunk, width).clone()
    gen = torch.Generator().manual_seed(101)
    # All integers in this range survive a shared BFP8 exponent exactly.
    for i in range(16):
        x[i, 0, 0, i * rows : (i + 1) * rows].random_(-127, 128, generator=gen)

    # The eager calls warm the program cache before the dense trace capture.
    for pattern in ("empty", "skewed", "dense"):
        words = torch.zeros(16, rows, dtype=torch.int32)
        if pattern == "skewed":
            # One active owner and one link. Mix four-hop, padded and single-hop rows.
            words[0].fill_(1 << 10)
            words[0, 1::3] = 0
            words[0, 2::3] = 1 << 1
        if pattern == "dense":
            words.fill_(0xFFFF)
            words[:, 2::4] |= 1 << 17
        words[:, 1::2] |= 1 << 16
        route = _mesh(mesh_device, words[:, None, None, None, :], ttnn.uint32)
        candidate = _mesh(mesh_device, x, ttnn.bfloat16)
        if pattern == "dense":
            _replay_codec(mesh_device, candidate, route, block, arena, x, rows)
        else:
            ttnn.experimental.moe_block.sparse_dispatch_2d(
                candidate, route, block.resources, arena=arena, expert_bfp8=True
            )

        bits = x.view(torch.int16)[:, 0, 0]
        owners = torch.cat([bits[i, i * rows : (i + 1) * rows] for i in range(16)])
        masks = words.flatten() & 0xFFFF
        # The shards are unpadded row-major BF16. Compare their bits in place.
        buf = ttnn.from_device(candidate).host_buffer()
        for chip in range(16):
            shard = buf.get_shard(ttnn.MeshCoordinate(*divmod(chip, 4)))
            actual = torch.from_dlpack(shard).view(torch.int16).reshape(case.chunk, width)
            matches = (actual == owners).all(-1)
            unchanged = (actual == bits[chip]).all(-1)
            required = (masks & (1 << chip)) != 0
            # Single-hop rows have no intermediate relays. Catch unintended broadcasts.
            if pattern == "skewed" and chip not in (0, 1):
                assert unchanged[2:rows:3].all(), chip
            assert ((matches & (masks != 0)) | (unchanged & ~required)).all(), (pattern, chip)
        ttnn.deallocate(candidate)
        ttnn.deallocate(route)


@pytest.mark.skipif(not ttnn.device.is_blackhole(), reason="Blackhole codec")
@bench._parametrize(
    [
        bench.BlockCase("kimi_k3_1", "xy4", 5120, chunks=((0, 0, 2560), (1, 2560, 5120))),
        bench.BlockCase("glm53", "8x4", 2560),
        bench.BlockCase("glm53", "8x4", 5120),
    ]
)
def test_model_codec(case, mesh_device, device_params):
    # Use each model's payload, worker grid and arena.
    model = bench.MODELS[case.model]
    ffn = TtMoEBlockFfn(mesh_device, model.cfg, layer_idx=model.layer)
    block = ffn._block(case.chunk, len(case.chunks) if case.chunks else 1)
    slots = block.resources.config.split_tokens  # Includes the head's padding for GLM 2,560 on 8×4.
    arena = ttnn.allocate_tensor_on_device(block.arena_spec, mesh_device)
    chips = mesh_device.get_num_devices()
    words = torch.zeros(chips, 1, 1, 1, slots // chips, 1 if chips <= 16 else 2, dtype=torch.int32)
    words[0, ..., 0] = 1 << 1  # Route chip 0's rows to chip 1.
    route = _mesh(mesh_device, words.flatten(-2), ttnn.uint32)
    # In a group with a 1.0 maximum, 38.25/64 rounds to 38.5/64 in E8M6
    # and then 39/64 under the shared exponent. This distinguishes BFP8
    # transport from raw BF16 and from rounding just once.
    # Vary the sign across faces to exercise both halves of a wide row.
    width = ffn.dims.routed_width
    row = torch.full((width,), 38.25 / 64, dtype=torch.bfloat16)
    groups = row.view(-1, 16)
    groups[:, 0] = 1
    groups[1::2].neg_()
    expected = torch.where(row.abs() == 1, row, row.sign() * (39 / 64))
    # The last four bytes of each group include all NoC completion markers.
    # Negative zero and tiny negatives must pack to zero, never the 0x80 sentinel.
    groups[:, 12::2] = -0.0
    groups[:, 13::2] = -(2**-16)
    expected.view(-1, 16)[:, 12:] = 0
    x = ttnn.from_torch(row.repeat(1, 1, slots, 1), device=mesh_device, layout=ttnn.ROW_MAJOR_LAYOUT)
    ttnn.experimental.moe_block.sparse_dispatch_2d(x, route, block.resources, arena=arena, expert_bfp8=True)
    # The last owner row is encoded. Prefix and locally owned rows retain their BF16 bits.
    received = ttnn.to_torch(ttnn.get_device_tensors(x)[1]).reshape(slots, width)
    assert torch.equal(received[slots // chips - 1].view(torch.int16), expected.view(torch.int16))
    assert torch.equal(received[0].view(torch.int16), row.view(torch.int16))
