# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Blackhole MoE dispatch transport selection and replay on ring × ring meshes."""

import pytest
import torch

import ttnn
from models.demos.deepseek_v3_d_p.tests.moe_block import test_moe_block_models as bench
from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block_ffn import TtMoEBlockFfn
from tt_py_test_utils_common.moe_block_op_checks import check_dispatch_landing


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


def _codec_rows(rows, width):
    # Cycle through all 8,192 codes. +0 replaces 0x3200. Alternate valid rows
    # with outliers that must survive bit-for-bit, including signed zero and NaNs.
    magnitudes = torch.arange(100 << 7, 132 << 7, dtype=torch.int32)
    legal = torch.cat((magnitudes, magnitudes | 0x8000)).to(torch.int16)
    legal[0] = 0
    bits = legal.repeat(rows * width // len(legal)).view(rows, width)
    bits[::64].fill_(0xC1FF - 65536)  # Worker 0 packs to all ones.
    bits[2::16, ::33] = 0  # Mix zeros into all vector positions.
    bad = torch.tensor([0x3200, 0x8000, 1, 0x31FF, 0x4200, 0x7F80, 0xFF80, 0x7FA5], dtype=torch.int32)
    odd = torch.arange(1, rows, 2)
    bits[odd, (odd * 53) % width] = bad[(odd // 2) % len(bad)].to(torch.int16)
    return bits.view(torch.bfloat16)


def _replay_codec(mesh_device, candidate, route, block, arena, x, rows):
    trace = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    ttnn.experimental.moe_block.sparse_dispatch_2d(candidate, route, block.resources, arena=arena)
    ttnn.end_trace_capture(mesh_device, trace, cq_id=0)
    try:
        # Worker 0's rows start at 0xc1ff, which packs to all ones in the
        # first vector. On replay 2 replace them with +0 and reset stale rows.
        for expected in (0xFFFFFFFF, 0):
            if expected == 0:
                x[0, 0, 0, :rows:64] = 0
                ttnn.copy_host_to_device_tensor(_mesh(mesh_device, x, ttnn.bfloat16, host=True), candidate)
            with check_dispatch_landing(mesh_device, arena, expected):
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
    for i in range(16):
        x[i, 0, 0, i * rows : (i + 1) * rows] = torch.randn(rows, width, generator=gen)
    x[0, 0, 0, :rows] = _codec_rows(rows, width)

    # The eager calls warm the program cache before the dense trace capture.
    for pattern in ("empty", "skewed", "dense"):
        words = torch.zeros(16, rows, dtype=torch.int32)
        if pattern == "skewed":
            # One active owner, one link, four hops to (2,2), and padded rows.
            words[0].fill_(1 << 10)
            words[0, 1::3] = 0
        if pattern == "dense":
            words.fill_(0xFFFF)
            words[:, 2::4] |= 1 << 17
        words[:, 1::2] |= 1 << 16
        route = _mesh(mesh_device, words[:, None, None, None, :], ttnn.uint32)
        candidate = _mesh(mesh_device, x, ttnn.bfloat16)
        if pattern == "dense":
            _replay_codec(mesh_device, candidate, route, block, arena, x, rows)
        else:
            ttnn.experimental.moe_block.sparse_dispatch_2d(candidate, route, block.resources, arena=arena)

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
            # Only routed rows can appear on intermediate relays.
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
    # Use the model's actual payload, worker grid and arena. A raw dispatch also
    # produces zeros in DRAM, so check the receiver's encoded L1 page directly.
    model = bench.MODELS[case.model]
    ffn = TtMoEBlockFfn(mesh_device, model.cfg, layer_idx=model.layer)
    block = ffn._block(case.chunk, len(case.chunks) if case.chunks else 1)
    slots = block.resources.config.split_tokens  # Includes the head's padding for GLM 2,560 on 8×4.
    arena = ttnn.allocate_tensor_on_device(block.arena_spec, mesh_device)
    x = ttnn.from_torch(
        torch.zeros(1, 1, slots, ffn.dims.routed_width, dtype=torch.bfloat16),
        device=mesh_device,
        layout=ttnn.ROW_MAJOR_LAYOUT,
    )
    chips = mesh_device.get_num_devices()
    words = torch.zeros(chips, 1, 1, 1, slots // chips, 1 if chips <= 16 else 2, dtype=torch.int32)
    words[0, ..., 0] = 1 << 1  # Route chip 0's rows to chip 1.
    route = _mesh(mesh_device, words.flatten(-2), ttnn.uint32)
    with check_dispatch_landing(mesh_device, arena, expected_word=0):
        ttnn.experimental.moe_block.sparse_dispatch_2d(x, route, block.resources, arena=arena)
