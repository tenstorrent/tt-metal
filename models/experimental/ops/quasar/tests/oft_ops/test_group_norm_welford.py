# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""GroupNorm with use_welford=True on small Quasar configs (sharded and DRAM)."""

import pytest
import torch
import torch.nn.functional as F

import ttnn
from models.experimental.ops.quasar.tests.oft_ops import op_utils as U

EPS = 1e-5
# Worst cases seen on Wormhole for these inputs were 0.19 (bf16) and 0.024 (fp32).
ATOL_BF16 = 0.25
ATOL_FP32 = 0.04


def _torch_gn(x, groups, weight, bias):
    n, _, hw, c = x.shape
    nchw = x.float().reshape(n, hw, c).permute(0, 2, 1)
    w = None if weight is None else weight.float()
    b = None if bias is None else bias.float()
    out = F.group_norm(nchw, groups, w, b, eps=EPS)
    return out.permute(0, 2, 1).reshape(x.shape)


def _ckc(mesh, dtype):
    return ttnn.init_device_compute_kernel_config(
        mesh.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=dtype != "bf16",
        packer_l1_acc=False,
    )


def _check(expected, out, mesh, fp32):
    host = U.from_tt(out, mesh)
    # assert_pcc accepts a shorter host tensor as a partial readback; this one is a full readback.
    assert host.numel() >= expected.numel(), (host.shape, expected.shape)
    U.assert_pcc(expected, out, pcc=0.999, mesh_device=mesh, host=host)
    # PCC ignores a constant scale or offset, so also bound the absolute error.
    actual = host.float().reshape(-1)[: expected.numel()]
    err = (actual - expected.reshape(-1)).abs().max().item()
    print(f"max abs err {err}")
    assert err < (ATOL_FP32 if fp32 else ATOL_BF16), err


@U.with_default_mesh()
# bf16-acc: bf16 input with fp32 Dest (the group_norm default for Welford), which turns on the SFPU
# local statistics combine.
@pytest.mark.parametrize("dtype", ["bf16", "bf16-acc", "fp32"])
@pytest.mark.parametrize("gb", ["none", "gamma", "beta", "both"])
@pytest.mark.parametrize(
    "shape, groups, shard, rm, grid, inplace",
    [
        pytest.param((1, 1, 128, 64), 16, "hs", False, (2, 1), False, id="c64-hs-tile-2core"),
        pytest.param((1, 1, 128, 256), 16, "hs", True, (2, 1), False, id="c256-hs-rm-2core"),
        pytest.param((1, 1, 64, 128), 16, "bs", False, (1, 2), False, id="c128-bs-tile"),
        pytest.param((1, 1, 64, 128), 16, "bs", True, (1, 2), False, id="c128-bs-rm"),
        pytest.param((1, 1, 64, 64), 8, "hs", False, (1, 1), False, id="c64-g8-1core-tile"),
        # 24 channels per group: groups cross tile boundaries.
        pytest.param((1, 1, 128, 96), 4, "hs", False, (2, 1), False, id="c96-g4-hs-tile-2core"),
        pytest.param((2, 1, 64, 64), 8, "hs", False, (2, 1), False, id="n2-c64-hs-tile-2core"),
        # In-place needs row-major input.
        pytest.param((1, 1, 128, 256), 16, "hs", True, (2, 1), True, id="c256-hs-rm-2core-inplace"),
    ],
)
def test_gn_welford_sharded(ttnn_mesh_device, reset_seeds, shape, groups, shard, rm, grid, inplace, gb, dtype):
    mesh = ttnn_mesh_device
    c = shape[3]
    gx, gy = grid
    cores = U.model_grid(mesh, gx, gy)
    hw = shape[0] * shape[2]
    if shard == "hs":
        spec = ttnn.ShardSpec(cores, [hw // (gx * gy), c], ttnn.ShardOrientation.ROW_MAJOR)
        memcfg = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)
        cac = 1
    else:
        spec = ttnn.ShardSpec(cores, [hw // gx, c // gy], ttnn.ShardOrientation.COL_MAJOR)
        memcfg = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.BLOCK_SHARDED, ttnn.BufferType.L1, spec)
        cac = gy
    fp32 = dtype == "fp32"
    tdt = ttnn.float32 if fp32 else ttnn.bfloat16
    # Groups with different statistics, so a mix-up between groups shows.
    x = torch.randn(shape) * 3 + torch.arange(c).float() * 0.1
    x = x.to(torch.float32 if fp32 else torch.bfloat16)
    weight = torch.rand(c) + 0.5 if gb in ("gamma", "both") else None
    bias = torch.rand(c) - 0.5 if gb in ("beta", "both") else None

    layout = ttnn.ROW_MAJOR_LAYOUT if rm else ttnn.TILE_LAYOUT
    tt_x = ttnn.from_torch(x, dtype=tdt, layout=layout, device=mesh, memory_config=memcfg)
    mask = ttnn.to_device(ttnn.create_group_norm_input_mask(c, groups, cac, ttnn.bfloat16), mesh)

    def wb(t):
        if t is None:
            return None
        return U.to_tt(ttnn.create_group_norm_weight_bias_rm(t, c, cac), mesh, layout=ttnn.ROW_MAJOR_LAYOUT)

    out = ttnn.group_norm(
        tt_x,
        num_groups=groups,
        input_mask=mask,
        weight=wb(weight),
        bias=wb(bias),
        memory_config=memcfg,
        core_grid=ttnn.CoreGrid(y=gy, x=gx),
        epsilon=EPS,
        inplace=inplace,
        compute_kernel_config=_ckc(mesh, dtype),
        use_welford=True,
    )
    _check(_torch_gn(x, groups, weight, bias), out, mesh, fp32)


@U.with_default_mesh()
# bf16-acc: bf16 input with fp32 Dest (the group_norm default for Welford), which turns on the SFPU
# local statistics combine.
@pytest.mark.parametrize("dtype", ["bf16", "bf16-acc", "fp32"])
@pytest.mark.parametrize("gb", ["none", "gamma", "both"])
@pytest.mark.parametrize(
    "shape, groups, grid, num_out_blocks",
    [
        pytest.param((1, 1, 512, 256), 16, (2, 1), 2, id="c256-dram-2x1-nob2"),
        pytest.param((1, 1, 256, 128), 8, (2, 1), 1, id="c128-dram-2x1-nob1"),
        pytest.param((1, 1, 128, 64), 4, (1, 1), 1, id="c64-dram-1x1"),
        # 32 or more channels per group: bf16 takes the per-group normalize path, not row stats.
        pytest.param((1, 1, 128, 128), 4, (1, 1), 1, id="c128-g4-dram-1x1"),
        # 48 channels per group: groups cross tile boundaries.
        pytest.param((1, 1, 128, 96), 2, (1, 1), 1, id="c96-g2-dram-1x1"),
        pytest.param((2, 1, 128, 64), 4, (1, 1), 1, id="n2-c64-dram-1x1"),
    ],
)
def test_gn_welford_dram(ttnn_mesh_device, reset_seeds, shape, groups, grid, num_out_blocks, gb, dtype):
    mesh = ttnn_mesh_device
    gx, gy = grid
    U.model_grid(mesh, gx, gy)
    c = shape[3]
    fp32 = dtype == "fp32"
    tdt = ttnn.float32 if fp32 else ttnn.bfloat16
    core_grid = ttnn.CoreGrid(y=gy, x=gx)
    x = torch.randn(shape) * 3 + torch.arange(c).float() * 0.1
    x = x.to(torch.float32 if fp32 else torch.bfloat16)
    weight = torch.rand(c) + 0.5 if gb in ("gamma", "both") else None
    bias = torch.rand(c) - 0.5 if gb == "both" else None
    tt_x = ttnn.from_torch(x, dtype=tdt, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    # The helper needs at least one tensor; with no affine, pass a placeholder and keep only the mask.
    params = [t for t in (weight, bias) if t is not None] or [torch.ones(c)]
    tt_params, mask = ttnn.dram_group_norm_params_from_torch(
        params, c, groups, mesh, core_grid=core_grid, return_mask=True
    )
    gamma = tt_params[0] if weight is not None else None
    beta = tt_params[1] if bias is not None else None
    out = ttnn.group_norm(
        tt_x,
        num_groups=groups,
        input_mask=mask,
        weight=gamma,
        bias=beta,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        output_layout=ttnn.TILE_LAYOUT,
        core_grid=core_grid,
        inplace=False,
        num_out_blocks=num_out_blocks,
        epsilon=EPS,
        compute_kernel_config=_ckc(mesh, dtype),
        use_welford=True,
    )
    _check(_torch_gn(x, groups, weight, bias), out, mesh, fp32)
