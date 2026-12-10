# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""``ttnn.experimental.deepseek.sharded_rmsnorm`` (ported from DeepSeek V4.1, Wormhole single-row path) at GLM-5.3's
decode shape: one [1, 6144] row WIDTH_SHARDED in L1, against torch, for each input / output form; and its traced
time against the 16-core ``decode_rms_norm`` the decode step used."""

from __future__ import annotations

import pytest
import torch

import ttnn
from models.experimental.glm53.tests.decode.test_width_sharded_all_reduce import traced_us
from models.experimental.glm53.tests.helpers import pcc
from models.experimental.glm53.tt.common import TPContext, decode_rms_norm, norm_gamma_rm

D = 6144
EPS = 1e-5


def sharded(device, cores: int, height: int) -> ttnn.MemoryConfig:
    grid = ttnn.num_cores_to_corerangeset(cores, device.compute_with_storage_grid_size(), row_wise=True)
    return ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(grid, (height, D // cores), ttnn.ShardOrientation.ROW_MAJOR),
    )


def reference(x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + EPS) * g.float()


@pytest.mark.parametrize("cores", [8, 24, 48])
@pytest.mark.parametrize("in_layout", ["rm", "tile"])
@pytest.mark.parametrize("out_form", ["rm_sharded", "rm_dram", "tile_sharded", "tile_dram"])
def test_sharded_rmsnorm_wh(stage, cores, in_layout, out_form):
    ctx = TPContext(stage)
    dev = ctx.device
    torch.manual_seed(cores)
    x = (torch.randn(1, 1, 1, D) * 3 + 0.5).to(torch.bfloat16)
    g = (torch.rand(1, 1, 1, D) + 0.5).to(torch.bfloat16)
    want = reference(x, g)

    up = lambda t, layout, mem: ttnn.from_torch(
        t, dtype=ttnn.bfloat16, layout=layout, device=dev, memory_config=mem, mesh_mapper=ctx.replicate()
    )
    if in_layout == "rm":
        xt = up(x, ttnn.ROW_MAJOR_LAYOUT, sharded(dev, cores, 1))
    else:
        xt = up(x, ttnn.TILE_LAYOUT, sharded(dev, cores, 32))
    gt = up(g, ttnn.TILE_LAYOUT, ttnn.DRAM_MEMORY_CONFIG)
    out_layout = ttnn.ROW_MAJOR_LAYOUT if out_form.startswith("rm") else ttnn.TILE_LAYOUT
    if out_form.endswith("sharded"):
        out_mem = sharded(dev, cores, 1 if out_form.startswith("rm") else 32)
    else:
        out_mem = ttnn.DRAM_MEMORY_CONFIG
    run = lambda: ttnn.experimental.deepseek.sharded_rmsnorm(
        xt, gt, epsilon=EPS, memory_config=out_mem, output_layout=out_layout
    )
    for _ in range(2):  # the second run hits the program cache
        y = run()
        got = ttnn.to_torch(y, mesh_composer=ttnn.ConcatMeshToTensor(dev, dim=0)).float()
        for c in range(ctx.tp):
            row = got[c : c + 1].reshape(1, -1)[:, :D]
            p = pcc(row, want.reshape(1, -1))
            err = ((row - want.reshape(1, -1)).abs().max() / want.abs().max()).item()
            assert p > 0.99995 and err < 1e-2, f"chip {c}: pcc {p:.6f}, max rel err {err:.2e}"

    if in_layout == "rm" and out_form == "rm_sharded" and cores == 24:
        x32 = up(torch.cat([x, torch.zeros(1, 1, 31, D, dtype=torch.bfloat16)], 2), ttnn.TILE_LAYOUT, None)
        g_rm = up(norm_gamma_rm(g.float().reshape(-1)), ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG)
        old = lambda: decode_rms_norm(ctx, x32, g_rm, EPS, sharded_out=True)
        print(
            f"\nsharded_rmsnorm (RM row, {cores} cores) {traced_us(dev, run):.1f} us vs decode_rms_norm "
            f"(TILE row, 16 cores) {traced_us(dev, old):.1f} us"
        )


@pytest.mark.parametrize("cores", [16, 24])
@pytest.mark.parametrize("out_form", ["rm_dram", "tile_sharded", "tile_dram"])
def test_sharded_rmsnorm_residual_wh(stage, cores, out_form):
    """The fused residual add: ``x += r`` in place, then ``norm(x)``; three steps in a row (the program cache path
    re-points the residual and output buffers)."""
    ctx = TPContext(stage)
    dev = ctx.device
    torch.manual_seed(7)
    mem = sharded(dev, cores, 1)
    up = lambda t, layout, m: ttnn.from_torch(
        t, dtype=ttnn.bfloat16, layout=layout, device=dev, memory_config=m, mesh_mapper=ctx.replicate()
    )
    down = lambda t: ttnn.to_torch(t, mesh_composer=ttnn.ConcatMeshToTensor(dev, dim=0)).float()[0:1].reshape(1, -1)
    x = (torch.randn(1, 1, 1, D) * 2).to(torch.bfloat16)
    g = (torch.rand(1, 1, 1, D) + 0.5).to(torch.bfloat16)
    xt = up(x, ttnn.ROW_MAJOR_LAYOUT, mem)
    gt = up(g, ttnn.TILE_LAYOUT, ttnn.DRAM_MEMORY_CONFIG)
    out_layout = ttnn.ROW_MAJOR_LAYOUT if out_form.startswith("rm") else ttnn.TILE_LAYOUT
    out_mem = sharded(dev, cores, 32) if out_form == "tile_sharded" else ttnn.DRAM_MEMORY_CONFIG
    acc = x.float()
    for step in range(3):
        r = (torch.randn(1, 1, 1, D) * 0.5).to(torch.bfloat16)
        rt = up(r, ttnn.ROW_MAJOR_LAYOUT, mem)
        y = ttnn.experimental.deepseek.sharded_rmsnorm(
            xt, gt, epsilon=EPS, memory_config=out_mem, output_layout=out_layout, residual=rt
        )
        acc = (acc + r.float()).to(torch.bfloat16).float()  # the device rounds the sum to bf16
        got_x, got_y = down(xt), down(y)[:, :D]
        want_y = reference(acc.reshape(1, 1, 1, D), g).reshape(1, -1)
        assert (got_x - acc.reshape(1, -1)).abs().max() <= 1e-2 * acc.abs().max(), f"step {step}: x += r"
        assert pcc(got_y, want_y) > 0.99995, f"step {step}: norm pcc {pcc(got_y, want_y):.6f}"
        acc = got_x.reshape(1, 1, 1, D)


@pytest.mark.parametrize("cores", [16, 64])
@pytest.mark.parametrize("out_form", ["tile_sharded", "tile_dram", "rm_dram"])
@pytest.mark.parametrize("residual", [False, True], ids=["plain", "residual"])
def test_sharded_rmsnorm_rows_wh(stage, cores, out_form, residual):
    """The MTP verify step's residual stream: two token rows [1, 1, 2, D] in [2, 32] tiles, WIDTH_SHARDED in L1, each
    row normed on its own (the several-row mode, Wormhole port); with ``residual`` the fused ``x += r`` in place first,
    three steps in a row (the program cache path re-points the input, residual and output buffers)."""
    ctx = TPContext(stage)
    dev = ctx.device
    torch.manual_seed(cores)
    rows = 2
    tile = ttnn.Tile([rows, 32])
    up = lambda t, layout, m, tl=None: ttnn.from_torch(
        t, dtype=ttnn.bfloat16, layout=layout, tile=tl, device=dev, memory_config=m, mesh_mapper=ctx.replicate()
    )
    down = lambda t: ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float().reshape(-1, D)[:rows]
    mem = sharded(dev, cores, rows)
    x = (torch.randn(1, 1, rows, D) * torch.tensor([3.0, 0.2]).reshape(1, 1, rows, 1) + 0.5).to(torch.bfloat16)
    g = (torch.rand(1, 1, 1, D) + 0.5).to(torch.bfloat16)
    xt = up(x, ttnn.TILE_LAYOUT, mem, tile)
    gt = up(g, ttnn.TILE_LAYOUT, ttnn.DRAM_MEMORY_CONFIG)
    out_layout = ttnn.ROW_MAJOR_LAYOUT if out_form.startswith("rm") else ttnn.TILE_LAYOUT
    out_mem = mem if out_form == "tile_sharded" else ttnn.DRAM_MEMORY_CONFIG
    acc = x.float().reshape(rows, D)
    for step in range(3 if residual else 2):
        kw = {}
        if residual:
            r = (torch.randn(1, 1, rows, D) * 0.5).to(torch.bfloat16)
            kw["residual"] = up(r, ttnn.TILE_LAYOUT, mem, tile)
            acc = (acc + r.float().reshape(rows, D)).to(torch.bfloat16).float()  # the device rounds the sum to bf16
        y = ttnn.experimental.deepseek.sharded_rmsnorm(
            xt, gt, epsilon=EPS, memory_config=out_mem, output_layout=out_layout, **kw
        )
        if out_layout == ttnn.TILE_LAYOUT:
            assert y.get_tile().tile_shape == [rows, 32], y.get_tile().tile_shape
        got_y = down(y)
        want_y = reference(acc.reshape(1, 1, rows, D), g).reshape(rows, D)
        for j in range(rows):
            p = pcc(got_y[j : j + 1], want_y[j : j + 1])
            assert p > 0.99995, f"step {step} row {j}: norm pcc {p:.6f}"
        if residual:
            got_x = down(xt)
            assert (got_x - acc).abs().max() <= 1e-2 * acc.abs().max(), f"step {step}: x += r"
            acc = got_x
