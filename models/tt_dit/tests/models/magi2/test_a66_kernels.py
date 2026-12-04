# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""a66 kernels on one device (any Blackhole card): the refiner's fused side merge (rf_kernels.side_merge) and the
up/gate linear + swiglu7 minimal_matmul (refiner_rows._up_gate_swiglu's op), each against the ttnn path it replaces
and an fp64 torch reference."""

from __future__ import annotations

import os

import pytest
import torch
from loguru import logger

import ttnn


@pytest.fixture(scope="module")
def dev():
    d = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
    yield d
    ttnn.close_mesh_device(d)


def _up(t: torch.Tensor, d, dtype=ttnn.bfloat16):
    return ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=d,
                           mesh_mapper=ttnn.ReplicateTensorToMesh(d))  # fmt: skip


def _down(t) -> torch.Tensor:
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0]).double()


def _cmp(name: str, a: torch.Tensor, b: torch.Tensor) -> dict:
    a, b = a.double().flatten(), b.double().flatten()
    ac, bc = a - a.mean(), b - b.mean()
    res = {"pcc": float((ac @ bc) / (ac.norm() * bc.norm() + 1e-300)), "max_diff": float((a - b).abs().max()),
           "max_ref": float(b.abs().max()), "rmse_std": float((a - b).pow(2).mean().sqrt() / (b.std() + 1e-300)),
           "frac_diff": float((a != b).double().mean()), "finite": bool(torch.isfinite(a).all())}  # fmt: skip
    logger.info(f"A66 {name}: {res}")
    return res


@pytest.mark.parametrize("ts", [128, 512])
def test_side_merge(dev, ts):
    from models.tt_dit.models.transformers.magi2 import ops_magi2 as om
    from models.tt_dit.models.transformers.magi2 import rf_kernels as rk

    sp, H, D = 8, 8, 128
    scale = D**-0.5
    gen = torch.Generator().manual_seed(66)
    O = torch.randn(sp, H, ts, D, generator=gen).bfloat16()
    m = (torch.randn(sp, H, ts, generator=gen) * 20).bfloat16()
    l = (torch.rand(sp, H, ts, generator=gen) * 500 + 1).bfloat16()
    l[3, :, : ts // 4] = 0  # partials with no kept key (max 0, sum 0)
    m[3, :, : ts // 4] = 0
    st = torch.zeros(sp, H, ts, 64, dtype=torch.bfloat16)
    st[..., 0] = m
    st[..., 32] = l
    g = torch.cat([O, st], dim=-1).reshape(1, sp * H, ts, D + 64)
    gd = _up(g, dev)
    # fp64 reference
    md, ld = m.double(), l.double()
    mg = torch.where(ld > 0, md, md - 1e30)
    mx = mg.max(dim=0, keepdim=True).values
    w = ld * torch.exp(scale * (mg - mx))
    ref = (O.double() * w[..., None]).sum(0) / w.sum(0)[..., None]
    fused = rk.side_merge(gd, H, scale)
    go = ttnn.slice(gd, [0, 0, 0, 0], [1, sp * H, ts, D])
    gs = ttnn.slice(gd, [0, 0, 0, D], [1, sp * H, ts, D + 64])
    ops = om._merge_gathered(go, gs, H, ts, D, scale)
    f, o = _down(fused)[0], _down(ops)[0]
    rf = _cmp(f"side_merge[{ts}] fused vs fp64", f, ref)
    ro = _cmp(f"side_merge[{ts}] ttnn ops vs fp64", o, ref)
    rfo = _cmp(f"side_merge[{ts}] fused vs ttnn ops", f, o)
    assert rf["finite"] and rf["pcc"] >= 0.99999 and rf["rmse_std"] <= max(1.5 * ro["rmse_std"], 0.005), (rf, ro)
    assert rfo["max_diff"] <= rfo["max_ref"] / 128, rfo


@pytest.mark.parametrize("rows,n", [(1024, 11008), (256, 1024)])
def test_swfuse(dev, rows, n):
    from models.tt_dit.models.transformers.magi2 import layers_magi2 as lm
    from models.tt_dit.models.transformers.magi2 import refiner_rows as rr

    k = 4096
    gen = torch.Generator().manual_seed(67)
    x = torch.randn(1, 1, rows, k, generator=gen).bfloat16()
    w = (torch.randn(1, 1, k, 2 * n, generator=gen) * (6.0 / k**0.5)).bfloat16()  # outputs well past the +-7 clamps
    xd, wd = _up(x, dev), _up(w, dev)
    comp = lm.hifi4(dev)
    y = ttnn.matmul(xd, wd, dtype=ttnn.bfloat16, compute_kernel_config=comp)
    s_ops = lm.swiglu7_halves(y)
    wil = rr._interleave_pairs(wd)
    # the interleave is exact
    wh, wih = _down(wd)[0, 0], _down(wil)[0, 0]
    nt = n // 32
    want = wh.view(k, 2, nt, 32).permute(0, 2, 1, 3).reshape(k, 2 * n)
    assert torch.equal(wih, want)
    g = ttnn.CoreCoord(min(12, dev.compute_with_storage_grid_size().x), min(10, dev.compute_with_storage_grid_size().y))
    mc = ttnn.MinimalMatmulConfig(M_block_size=8, K_block_size=8, N_block_size=8, subblock_h=2, subblock_w=2,
                                  compute_with_storage_grid_size=g)  # fmt: skip
    s_f = ttnn.experimental.minimal_matmul(input_tensor=xd, weight_tensor=wil, config=mc, compute_kernel_config=comp,
                                           dtype=ttnn.bfloat16,
                                           fused_activation=ttnn.UnaryWithParam(ttnn.UnaryOpType.HARDTANH),
                                           fuse_swiglu=True)  # fmt: skip
    yb = (x.double()[0, 0] @ w.double()[0, 0]).bfloat16().double()
    gt, ut = yb[:, :n], yb[:, n:]
    gm = gt.clamp(max=7.0)
    ref = (gm * torch.sigmoid(1.702 * gm) * (ut.clamp(-7.0, 7.0) + 1)).bfloat16().double()
    f, o = _down(s_f)[0, 0], _down(s_ops)[0, 0]
    rf = _cmp(f"swfuse[{rows}x{n}] fused vs fp64", f, ref)
    ro = _cmp(f"swfuse[{rows}x{n}] ops vs fp64", o, ref)
    rfo = _cmp(f"swfuse[{rows}x{n}] fused vs ops", f, o)
    assert rf["finite"] and rf["pcc"] >= 0.99999 and rfo["max_diff"] <= rfo["max_ref"] / 128, (rf, ro, rfo)
