# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 2 (numerical configurability) pins: the paths the new dtypes / 16-bit DEST open that the golden
cartesian does not reach.

- R1e exact pricing (l1_ledger.md fold-in): fp32 B doubles the resident slab, and the old whole-region / depth-2 gate
  pushed the VAE to_out call (16384x512x256 + bias) off R1e; priced as allocated it runs R1e again -- the plan and the
  numbers of that walk with a bias row tail in fp32-B tile pages.
- Every new A dtype x 16-bit DEST through the epilogue set on one multi-K-block shape (the no-reload walks).
"""

from __future__ import annotations

import pytest
import torch
import ttnn

from ttnn.operations.g1_minimal_matmul import g1_minimal_matmul
from ttnn.operations.g1_minimal_matmul import g1_minimal_matmul_program_descriptor as pd

BF16, BFP8, BFP4, FP32 = ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b, ttnn.float32


def _tt(x, dt, device):
    return ttnn.from_torch(x, dtype=dt, layout=ttnn.TILE_LAYOUT, device=device)


def check_output(exp, got, tolerance):
    """PCC >= tolerance[0] and relative RMS (RMS error / reference std) <= tolerance[1]."""
    exp, got = exp.float().flatten(), got.float().flatten()
    pcc = torch.corrcoef(torch.stack([exp, got]))[0, 1].item()
    rel_rms = ((exp - got).pow(2).mean().sqrt() / exp.std()).item()
    return pcc >= tolerance[0] and rel_rms <= tolerance[1], f"pcc {pcc:.6f} rel_rms {rel_rms:.5f} vs {tolerance}"


def _ref(a, b, bias=None, act="none"):
    y = a.float() @ b.float()
    if bias is not None:
        y = y + bias.reshape(-1).float()
    if act == "silu":
        return torch.nn.functional.silu(y)
    if act == "gelu":
        return torch.nn.functional.gelu(y)
    if act == "swiglu":
        g = y.reshape(*y.shape[:-1], y.shape[-1] // 64, 2, 32)
        return (torch.nn.functional.silu(g[..., 0, :]) * g[..., 1, :]).reshape(*y.shape[:-1], -1)
    return y


def test_r1e_fp32_weight_bias_exact_price(device):
    g = device.compute_with_storage_grid_size()
    if g.x * g.y < 64:
        pytest.skip("the pinned plan assumes >= 64 cores")
    torch.manual_seed(0)
    a_t = torch.randn(1, 1, 16384, 512)
    b_t = torch.randn(512, 256) / 512**0.5
    bias_t = torch.randn(1, 256)
    a, b, bias = _tt(a_t, BF16, device), _tt(b_t, FP32, device), _tt(bias_t, FP32, device)
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, 16384, 256]), BF16, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    geom, grid, blk, _ = pd.plan(
        a, b, out, True, device, epilogue="bias", row=bias, math_fidelity=ttnn.MathFidelity.HiFi2
    )
    assert pd.r1_b_mcast(geom, grid, blk), (grid, blk)
    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
    got = ttnn.to_torch(g1_minimal_matmul(a, b, bias, compute_kernel_config=cfg)).float()
    exp = _ref(ttnn.to_torch(a).float(), b_t, bias_t)
    ok, msg = check_output(exp, got, tolerance=(0.9999, 0.015))
    assert ok, msg


@pytest.mark.parametrize("act", ["none", "silu", "bias+gelu", "swiglu", "bias+swiglu"])
@pytest.mark.parametrize("adt", [BF16, BFP8, BFP4], ids=["bf16", "bfp8", "bfp4"])
def test_dest16_epilogues_multi_k_block(device, adt, act):
    """16-bit DEST, 2+ K-blocks (no partials reload), every new A dtype through the fused epilogue set."""
    torch.manual_seed(0)
    has_bias, a_name = act.startswith("bias"), act.split("+")[-1]
    m, k, n = 256, 1024, 512
    a_t, b_t, bias_t = torch.randn(m, k), torch.randn(k, n) / k**0.5, torch.randn(1, n)
    a, b = _tt(a_t, adt, device), _tt(b_t, BF16, device)
    bias = _tt(bias_t, BF16, device) if has_bias else None
    fa = {"silu": ttnn.UnaryOpType.SILU, "gelu": (ttnn.UnaryOpType.GELU, False)}.get(a_name)
    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=False)
    got = g1_minimal_matmul(
        a, b, bias, fused_activation=fa, fuse_swiglu=a_name == "swiglu", compute_kernel_config=cfg, dtype=BF16
    )
    exp = _ref(ttnn.to_torch(a).float(), ttnn.to_torch(b).float(), bias_t if has_bias else None, a_name)
    ok, msg = check_output(exp, ttnn.to_torch(got).float(), tolerance=(0.999, 0.06))
    assert ok, msg
