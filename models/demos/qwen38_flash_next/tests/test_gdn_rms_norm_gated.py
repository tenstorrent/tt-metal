# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Fused GDN decode output (ttnn.transformer.gdn_rms_norm_gated) on Galaxy (8, 4), against the op chain it replaces and
a float64 torch reference.

The op is the gated RMS norm between the recurrence and the output projection (TEN-106 step 3): per user and head,
o / sqrt(mean(o^2) + eps) * weight * sigmoid(z), from o [B, 1, H, V] fp32 to the [1, B, H * V] layout of z. The chain
is TPGatedDeltaNet.forward_decode's: reshape, rms_norm, reshape, sigmoid(z), multiply. Each head gets its own scale,
a few at the edges (all zeros, tiny where eps dominates, large), so the per-head norm is checked too.
"""
import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy, pcc

H, V = 12, 128  # value heads of one chip, their width (Flash-Next: 48 / TP 4, 128)
EPS = 1e-6  # the norm's epsilon in TPGatedDeltaNet.forward_decode
PCC = 0.9999
# Per-head scales of o: head 0 all zeros, head 1 tiny (mean of o^2 near eps), head 2 large; the others 0.1 .. 3.
EDGE_SCALES = {0: 0.0, 1: 1e-3, 2: 100.0}


def _upload(mesh_device, x, dtype, memory_config=ttnn.L1_MEMORY_CONFIG):
    return ttnn.from_torch(
        x,
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        memory_config=memory_config,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )


def _device0(t):
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0]).double()


def _chain(o, z, weight, batch):
    """TPGatedDeltaNet.forward_decode from the recurrence output to the output projection's input."""
    _L1 = ttnn.L1_MEMORY_CONFIG
    out_r = ttnn.reshape(o, (batch, H, V))
    out_n = ttnn.rms_norm(out_r, weight=weight, epsilon=EPS, memory_config=_L1)
    out_f = ttnn.reshape(out_n, (1, batch, H * V))
    gate = ttnn.sigmoid(z, memory_config=_L1)
    gated = ttnn.multiply(out_f, gate, memory_config=_L1)
    for t in (out_n, gate):
        ttnn.deallocate(t)
    return gated


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize("batch", [4, 32])  # the users of one mesh row (Galaxy 8x4), a full tile row
def test_gdn_rms_norm_gated(mesh_device, batch):
    gen = torch.Generator().manual_seed(0)
    scale = 0.1 + 2.9 * torch.rand(batch, 1, H, 1, generator=gen)
    for head, s in EDGE_SCALES.items():
        scale[:, :, head] = s
    o_h = torch.randn(batch, 1, H, V, generator=gen) * scale
    z_h = (torch.randn(1, batch, H * V, generator=gen) * 3).to(torch.bfloat16)
    w_h = (1 + 0.5 * torch.randn(1, 1, V, generator=gen)).to(torch.bfloat16)

    # Reference in fp64 from the same (rounded) inputs.
    o64 = o_h.double()[:, 0]  # [B, H, V]
    normed = o64 * torch.rsqrt((o64 * o64).mean(-1, keepdim=True) + EPS) * w_h.double()[0]
    ref = (normed.reshape(batch, H * V) * torch.sigmoid(z_h.double()[0]))[None]

    o = _upload(mesh_device, o_h, ttnn.float32)
    z = _upload(mesh_device, z_h, ttnn.bfloat16)
    w = _upload(mesh_device, w_h, ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG)  # the chain's weight (the model's norm_w)
    # The op's: fp32, in every row of a tile (Qwen38GatedDeltaNet._norm_w_rows)
    w_rows = _upload(mesh_device, w_h.float().expand(1, 32, V).contiguous(), ttnn.float32, ttnn.DRAM_MEMORY_CONFIG)
    out = ttnn.transformer.gdn_rms_norm_gated(o, z, w_rows, eps=EPS, memory_config=ttnn.L1_MEMORY_CONFIG)
    chain = _chain(o, z, w, batch)
    got, old = _device0(out), _device0(chain)
    for t in (out, chain, o, z, w, w_rows):
        ttnn.deallocate(t)

    assert got.shape == (1, batch, H * V)
    op_pcc, chain_pcc = pcc(got, ref), pcc(old, ref)
    print(
        f"B={batch}: op vs fp64 pcc {op_pcc:.7f} max|diff| {(got - ref).abs().max():.3e}; "
        f"chain vs fp64 pcc {chain_pcc:.7f} max|diff| {(old - ref).abs().max():.3e}; "
        f"op vs chain pcc {pcc(got, old):.7f}"
    )
    assert op_pcc >= PCC, f"op vs fp64 PCC {op_pcc:.7f} < {PCC}"
    assert pcc(got, old) >= PCC, f"op vs chain PCC {pcc(got, old):.7f} < {PCC}"
    # Per head, so that a small or zero head is not hidden in the PCC of all of them
    for head in range(1, H):  # head 0 is all zeros: o is 0 there, and so is the output
        cols = slice(head * V, (head + 1) * V)
        head_pcc = pcc(got[..., cols], ref[..., cols])
        assert head_pcc >= PCC, f"head {head} (scale {float(scale[0, 0, head]):.3g}): PCC {head_pcc:.7f} < {PCC}"
    assert torch.equal(got[..., :V], torch.zeros_like(got[..., :V])), "an all-zero head must give zeros"
