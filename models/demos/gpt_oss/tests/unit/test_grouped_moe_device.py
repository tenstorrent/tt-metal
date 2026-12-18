# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The grouped MoE of the batched DFlash verify (tt/dflash/grouped_moe.py GroupedMoE: route, X_g gather, gate|up +
SwiGLU, down, combine) against torch, on one layer of random gpt-oss-20b-shaped expert weights.

The routing sends 3 of every 4 rows to experts 0 - 3 (each then has many slots: several slot groups, multicast runs
of cores loading the same block) and the other rows to random experts, with distinct BF16 logits (no tie at the 4th).
Rows 256 (expert units), 512 and 1024 (fine units, X_g on 10 core rows), the 512 / 1024-row passes sharing the 256-row
pass's relaid weights as the model does. Checks every row's output against torch on the stored values (PCC), and that
a second run gives the same bits (a device-side race shows up as a difference). Then a second input, its busy experts
4 - 7, on the programs the first one built: another slot plan, as in the model's next layer or round.

Run on Blackhole (one chip is enough):
    pytest models/demos/gpt_oss/tests/unit/test_grouped_moe_device.py
"""

import pytest
import torch

import ttnn
from models.common.utility_functions import is_blackhole
from models.demos.gpt_oss.tt.dflash.grouped_moe import E, GroupedMoE

H, IL, IL_PAD, K = 2880, 720, 736, 4  # hidden, expert intermediate (padded to 23 tiles), experts per row
ALPHA, LIMIT = 1.702, 7.0  # gpt-oss SwiGLU (gmoe_swiglu.hpp)
MIN_PCC = 0.99  # per row


def _stored(w, dtype):
    """w as the device holds it in `dtype` (a host pack and unpack)."""
    return ttnn.to_torch(ttnn.from_torch(w, dtype=dtype, layout=ttnn.TILE_LAYOUT)).float()


def _weights(seed):
    """Random expert weights on the stored BFP4 / BF16 values, expert e's columns (rows of down) e x 736 ..
    e x 736 + 735 (the device gets them in the dense layout: _dense), the 16 padded ones 0."""
    g = torch.Generator().manual_seed(seed)
    pad = torch.ones(E, IL_PAD)
    pad[:, IL:] = 0
    pad = pad.reshape(-1)
    w = dict(
        gate=torch.randn(H, E * IL_PAD, generator=g) * 0.02 * pad,
        up=torch.randn(H, E * IL_PAD, generator=g) * 0.02 * pad,
        down=torch.randn(E * IL_PAD, H, generator=g) * 0.02 * pad[:, None],
        gate_bias=torch.randn(1, E * IL_PAD, generator=g) * 0.1 * pad,
        up_bias=torch.randn(1, E * IL_PAD, generator=g) * 0.1 * pad,
        down_bias=torch.randn(E, H, generator=g) * 0.1,
    )
    for k in ("gate", "up", "down"):
        w[k] = _stored(w[k], ttnn.bfloat4_b)
    for k in ("gate_bias", "up_bias", "down_bias"):
        w[k] = _stored(w[k], ttnn.bfloat16)
    return w


def _dense(w, rows=False):
    """w ([H, E x 736] columns or, rows=True, [E x 736, H] rows; expert e's block e) in the dense decode layout the
    model gives GroupedMoE (experts/weights.py DenseDecodeExpertWeights): expert e's tile t at tile t x E + e. Whole
    tiles move, so the stored BFP4 values are unchanged."""
    if rows:
        return w.reshape(E, IL_PAD // 32, 32, -1).transpose(0, 1).reshape(E * IL_PAD, -1)
    return w.reshape(w.shape[0], E, IL_PAD // 32, 32).transpose(1, 2).reshape(w.shape[0], -1)


def _logits(rows, seed, hot=0):
    """[rows, E] distinct BF16-exact logits: rows r % 4 != 0 rank experts hot .. hot + 3 first, the others a random
    order."""
    g = torch.Generator().manual_seed(seed)
    out = torch.empty(rows, E)
    for r in range(rows):
        order = torch.randperm(E, generator=g)
        if r % 4:
            rest = order[(order < hot) | (order >= hot + K)]
            order = torch.cat([hot + torch.randperm(K, generator=g), rest])
        out[r, order] = torch.arange(E, 0, -1, dtype=torch.float) * 0.125  # order[0] the largest
    return out


def _reference(x, logits, w):
    """[rows, H]: each row's top-4 experts' SwiGLU MLPs (with biases), weighted by the softmax of their logits."""
    top, ids = logits.topk(K, dim=-1)
    weights = torch.softmax(top, dim=-1).bfloat16().float()  # (the route op rounds them to BF16)
    out = torch.zeros(x.shape[0], H, dtype=torch.float64)
    for e in range(E):
        cols = slice(e * IL_PAD, (e + 1) * IL_PAD)
        rows, k = (ids == e).nonzero(as_tuple=True)
        if rows.numel() == 0:
            continue
        xe = x[rows].double()
        gate = (xe @ w["gate"][:, cols].double() + w["gate_bias"][0, cols]).clamp(max=LIMIT)
        up = (xe @ w["up"][:, cols].double() + w["up_bias"][0, cols]).clamp(-LIMIT, LIMIT)
        act = (up + 1) * gate * torch.sigmoid(ALPHA * gate)
        y = act @ w["down"][cols].double() + w["down_bias"][e].double()
        out.index_add_(0, rows, y * weights[rows, k].double()[:, None])
    return out


def _row_pcc(a, b):
    """Each row's Pearson correlation of a and b ([rows, n])."""
    a, b = a - a.mean(-1, keepdim=True), b - b.mean(-1, keepdim=True)
    return (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1)).clamp_min(1e-30)


def _device(mesh, t, dtype, mc=ttnn.DRAM_MEMORY_CONFIG):
    return ttnn.from_torch(
        t[None, None] if t.dim() == 2 else t,
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=mc,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


def _host(t):
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float().reshape(-1, t.shape[-1])


def _run(g, mesh, x, logits):
    x8 = _device(mesh, x, ttnn.bfloat8_b, ttnn.L1_MEMORY_CONFIG)
    lg = _device(mesh, logits, ttnn.bfloat16, ttnn.L1_MEMORY_CONFIG)
    g.route(lg, 0)
    out = g.from_x8(0, x8)
    result = _host(out)
    for t in (x8, lg, out):
        t.deallocate(True)
    return result


@pytest.mark.skipif(not is_blackhole(), reason="the grouped MoE kernels are built for Blackhole")
@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
def test_grouped_moe_matches_torch(mesh_device):
    w = _weights(0)
    moe = [
        dict(
            gate=_device(mesh_device, _dense(w["gate"]), ttnn.bfloat4_b),
            up=_device(mesh_device, _dense(w["up"]), ttnn.bfloat4_b),
            down=_device(mesh_device, _dense(w["down"], rows=True), ttnn.bfloat4_b),
            gate_bias=_device(mesh_device, _dense(w["gate_bias"]), ttnn.bfloat16),
            up_bias=_device(mesh_device, _dense(w["up_bias"]), ttnn.bfloat16),
            down_bias=_device(mesh_device, w["down_bias"], ttnn.bfloat16),
        )
    ]
    first = None
    for rows in (256, 512, 1024):
        g = GroupedMoE(mesh_device, moe if first is None else None, H, rows=rows, share=first)
        first = first or g
        # input 0 twice (the same bits), then input 1 on the programs input 0 built: other rows, and the busy experts
        # 4 - 7 instead of 0 - 3, so another slot plan (the route op's table, read on device), as in the model's next
        # layer or round
        for i in range(2):
            seed = 2 * rows + i
            x = _stored(torch.randn(rows, H, generator=torch.Generator().manual_seed(seed)), ttnn.bfloat8_b)
            logits = _logits(rows, seed + 1000, hot=4 * i)
            out = _run(g, mesh_device, x, logits)
            if i == 0:
                again = _run(g, mesh_device, x, logits)
                assert torch.equal(out, again), f"{rows} rows: a second run gave different values (a device-side race?)"
            worst = _row_pcc(_reference(x, logits, w), out.double()).min().item()
            assert worst >= MIN_PCC, f"{rows} rows, input {i}: lowest row PCC {worst:.4f} < {MIN_PCC}"
