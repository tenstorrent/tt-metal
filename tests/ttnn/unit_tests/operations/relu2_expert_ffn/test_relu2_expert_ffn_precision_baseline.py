# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Precision baseline: PCC / max abs / mean abs / relative RMS / got-vs-true ratio over the in-region rows,
against an fp32 reference on the device's dequantized weights. Prints a table row per shape."""

import pytest
import torch
import ttnn

from ttnn.operations.relu2_expert_ffn import relu2_expert_ffn

N = 16


def comp_pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return True, torch.corrcoef(torch.stack([a, b]))[0, 1].item()


def comp_allclose(a, b):
    d = (a - b).abs()
    return True, f"Max ATOL Delta: {d.max().item()}"


def _offs(counts):
    offs, o = [], 0
    for c in counts:
        offs.append(o)
        o += -(-c // 32) * 32
    return offs, max(o, 32)


@pytest.mark.parametrize(
    "L,I,counts",
    [
        (256, 512, [32] * 16),
        (1536, 7168, [32] * 16),
        (1536, 7168, [96, 112, 64, 180, 75, 101, 140, 88, 59, 130, 97, 110, 85, 120, 70, 73]),
    ],
    ids=["small", "model_32each", "model_typical1600"],
)
def test_precision_baseline(device, L, I, counts):
    torch.manual_seed(42)
    offs, R = _offs(counts)
    x = torch.randn(R, L).bfloat16()
    w1d, w2d, w1r, w2r = [], [], [], []
    for _ in range(N):
        a = ttnn.from_torch(
            (torch.randn(L, I) / L**0.5).bfloat16(), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device
        )
        b = ttnn.from_torch(
            (torch.randn(I, L) / I**0.5 * 4).bfloat16(), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device
        )
        w1d.append(a)
        w2d.append(b)
        w1r.append(ttnn.to_torch(a).float())
        w2r.append(ttnn.to_torch(b).float())
    tx = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    to = ttnn.from_torch(torch.tensor(offs, dtype=torch.int32), dtype=ttnn.uint32, device=device)
    tc = ttnn.from_torch(torch.tensor(counts, dtype=torch.int32), dtype=ttnn.uint32, device=device)
    got = ttnn.to_torch(relu2_expert_ffn(tx, to, tc, w1d, w2d)).float()
    exp_rows, got_rows = [], []
    for e, (o, c) in enumerate(zip(offs, counts)):
        if c:
            h = x[o : o + c].float() @ w1r[e]
            exp_rows.append((torch.relu(16 * torch.tanh(h / 16)) ** 2) @ w2r[e])
            got_rows.append(got[o : o + c])
    exp, g = torch.cat(exp_rows), torch.cat(got_rows)
    _, pcc = comp_pcc(exp, g)
    _, allclose = comp_allclose(exp, g)
    err = g - exp
    rel_rms = (err.pow(2).mean().sqrt() / exp.pow(2).mean().sqrt()).item()
    big = exp.abs() > exp.abs().median()
    ratio = g[big] / exp[big]
    print(
        f"\nPRECISION L={L} I={I} rows={sum(counts)}: pcc={pcc:.6f} max_abs={err.abs().max().item():.4f} "
        f"mean_abs={err.abs().mean().item():.5f} rel_rms={rel_rms:.5f} ratio_median={ratio.median().item():.4f} "
        f"ratio_iqr=({ratio.quantile(0.25).item():.4f},{ratio.quantile(0.75).item():.4f}) | {allclose}"
    )
    assert pcc >= 0.995 and rel_rms <= 0.06
