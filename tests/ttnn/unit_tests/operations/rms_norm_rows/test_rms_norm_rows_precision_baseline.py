# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Precision baseline for rms_norm_rows vs a float32 PyTorch reference.

Prints PCC / max abs / mean abs / relative RMS and the got/true ratio median + spread (a scale bug shows as a
ratio median away from 1 with high PCC)."""

import pytest
import torch
import ttnn

from ttnn.comparison import comp_pcc
from ttnn.operations.rms_norm_rows import rms_norm_rows


@pytest.mark.parametrize("shape", [(1, 1, 32, 64), (1, 1, 96, 2048), (1, 1, 640, 5632)])
def test_rms_norm_rows_precision_baseline(device, shape):
    torch.manual_seed(42)
    x = torch.randn(shape).to(torch.bfloat16)
    gamma = torch.randn(shape[-1]).to(torch.bfloat16)
    tx = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    tg = ttnn.from_torch(gamma.reshape(1, 1, 1, -1), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    got = ttnn.to_torch(rms_norm_rows(tx, gamma=tg, epsilon=1e-5)).float()
    xf = x.float()
    ref = xf / torch.sqrt((xf * xf).mean(-1, keepdim=True) + 1e-5) * gamma.float()

    passed, pcc = comp_pcc(ref, got, 0.9999)
    diff = (got - ref).abs()
    rel_rms = (diff.pow(2).mean().sqrt() / ref.std()).item()
    mask = ref.abs() > 1e-2
    ratio = got[mask] / ref[mask]
    print(
        f"\nPRECISION {shape}: pcc={pcc} max_abs={diff.max().item():.4e} mean_abs={diff.mean().item():.4e} "
        f"rel_rms={rel_rms:.4e} ratio_median={ratio.median().item():.6f} "
        f"ratio_p01={ratio.quantile(0.01).item():.5f} ratio_p99={ratio.quantile(0.99).item():.5f}"
    )
    assert passed, pcc
    assert rel_rms < 0.01
