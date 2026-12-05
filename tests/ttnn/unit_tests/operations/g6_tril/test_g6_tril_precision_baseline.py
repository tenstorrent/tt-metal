# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Precision baseline for g6_tril (a selection: the expected result is bit-exact).

Production shapes only (BB-22): c3 (one tile), c1/c4 (512^2, d = 0 / -1), c2 (2048^2). Records PCC,
max/mean abs error, relative RMS (RMS error / std of the reference), the bit-mismatch count and the
got/true ratio spread over finite non-zero reference elements. Gate: bit equality (helpers.TOLERANCES
= ("exact", None)); PCC/RMS are recorded for the report only.
"""

import pytest
import torch
import ttnn

from models.common.utility_functions import comp_allclose, comp_pcc
from ttnn.operations.g6_tril import g6_tril

CASES = [
    ((1, 1, 32, 32), 0),
    ((1, 1, 512, 512), 0),
    ((1, 1, 512, 512), -1),
    ((1, 1, 2048, 2048), 0),
]


@pytest.mark.parametrize("shape, diagonal", CASES, ids=lambda v: str(v))
def test_precision_baseline(device, shape, diagonal):
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=torch.float32).to(torch.bfloat16)
    expected = torch.tril(x, diagonal)
    x_dev = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    actual = ttnn.to_torch(g6_tril(x_dev, diagonal))

    mismatches = int((actual.view(torch.int16) != expected.view(torch.int16)).sum())
    _, pcc = comp_pcc(expected, actual)
    _, allclose_msg = comp_allclose(expected, actual)
    e32, a32 = expected.float(), actual.float()
    max_abs = float((e32 - a32).abs().max())
    mean_abs = float((e32 - a32).abs().mean())
    rel_rms = float(torch.sqrt(((e32 - a32) ** 2).mean()) / e32.std())
    nz = (e32 != 0) & torch.isfinite(e32)
    r = a32[nz] / e32[nz]
    q = torch.quantile(r[: min(r.numel(), 1 << 20)], torch.tensor([0.05, 0.5, 0.95]))
    print(
        f"\nBASELINE shape={shape} d={diagonal}: pcc={pcc:.6f} max_abs={max_abs:.3e} mean_abs={mean_abs:.3e} "
        f"rel_rms={rel_rms:.3e} bit_mismatches={mismatches} ratio p5/p50/p95="
        f"{q[0]:.4f}/{q[1]:.4f}/{q[2]:.4f} ({allclose_msg})"
    )
    assert mismatches == 0
