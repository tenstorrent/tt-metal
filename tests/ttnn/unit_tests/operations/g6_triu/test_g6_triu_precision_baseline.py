# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""g6_triu precision baseline: the op is a bit copy, so the expected numbers are PCC 1, zero error,
zero ULP and a got/true ratio of exactly 1.0 on every non-zero kept element. Shapes stay inside the
contract (BB-22): c3 (one tile), c1 / c4 (512^2, d 1 / 0), c2 (2048^2, d 1)."""

import pytest
import torch
import ttnn

from models.common.utility_functions import comp_allclose, comp_pcc

from ttnn.operations.g6_triu import g6_triu


def _ulp_bf16(a, b):
    """Max |ordered-int16 difference| between two bf16 tensors (0 = bit-identical, NaN payloads included)."""

    def ordered(x):
        i = x.contiguous().view(torch.int16).to(torch.int32)
        return torch.where(i < 0, -(i & 0x7FFF), i)

    return int((ordered(a) - ordered(b)).abs().max())


@pytest.mark.parametrize(
    "shape,diagonal",
    [((1, 1, 32, 32), 0), ((1, 1, 512, 512), 1), ((1, 1, 512, 512), 0), ((1, 1, 2048, 2048), 1)],
    ids=["c3-32-d0", "c1-512-d1", "c4-512-d0", "c2-2048-d1"],
)
def test_g6_triu_precision_baseline(shape, diagonal, device):
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=torch.float32).to(torch.bfloat16)
    x_dev = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    got = ttnn.to_torch(g6_triu(x_dev, diagonal))
    ref = torch.triu(x, diagonal)

    _, pcc = comp_pcc(ref, got)
    _, allclose_msg = comp_allclose(ref, got)
    g, r = got.float(), ref.float()
    err = (g - r).abs()
    rel_rms = float(torch.sqrt(((g - r) ** 2).mean()) / r.std())
    ulp = _ulp_bf16(got, ref)
    mismatched_bits = int((got.view(torch.int16) != ref.view(torch.int16)).sum())

    nz = r != 0
    ratio = g[nz] / r[nz]
    q = torch.quantile(ratio[: min(ratio.numel(), 1 << 20)], torch.tensor([0.05, 0.5, 0.95]))
    print(
        f"\n[g6_triu precision] {shape} d={diagonal}: pcc={pcc} max_abs={float(err.max()):.3e} "
        f"mean_abs={float(err.mean()):.3e} rel_rms={rel_rms:.3e} max_ulp={ulp} bit_mismatches={mismatched_bits} "
        f"ratio p5/p50/p95={float(q[0]):.6f}/{float(q[1]):.6f}/{float(q[2]):.6f} ({allclose_msg})"
    )

    assert mismatched_bits == 0 and ulp == 0
    assert pcc >= 0.999999 and rel_rms == 0.0
    assert float(q[0]) == float(q[2]) == 1.0
