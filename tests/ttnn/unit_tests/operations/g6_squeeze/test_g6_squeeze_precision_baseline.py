# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Precision baseline for g6_squeeze.

The op moves bytes and computes nothing, so the expected baseline is bit-exact:
PCC 1.0, zero abs error, zero relative RMS, zero ULP distance, and a got/true ratio
of exactly 1.0 everywhere. The test measures and prints all of them (PCC + relative
RMS gate as eval/metrics.check_output does) and then asserts bit identity, which is
the op's real tolerance (helpers.TOLERANCES = ("exact", None)).
Shapes: production cases only (BB-22) — small / medium / large TILE plus one RM.
"""

import pytest
import torch
import ttnn

from models.common.utility_functions import comp_allclose, comp_pcc
from ttnn.operations.g6_squeeze import g6_squeeze

TILE = ttnn.TILE_LAYOUT
RM = ttnn.ROW_MAJOR_LAYOUT

CASES = [
    ((1, 1, 32, 2560), 0, TILE),  # c18 small
    ((1, 1, 256, 3072), 0, TILE),  # c2 medium
    ((1, 1, 2048, 3072), 0, TILE),  # c1 perf focus (larger)
    ((1, 1, 66, 128, 256), 0, RM),  # c7 RM
]


def _ulp_max(got: torch.Tensor, exp: torch.Tensor) -> int:
    # bf16 bits -> monotone integer ordering, then max |distance|.
    def ordered(t):
        b = t.contiguous().view(torch.int16).to(torch.int32)
        return torch.where(b < 0, -(b & 0x7FFF), b)

    return int((ordered(got) - ordered(exp)).abs().max().item())


@pytest.mark.parametrize(
    "shape, dim, layout",
    CASES,
    ids=[f"{'x'.join(map(str, s))}-{'tile' if l == TILE else 'rm'}" for s, d, l in CASES],
)
def test_g6_squeeze_precision_baseline(device, shape, dim, layout):
    torch.manual_seed(1234)
    torch_x = torch.randn(shape, dtype=torch.bfloat16)
    x = ttnn.from_torch(
        torch_x, dtype=ttnn.bfloat16, layout=layout, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    expected = torch.squeeze(ttnn.to_torch(x), dim)
    got = ttnn.to_torch(g6_squeeze(x, dim))
    assert got.shape == expected.shape

    pcc_ok, pcc = comp_pcc(expected, got, 0.9999)
    _, allclose_msg = comp_allclose(expected, got)
    e = expected.float()
    g = got.float()
    err = g - e
    max_abs = err.abs().max().item()
    mean_abs = err.abs().mean().item()
    rel_rms = (err.pow(2).mean().sqrt() / e.std()).item()
    ulp = _ulp_max(got, expected)
    nz = (e != 0) & torch.isfinite(e)
    r = g[nz] / e[nz]
    r_med = r.median().item()
    r_spread = (torch.quantile(r, 0.95) - torch.quantile(r, 0.05)).item()
    print(
        f"\n[precision] {shape} {layout}: PCC={pcc} max_abs={max_abs:.3g} mean_abs={mean_abs:.3g} "
        f"rel_rms={rel_rms:.3g} ulp_max={ulp} ratio_median={r_med:.6f} ratio_p95-p5={r_spread:.3g} | {allclose_msg}"
    )

    assert pcc_ok
    assert rel_rms <= 1e-6
    assert ulp == 0
    assert torch.equal(got.view(torch.int16), expected.contiguous().view(torch.int16))
