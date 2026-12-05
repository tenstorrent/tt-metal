# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Precision baseline for g6_tilize_with_zero_padding (verifier).

The op is an exact copy + zero padding, graded bit-for-bit. This baseline still records the standard
metrics (PCC, max / mean abs error, relative RMS, got/true ratio spread) plus the bit-level ones
(mismatching bit patterns, max ULP distance), on the contract's three cases only (BB-22).
Gate: zero bit mismatches over the whole output, padding included.
"""

import pytest
import torch
import ttnn

from models.common.utility_functions import comp_allclose, comp_pcc
from ttnn.operations.g6_tilize_with_zero_padding import g6_tilize_with_zero_padding

SHAPES = [
    (1, 1, 1000, 512),  # c1 (perf-flagged)
    (1, 1, 100, 256),  # c2
    (1, 1, 33, 64),  # c3
]


def _reference(x):
    *lead, h, w = x.shape
    out = torch.zeros(tuple(lead) + (-(-h // 32) * 32, -(-w // 32) * 32), dtype=x.dtype)
    out[..., :h, :w] = x
    return out


def _ordered(bits):
    """Map int16 bf16 patterns onto a monotonic integer line (for ULP distance)."""
    b = bits.to(torch.int32)
    return torch.where(b < 0, -(b & 0x7FFF), b)


@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: "x".join(map(str, s)))
def test_precision_baseline(device, shape):
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=torch.bfloat16)
    tt_in = ttnn.from_torch(
        x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    got = ttnn.to_torch(g6_tilize_with_zero_padding(tt_in))
    exp = _reference(x)
    assert tuple(got.shape) == tuple(exp.shape)

    g_bits, e_bits = got.contiguous().view(torch.int16), exp.contiguous().view(torch.int16)
    mismatches = int((g_bits != e_bits).sum())
    max_ulp = int((_ordered(g_bits) - _ordered(e_bits)).abs().max())

    _, pcc = comp_pcc(exp, got)
    _, allclose_msg = comp_allclose(exp, got)
    gf, ef = got.float(), exp.float()
    abs_err = (gf - ef).abs()
    rel_rms = float(torch.sqrt(((gf - ef) ** 2).mean()) / ef.std())

    nz = ef != 0
    r = gf[nz] / ef[nz]
    r_med = float(r.median())
    r_p5, r_p95 = (float(q) for q in torch.quantile(r[: 1 << 20], torch.tensor([0.05, 0.95])))

    print(
        f"\nBASELINE {shape}: pcc={pcc:.6f} max_abs={float(abs_err.max()):.3e} "
        f"mean_abs={float(abs_err.mean()):.3e} rel_rms={rel_rms:.3e} "
        f"ratio median={r_med:.6f} p5={r_p5:.6f} p95={r_p95:.6f} "
        f"bit_mismatches={mismatches} max_ulp={max_ulp} ({allclose_msg})"
    )
    assert mismatches == 0, f"{mismatches} bit mismatches (max ULP {max_ulp})"
