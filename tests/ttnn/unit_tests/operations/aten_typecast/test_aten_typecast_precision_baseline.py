# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Precision baseline for aten_typecast over the supported (src, dst) pairs.

A dtype conversion has one right value per element, so the contract is exact (the golden check is
eval/golden_tests/aten_typecast/helpers.py::check_exact). This file measures how far each supported pair is from
that contract, on 4 shapes and 2 input distributions, and prints one line per case (run with -s to see them):

    PCC (comp_pcc), max abs error (comp_allclose), mean abs error, relative RMS (RMS error / std(reference), as
    eval/metrics.check_output defines it), max ULP distance in dst's holder (bit distance on the value-ordered
    integer line, so it is exact at every binade), and the got/true ratio r = actual / expected over the finite,
    non-zero reference elements: median and p5 / p95.

The ratio is the scale-bug detector: a tight cluster around a constant != 1.0 means a uniform scale / structural
bug; ordinary rounding noise is a broad spread centred on 1.0; an exact op gives 1.0 / 1.0 / 1.0.

Gate: max ULP == 0 (exact), PCC >= 0.999999 and relative RMS == 0.
"""

from __future__ import annotations

import pytest
import torch
import ttnn

from models.common.utility_functions import comp_allclose, comp_pcc
from ttnn.operations.aten_typecast import SUPPORTED, aten_typecast

_TORCH = {"float32": torch.float32, "bfloat16": torch.bfloat16}
_TTNN = {"float32": ttnn.float32, "bfloat16": ttnn.bfloat16}
_BITS = {torch.float32: (torch.int32, 32), torch.bfloat16: (torch.int16, 16)}

PAIRS = [
    (s, d)
    for s in ("float32", "bfloat16")
    for d in ("float32", "bfloat16")
    if s in SUPPORTED["src"] and d in SUPPORTED["dst"]
]

SHAPES = [
    pytest.param((1, 1, 32, 32), id="small_1tile"),
    pytest.param((1, 1, 16, 128), id="decode_heads_nonaligned"),
    pytest.param((1, 128, 1024), id="prefill_1024"),
    pytest.param((1, 128, 3072), id="prefill_3072"),
]

DISTRIBUTIONS = ["randn", "wide"]


def _make_input(shape, src, dist):
    g = torch.Generator().manual_seed(1234)
    x = torch.randn(shape, generator=g, dtype=torch.float32)
    if dist == "wide":
        # every binade from 2^-40 to 2^40, random mantissas: rounding exercised at every exponent
        x = x * torch.exp2(torch.randint(-40, 41, shape, generator=g).to(torch.float32))
    return x.to(_TORCH[src])


def _ordered(t):
    view, width = _BITS[t.dtype]
    b = t.view(view).to(torch.int64)
    return torch.where(b < 0, -(b + (1 << (width - 1))), b)


def _measure(actual: torch.Tensor, expected: torch.Tensor) -> dict:
    a64, e64 = actual.double(), expected.double()
    _, pcc = comp_pcc(e64, a64, pcc=0.999999)
    _, allclose_msg = comp_allclose(e64, a64)
    err = a64 - e64
    max_abs = float(err.abs().max())
    mean_abs = float(err.abs().mean())
    rel_rms = float(err.pow(2).mean().sqrt() / e64.std())
    max_ulp = int((_ordered(actual) - _ordered(expected)).abs().max())
    mask = torch.isfinite(e64) & (e64 != 0)
    r = a64[mask] / e64[mask]
    q = torch.quantile(r.float(), torch.tensor([0.05, 0.5, 0.95])) if r.numel() else torch.ones(3)
    return {
        "pcc": float(pcc),
        "max_abs": max_abs,
        "mean_abs": mean_abs,
        "rel_rms": rel_rms,
        "max_ulp": max_ulp,
        "ratio_p5": float(q[0]),
        "ratio_median": float(q[1]),
        "ratio_p95": float(q[2]),
        "allclose": allclose_msg,
    }


@pytest.mark.parametrize("dist", DISTRIBUTIONS)
@pytest.mark.parametrize("src,dst", PAIRS, ids=[f"{s}-{d}" for s, d in PAIRS])
@pytest.mark.parametrize("shape", SHAPES)
def test_aten_typecast_precision_baseline(device, shape, src, dst, dist):
    x = _make_input(shape, src, dist)
    tx = ttnn.from_torch(
        x, dtype=_TTNN[src], layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    out = aten_typecast(tx, src=src, dst=dst)
    actual = ttnn.to_torch(out).reshape(shape)
    expected = x.to(_TORCH[dst])
    assert actual.dtype == expected.dtype

    m = _measure(actual, expected)
    print(
        f"\nPRECISION_BASELINE shape={shape} {src}->{dst} dist={dist}: pcc={m['pcc']:.9f} "
        f"max_abs={m['max_abs']:.3e} mean_abs={m['mean_abs']:.3e} rel_rms={m['rel_rms']:.3e} "
        f"max_ulp={m['max_ulp']} ratio(p5/median/p95)={m['ratio_p5']:.6f}/{m['ratio_median']:.6f}/"
        f"{m['ratio_p95']:.6f} [{m['allclose']}]"
    )

    assert m["max_ulp"] == 0, f"{src}->{dst} not exact: {m}"
    assert m["pcc"] >= 0.999999, f"{src}->{dst} PCC {m['pcc']}"
    assert m["rel_rms"] == 0.0, f"{src}->{dst} relative RMS {m['rel_rms']}"
