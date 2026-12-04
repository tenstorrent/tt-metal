# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Correctness gate for every e4m3_lean_sfpu variant, through the op's own pipeline (DRAM interleaved, multi-core,
Float32 / Float16_b / Int32 sources): exact vs torch's x.to(float8_e4m3fn) on every finite |x| <= 464 (values,
-0.0 == +0.0). Outside the contract the behaviour is logged, not asserted.

    E4M3_VARIANTS=base,magic  scripts/run_safe_pytest.sh <this file>
    E4M3_EXHAUSTIVE_LO=96 E4M3_EXHAUSTIVE_HI=135  (biased-exponent range of the exhaustive float32 sweep)
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
from loguru import logger

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e4m3_bench import VARIANTS, F8_MAX_INPUT, check, convert, reference, selected_variants  # noqa: E402

ALL = ("op",) + tuple(VARIANTS)


def _variants():
    return selected_variants(ALL)


def _over(values: torch.Tensor, width=1024) -> torch.Tensor:
    import torch  # local: no module-level torch import under ttnn/

    flat = values.flatten()
    block = 32 * width
    pad = (-flat.numel()) % block
    if pad:
        flat = torch.cat([flat, torch.zeros(pad, dtype=flat.dtype)])
    return flat.reshape(-1, width)


def _float8_values() -> torch.Tensor:
    import torch  # local: no module-level torch import under ttnn/

    return torch.arange(256, dtype=torch.int32).to(torch.uint8).view(torch.float8_e4m3fn).to(torch.float64)


def _midpoints() -> torch.Tensor:
    import torch  # local: no module-level torch import under ttnn/

    v = _float8_values()[:0x7F]  # 0 .. 448 ascending
    return torch.cat([(v[:-1] + v[1:]) / 2, torch.tensor([F8_MAX_INPUT], dtype=torch.float64)])


def _neighbours(x: torch.Tensor) -> torch.Tensor:
    import torch  # local: no module-level torch import under ttnn/

    view = torch.int32 if x.dtype == torch.float32 else torch.int16
    b = x.view(view)
    return torch.cat([x, (b + 1).view(x.dtype), (b - 1).view(x.dtype), (b + 2).view(x.dtype), (b - 2).view(x.dtype)])


def _regression() -> torch.Tensor:
    import torch  # local: no module-level torch import under ttnn/

    s = 2.0**-10
    vals = [448.0, 449.0, 456.0, 463.0, 464.0, 384.0, 400.0, 416.0, 432.0, 0.0, s, 1.5 * s, 2 * s, 2.5 * s, 3 * s,
            5 * s, 7 * s, 14 * s, 15 * s, 2.0**-6, 2.0**-6 * (1 + 2.0**-4), 2.0**-6 * (1 + 3 * 2.0**-4),
            2.0**-6 * (1 - 2.0**-5), 1.0625, 1.1875, 1 + 2.0**-4 + 2.0**-10, 240.0, 248.0, 272.0, 288.0, 2.0**-30, 0.1,
            3.14159, 1.0, 2.0**-9, 2.0**-7, 100.0,
            # out of contract: torch NaN
            464.0001, 465.0, 479.0, 480.0, 1000.0, 3.0e38, float("inf"), float("nan")]  # fmt: skip
    return torch.tensor(vals, dtype=torch.float64)


def _report(tag, v, res):
    logger.info(f"{tag:28s} {v:12s} inside={res['n_inside']:>9d} bad={res['n_bad']:>6d} outside={res.get('outside')}")
    assert res["n_bad"] == 0, f"{tag} {v}: {res['n_bad']} mismatches: " + "; ".join(res["bad_examples"])


def _random_f32(n, seed):
    import torch  # local: no module-level torch import under ttnn/

    g = torch.Generator().manual_seed(seed)
    mag = torch.exp2(torch.empty(n, dtype=torch.float64).uniform_(-16, 9.2, generator=g))
    sgn = torch.where(torch.rand(n, generator=g) < 0.5, -1.0, 1.0).to(torch.float64)
    x = (mag * sgn).to(torch.float32)
    # plus raw random bit patterns with exponents across the whole contract range (random low mantissa bits)
    bits = torch.randint(0x30000000, 0x44000000, (n,), generator=g, dtype=torch.int64).to(torch.int32)
    raw = bits.view(torch.float32) * torch.where(torch.rand(n, generator=g) < 0.5, -1.0, 1.0)
    return torch.cat([x, raw])


@pytest.mark.parametrize("v", _variants())
def test_value_sets(device, v):
    # every bfloat16 bit pattern, as a bfloat16 source and as a float32 source
    import torch  # local: no module-level torch import under ttnn/

    xb = torch.arange(0, 1 << 16, dtype=torch.int32).to(torch.int16).view(torch.bfloat16).reshape(256, 256)
    _report("bf16 every pattern", v, check(xb, convert(xb, "bfloat16", device, v)))
    xf = xb.to(torch.float32)
    _report("bf16 patterns as f32", v, check(xf, convert(xf, "float32", device, v)))

    # every float8 midpoint and its +-1, +-2 ulp neighbours, both signs, float32 and bfloat16; the regression list
    for src, td in (("float32", torch.float32), ("bfloat16", torch.bfloat16)):
        mid = _midpoints().to(td)
        vals = torch.cat([_neighbours(mid[mid > 0]), _regression().to(td), _float8_values().to(td)])
        x = _over(torch.cat([vals, -vals]))
        _report(f"midpoints+nbrs {src}", v, check(x, convert(x, src, device, v)))

    # random float32 (log-uniform magnitudes and raw bit patterns), both signs
    x = _over(_random_f32(1 << 20, seed=7))
    _report("random f32", v, check(x, convert(x, "float32", device, v)))


@pytest.mark.parametrize("v", _variants())
def test_int32_source(device, v):
    """i2f + e4m3: every integer in [-1024, 1024] (in contract: |v| <= 464), plus every 32-bit integer tie class."""
    import torch  # local: no module-level torch import under ttnn/

    ints = torch.arange(-1024, 1025, dtype=torch.int32)
    x = _over(ints).to(torch.int32)
    _report("int32 [-1024,1024]", v, check(x, convert(x, "int32", device, v)))


def _exhaustive_range():
    lo = int(os.environ.get("E4M3_EXHAUSTIVE_LO", "96"))
    hi = int(os.environ.get("E4M3_EXHAUSTIVE_HI", "135"))
    return lo, hi


@pytest.mark.parametrize("v", _variants())
def test_exhaustive_f32(device, v):
    """Every positive float32 with biased exponent in [LO, HI] (one binade, 2^23 values, per op call); the sign is
    handled symmetrically by every variant (abs / copysign) and is covered by the value sets above."""
    import torch  # local: no module-level torch import under ttnn/

    lo, hi = _exhaustive_range()
    base = torch.arange(1 << 23, dtype=torch.int64)
    total_bad = total_inside = 0
    nonzero = 0
    for e in range(lo, hi + 1):
        x = ((base + (e << 23)).to(torch.int32)).view(torch.float32).reshape(2048, 4096)
        if os.environ.get("E4M3_EXHAUSTIVE_NEG"):
            x = -x
        actual = convert(x, "float32", device, v)
        res = check(x, actual)
        total_bad += res["n_bad"]
        total_inside += res["n_inside"]
        nonzero += int((actual != 0).sum())
        if res["n_bad"]:
            logger.info(f"exhaustive e={e} {v}: {res['n_bad']} bad: " + "; ".join(res["bad_examples"][:4]))
    logger.info(
        f"exhaustive f32 e in [{lo},{hi}] {v}: checked {total_inside} in-contract values "
        f"({nonzero} nonzero outputs), total bad = {total_bad}"
    )
    assert total_bad == 0


def _holder_bits(x, src, device, v):
    import torch  # local: no module-level torch import under ttnn/
    from e4m3_bench import run_f8, to_device
    import ttnn

    out = ttnn.to_torch(run_f8(to_device(x, src, device), src, v)).reshape(x.shape)
    return out.view(torch.int16)


@pytest.mark.parametrize("v", [v for v in _variants() if v not in ("op", "base")])
def test_bits_vs_base(device, v):
    """Informational: how many bfloat16-holder output BITS differ from the current element (base), inside and outside
    the contract (-0.0 vs +0.0, the sign of the +-inf a NaN packs to, finite vs non-finite above 464)."""
    import torch  # local: no module-level torch import under ttnn/

    xb = torch.arange(0, 1 << 16, dtype=torch.int32).to(torch.int16).view(torch.bfloat16).reshape(256, 256)
    sets = [
        ("bf16 every pattern", xb, "bfloat16"),
        ("as f32", xb.to(torch.float32), "float32"),
        ("random f32", _over(_random_f32(1 << 18, seed=11)), "float32"),
        ("int32 [-1024,1024]", _over(torch.arange(-1024, 1025, dtype=torch.int32)).to(torch.int32), "int32"),
    ]
    for tag, x, src in sets:
        b0 = _holder_bits(x, src, device, "base")
        b1 = _holder_bits(x, src, device, v)
        diff = b0 != b1
        xf = x.to(torch.float64)
        inside = torch.isfinite(xf) & (xf.abs() <= F8_MAX_INPUT)
        zero_sign = diff & inside & ((b0 & 0x7FFF) == 0) & ((b1 & 0x7FFF) == 0)
        logger.info(
            f"bits vs base {tag:20s} {v:22s} differ inside={int((diff & inside).sum())} "
            f"(of which +-0 sign={int(zero_sign.sum())}) outside={int((diff & ~inside).sum())} of {int((~inside).sum())}; "
            f"-0.0 outputs base={int((b0 == -32768).sum())} {v}={int((b1 == -32768).sum())}"
        )
