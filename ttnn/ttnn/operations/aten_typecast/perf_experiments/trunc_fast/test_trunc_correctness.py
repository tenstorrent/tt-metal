# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""trunc_fast correctness gate: every variant through the op harness (the op's own program, compute kernel swapped) must
be bit-equal to torch's x.to(int32) (truncation toward zero) on every in-range input:
  * every bfloat16 bit pattern (in range: finite, -2^31 <= x < 2^31);
  * float32 around every integer boundary: n - 1, n, n + 1 and their +-1 / +-2 ulp neighbours for n = 2^k, 3 * 2^(k-1)
    over k = 0..31, every exponent's smallest / largest / middle mantissa in (-1, 1) (normals and denormals), both signs;
  * random float32 bit patterns in range, and a multi-block shape (block_tiles 4) of random values;
  * the trunc_wrap16 / trunc_wrap8 / trunc_wrapu8 chains (trunc then the op's WrapInt in one chain), vs torch's int32
    truncation narrowed in two's complement.
Out-of-range (|x| >= 2^31 except -2^31, inf, NaN) is undefined in torch and excluded from the check; how each variant
behaves there (saturated like the baseline or not) is recorded.
Run: CHIP=N scripts/run_safe_pytest.sh <this file> --import-mode=prepend [-k <variant>]
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import pytest
import ttnn
from loguru import logger

sys.path.insert(0, str(Path(__file__).parent))
import trunc_bench  # noqa: E402

RESULTS = Path(__file__).parent / "results"
VARIANTS = [v for v in os.environ.get("TRUNC_VARIANTS", ",".join(trunc_bench.VARIANTS.values())).split(",") if v]


def _in_range(x: torch.Tensor) -> torch.Tensor:
    import torch  # local: no module-level torch import under ttnn/

    xf = x.to(torch.float64)
    return torch.isfinite(xf) & (xf >= -(2.0**31)) & (xf < 2.0**31)


def _ref_int32(x: torch.Tensor) -> torch.Tensor:
    import torch  # local: no module-level torch import under ttnn/

    xf = x.to(torch.float64)
    safe = torch.where(_in_range(x), xf, torch.zeros_like(xf))
    return safe.trunc().to(torch.int64).to(torch.int32)


def _wrap(v: torch.Tensor, bits: int, signed: bool) -> torch.Tensor:
    import torch  # local: no module-level torch import under ttnn/

    m = (1 << bits) - 1
    w = v.to(torch.int64) & m
    if signed:
        w = torch.where(w >= (1 << (bits - 1)), w - (1 << bits), w)
    return w.to(torch.int32)


def _pad(v: torch.Tensor, shape) -> torch.Tensor:
    n = math.prod(shape)
    v = v.flatten()
    return v.repeat(-(-n // v.numel()))[:n].reshape(shape)


def _bf16_all():
    import torch  # local: no module-level torch import under ttnn/

    return torch.arange(0, 1 << 16, dtype=torch.int32).to(torch.int16).view(torch.bfloat16).reshape(1, 1, 256, 256)


def _f32_boundaries():
    import torch  # local: no module-level torch import under ttnn/

    vals = []
    for k in range(0, 32):
        for n in (2**k, 3 * 2 ** (k - 1) if k >= 1 else 1):
            for nn in (n - 1, n, n + 1):
                if nn <= 0:
                    continue
                f = torch.tensor([float(nn)], dtype=torch.float32)
                b = f.view(torch.int32)
                for d in (-2, -1, 0, 1, 2):
                    vals.append((b + d).view(torch.float32))
    # (-1, 1): every exponent's smallest / largest / middle mantissa, normals and denormals
    e = torch.arange(0, 127, dtype=torch.int32)
    for man in (0, 1, 0x400000, 0x7FFFFE, 0x7FFFFF, 0x2AAAAA):
        vals.append(((e << 23) | man).view(torch.float32))
    vals.append(
        torch.tensor([0.5, 0.99999994, 0.9999999, 1.0 - 2.0**-23, 2.0**-126, 1e-45, 0.0], dtype=torch.float32)
    )
    # the extremes of the range
    vals.append(
        torch.tensor([2147483520.0, 2147483392.0, 16777216.0, 16777215.0, 8388608.5, 8388607.5], dtype=torch.float32)
    )
    pos = torch.cat([v.flatten() for v in vals])
    allv = torch.cat([pos, -pos, torch.tensor([-2147483648.0, -2147483520.0], dtype=torch.float32)])
    return allv


def _f32_random(n, seed):
    import torch  # local: no module-level torch import under ttnn/

    g = torch.Generator().manual_seed(seed)
    bits = torch.randint(-(2**31), 2**31 - 1, (n,), generator=g, dtype=torch.int64).to(torch.int32)
    x = bits.view(torch.float32)
    # keep in-range ones mostly: fold exponents above 157 (2^31) down
    e = (bits >> 23) & 0xFF
    folded = torch.where(e > 157, (bits & ~(0xFF << 23)) | ((e % 158) << 23), bits)
    return folded.view(torch.float32)


def _sets():
    import torch  # local: no module-level torch import under ttnn/

    s = [("bf16_every_pattern", "bfloat16", _bf16_all())]
    s.append(("f32_boundaries", "float32", _pad(_f32_boundaries(), (1, 1, 128, 256))))
    s.append(("f32_random_bits", "float32", _f32_random(64 * 1024, 7).reshape(1, 1, 256, 256)))
    g = torch.Generator().manual_seed(11)
    big = (
        torch.randn((1, 1, 2048, 2048), generator=g)
        * torch.exp2(torch.randint(-12, 31, (1, 1, 2048, 2048), generator=g).float())
    ).clamp(-(2.0**31), 2.0**31 - 128)
    s.append(("f32_multiblock_2048x2048", "float32", big))
    s.append(("bf16_multiblock_2048x2048", "bfloat16", big.to(torch.bfloat16)))
    s.append(("f32_focus_2x3x64x512", "float32", (torch.randn((2, 3, 64, 512), generator=g) * 1000.0)))
    s.append(
        ("bf16_focus_2x3x64x512", "bfloat16", (torch.randn((2, 3, 64, 512), generator=g) * 1000.0).to(torch.bfloat16))
    )
    return s


def _to_dev(x, src, device):
    return ttnn.from_torch(
        x, dtype=trunc_bench.TTNN_DT[src], layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )


def _check(got, x, label, wrap=None):
    import torch  # local: no module-level torch import under ttnn/

    ok = _in_range(x)
    ref = _ref_int32(x)
    if wrap is not None:
        ref = _wrap(ref, *wrap)
    got = got.reshape(x.shape).to(torch.int32)
    bad = (got != ref) & ok
    nbad = int(bad.sum())
    if nbad:
        idx = bad.flatten().nonzero().flatten()[:6]
        xs, gs, rs = x.flatten(), got.flatten(), ref.flatten()
        shown = "; ".join(
            f"x={xs[i].item()!r} (0x{int(xs[i:i+1].to(torch.float32).view(torch.int32).item()) & 0xFFFFFFFF:08x}) got={gs[i].item()} ref={rs[i].item()}"
            for i in idx.tolist()
        )
        pytest.fail(f"{label}: {nbad} mismatches of {int(ok.sum())}: {shown}")
    # out-of-range behaviour (wrap-free recipe only): saturated like the baseline?
    sat = None
    if wrap is None and int((~ok).sum()):
        xo, go = x[~ok].to(torch.float64), got[~ok]
        nan = torch.isnan(xo)
        want = torch.where(
            (xo > 0) | (nan & (x[~ok].to(torch.float32).view(torch.int32) >= 0)),
            torch.tensor(2**31 - 1, dtype=torch.int32),
            torch.tensor(-(2**31), dtype=torch.int32),
        )
        sat = f"{int((go == want).sum())}/{go.numel()}"
    return int(ok.sum()), sat


@pytest.mark.parametrize("variant", VARIANTS)
def test_trunc_exact(device, variant):
    summary = {}
    for label, src, x in _sets():
        out = trunc_bench.run_op(_to_dev(x, src, device), device, src=src, dst="int32", variant=variant)
        n, sat = _check(ttnn.to_torch(out), x, f"{variant} {label}")
        summary[label] = {"checked": n, "out_of_range_saturated": sat}
    # int64 dst (int32 holder) selects the same recipe
    x = _bf16_all()
    out = trunc_bench.run_op(_to_dev(x, "bfloat16", device), device, src="bfloat16", dst="int64", variant=variant)
    n, sat = _check(ttnn.to_torch(out), x, f"{variant} bf16->int64")
    summary["bf16_every_pattern_to_int64"] = {"checked": n, "out_of_range_saturated": sat}
    logger.info(f"{variant}: exact on every set: {summary}")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"correct_{variant}.json").write_text(json.dumps(summary, indent=1))


WRAPS = {"int16": (16, True), "int8": (8, True), "uint8": (8, False)}


@pytest.mark.parametrize("variant", VARIANTS)
def test_trunc_wrap_exact(device, variant):
    for dst, wrap in WRAPS.items():
        for label, src, x in (("bf16_every_pattern", "bfloat16", _bf16_all()),
                              ("f32_boundaries", "float32", _pad(_f32_boundaries(), (1, 1, 128, 256)))):  # fmt: skip
            out = trunc_bench.run_op(_to_dev(x, src, device), device, src=src, dst=dst, variant=variant)
            _check(ttnn.to_torch(out), x, f"{variant} {label}->{dst}", wrap=wrap)
    logger.info(f"{variant}: trunc_wrap16 / 8 / u8 exact")
