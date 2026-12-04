# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""e4m3_nan_lean correctness gate (the only pass/fail): the whole op (its reader / writer / work split, compute swapped
per variant, nl_bench.py) on float32 / bfloat16 -> float8_e4m3fn, and the isolated one-tile bench.

Contract: every finite |x| <= 464 gives torch's float8_e4m3fn value (compared as values, -0.0 == +0.0); every other
input (|x| > 464, +-inf, NaN, either sign) gives a non-finite value. A variant marked as not keeping the contract
(nonan) is only checked in range; its out-of-range behaviour is reported.

Env: NL_VARIANTS=a,b (default: nl_base,lenan5,nonan). Run: CHIP=N scripts/run_safe_pytest.sh <this file>
"""

import os

os.environ.setdefault("TT_METAL_LOGGER_LEVEL", "error")

import json
import math
import sys
from pathlib import Path

import pytest
import ttnn
from loguru import logger

sys.path.insert(0, str(Path(__file__).parent))
import nl_bench  # noqa: E402

RESULTS = Path(__file__).parent / "results"
F8_MAX_INPUT = 464.0
VARIANTS = os.environ.get("NL_VARIANTS", "nl_base,lenan5,nonan").split(",")


def _td(name):
    import torch

    return getattr(torch, name)


TTNN = {"float32": ttnn.float32, "bfloat16": ttnn.bfloat16}


def _over(values, shape):
    n = math.prod(shape)
    v = values.flatten()
    return v.repeat(-(-n // v.numel()))[:n].reshape(shape)


def _float8_values():
    import torch

    codes = torch.cat([torch.arange(0x00, 0x7F), torch.arange(0x80, 0xFF)])
    return codes.to(torch.uint8).view(torch.float8_e4m3fn)


def _midpoint_set(td):
    """Every float8 midpoint (the RNE ties), +-1 ulp of each in td, 464 and the subnormal / underflow edges."""
    import torch

    v = _float8_values()[:0x7F].double()
    mid = torch.cat([(v[:-1] + v[1:]) / 2, torch.tensor([F8_MAX_INPUT], dtype=torch.float64)]).to(td)
    mid = mid[mid > 0]
    view = torch.int32 if td == torch.float32 else torch.int16
    b = mid.view(view)
    neigh = torch.cat([mid, (b + 1).view(td), (b - 1).view(td)])
    s = 2.0**-10
    reg = torch.tensor(
        [448.0, 449.0, 456.0, 463.0, 464.0, 384.0, 400.0, 416.0, 432.0, 0.0, s, 1.5 * s, 2 * s, 2.5 * s, 3 * s,
         2.0**-6, 2.0**-6 * (1 - 2.0**-5), 1.0625, 1.1875, 240.0, 248.0, 272.0, 288.0, 2.0**-30, 0.1, 2.0**-9,
         2.0**-130, 1.0e-40, 2.0, 1.9999999, 2.0000002],
        dtype=torch.float64,
    ).to(td)  # fmt: skip
    vals = torch.cat([reg, neigh])
    return torch.cat([vals, -vals])


def _above_set(td):
    import torch

    t = torch.tensor(
        [464.0001, 465.0, 479.0, 480.0, 500.0, 511.0, 512.0, 1000.0, 1.0e6, 2.0**107, 3.0e38, float("inf"),
         float("nan"), 448.0, 464.0, 1.0, 0.0]
    ).to(td)  # fmt: skip
    if td == torch.float32:
        # the first float32 above 464, and float32 NaN payloads (quiet / signalling / all-ones)
        extra = torch.tensor([0x43E80001, 0x7F800001, 0x7FC00000, 0x7FFFFFFF], dtype=torch.int32).view(torch.float32)
        t = torch.cat([t, extra])
    return torch.cat([t, -t])


def _random_float(shape, td, seed=7):
    import torch

    torch.manual_seed(seed)
    x = torch.randn(shape, dtype=torch.float32)
    scale = torch.exp2(torch.randint(-14, 9, shape).to(torch.float32))
    return (x * scale).clamp(-F8_MAX_INPUT, F8_MAX_INPUT).to(td)


def _random_bits_f32(shape, seed=13):
    """Arbitrary float32 bit patterns: every class (denormals, huge, inf, NaN), both signs."""
    import torch

    g = torch.Generator().manual_seed(seed)
    return torch.randint(-(2**31), 2**31, shape, generator=g, dtype=torch.int64).to(torch.int32).view(torch.float32)


def _sets():
    import torch

    bf_all = torch.arange(0, 1 << 16, dtype=torch.int32).to(torch.int16).view(torch.bfloat16).reshape(1, 1, 256, 256)
    sets = [("bf16_every_value", "bfloat16", bf_all, None)]
    for src in ("float32", "bfloat16"):
        td = _td(src)
        sets.append(
            (
                f"{src}_midpoints_above",
                src,
                _over(torch.cat([_midpoint_set(td), _above_set(td)]), (1, 1, 64, 128)),
                None,
            )
        )
        sets.append((f"{src}_random_2x3x64x512", src, _random_float((2, 3, 64, 512), td), None))
    sets.append(
        (
            "float32_random_1x1x2048x2048_multiblock",
            "float32",
            _random_float((1, 1, 2048, 2048), _td("float32"), seed=11),
            None,
        )
    )
    sets.append(("float32_random_bits_1x1x1024x1024", "float32", _random_bits_f32((1, 1, 1024, 1024)), None))
    sets.append(("bfloat16_3x50x200", "bfloat16", _random_float((3, 50, 200), _td("bfloat16"), seed=3), None))
    sets.append(("bfloat16_1x128x3072_l1out", "bfloat16", _random_float((1, 128, 3072), _td("bfloat16"), seed=5), "l1"))
    return sets


def _check(actual, x, keeps_contract):
    """Exact in range; returns the out-of-range summary (non-finite count and the distinct holder bit patterns)."""
    import torch

    xf = x.double()
    inside = torch.isfinite(xf) & (xf.abs() <= F8_MAX_INPUT)
    ref = x.to(torch.float8_e4m3fn).to(torch.float32)
    a = actual.reshape(x.shape)
    af = a.to(torch.float32)
    same = (af == ref)[inside]
    if not bool(same.all()):
        bad = (~same).nonzero().flatten()[:6]
        xi, ai, ri = x[inside].flatten(), af[inside].flatten(), ref[inside].flatten()
        shown = "; ".join(f"x={xi[i].item()!r} got={ai[i].item()!r} torch={ri[i].item()!r}" for i in bad.tolist())
        return False, f"{int((~same).sum())} in-range mismatches: {shown}", {}
    outside = af[~inside]
    nonfinite = int((~torch.isfinite(outside)).sum())
    bits = sorted({f"0x{int(v) & 0xFFFF:04x}" for v in a[~inside].view(torch.int16).flatten().tolist()})
    summary = {"checked": int(inside.sum()), "above464": int(outside.numel()), "above464_nonfinite": nonfinite,
               "holder_bits_above464": bits[:8]}  # fmt: skip
    if keeps_contract and nonfinite != outside.numel():
        return False, f"{outside.numel() - nonfinite} finite outputs above 464", summary
    return True, "", summary


def test_whole_op_correctness(device):
    import torch

    failures, report = [], {}
    for label, src, x, mem in _sets():
        tx = ttnn.from_torch(
            x, dtype=TTNN[src], layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        for variant in ["base"] + VARIANTS:
            out = nl_bench.prefilled_output(
                list(x.shape), "float8_e4m3fn", device, ttnn.L1_MEMORY_CONFIG if mem == "l1" else None
            )
            out = nl_bench.run(tx, out, src, "float8_e4m3fn", variant)
            ok, why, summary = _check(ttnn.to_torch(out), x, nl_bench.KEEPS_CONTRACT[variant])
            report[f"{variant}/{label}"] = {"ok": ok, **summary, **({"why": why} if why else {})}
            logger.info(f"{variant:8s} {label:42s} ok={ok} {summary} {why}")
            if not ok and nl_bench.KEEPS_CONTRACT[variant]:
                failures.append(f"{variant} {label}: {why}")
            ttnn.deallocate(out)
        ttnn.deallocate(tx)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "correctness_whole_op.json").write_text(json.dumps(report, indent=1))
    assert not failures, "\n".join(failures)


@pytest.mark.parametrize("src", ["float32", "bfloat16"])
def test_iso_correctness(device, src):
    import torch

    td = _td(src)
    x = _over(torch.cat([_midpoint_set(td), _above_set(td), _random_float((1024,), td)]), (32, 32))
    x_dev = ttnn.from_torch(
        x, dtype=TTNN[src], layout=ttnn.TILE_LAYOUT, device=device, memory_config=nl_bench.sharded_tile_config()
    )
    failures = []
    for variant in VARIANTS:
        for reps in (1, 5):
            ok, why, summary = _check(
                ttnn.to_torch(nl_bench.run_iso(device, x_dev, variant, reps)), x, nl_bench.KEEPS_CONTRACT[variant]
            )
            logger.info(f"iso {src} {variant:8s} reps={reps} ok={ok} {summary} {why}")
            if not ok and nl_bench.KEEPS_CONTRACT[variant]:
                failures.append(f"iso {src} {variant} reps={reps}: {why}")
    assert not failures, "\n".join(failures)


def test_stress_f32_unpack_to_dest(device):
    """Float32 input unpacks straight to DEST (UnpackToDestFp32) on the unpack thread while the math thread's
    SFPLOADMACRO stores (instruction-counted delay) drain: repeat large f32 launches to catch a lost DEST write."""
    reps = int(os.environ.get("NL_STRESS_REPS", "6"))
    variant = os.environ.get("NL_STRESS_VARIANT", "lenan5")
    failures = []
    for k in range(reps):
        for shape in ((1, 1, 2048, 2048), (2, 3, 64, 512), (1, 1, 32, 643 * 32)):
            x = _random_bits_f32(shape, seed=100 + k)
            tx = ttnn.from_torch(
                x, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
            )
            out = nl_bench.prefilled_output(list(shape), "float8_e4m3fn", device)
            out = nl_bench.run(tx, out, "float32", "float8_e4m3fn", variant)
            ok, why, summary = _check(ttnn.to_torch(out), x, True)
            if not ok:
                failures.append(f"rep {k} {shape}: {why}")
            ttnn.deallocate(out)
            ttnn.deallocate(tx)
    logger.info(f"stress {variant}: {reps} reps x 3 shapes, failures={len(failures)}")
    assert not failures, "\n".join(failures)
