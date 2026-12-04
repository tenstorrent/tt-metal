# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""rne_bf16_fast correctness gate (device): every variant vs torch x.to(torch.bfloat16).

Inputs (float32 bit patterns), compute-only bench, 64 cores:
  ties   every high-16 pattern (sign, exponent, 7-bit mantissa) x low-16 in {0, 1, 0x4000, 0x7FFF, 0x8000, 0x8001,
         0xC000, 0xFFFF}: every tie (0x8000), its nextafter neighbours, round-up carries into the next binade
  sweep  every low-16 pattern for 8 high-16 patterns (1.0, 1.0+ulp, -1.0, pi, min normal x2, max finite x2)
  random uniform 32-bit patterns with exponent in [1, 254]
  special +-0, +-inf, NaNs, subnormals (incl. those that round up to the min normal), bf16 max + half ulp neighbours
In-contract = finite normal input whose torch bf16 result is finite: bit-exact required for the exact-claimed variants.
Everything else is reported per category (written to results/correctness_<variant>_<recipe>.json).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import ttnn

sys.path.insert(0, str(Path(__file__).parent))
import rne_bench  # noqa: E402

RESULTS = Path(__file__).parent / "results"
NUM_CORES = 64
TILE_ELEMS = 1024


def _u32_to_f32(u: np.ndarray) -> torch.Tensor:
    import torch  # local: no module-level torch import under ttnn/

    return torch.from_numpy(u.astype(np.uint32).view(np.float32).copy())


def _f32_inputs(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    hi = np.arange(1 << 16, dtype=np.uint64)
    lows = np.array([0x0000, 0x0001, 0x4000, 0x7FFF, 0x8000, 0x8001, 0xC000, 0xFFFF], dtype=np.uint64)
    ties = ((hi[:, None] << 16) | lows[None, :]).reshape(-1)
    sweep_hi = np.array([0x3F80, 0x3F81, 0xBF80, 0x4049, 0x0080, 0x8080, 0x7F7E, 0x7F7F], dtype=np.uint64)
    sweep = ((sweep_hi[:, None] << 16) | np.arange(1 << 16, dtype=np.uint64)[None, :]).reshape(-1)
    n_rand = 512 * TILE_ELEMS
    exp = rng.integers(1, 255, n_rand, dtype=np.uint64)
    rand = (
        (rng.integers(0, 2, n_rand, dtype=np.uint64) << 31)
        | (exp << 23)
        | rng.integers(0, 1 << 23, n_rand, dtype=np.uint64)
    )
    special = np.array(
        [0x00000000, 0x80000000, 0x7F800000, 0xFF800000, 0x7FC00000, 0xFFC00000, 0x7F800001, 0x7FFFFFFF, 0xFFFFFFFF]
        + [0x00000001, 0x00400000, 0x007F7FFF, 0x007F8000, 0x007FFFFF, 0x807F8000, 0x80000001, 0x00008000]
        + [0x7F7F7FFF, 0x7F7F8000, 0x7F7F8001, 0x7F7FFFFF, 0xFF7F8000, 0xFF7F7FFF, 0x7F7EFFFF, 0x7F7F0000],
        dtype=np.uint64,
    )
    u = np.concatenate([ties, sweep, rand, special])
    per = NUM_CORES * TILE_ELEMS
    pad = (-len(u)) % per
    return np.concatenate([u, np.zeros(pad, dtype=np.uint64)]).astype(np.uint32)


def _i32_inputs(seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vals = []
    for e in range(0, 31):
        base = 1 << e
        step = max(1, base >> 7)  # bf16 ulp at this binade (8 significant bits)
        half = step >> 1
        m = np.arange(0, 256, dtype=np.int64)[:, None]
        low = np.array([0, 1, half - 1, half, half + 1, step - 1, (step >> 2), 3 * (step >> 2)], dtype=np.int64)[
            None, :
        ]
        v = (base + m * step + low).reshape(-1)
        vals.append(v)
    v = np.concatenate(vals)
    v = v[(v >= 0) & (v < (1 << 31))]
    v = np.concatenate(
        [v, -v, np.array([0, -(1 << 31), (1 << 31) - 1, 257, (1 << 24) + (1 << 16) + 1], dtype=np.int64)]
    )
    r = rng.integers(-(1 << 31), (1 << 31), 256 * TILE_ELEMS, dtype=np.int64)
    v = np.concatenate([v, r])
    per = NUM_CORES * TILE_ELEMS
    pad = (-len(v)) % per
    return np.concatenate([v, np.zeros(pad, dtype=np.int64)]).astype(np.int32)


def _classify(u: np.ndarray, ref_bits: np.ndarray) -> dict:
    exp = (u >> 23) & 0xFF
    mant = u & 0x7FFFFF
    ref_finite = ((ref_bits >> 7) & 0xFF) != 0xFF
    normal = (exp >= 1) & (exp <= 254)
    return {
        "in_contract": normal & ref_finite,
        "overflow": normal & ~ref_finite,
        "zero": (exp == 0) & (mant == 0),
        "subnormal": (exp == 0) & (mant != 0),
        "inf": (exp == 255) & (mant == 0),
        "nan": (exp == 255) & (mant != 0),
    }


def _bf16_bits(t: torch.Tensor) -> np.ndarray:
    import torch  # local: no module-level torch import under ttnn/

    return t.contiguous().view(torch.int16).numpy().astype(np.uint16).astype(np.uint32)


def _run(device, x_torch, variant):
    out = rne_bench.run_bench(x_torch.reshape(-1, 32), device, variant=variant, num_cores=NUM_CORES, block_tiles=1)
    return ttnn.to_torch(out).reshape(-1)


def _bits_to_value(b: np.ndarray) -> np.ndarray:
    return (b.astype(np.uint32) << 16).view(np.float32)


@pytest.mark.parametrize("variant", list(rne_bench.VARIANTS.values()))
def test_rne_f32(device, variant):
    import torch  # local: no module-level torch import under ttnn/

    u = _f32_inputs()
    x = _u32_to_f32(u)
    ref = _bf16_bits(x.to(torch.bfloat16))
    got = _bf16_bits(_run(device, x, variant))
    cats = _classify(u, ref)
    report = {"variant": variant, "recipe": "rne_bf16", "n": int(len(u))}
    for name, mask in cats.items():
        n = int(mask.sum())
        if name == "nan":
            got_nan = ((got >> 7) & 0xFF == 0xFF) & ((got & 0x7F) != 0)
            bad = mask & ~got_nan
        else:
            bad = mask & (_bits_to_value(got) != _bits_to_value(ref))  # as values: -0.0 == +0.0
        bits_bad = mask & (got != ref)
        ex = [
            f"{int(a):08x}->{int(g):04x} (torch {int(r):04x})"
            for a, g, r in zip(u[bad][:6], got[bad][:6], ref[bad][:6])
        ]
        if name not in ("in_contract",):
            ex_bits = [
                f"{int(a):08x}->{int(g):04x} (torch {int(r):04x})"
                for a, g, r in zip(u[mask][:12], got[mask][:12], ref[mask][:12])
            ]
        else:
            ex_bits = []
        report[name] = {
            "n": n,
            "value_mismatch": int(bad.sum()),
            "bit_mismatch": int(bits_bad.sum()),
            "examples": ex,
            "samples": ex_bits,
        }
    # +0.0 is a golden input value: it must stay +0.0
    pos_zero = u == 0
    report["pos_zero_ok"] = bool((got[pos_zero] == 0).all())
    # tie-specific counter (low 16 bits == 0x8000, in contract)
    tie = cats["in_contract"] & ((u & 0xFFFF) == 0x8000)
    report["ties"] = {"n": int(tie.sum()), "value_mismatch": int((tie & (got != ref)).sum())}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"correctness_{variant}_rne_bf16.json").write_text(json.dumps(report, indent=1))
    print(
        json.dumps(
            {
                k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != "samples"})
                for k, v in report.items()
            }
        )
    )
    if variant in rne_bench.EXACT_CLAIMED:
        assert report["in_contract"]["value_mismatch"] == 0, report["in_contract"]
        assert report["pos_zero_ok"]


@pytest.mark.parametrize("variant", list(rne_bench.VARIANTS.values()))
def test_rne_i2f(device, variant):
    import torch  # local: no module-level torch import under ttnn/

    v = _i32_inputs()
    x = torch.from_numpy(v.copy())
    ref = _bf16_bits(x.to(torch.bfloat16))
    got = _bf16_bits(_run(device, x, variant))
    bad = got != ref
    report = {
        "variant": variant,
        "recipe": "i2f_rne_bf16",
        "n": int(len(v)),
        "mismatch": int(bad.sum()),
        "examples": [
            f"{int(a)}->{int(g):04x} (torch {int(r):04x})" for a, g, r in zip(v[bad][:8], got[bad][:8], ref[bad][:8])
        ],
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"correctness_{variant}_i2f_rne_bf16.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report))
    if variant in rne_bench.EXACT_CLAIMED:
        assert report["mismatch"] == 0, report
