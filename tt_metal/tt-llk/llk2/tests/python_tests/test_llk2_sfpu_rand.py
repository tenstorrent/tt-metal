# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""OP-SFPU-RAND (CONTRACT.md §OP-SFPU-RAND, deviation D-31: the PRNG stream is state kept between calls):
llk::vec_rand(acc, seed, from, scale) fills a Dest tensor with uniform values in [from, from + scale] (fp32 bit
patterns), reseeding the hardware PRNG first when seed != 0 and continuing its stream when seed == 0.

LLK 1.0 usage reproduced: Qwen sampling.cpp generate_rand_tile: `if (seed != 0) rand_tile_init(seed);` then in
tile_regs_acquire..commit `rand_tile(0, 0, 0x437FFFFF)` (scale = nextafter(256.0f, 0)), `rounding_op_tile_init();
floor_tile(0);`, pack Float16_b with a 16-bit Dest: every datum an integer 0..255. Also a raw Float32 draw (32-bit Dest).

A random op has no elementwise golden. Checks per run (run.yaml: zero-variance rule does not apply, PCC undefined):
structure (range, integrality after floor, every tile and every block distinct: the stream advances), statistics
(mean and a 16-bin chi-square against uniform), determinism (two LLK1 runs with one seed are bitwise equal; a
different seed differs) and equivalence: the hybrid / LLK2 run with the same seed must be BITWISE equal to the LLK1
run (same PRNG, same draw order; bitwise_expected=True).
"""

from __future__ import annotations

import pytest
import torch
from helpers.format_config import DataFormat
from helpers.llk_params import DestAccumulation
from llk2_common import (
    TILE_DATUMS,
    TILE_DIM,
    _log,
    _test_id,
    equivalence,
    impl_params,
    make_operand,
)
from llk2_vec_common import run_vec_kernel

OP = "OP-SFPU-RAND"
HEADERS = ("compute_api/dest.h", "compute_api/pack.h", "compute_api/vec.h")
IMPLS = impl_params("vec", *HEADERS)

F = DataFormat
D = DestAccumulation
QWEN_SCALE = 0x437FFFFF  # nextafter(256.0f, 0.0f)
QWEN_SEED = 42


def f32_bits(x: float) -> int:
    return int(torch.tensor([x], dtype=torch.float32).view(torch.int32)[0]) & 0xFFFFFFFF


# (name, out format, Dest mode, from bits, scale bits, floor)
CASES = [
    ("qwen_floor_digits", F.Float16_b, D.No, 0, QWEN_SCALE, True),
    ("bf16_dest32_floor", F.Float16_b, D.Yes, 0, QWEN_SCALE, True),
    ("fp32_unit", F.Float32, D.Yes, 0, f32_bits(1.0), False),
    ("fp32_shifted", F.Float32, D.Yes, f32_bits(-3.0), f32_bits(6.0), False),
]
CASE_IDS = [c[0] for c in CASES]


def draw_mask(case, n: int) -> torch.Tensor:
    """Datums (tile order) that hold a draw. 32-bit Dest: all. 16-bit Dest: rows 0..7 of every face only -- LLK1's
    rand stores FP32 words and a 32-bit store at row r lands at 16-bit row 2 * (r & ~7) + (r & 7) (tt-llk
    test_sfpu_rand_stale_addrmod.py); rows 8..15 keep what Dest held (unspecified, D-32).
    """
    if case[2] == D.Yes:
        return torch.ones(n, dtype=torch.bool)
    row_in_face = torch.arange(n) % 256 // 16
    return row_in_face < 8


def run_rand(impl, case, seed=QWEN_SEED, tiles=2, blocks=2, full=False):
    """The draws (draw_mask positions; full=True: every datum)."""
    res = _run_rand(impl, case, seed, tiles, blocks)
    return res if full else res[draw_mask(case, res.numel())]


def _run_rand(impl, case, seed=QWEN_SEED, tiles=2, blocks=2):
    _, fmt, dest_acc, frm, scale, floor = case
    dummy = make_operand(
        TILE_DIM * blocks, tiles * TILE_DIM, fmt, seed=0
    )  # the kernel reads no input
    res = run_vec_kernel(
        "llk2_sfpu_rand_test.cpp",
        impl,
        [dummy],
        fmt,
        dest_acc,
        {
            "TILES": tiles,
            "BLOCKS": blocks,
            "SEED": seed,
            "FROM": frm,
            "SCALE": scale,
            "FLOOR": floor,
        },
    )
    return res


def bounds(case):
    _, _, _, frm, scale, _ = case
    lo = float(
        torch.tensor([frm], dtype=torch.int64).to(torch.int32).view(torch.float32)[0]
    )
    sc = float(
        torch.tensor([scale], dtype=torch.int64).to(torch.int32).view(torch.float32)[0]
    )
    return lo, lo + sc


def per_tile(case) -> int:
    return TILE_DATUMS if case[2] == D.Yes else TILE_DATUMS // 2


def stats_ok(res: torch.Tensor, case, bins=16) -> tuple[bool, dict]:
    """Range, integrality, distinct tiles, mean and chi-square vs uniform on [lo, hi)."""
    lo, hi = bounds(case)
    floor = case[5]
    m = {"n": int(res.numel())}
    reasons = []
    if not bool(torch.isfinite(res).all()):
        reasons.append("non-finite")
    if float(res.min()) < lo or float(res.max()) > hi:
        reasons.append(
            f"range [{float(res.min())}, {float(res.max())}] outside [{lo}, {hi}]"
        )
    if floor and not bool((res == torch.floor(res)).all()):
        reasons.append("not integral after floor")
    tiles = (
        res.reshape(-1, per_tile(case))
        if res.numel() % per_tile(case) == 0
        else res.reshape(1, -1)
    )
    for i in range(1, tiles.shape[0]):
        if torch.equal(tiles[i], tiles[0]):
            reasons.append(f"tile {i} repeats tile 0 (the stream did not advance)")
    mean = float(res.mean())
    m["mean"] = mean
    width = hi - lo
    # mean of n uniforms: sd = width / sqrt(12 n); allow 5 sd
    if abs(mean - (lo + width / 2)) > 5 * width / (12 * res.numel()) ** 0.5:
        reasons.append(f"mean {mean} far from {lo + width / 2}")
    h = torch.histc(res.float(), bins=bins, min=lo, max=hi)
    exp = res.numel() / bins
    chi2 = float(((h - exp) ** 2 / exp).sum())
    m["chi2"] = chi2
    if chi2 > (bins - 1) + 8 * (2 * (bins - 1)) ** 0.5:  # ~ p < 1e-6 for 15 dof
        reasons.append(f"chi2 {chi2:.1f} vs uniform")
    m["distinct"] = int(torch.unique(res).numel())
    if m["distinct"] < (64 if floor else res.numel() // 2):
        reasons.append(f"only {m['distinct']} distinct values")
    return not reasons, {**m, "reasons": reasons}


def assert_stats(res, case):
    ok, m = stats_ok(res, case)
    _log({"test": _test_id(), "kind": "positive", "ok": ok, "rule": "rand-stats", **m})
    assert ok, f"random tile fails the structural / statistical checks: {m}"


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("case", CASES, ids=CASE_IDS)
def test_llk2_sfpu_rand(impl, case):
    res = run_rand(impl, case)
    assert_stats(res, case)
    # same seed, same draw order -> the LLK2 stream must equal LLK1's bit for bit
    equivalence(
        f"{OP}-{case[0]}-seed{QWEN_SEED}", impl, res, case[1], bitwise_expected=True
    )


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.xfail(
    strict=True,
    reason="LLK1 finding: in a 16-bit Dest rand_tile draws only rows 0..7 of each face; rows 8..15 keep stale Dest "
    "(Qwen sampling.cpp generate_rand_tile runs with a 16-bit Dest)",
)
def test_llk2_sfpu_rand_dest16_full_tile(impl):
    """Every datum of the Qwen rand tile is a draw (what sampling.cpp's comment assumes)."""
    case = CASES[0]
    assert_stats(run_rand(impl, case, full=True), case)


@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_sfpu_rand_seed_determinism(impl):
    """One seed twice -> bitwise equal; another seed -> a different tile."""
    case = CASES[0]
    a = run_rand(impl, case, seed=7, tiles=1, blocks=1)
    b = run_rand(impl, case, seed=7, tiles=1, blocks=1)
    c = run_rand(impl, case, seed=8, tiles=1, blocks=1)
    same = float((a == c).double().mean())
    _log(
        {
            "test": _test_id(),
            "kind": "positive",
            "rule": "rand-seed",
            "a_eq_b": bool(torch.equal(a, b)),
            "a_eq_c_frac": same,
        }
    )
    assert torch.equal(a, b), "same seed, different draw"
    assert same < 0.1, f"seeds 7 and 8 agree on {same:.2%} of the datums"


# ---- negative controls -----------------------------------------------------------------------------------------


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_sfpu_rand_negctl_biased(impl):
    """The statistical check must reject a biased tile made from the real one (x^2 / 255: skewed to 0)."""
    case = CASES[0]
    res = run_rand(impl, case)
    assert_stats(res, case)
    ok, m = stats_ok(torch.floor(res * res / 255.0), case)
    _log({"test": _test_id(), "kind": "negative_control", "detected": not ok, **m})
    assert not ok, f"negative control NOT detected: a biased tile passed: {m}"


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_sfpu_rand_negctl_stuck_stream(impl):
    """A run whose second tile repeats the first (a PRNG that did not advance) must be rejected."""
    case = CASES[1]
    res = run_rand(impl, case)
    stuck = res.clone().reshape(-1, per_tile(case))
    stuck[1:] = stuck[0]
    ok, m = stats_ok(stuck.flatten(), case)
    _log({"test": _test_id(), "kind": "negative_control", "detected": not ok, **m})
    assert not ok, f"negative control NOT detected: a stuck stream passed: {m}"


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_sfpu_rand_negctl_other_seed(impl):
    """The bitwise equivalence rule must reject a draw of another seed (what a reseed bug would give)."""
    case = CASES[0]
    a = run_rand(impl, case, seed=11, tiles=1, blocks=1)
    b = run_rand(impl, case, seed=12, tiles=1, blocks=1)
    detected = not torch.equal(a, b)
    _log({"test": _test_id(), "kind": "negative_control", "detected": detected})
    assert detected, "negative control NOT detected: two seeds gave the same tile"
