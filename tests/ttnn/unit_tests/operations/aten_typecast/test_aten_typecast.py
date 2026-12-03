# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Acceptance test for aten_typecast — Phase 0 + Refinements 1, 2 and 4 (src and dst in all nine dtypes: float32,
bfloat16, float8_e4m3fn, bool, int64, int32, int16, int8, uint8).

aten_typecast(x, *, src, dst, memory_config=None) is torch's x.to(dst) on a TILE tensor held in src's holder
(float32 in FLOAT32; bfloat16, bool and float8_e4m3fn in BFLOAT16; the integers in INT32).

The limit here is exact value equality. The golden suite's own check is exact too: eval/golden_tests/aten_typecast/
helpers.py, check_exact. That helper has no TOLERANCES entry, because a conversion has one right value. So every
comparison here is exact: floats must equal torch's values (any NaN matches any NaN and -0.0 equals +0.0). The
float -> float inputs are torch.randn values scaled by exact powers of two, so rounding is exercised in every binade.
They are finite, normal and nonzero: never NaN, inf, -0.0 or subnormal. float -> integer inputs are fractions of both
signs in every binade up to dst's range, whose truncation fits dst (outside it torch is undefined). int32 / int64
inputs cover every magnitude class of both signs plus the extremes +-2^31; narrower integer inputs are uniform over
their dtype's range plus its extremes; -> bool inputs carry a share of zeros.

Coverage:
- all 64 pairs of {float32, bfloat16, bool, int64, int32, int16, int8, uint8}^2. The 9 pairs of {float32, bfloat16,
  int32}^2 run over tile-aligned, non-aligned, rank-1, multi-batch, prefill-sized and multi-block-per-core shapes; the
  55 Refinement 2 pairs over an aligned multi-batch, a non-aligned and a rank-1 shape, plus one multi-block shape per
  new recipe (wrap*, trunc + wrap*, nonzero_f, nonzero_i, and bool -> integer trunc);
- round-half-to-even ties for float32 -> bfloat16, including the tie past bfloat16's largest value (-> inf);
- int32 -> bfloat16's two roundings through float32 (257 -> 256, 2^24 + 2^16 + 1 -> 2^24) and int32 -> float32 ties
  above 2^24, on one tile pair and on a shape with several DEST groups per block (the two SFPU typecasts' inits are
  re-emitted per group); float -> int32 truncation toward zero; int32 -> int32 at +-2^31 (raw bits through DEST);
- Refinement 2 edges, on the same two shapes: two's-complement wraparound at every boundary (int32 -> int16 / int8 /
  uint8, and every value of int8 / uint8 / int16 into the narrower types); float -> int16 / int8 / uint8 truncation at
  the type limits and on negative fractions; x != 0 on NaN, +-inf, +-0.0 and subnormals (float -> bool), on 0, +-1 and
  +-2^31 (integer -> bool), and bool -> every dtype;
- Refinement 4 (float8_e4m3fn, held in BFLOAT16): the 17 pairs with float8 on either side over the R2 shapes plus a
  multi-block shape per recipe; the e4m3 rounding on the design's regression list (2^-10 -> 0, 3*2^-10 -> 2^-8,
  248 -> 256, 464 -> 448, 400 -> 384, 432 -> 448), every float8 midpoint and its float32 / bfloat16 neighbours
  (sticky bits), every bfloat16 value, every integer in [-464, 464] (i2f + e4m3), and every float8 value into every
  dtype. Magnitudes above 464 (torch: NaN) only have to come back non-finite: the Float16_b packer turns a NaN into
  +-inf, as on every bfloat16-holder path (outside the input contract);
- copies return a new buffer, and memory_config places the output;
- contract violations raise ValueError; pairs outside SUPPORTED raise NotImplementedError. That check follows the
  op's SUPPORTED, so it stays valid as refinements add dtypes.
"""

from __future__ import annotations

import math

import pytest
import torch
import ttnn

from ttnn.operations.aten_typecast import aten_typecast
from ttnn.operations.aten_typecast import SUPPORTED

TORCH_DTYPE = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float8_e4m3fn": torch.float8_e4m3fn,
    "bool": torch.bool,
    "int64": torch.int64,
    "int32": torch.int32,
    "int16": torch.int16,
    "int8": torch.int8,
    "uint8": torch.uint8,
}
HOLDER = {
    "float32": ttnn.float32,
    "bfloat16": ttnn.bfloat16,
    "float8_e4m3fn": ttnn.bfloat16,
    "bool": ttnn.bfloat16,
    "int64": ttnn.int32,
    "int32": ttnn.int32,
    "int16": ttnn.int32,
    "int8": ttnn.int32,
    "uint8": ttnn.int32,
}
_HOLDER_TORCH = {ttnn.float32: torch.float32, ttnn.bfloat16: torch.bfloat16, ttnn.int32: torch.int32}

PHASE0_PAIRS = [
    ("float32", "bfloat16"),
    ("bfloat16", "float32"),
    ("float32", "float32"),
    ("bfloat16", "bfloat16"),
]
# Refinement 1: int32 on either side. With the Phase 0 pairs, the whole {float32, bfloat16, int32}^2 square.
R1_PAIRS = [
    ("float32", "int32"),  # trunc
    ("bfloat16", "int32"),  # trunc
    ("int32", "float32"),  # i2f
    ("int32", "bfloat16"),  # i2f + rne_bf16
    ("int32", "int32"),  # copy of raw Int32 bits
]
PAIRS = PHASE0_PAIRS + R1_PAIRS
# Refinement 2: int64, int16, int8, uint8 and bool on either side. With PAIRS, the whole 64-pair square.
R2_DTYPES = ["float32", "bfloat16", "bool", "int64", "int32", "int16", "int8", "uint8"]
R2_PAIRS = [(s, d) for s in R2_DTYPES for d in R2_DTYPES if (s, d) not in PAIRS]
# Refinement 4: float8_e4m3fn on either side. With the 64-pair square, all 81 pairs.
F8 = "float8_e4m3fn"
DTYPES = ["float32", "bfloat16", F8, "bool", "int64", "int32", "int16", "int8", "uint8"]
R4_PAIRS = [(s, d) for s in DTYPES for d in DTYPES if F8 in (s, d)]
# One pair per recipe a float8 pair runs, on a multi-block shape: e4m3 (Float32 and Float16_b input), i2f + e4m3 (two
# SFPU elements, inits re-emitted per DEST group), and float8 as a bfloat16-holder source (copy, trunc + wrap8).
R4_MULTI_BLOCK_PAIRS = [
    ("float32", F8),
    ("bfloat16", F8),
    ("int32", F8),
    (F8, "float32"),
    (F8, "int8"),
]
F8_MAX_INPUT = 464.0  # the tie that rounds to float8's largest value 448; above it torch gives NaN (not tested)
INT32_MIN, INT32_MAX = -(2**31), 2**31 - 1
# Value ranges of the integer dtypes. int64 is held in int32, so its values stay in int32's range.
INT_RANGE = {
    "int64": (INT32_MIN, INT32_MAX),
    "int32": (INT32_MIN, INT32_MAX),
    "int16": (-(2**15), 2**15 - 1),
    "int8": (-(2**7), 2**7 - 1),
    "uint8": (0, 2**8 - 1),
}

SHAPES = [
    pytest.param((1, 1, 32, 32), id="single_tile"),
    pytest.param((1, 1, 64, 128), id="multi_tile"),
    pytest.param((1, 1, 96, 64), id="non_square"),
    pytest.param((2, 3, 64, 512), id="multi_batch"),  # 192 tiles: more tiles than cores
    pytest.param((1, 128, 1024), id="prefill_1024"),  # 128 tiles
    pytest.param((1, 128, 3072), id="prefill_3072"),  # 384 tiles, DRAM-bound
    pytest.param((1, 1, 1024), id="decode_hidden"),  # non-aligned: 32 tiles with one valid row each
    pytest.param((1, 1, 16, 128), id="decode_heads"),  # non-aligned: 4 tiles
    pytest.param((3, 50, 200), id="partial_tiles"),  # non-aligned along both dims, per-image padding
    pytest.param((1,), id="rank1"),  # one element, one tile
    pytest.param((1, 1, 2048, 2048), id="multi_block_per_core"),  # 4096 tiles: > 32 tiles per core, ragged tail
]
R2_SHAPES = [
    pytest.param((2, 3, 64, 512), id="multi_batch"),  # tile-aligned, 192 tiles over 96 cores
    pytest.param((3, 50, 200), id="partial_tiles"),  # non-aligned along both dims, per-image padding
    pytest.param((1,), id="rank1"),  # one element, one tile
]
# One pair per new recipe on a multi-block shape (every core owns two blocks of several DEST groups each): the
# single-element chains hoist their init, trunc + wrap re-emits both inits per group.
R2_MULTI_BLOCK_PAIRS = [
    ("int32", "int16"),  # wrap16
    ("int16", "int8"),  # wrap8
    ("int8", "uint8"),  # wrapu8
    ("float32", "int16"),  # trunc + wrap16
    ("bfloat16", "int8"),  # trunc + wrap8
    ("float32", "uint8"),  # trunc + wrapu8
    ("bfloat16", "bool"),  # nonzero_f
    ("int64", "bool"),  # nonzero_i
    ("bool", "int32"),  # trunc of 0.0 / 1.0
    ("uint8", "float32"),  # i2f of a narrow integer
]


# --- reference and helpers -------------------------------------------------------------------------------------------


def torch_reference(x: torch.Tensor, dst: str) -> torch.Tensor:
    """torch's own x.to(dst) on the CPU, as dst's holder holds it."""
    return x.to(TORCH_DTYPE[dst]).to(_HOLDER_TORCH[HOLDER[dst]])


def make_float_input(shape, src: str) -> torch.Tensor:
    """Seeded torch.randn values spread over many binades by exact power-of-two scales, in src's dtype."""
    torch.manual_seed(42)
    x = torch.randn(shape, dtype=torch.float32)
    scale = torch.exp2(torch.randint(-40, 41, shape).to(torch.float32))
    return (x * scale).to(TORCH_DTYPE[src])


def _signs(shape) -> torch.Tensor:
    return torch.where(torch.rand(shape) < 0.5, -1.0, 1.0).to(torch.float64)


def make_float_to_int_input(shape, src: str, dst: str) -> torch.Tensor:
    """Seeded fractions of both signs, magnitudes 2^U(-3, log2(dst's top + 1)) (every binade), whose truncation fits
    dst; toward uint8 negatives only in (-1, 0), which truncate to 0."""
    torch.manual_seed(42)
    lo, hi = INT_RANGE[dst]
    top = math.log2(hi + 1)
    m = torch.exp2(torch.rand(shape, dtype=torch.float64) * (top + 3) - 3)
    s = _signs(shape)
    if lo == 0:
        s = torch.where(m < 1, s, torch.ones_like(s))
    x = (m * s).to(TORCH_DTYPE[src])
    t = x.double().trunc()
    return torch.where((t < lo) | (t > hi), torch.zeros_like(x), x)  # rounding to src can step past the top


def make_int32_input(shape) -> torch.Tensor:
    """Seeded integers of both signs, magnitudes floor(2^U(0, 31)) (bfloat16's ties above 2^8, float32's above 2^24),
    with the extremes +-2^31 and a few ties first."""
    torch.manual_seed(42)
    mag = torch.exp2(torch.rand(shape, dtype=torch.float64) * 31).floor()
    x = (mag * _signs(shape)).clamp(INT32_MIN, INT32_MAX).to(torch.int64).flatten()
    edges = torch.tensor(
        [INT32_MIN, INT32_MAX, 0, 1, -1, 257, -259, 2**24 + 1, 2**24 + 2**16 + 1], dtype=torch.int64
    )
    k = min(x.numel(), edges.numel())
    x[:k] = edges[:k]
    return x.reshape(shape).to(torch.int32)


def _some_zeros(x: torch.Tensor, share: float = 0.25) -> torch.Tensor:
    """A share of the values set to 0: what x != 0 is about."""
    return torch.where(torch.rand(x.shape) < share, torch.zeros_like(x), x)


def make_int_input(shape, src: str, dst: str) -> torch.Tensor:
    """Values of integer dtype src: int32 / int64 as make_int32_input; narrower types uniform over their range with
    their extremes first. Toward bool, a quarter of them 0."""
    if src in ("int32", "int64"):
        x = make_int32_input(shape).to(torch.int64)
    else:
        torch.manual_seed(42)
        lo, hi = INT_RANGE[src]
        x = torch.randint(lo, hi + 1, shape, dtype=torch.int64).flatten()
        edges = torch.tensor(sorted({lo, hi, 0, 1, lo + 1, hi - 1, (lo + hi + 1) // 2}), dtype=torch.int64)
        k = min(x.numel(), edges.numel())
        x[:k] = edges[:k]
        x = x.reshape(shape)
    if dst == "bool":
        x = _some_zeros(x)
    return x.to(TORCH_DTYPE[src])


def float8_values() -> torch.Tensor:
    """Every finite float8_e4m3fn value, both signs (bit patterns 0x00-0x7e and 0x80-0xfe)."""
    codes = torch.cat([torch.arange(0x00, 0x7F), torch.arange(0x80, 0xFF)])
    return codes.to(torch.uint8).view(torch.float8_e4m3fn)


def _fits_after_trunc(x: torch.Tensor, dst: str) -> torch.Tensor:
    """x with the values whose truncation falls outside integer dst's range set to 0 (torch is undefined there)."""
    lo, hi = INT_RANGE[dst]
    t = x.double().trunc()
    return torch.where((t < lo) | (t > hi), torch.zeros_like(x), x)


def make_float8_input(shape, dst: str) -> torch.Tensor:
    """Seeded float8_e4m3fn values (every finite value equally likely, -0.0 excluded); toward an integer, only those
    whose truncation fits dst; toward bool, a quarter of them 0."""
    torch.manual_seed(42)
    values = float8_values()
    values = values[values.view(torch.uint8) != 0x80]  # no -0.0
    x = values[torch.randint(0, values.numel(), shape)]
    if dst in INT_RANGE:
        x = _fits_after_trunc(x.float(), dst).to(torch.float8_e4m3fn)
    if dst == "bool":
        x = _some_zeros(x.float()).to(torch.float8_e4m3fn)
    return x


def make_float_to_float8_input(shape, src: str) -> torch.Tensor:
    """Seeded magnitudes 2^U(-14, log2(464)) of both signs in src's dtype: underflow to 0 (2^-10 and below), the
    subnormal grid (2^-9 .. 2^-6), normals, up to the tie at 464 (-> 448); random mantissas (float32: all 23 bits)."""
    torch.manual_seed(42)
    m = torch.exp2(torch.rand(shape, dtype=torch.float64) * (math.log2(F8_MAX_INPUT) + 14) - 14)
    return (m * _signs(shape)).to(TORCH_DTYPE[src]).clamp(-F8_MAX_INPUT, F8_MAX_INPUT)


def make_int_to_float8_input(shape, src: str) -> torch.Tensor:
    """Seeded integers in [-464, 464] (within src's range), the extremes first."""
    torch.manual_seed(42)
    lo, hi = INT_RANGE[src]
    lo, hi = max(lo, -int(F8_MAX_INPUT)), min(hi, int(F8_MAX_INPUT))
    x = torch.randint(lo, hi + 1, shape, dtype=torch.int64).flatten()
    edges = torch.tensor(sorted({lo, hi, 0, 1, 17, 19, 300, 464, 456, 440} & set(range(lo, hi + 1))), dtype=torch.int64)
    k = min(x.numel(), edges.numel())
    x[:k] = edges[:k]
    return x.reshape(shape).to(TORCH_DTYPE[src])


def make_input(shape, src: str, dst: str) -> torch.Tensor:
    if src == "bool":
        torch.manual_seed(42)
        return torch.rand(shape) < 0.5
    if src == F8:
        return make_float8_input(shape, dst)
    if src in INT_RANGE:
        return make_int_to_float8_input(shape, src) if dst == F8 else make_int_input(shape, src, dst)
    if dst == F8:
        return make_float_to_float8_input(shape, src)
    if dst in INT_RANGE:
        return make_float_to_int_input(shape, src, dst)
    if dst == "bool":
        return _some_zeros(make_float_input(shape, src))
    return make_float_input(shape, src)


def to_device(x: torch.Tensor, src: str, device, memory_config=None) -> ttnn.Tensor:
    return ttnn.from_torch(
        x.to(_HOLDER_TORCH[HOLDER[src]]),
        dtype=HOLDER[src],
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=memory_config or ttnn.DRAM_MEMORY_CONFIG,
    )


def _bits(v: torch.Tensor) -> str:
    if v.dtype == torch.float32:
        return f"{v.item()!r} (0x{v.reshape(1).view(torch.int32).item() & 0xFFFFFFFF:08x})"
    if v.dtype == torch.bfloat16:
        return f"{v.item()!r} (0x{v.reshape(1).view(torch.int16).item() & 0xFFFF:04x})"
    return repr(v.item())


def assert_exact(out: ttnn.Tensor, x: torch.Tensor, dst: str) -> None:
    """Shape / dtype / layout as the contract states, then torch's values exactly."""
    expected = torch_reference(x, dst)
    assert list(out.shape) == list(x.shape), f"shape {list(out.shape)} != {list(x.shape)}"
    assert out.dtype == HOLDER[dst], f"dtype {out.dtype} != {HOLDER[dst]}"
    assert out.layout == ttnn.TILE_LAYOUT, f"layout {out.layout} != TILE"
    actual = ttnn.to_torch(out)
    assert actual.dtype == expected.dtype, f"readback dtype {actual.dtype} != {expected.dtype}"
    assert_values_equal(actual.reshape(expected.shape), expected, x)


def assert_values_equal(actual: torch.Tensor, expected: torch.Tensor, x: torch.Tensor) -> None:
    """torch's values exactly: any NaN matches any NaN, -0.0 equals +0.0."""
    same = actual == expected
    if actual.is_floating_point():
        same = same | (torch.isnan(actual) & torch.isnan(expected))
    if bool(same.all()):
        return
    bad = (~same).flatten().nonzero().flatten()
    xs, a, e = x.flatten(), actual.flatten(), expected.flatten()
    shown = "; ".join(f"[{i}] {_bits(xs[i])} -> got {_bits(a[i])}, torch {_bits(e[i])}" for i in bad[:6].tolist())
    pytest.fail(f"{bad.numel()} of {expected.numel()} elements differ from torch: {shown}")


# --- values: the {float32, bfloat16, int32}^2 square -----------------------------------------------------------------


@pytest.mark.parametrize("src,dst", PAIRS, ids=[f"{s}-{d}" for s, d in PAIRS])
@pytest.mark.parametrize("shape", SHAPES)
def test_aten_typecast(device, shape, src, dst):
    x = make_input(shape, src, dst)
    out = aten_typecast(to_device(x, src, device), src=src, dst=dst)
    assert_exact(out, x, dst)


@pytest.mark.parametrize("src,dst", R2_PAIRS, ids=[f"{s}-{d}" for s, d in R2_PAIRS])
@pytest.mark.parametrize("shape", R2_SHAPES)
def test_aten_typecast_r2(device, shape, src, dst):
    x = make_input(shape, src, dst)
    out = aten_typecast(to_device(x, src, device), src=src, dst=dst)
    assert_exact(out, x, dst)


@pytest.mark.parametrize("src,dst", R2_MULTI_BLOCK_PAIRS, ids=[f"{s}-{d}" for s, d in R2_MULTI_BLOCK_PAIRS])
def test_aten_typecast_r2_multi_block(device, src, dst):
    shape = (1, 1, 2048, 2048)  # 4096 tiles: two blocks per core, ragged tail
    x = make_input(shape, src, dst)
    out = aten_typecast(to_device(x, src, device), src=src, dst=dst)
    assert_exact(out, x, dst)


@pytest.mark.parametrize("src,dst", R4_PAIRS, ids=[f"{s}-{d}" for s, d in R4_PAIRS])
@pytest.mark.parametrize("shape", R2_SHAPES)
def test_aten_typecast_r4(device, shape, src, dst):
    x = make_input(shape, src, dst)
    out = aten_typecast(to_device(x, src, device), src=src, dst=dst)
    assert_exact(out, x, dst)


@pytest.mark.parametrize("src,dst", R4_MULTI_BLOCK_PAIRS, ids=[f"{s}-{d}" for s, d in R4_MULTI_BLOCK_PAIRS])
def test_aten_typecast_r4_multi_block(device, src, dst):
    shape = (1, 1, 2048, 2048)  # 4096 tiles: several blocks per core, ragged tail
    x = make_input(shape, src, dst)
    out = aten_typecast(to_device(x, src, device), src=src, dst=dst)
    assert_exact(out, x, dst)


def _over(values: torch.Tensor, shape=(32, 64)) -> torch.Tensor:
    n = math.prod(shape)
    v = values.flatten()
    return v.repeat(-(-n // v.numel()))[:n].reshape(shape)


def test_float32_to_bfloat16_rounds_half_to_even(device):
    """Exact ties between bfloat16 neighbours go to the even one; their float32 neighbours go to the nearer one."""
    ties = torch.tensor(
        [(1 + k * 2.0**-8) * 2.0**e for e in (-100, -20, -1, 0, 7, 20, 100) for k in (1, 3, 5, 127, 255)],
        dtype=torch.float64,
    )
    ties = torch.cat([ties, -ties]).to(torch.float32)  # 9 significant bits: exact in float32
    up = torch.nextafter(ties, torch.full_like(ties, float("inf")))
    down = torch.nextafter(ties, torch.full_like(ties, float("-inf")))
    # the tie past bfloat16's largest finite value rounds to +-inf, as torch
    top = torch.tensor([0x7F7F8000, 0xFF7F8000 - (1 << 32)], dtype=torch.int32).view(torch.float32)
    x = _over(torch.cat([ties, up, down, top]))
    out = aten_typecast(to_device(x, "float32", device), src="float32", dst="bfloat16")
    assert_exact(out, x, "bfloat16")


# Refinement 1 ties and edges. Each runs on one tile pair and on a shape where every core's block spans several DEST
# groups (1024 tiles: ~10 per core, fp32 DEST holds 4), so per-group init re-emission is exercised.
EDGE_SHAPES = [pytest.param((32, 64), id="two_tiles"), pytest.param((1, 1, 1024, 1024), id="multi_dest_group")]


def _ints(values, shape) -> torch.Tensor:
    assert all(INT32_MIN <= v <= INT32_MAX for v in values)
    return _over(torch.tensor(values, dtype=torch.int64), shape).to(torch.int32)


@pytest.mark.parametrize("shape", EDGE_SHAPES)
def test_int32_to_bfloat16_rounds_twice_half_to_even(device, shape):
    """torch rounds int32 -> float32 -> bfloat16, both to nearest even: 257 -> 256, 259 -> 260, and above 2^24 a value
    just past a bfloat16 midpoint lands on it in float32 first (2^24 + 2^16 + 1 -> 2^24, not 2^24 + 2^17)."""
    vals = [257, 259, -257, -259]
    for k in (8, 9, 12, 15, 20, 23):
        for m in (1, 3, 5, 255):
            v = 2**k + m * 2 ** (k - 8)  # halfway between bfloat16 neighbours
            vals += [v, v - 1, v + 1, -v]
    for v in (2**24 + 2**16 + 1, 2**25 + 2**17 + 1, 2**30 + 2**22 + 2**6):
        vals += [v, -v]
    x = _ints(vals + [INT32_MAX, INT32_MIN, 0, 1, -1], shape)
    out = aten_typecast(to_device(x, "int32", device), src="int32", dst="bfloat16")
    assert_exact(out, x, "bfloat16")


@pytest.mark.parametrize("shape", EDGE_SHAPES)
def test_int32_to_float32_rounds_half_to_even(device, shape):
    vals = []
    for k in (24, 25, 30):
        for m in (1, 3):
            v = 2**k + m * 2 ** (k - 24)  # halfway between float32 neighbours
            vals += [v, v - 1, v + 1, -v]
    x = _ints(vals + [2**31 - 64, 2**31 - 65, INT32_MAX, INT32_MIN, -(2**31 - 64), 2**24 - 1], shape)
    out = aten_typecast(to_device(x, "int32", device), src="int32", dst="float32")
    assert_exact(out, x, "float32")


@pytest.mark.parametrize("src", ["float32", "bfloat16"])
@pytest.mark.parametrize("shape", EDGE_SHAPES)
def test_float_to_int32_truncates_toward_zero(device, shape, src):
    fr = [0.25, 0.5, 0.75, 0.999, 1.5, 2.5, 2.75, 127.5, 128.5, 2.0**22 + 0.5, 2.0**-100]
    top = 2.0**31 - 128 if src == "float32" else 2.0**31 - 2.0**23  # the largest value below 2^31
    vals = fr + [-v for v in fr] + [0.0, -0.0, top, -top, -(2.0**31)]
    x = _over(torch.tensor(vals, dtype=torch.float64), shape).to(TORCH_DTYPE[src])
    out = aten_typecast(to_device(x, src, device), src=src, dst="int32")
    assert_exact(out, x, "int32")


@pytest.mark.parametrize("shape", EDGE_SHAPES)
def test_int32_copy_keeps_raw_bits(device, shape):
    """int32 -> int32 is a copy of raw Int32 bits through DEST (UnpackToDestFp32): +-2^31 and bit patterns that are
    NaN / inf / subnormal when read as float32 come back unchanged."""
    vals = [INT32_MIN, INT32_MAX, -1, 0, 1, 0x7F800000, 0x7FC00001, -0x00800000, 0x00000001, 0x12345678, -0x12345678]
    x = _ints(vals, shape)
    out = aten_typecast(to_device(x, "int32", device), src="int32", dst="int32")
    assert_exact(out, x, "int32")


# --- Refinement 2 edges ----------------------------------------------------------------------------------------------

_WRAP = [
    0,
    1,
    -1,
    127,
    128,
    129,
    255,
    256,
    257,
    383,
    -127,
    -128,
    -129,
    -255,
    -256,
    -257,
    32767,
    32768,
    65535,
    65536,
    -32768,
    -32769,
    -65536,
    INT32_MAX,
    INT32_MAX - 127,
    INT32_MIN,
    0x12345678,
    -0x12345678,
    0x7FFF8080,
    -0x7FFF8080,
]


@pytest.mark.parametrize("dst", ["int16", "int8", "uint8"])
@pytest.mark.parametrize("src", ["int32", "int64"])
@pytest.mark.parametrize("shape", EDGE_SHAPES)
def test_int_wraps_at_every_boundary(device, shape, src, dst):
    """Two's-complement wraparound from the full int32 range: 128 -> -128 (int8), -1 -> 255 (uint8), 32768 -> -32768
    (int16), +-2^31 and patterns whose low bits sit just past each sign boundary."""
    x = _ints(_WRAP, shape).to(TORCH_DTYPE[src])
    out = aten_typecast(to_device(x, src, device), src=src, dst=dst)
    assert_exact(out, x, dst)


_NARROW_PAIRS = [(s, d) for s in ("int16", "int8", "uint8") for d in ("int16", "int8", "uint8") if s != d]


@pytest.mark.parametrize("src,dst", _NARROW_PAIRS, ids=[f"{s}-{d}" for s, d in _NARROW_PAIRS])
@pytest.mark.parametrize("shape", EDGE_SHAPES)
def test_narrow_int_every_value(device, shape, src, dst):
    """Every value of int8 / uint8 (and a sweep of int16 with its extremes) into the other narrow types: wraps where dst
    is narrower or of the other signedness (200 -> -56, -1 -> 255), copies where every value fits."""
    lo, hi = INT_RANGE[src]
    vals = list(range(lo, hi + 1, 1 if hi - lo < 256 else 97)) + [lo, hi, -1 if lo < 0 else 0, 255, 256, 128]
    vals = [v for v in vals if lo <= v <= hi]
    x = _over(torch.tensor(vals, dtype=torch.int64), shape).to(TORCH_DTYPE[src])
    out = aten_typecast(to_device(x, src, device), src=src, dst=dst)
    assert_exact(out, x, dst)


@pytest.mark.parametrize("dst", ["int16", "int8", "uint8", "int64"])
@pytest.mark.parametrize("src", ["float32", "bfloat16"])
@pytest.mark.parametrize("shape", EDGE_SHAPES)
def test_float_to_narrow_int_truncates(device, shape, src, dst):
    """Truncation toward zero, then dst's range: negative fractions, the limits and just inside them."""
    lo, hi = INT_RANGE[dst]
    fr = [0.25, 0.5, 0.75, 0.999, 1.5, 2.5, 2.75, 100.5, 126.75]
    vals = fr + [0.0, -0.0, float(hi), float(lo), hi + 0.5, lo - 0.5, hi - 0.25, lo + 0.25]
    vals += [-v for v in fr] if lo < 0 else [-0.25, -0.5, -0.999]  # uint8: negatives only in (-1, 0)
    v = torch.tensor(vals, dtype=torch.float64).to(TORCH_DTYPE[src])
    t = v.double().trunc()
    v = v[(t >= lo) & (t <= hi)]  # rounding to src can step past a limit (bfloat16(32767.5) = 32768); torch is
    x = _over(v, shape)  # undefined outside dst's range
    out = aten_typecast(to_device(x, src, device), src=src, dst=dst)
    assert_exact(out, x, dst)


# NaN (quiet, negative, signaling) -> True, +-0.0 -> False, +-inf, the smallest normal, +-1 and the largest -> True
_BOOL_F32 = [
    0x7FC00000,
    0xFFC00000,
    0x7F800001,
    0x00000000,
    0x80000000,
    0x7F800000,
    0xFF800000,
    0x00800000,
    0x3F800000,
    0xBF800000,
    0x7F7FFFFF,
    0xFF7FFFFF,
    0x3F000000,
    0x00000001,
    0x80000001,
    0x007FFFFF,
]
_BOOL_BF16 = [0x7FC0, 0xFFC0, 0x7F81, 0x0000, 0x8000, 0x7F80, 0xFF80, 0x0080, 0x3F80, 0xBF80, 0x7F7F, 0xFF7F, 0x3F00]


def _from_bits(patterns, dtype, shape) -> torch.Tensor:
    width, view = (32, torch.int32) if dtype == torch.float32 else (16, torch.int16)
    signed = [p - (1 << width) if p >= 1 << (width - 1) else p for p in patterns]
    return _over(torch.tensor(signed, dtype=view).view(dtype), shape)


@pytest.mark.parametrize("src", ["float32", "bfloat16"])
@pytest.mark.parametrize("shape", EDGE_SHAPES)
def test_float_to_bool_is_nonzero(device, shape, src):
    """torch's x != 0: NaN -> True, -0.0 -> False, +-inf -> True (float32 also carries subnormals -> True)."""
    patterns = _BOOL_F32 if src == "float32" else _BOOL_BF16
    x = _from_bits(patterns, TORCH_DTYPE[src], shape)
    out = aten_typecast(to_device(x, src, device), src=src, dst="bool")
    assert_exact(out, x, "bool")


@pytest.mark.parametrize("src", ["int32", "int64", "int16", "int8", "uint8"])
@pytest.mark.parametrize("shape", EDGE_SHAPES)
def test_int_to_bool_is_nonzero(device, shape, src):
    """v != 0 on the integer, including INT32_MIN (whose bits read as float -0.0) and the low-bit patterns that read as
    float subnormals."""
    lo, hi = INT_RANGE[src]
    vals = [v for v in [0, 1, -1, 2, 255, 256, lo, hi, INT32_MIN, INT32_MAX, 0x7FFFFF, 0x800000] if lo <= v <= hi]
    x = _over(torch.tensor(vals + [0, 0, 0], dtype=torch.int64), shape).to(TORCH_DTYPE[src])
    out = aten_typecast(to_device(x, src, device), src=src, dst="bool")
    assert_exact(out, x, "bool")


@pytest.mark.parametrize("dst", R2_DTYPES)
@pytest.mark.parametrize("shape", EDGE_SHAPES)
def test_bool_to_every_dtype(device, shape, dst):
    """bool (1.0 / 0.0 in BFLOAT16) -> 1 / 0 in every dtype."""
    x = _over(torch.tensor([True, False, False, True, True, False]), shape)
    out = aten_typecast(to_device(x, "bool", device), src="bool", dst=dst)
    assert_exact(out, x, dst)


# --- Refinement 4 edges: float8_e4m3fn ---------------------------------------------------------------------------------


def _f8_regression_values() -> list:
    """The design's e4m3 regression list, the ties near the top, the smallest normal and its ties, one past a tie."""
    s = 2.0**-10
    return [
        448.0, 449.0, 456.0, 463.0, 464.0,  # float8's largest value, and up to the tie at 464 (-> 448)
        384.0, 400.0, 416.0, 432.0,  # quantum 32 near the top: 400 -> 384, 432 -> 448 (ties to even)
        0.0, s, 1.5 * s, 2 * s, 2.5 * s, 3 * s, 5 * s, 7 * s, 14 * s, 15 * s,  # 2^-10 -> 0, 3 * 2^-10 -> 2^-8
        2.0**-6, 2.0**-6 * (1 + 2.0**-4), 2.0**-6 * (1 + 3 * 2.0**-4), 2.0**-6 * (1 - 2.0**-5),
        1.0625, 1.1875, 1 + 2.0**-4 + 2.0**-10, 240.0, 248.0, 272.0, 288.0,  # 248 -> 256 (tie to even)
        2.0**-30, 0.1, 3.14159, 1.0, 2.0**-9, 2.0**-7, 100.0,
    ]  # fmt: skip


def _float8_midpoints() -> torch.Tensor:
    """Every midpoint between neighbouring non-negative float8 values (and 464, between 448 and 480), float64."""
    v = float8_values()[:0x7F].double()  # 0x00 .. 0x7e: 0 .. 448, ascending
    return torch.cat([(v[:-1] + v[1:]) / 2, torch.tensor([F8_MAX_INPUT], dtype=torch.float64)])


def _neighbours(x: torch.Tensor) -> torch.Tensor:
    """x with its next value up and down in x's dtype (bit pattern +-1 on the magnitude)."""
    view = torch.int32 if x.dtype == torch.float32 else torch.int16
    b = x.view(view)
    return torch.cat([x, (b + 1).view(x.dtype), (b - 1).view(x.dtype)])


@pytest.mark.parametrize("src", ["float32", "bfloat16"])
@pytest.mark.parametrize("shape", EDGE_SHAPES)
def test_float_to_float8_rounds_half_to_even(device, shape, src):
    """e4m3: the regression list, every float8 midpoint (a tie, to even) and its neighbours in src's dtype (one past a
    tie rounds away from it: the sticky bits), both signs."""
    td = TORCH_DTYPE[src]
    mid = _float8_midpoints().to(td)
    vals = torch.cat([torch.tensor(_f8_regression_values(), dtype=torch.float64).to(td), _neighbours(mid[mid > 0])])
    vals = vals[vals.abs() <= F8_MAX_INPUT]
    x = _over(torch.cat([vals, -vals]), shape)
    out = aten_typecast(to_device(x, src, device), src=src, dst=F8)
    assert_exact(out, x, F8)


def _assert_float8_exact_in_contract(out: ttnn.Tensor, x: torch.Tensor) -> None:
    """Exact on |x| <= 464 (and NaN-free inputs); every other input must come back non-finite: torch gives NaN there,
    and the Float16_b packer writes the e4m3 NaN as +-inf (as for a NaN on every bfloat16-holder path)."""
    assert list(out.shape) == list(x.shape) and out.dtype == HOLDER[F8] and out.layout == ttnn.TILE_LAYOUT
    inside = torch.isfinite(x.float()) & (x.float().abs() <= F8_MAX_INPUT)
    actual = ttnn.to_torch(out).reshape(x.shape)
    assert not bool(torch.isfinite(actual[~inside]).any()), "an input above 464 / inf / NaN gave a finite float8 value"
    assert_values_equal(actual[inside], torch_reference(x[inside], F8), x[inside])


def test_bfloat16_to_float8_every_value(device):
    """Every bfloat16 bit pattern (subnormals flush to 0 on unpack; torch rounds them to 0 too)."""
    x = torch.arange(0, 1 << 16, dtype=torch.int32).to(torch.int16).view(torch.bfloat16).reshape(256, 256)
    out = aten_typecast(to_device(x, "bfloat16", device), src="bfloat16", dst=F8)
    _assert_float8_exact_in_contract(out, x)


def test_float32_to_float8_above_464_is_not_finite(device):
    """Above the 464 tie torch gives NaN; the op's e4m3 gives NaN in DEST, which the Float16_b pack writes as +-inf."""
    vals = [464.0001, 465.0, 479.0, 480.0, 1000.0, 3.0e38, float("inf"), float("nan"), 448.0, 464.0, 1.0, 0.0]
    t = torch.tensor(vals, dtype=torch.float32)
    x = _over(torch.cat([t, -t]), (32, 64))
    out = aten_typecast(to_device(x, "float32", device), src="float32", dst=F8)
    _assert_float8_exact_in_contract(out, x)


@pytest.mark.parametrize("src", ["int32", "int64", "int16", "int8", "uint8"])
@pytest.mark.parametrize("shape", EDGE_SHAPES)
def test_int_to_float8_every_value(device, shape, src):
    """i2f + e4m3: every integer in [-464, 464] within src's range (ties: 17 -> 16, 19 -> 20, 300 -> 288, ...)."""
    lo, hi = INT_RANGE[src]
    vals = list(range(max(lo, -int(F8_MAX_INPUT)), min(hi, int(F8_MAX_INPUT)) + 1))
    x = _over(torch.tensor(vals, dtype=torch.int64), shape).to(TORCH_DTYPE[src])
    out = aten_typecast(to_device(x, src, device), src=src, dst=F8)
    assert_exact(out, x, F8)


@pytest.mark.parametrize("dst", DTYPES)
@pytest.mark.parametrize("shape", EDGE_SHAPES)
def test_float8_to_every_dtype(device, shape, dst):
    """Every finite float8 value (+-0.0 included) into every dtype: copy (floats, float8), nonzero_f (bool), trunc
    (+ wrap) toward integers, where only the values whose truncation fits dst are defined."""
    v = float8_values()
    if dst in INT_RANGE:
        lo, hi = INT_RANGE[dst]
        t = v.double().trunc()
        v = v[(t >= lo) & (t <= hi)]
    x = _over(v.view(torch.uint8), shape).view(torch.float8_e4m3fn)
    out = aten_typecast(to_device(x, F8, device), src=F8, dst=dst)
    assert_exact(out, x, dst)


@pytest.mark.parametrize("dtype_name", ["float32", "bfloat16", "int32", "bool", "int64", "int16", "int8", "uint8", F8])
def test_copy_is_a_new_buffer(device, dtype_name):
    """src == dst is a copy into a freshly allocated output, never x itself."""
    x = make_input((1, 1, 64, 64), dtype_name, dtype_name)
    tx = to_device(x, dtype_name, device)
    out = aten_typecast(tx, src=dtype_name, dst=dtype_name)
    assert out.buffer_address() != tx.buffer_address()
    assert_exact(out, x, dtype_name)
    assert_exact(tx, x, dtype_name)  # the input is untouched


def test_default_output_placement_is_dram_interleaved(device):
    x = make_float_input((1, 1, 64, 128), "float32")
    out = aten_typecast(to_device(x, "float32", device), src="float32", dst="bfloat16")
    assert out.memory_config().buffer_type == ttnn.BufferType.DRAM
    assert out.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
    assert_exact(out, x, "bfloat16")


@pytest.mark.parametrize("src,dst", [("bfloat16", "float32"), ("float32", "bfloat16"), ("int32", "bfloat16")])
def test_memory_config_l1_interleaved(device, src, dst):
    x = make_input((1, 1, 64, 256), src, dst)
    out = aten_typecast(to_device(x, src, device), src=src, dst=dst, memory_config=ttnn.L1_MEMORY_CONFIG)
    assert out.memory_config().buffer_type == ttnn.BufferType.L1
    assert out.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
    assert_exact(out, x, dst)


# --- contract and support gate ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "src,dst,holder",
    [
        pytest.param("float64", "float32", ttnn.float32, id="unknown_src"),
        pytest.param("float32", "half", ttnn.float32, id="unknown_dst"),
        pytest.param("bfloat16", "float32", ttnn.float32, id="float32_holder_for_bfloat16"),
        pytest.param("float32", "bfloat16", ttnn.bfloat16, id="bfloat16_holder_for_float32"),
        pytest.param("int32", "float32", ttnn.bfloat16, id="bfloat16_holder_for_int32"),
        pytest.param("bool", "float32", ttnn.float32, id="float32_holder_for_bool"),
    ],
)
def test_contract_violations_raise_value_error(device, expect_error, src, dst, holder):
    torch.manual_seed(42)
    x = ttnn.from_torch(
        torch.randn((32, 32)).to(_HOLDER_TORCH[holder]),
        dtype=holder,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    # the message text is free-form (the op's choice), so any message matches
    with expect_error(ValueError, ""):
        aten_typecast(x, src=src, dst=dst)


def _valid_input(src: str) -> torch.Tensor:
    """Values of torch dtype src (a small tile), for the support-gate test."""
    torch.manual_seed(42)
    r = torch.randn((32, 64))
    if src == "bool":
        return r > 0
    if src in ("int64", "int32", "int16", "int8"):
        return (r * 100).trunc().to(TORCH_DTYPE[src])
    if src == "uint8":
        return (r.abs() * 100).trunc().to(torch.uint8)
    return r.to(TORCH_DTYPE[src])


_LATER_PAIRS = [
    ("float32", "int32"),
    ("bfloat16", "int64"),
    ("int32", "float32"),
    ("int32", "bfloat16"),
    ("int64", "bool"),
    ("bfloat16", "bool"),
    ("int32", "int8"),
    ("float32", "float8_e4m3fn"),
    ("float8_e4m3fn", "float32"),
]


@pytest.mark.parametrize("src,dst", _LATER_PAIRS, ids=[f"{s}-{d}" for s, d in _LATER_PAIRS])
def test_pairs_outside_supported_are_refused(device, expect_error, src, dst):
    """A pair outside SUPPORTED is refused with NotImplementedError (the registry's support refusal) before any work.

    Once a refinement adds the pair to SUPPORTED, the golden suite checks its values and this item skips.
    """
    if src in SUPPORTED["src"] and dst in SUPPORTED["dst"]:
        pytest.skip(f"{src} -> {dst} is supported now; its values are checked by the golden suite")
    x = _valid_input(src)
    # UnsupportedAxisValue / ExcludedCell subclass NotImplementedError; their message text is free-form
    with expect_error(NotImplementedError, ""):
        aten_typecast(to_device(x, src, device), src=src, dst=dst)
