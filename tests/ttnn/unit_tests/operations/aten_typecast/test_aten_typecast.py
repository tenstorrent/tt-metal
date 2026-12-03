# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Acceptance test for aten_typecast — Phase 0 + Refinement 1 (src and dst in {float32, bfloat16, int32}).

aten_typecast(x, *, src, dst, memory_config=None) is torch's x.to(dst) on a TILE tensor held in src's holder
(float32 in FLOAT32; bfloat16, bool and float8_e4m3fn in BFLOAT16; the integers in INT32).

The limit here is exact value equality. The golden suite's own check is exact too: eval/golden_tests/aten_typecast/
helpers.py, check_exact. That helper has no TOLERANCES entry, because a conversion has one right value. So every
comparison here is exact: floats must equal torch's values (any NaN matches any NaN and -0.0 equals +0.0, though the
inputs here contain neither). The float -> float inputs are torch.randn values scaled by exact powers of two, so
rounding is exercised in every binade. They are finite, normal and nonzero: never NaN, inf, -0.0 or subnormal.
float -> int32 inputs are fractions of both signs in every binade up to 2^31, whose truncation fits int32 (outside it
torch is undefined). int32 inputs cover every magnitude class of both signs plus the extremes +-2^31.

Coverage:
- all 9 pairs of {float32, bfloat16, int32}^2 over tile-aligned, non-aligned, rank-1, multi-batch, prefill-sized and
  multi-block-per-core shapes;
- round-half-to-even ties for float32 -> bfloat16, including the tie past bfloat16's largest value (-> inf);
- int32 -> bfloat16's two roundings through float32 (257 -> 256, 2^24 + 2^16 + 1 -> 2^24) and int32 -> float32 ties
  above 2^24, on one tile pair and on a shape with several DEST groups per block (the two SFPU typecasts' inits are
  re-emitted per group); float -> int32 truncation toward zero; int32 -> int32 at +-2^31 (raw bits through DEST);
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
INT32_MIN, INT32_MAX = -(2**31), 2**31 - 1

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


def make_float_to_int32_input(shape, src: str) -> torch.Tensor:
    """Seeded fractions of both signs, magnitudes 2^U(-3, 31) (every binade), whose truncation fits int32."""
    torch.manual_seed(42)
    m = torch.exp2(torch.rand(shape, dtype=torch.float64) * 34 - 3)
    x = (m * _signs(shape)).to(TORCH_DTYPE[src])
    t = x.double().trunc()
    return torch.where((t < INT32_MIN) | (t > INT32_MAX), torch.zeros_like(x), x)  # rounding to src can step past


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


def make_input(shape, src: str, dst: str) -> torch.Tensor:
    if src == "int32":
        return make_int32_input(shape)
    if dst == "int32":
        return make_float_to_int32_input(shape, src)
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
    actual = actual.reshape(expected.shape)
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


@pytest.mark.parametrize("dtype_name", ["float32", "bfloat16", "int32"])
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
