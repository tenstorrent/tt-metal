# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Acceptance test for aten_typecast — the Phase 0 spec (src and dst in {float32, bfloat16}).

aten_typecast(x, *, src, dst, memory_config=None) is torch's x.to(dst) on a TILE tensor held in src's holder
(float32 in FLOAT32; bfloat16, bool and float8_e4m3fn in BFLOAT16; the integers in INT32).

The limit here is exact value equality. The golden suite's own check is exact too: eval/golden_tests/aten_typecast/
helpers.py, check_exact. That helper has no TOLERANCES entry, because a conversion has one right value. So every
comparison here is exact: floats must equal torch's values (any NaN matches any NaN and -0.0 equals +0.0, though the
inputs here contain neither). The inputs are torch.randn values scaled by exact powers of two, so rounding is
exercised in every binade. They are finite, normal and nonzero: never NaN, inf, -0.0 or subnormal.

Coverage:
- every Phase 0 pair (float32 -> bfloat16, bfloat16 -> float32, and the two copies) over tile-aligned,
  non-aligned, rank-1, multi-batch, prefill-sized and multi-block-per-core shapes;
- round-half-to-even ties for float32 -> bfloat16, including the tie past bfloat16's largest value (-> inf);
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


# --- Phase 0 values --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("src,dst", PHASE0_PAIRS, ids=[f"{s}-{d}" for s, d in PHASE0_PAIRS])
@pytest.mark.parametrize("shape", SHAPES)
def test_aten_typecast(device, shape, src, dst):
    x = make_float_input(shape, src)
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


@pytest.mark.parametrize("dtype_name", ["float32", "bfloat16"])
def test_copy_is_a_new_buffer(device, dtype_name):
    """src == dst is a copy into a freshly allocated output, never x itself."""
    x = make_float_input((1, 1, 64, 64), dtype_name)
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


@pytest.mark.parametrize("src,dst", [("bfloat16", "float32"), ("float32", "bfloat16")])
def test_memory_config_l1_interleaved(device, src, dst):
    x = make_float_input((1, 1, 64, 256), src)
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
