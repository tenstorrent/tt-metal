# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Inputs, reference and checks shared by the aten_typecast pre-migration suite.

Pure torch plus ttnn host/upload calls; the operation itself is called only by the test files, through the
acceptance suite's ``aten_typecast_op`` fixture (or the host-perf harness's routes).

The reference and the comparison are the golden suite's own (eval/golden_tests/aten_typecast/helpers.py):
``pytorch_aten_typecast`` is torch's ``x.to(dst)`` on the CPU as dst's holder holds it, and ``check_exact`` is the
golden check (shape / dtype / TILE layout, then exact values: any NaN matches any NaN, -0.0 equals +0.0). A dtype
conversion has one right value per element, so the golden suite gates on exact equality, not on a PCC tolerance.
"""

from __future__ import annotations

import math

import torch
import ttnn

from eval.golden_tests.aten_typecast.helpers import (  # noqa: F401  (re-exported for the test files)
    HOLDER,
    INT_RANGE,
    TORCH_DTYPE,
    check_exact,
    pytorch_aten_typecast,
    to_holder,
)
from eval.golden_tests.aten_typecast.helpers import make_input as golden_make_input

F8 = "float8_e4m3fn"
DTYPES = ("float32", "bfloat16", F8, "bool", "int64", "int32", "int16", "int8", "uint8")
INT32_MIN, INT32_MAX = -(2**31), 2**31 - 1
F8_MAX_INPUT = (
    464  # the tie that rounds to float8's largest value, 448; above it torch gives NaN (outside the contract)
)


def make_input(shape, src, dst, seed=0):
    """The golden suite's seeded input (helpers.make_input), kept inside the golden input contract for every pair.

    helpers.make_input caps int32 / int64 -> float8_e4m3fn at |v| <= 464 but draws int16 (and, harmlessly, int8 /
    uint8) uniformly over the whole dtype; no golden cell has int16 -> float8. Above 464 torch gives NaN, which the
    BFLOAT16 holder cannot carry (the packer writes it as inf), so such values are folded back into [-464, 464]."""
    x = golden_make_input(shape, src, dst, seed=seed)
    if dst == F8 and src in INT_RANGE:
        x = (torch.remainder(x.to(torch.int64) + F8_MAX_INPUT, 2 * F8_MAX_INPUT + 1) - F8_MAX_INPUT).to(x.dtype)
    return x


def to_device(x: torch.Tensor, src: str, device, memory_config=None, layout=ttnn.TILE_LAYOUT) -> ttnn.Tensor:
    """x (torch dtype src) uploaded in src's holder: the op's input convention."""
    return ttnn.from_torch(
        to_holder(x),
        dtype=HOLDER[src],
        layout=layout,
        device=device,
        memory_config=memory_config or ttnn.DRAM_MEMORY_CONFIG,
    )


def assert_placement(out: ttnn.Tensor, memory_config=None) -> None:
    """The output sits where memory_config asks (DRAM interleaved when None)."""
    want = memory_config or ttnn.DRAM_MEMORY_CONFIG
    got = out.memory_config()
    assert got.buffer_type == want.buffer_type, f"output buffer type {got.buffer_type} != {want.buffer_type}"
    assert got.memory_layout == want.memory_layout, f"output memory layout {got.memory_layout} != {want.memory_layout}"


def assert_converted(out, x: torch.Tensor, dst: str, memory_config=None) -> None:
    """The op's whole output contract for x.to(dst): one ttnn.Tensor of x's shape, dst's holder, TILE, placed as asked,
    with torch's values exactly (the golden check_exact)."""
    assert isinstance(out, ttnn.Tensor), f"the op returns one ttnn.Tensor, got {type(out)}"
    assert_placement(out, memory_config)
    check_exact(
        out,
        pytorch_aten_typecast(x, dst),
        x=x,
        shape=list(x.shape),
        dtype=HOLDER[dst],
        expected_layout=ttnn.TILE_LAYOUT,
    )


def assert_tile_padding_zero(out: ttnn.Tensor) -> None:
    """Every element of the output's tile padding (outside its logical shape) is 0. The input's padding is 0 (from_torch
    pads with 0) and every conversion maps 0 to 0, so a padded region that is not 0 was never written or was written
    with another tile's data."""
    logical = list(out.shape)
    padded_shape = list(out.padded_shape)
    padded = ttnn.from_device(out).to_torch_with_padded_shape().reshape(padded_shape)
    assert len(logical) == len(padded_shape), f"rank of padded shape {padded_shape} != logical {logical}"
    outside = torch.ones(padded_shape, dtype=torch.bool)
    outside[tuple(slice(0, d) for d in logical)] = False
    bad = int((padded[outside] != 0).sum())
    assert (
        bad == 0
    ), f"{bad} of {int(outside.sum())} tile-padding elements are not 0 (logical {logical}, padded {padded_shape})"


# --- edge-value inputs (the numerics where "close to torch" and "torch's result" differ) -----------------------------


def fill(values: torch.Tensor, shape) -> torch.Tensor:
    """values repeated over shape (row-major)."""
    n = math.prod(shape)
    v = values.flatten()
    return v.repeat(-(-n // v.numel()))[:n].reshape(shape)


def from_bits(patterns, dtype) -> torch.Tensor:
    """Bit patterns as float32 (32-bit patterns) or bfloat16 (16-bit)."""
    width, view = (32, torch.int32) if dtype == torch.float32 else (16, torch.int16)
    signed = [p - (1 << width) if p >= 1 << (width - 1) else p for p in patterns]
    return torch.tensor(signed, dtype=view).view(dtype)


def float8_values() -> torch.Tensor:
    """Every finite float8_e4m3fn value, both signs (bit patterns 0x00-0x7e and 0x80-0xfe)."""
    codes = torch.cat([torch.arange(0x00, 0x7F), torch.arange(0x80, 0xFF)])
    return codes.to(torch.uint8).view(torch.float8_e4m3fn)


def ints(values, dtype=torch.int32) -> torch.Tensor:
    assert all(INT32_MIN <= v <= INT32_MAX for v in values)
    return torch.tensor(values, dtype=torch.int64).to(dtype)


def f32_bf16_ties() -> torch.Tensor:
    """Exact ties between bfloat16 neighbours (to even) and their float32 neighbours (to the nearer one), both signs, in
    tiny, unit and huge binades; the tie past bfloat16's largest finite value rounds to +-inf."""
    ties = torch.tensor(
        [(1 + k * 2.0**-8) * 2.0**e for e in (-100, -20, -1, 0, 7, 20, 100) for k in (1, 3, 5, 127, 255)],
        dtype=torch.float64,
    )
    ties = torch.cat([ties, -ties]).to(torch.float32)
    up = torch.nextafter(ties, torch.full_like(ties, float("inf")))
    down = torch.nextafter(ties, torch.full_like(ties, float("-inf")))
    top = from_bits([0x7F7F8000, 0xFF7F8000, 0x7F7F0000, 0x7F7F7FFF], torch.float32)
    return torch.cat([ties, up, down, top])


def int32_bf16_ties() -> torch.Tensor:
    """torch rounds int32 -> float32 -> bfloat16, both to nearest even: 257 -> 256, 259 -> 260; above 2^24 a value just
    past a bfloat16 midpoint lands on it in float32 first (2^24 + 2^16 + 1 -> 2^24)."""
    vals = [257, 259, -257, -259]
    for k in (8, 9, 12, 15, 20, 23):
        for m in (1, 3, 5, 255):
            v = 2**k + m * 2 ** (k - 8)
            vals += [v, v - 1, v + 1, -v]
    for v in (2**24 + 2**16 + 1, 2**25 + 2**17 + 1, 2**30 + 2**22 + 2**6):
        vals += [v, -v]
    return ints(vals + [INT32_MAX, INT32_MIN, 0, 1, -1])


def int32_f32_ties() -> torch.Tensor:
    """Ties between float32 neighbours above 2^24 (to even), their neighbours, and the int32 extremes."""
    vals = []
    for k in (24, 25, 30):
        for m in (1, 3):
            v = 2**k + m * 2 ** (k - 24)
            vals += [v, v - 1, v + 1, -v]
    return ints(vals + [2**31 - 64, 2**31 - 65, INT32_MAX, INT32_MIN, -(2**31 - 64), 2**24 - 1])


_FRACTIONS = [0.25, 0.5, 0.75, 0.999, 1.5, 2.5, 2.75, 100.5, 126.75, 127.5]


def float_to_int_truncation(src: str, dst: str) -> torch.Tensor:
    """Truncation toward zero, then dst's range: fractions of both signs, +-0.0, the limits and just inside them; only
    values whose truncation fits dst (outside it torch is undefined). uint8: negatives only in (-1, 0)."""
    lo, hi = INT_RANGE[dst]
    if dst in ("int32", "int64"):
        top = 2.0**31 - 128 if src == "float32" else 2.0**31 - 2.0**23  # the largest src value below 2^31
        edges = [top, -top, -(2.0**31), 2.0**22 + 0.5, 2.0**-100]
    else:
        edges = [float(hi), float(lo), hi + 0.5, lo - 0.5, hi - 0.25, lo + 0.25]
    vals = _FRACTIONS + edges + [0.0, -0.0]
    vals += [-v for v in _FRACTIONS] if lo < 0 else [-0.25, -0.5, -0.999]
    v = torch.tensor(vals, dtype=torch.float64).to(TORCH_DTYPE[src])
    t = v.double().trunc()
    return v[(t >= lo) & (t <= hi)]


WRAP = [0, 1, -1, 127, 128, 129, 255, 256, 257, 383, -127, -128, -129, -255, -256, -257, 32767, 32768, 65535, 65536,
        -32768, -32769, -65536, INT32_MAX, INT32_MAX - 127, INT32_MIN, 0x12345678, -0x12345678, 0x7FFF8080,
        -0x7FFF8080]  # fmt: skip

# NaN (quiet, negative, signaling) -> True, +-0.0 -> False, +-inf, the smallest normal, +-1 and the largest -> True
BOOL_F32 = [0x7FC00000, 0xFFC00000, 0x7F800001, 0x00000000, 0x80000000, 0x7F800000, 0xFF800000, 0x00800000,
            0x3F800000, 0xBF800000, 0x7F7FFFFF, 0xFF7FFFFF, 0x3F000000]  # fmt: skip
BOOL_BF16 = [0x7FC0, 0xFFC0, 0x7F81, 0x0000, 0x8000, 0x7F80, 0xFF80, 0x0080, 0x3F80, 0xBF80, 0x7F7F, 0xFF7F, 0x3F00]


def float8_grid(src: str) -> torch.Tensor:
    """float8_e4m3fn's grid: its largest value 448 and the tie at 464 (-> 448), ties to even near the top (400 -> 384,
    432 -> 448), 248 -> 256, the subnormal grid (multiples of 2^-9; 2^-10 is a tie -> 0), the smallest normal and its
    ties, one past a tie, and every float8 midpoint; both signs. Finite and <= 464 only (above it torch gives NaN)."""
    s = 2.0**-10
    vals = [448.0, 449.0, 456.0, 463.0, 464.0, 384.0, 400.0, 416.0, 432.0, 0.0, s, 1.5 * s, 2 * s, 2.5 * s, 3 * s,
            5 * s, 7 * s, 14 * s, 15 * s, 2.0**-6, 2.0**-6 * (1 + 2.0**-4), 2.0**-6 * (1 + 3 * 2.0**-4),
            2.0**-6 * (1 - 2.0**-5), 1.0625, 1.1875, 1 + 2.0**-4 + 2.0**-10, 240.0, 248.0, 272.0, 288.0, 2.0**-30,
            0.1, 3.14159, 1.0, 2.0**-9, 2.0**-7, 100.0]  # fmt: skip
    pos = float8_values()[:0x7F].double()  # 0 .. 448, ascending
    mids = (pos[:-1] + pos[1:]) / 2
    t = torch.cat([torch.tensor(vals, dtype=torch.float64), mids]).to(TORCH_DTYPE[src])
    t = t[t.abs() <= 464]
    return torch.cat([t, -t])
