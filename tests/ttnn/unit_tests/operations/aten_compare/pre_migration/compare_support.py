# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Test-only support for the aten_compare pre-migration suite: operand builders, an independent CPU reference
(torch's own op) and the exact output check. Nothing here imports or reads the operation's planner.

The contract checked (op_requirements.md, the public docstring): ``torch.<op>(a, b)`` as torch.bool held in BFLOAT16,
bit for bit (1.0 = 0x3f80, 0.0 = 0x0000), the broadcast shape, TILE layout, an interleaved memory config (DRAM unless
``memory_config`` says otherwise), and zeros in the output's tile padding.
"""

from __future__ import annotations

import math
import zlib

import torch
import ttnn

COMPARE_OPS = ("eq", "ne", "lt", "le", "gt", "ge")
LOGICAL_OPS = ("logical_and", "logical_or", "logical_xor")
OPS = COMPARE_OPS + LOGICAL_OPS

HOLDERS = {"bf16": ttnn.bfloat16, "f32": ttnn.float32, "i32": ttnn.int32}
TORCH_DTYPE = {ttnn.bfloat16: torch.bfloat16, ttnn.float32: torch.float32, ttnn.int32: torch.int32}
TTNN_DTYPE = {v: k for k, v in TORCH_DTYPE.items()}
INT32_MIN, INT32_MAX = -(2**31), 2**31 - 1


def is_number(v):
    """A Python number operand (bool, int, float), as opposed to a tensor."""
    return isinstance(v, (bool, int, float))


def seed_of(text):
    """A stable seed for a case id."""
    return zlib.crc32(text.encode()) & 0x7FFFFFFF


# --------------------------------------------------------------------------- value pools

# Small values repeat across both operands (ties); the rest are values the holders round or order differently:
# 1 + 2^-23 is 1.0 in bfloat16, 2^-149 is 0 there, past 2^24 float32 holds every other integer, float32's largest
# finite is inf in bfloat16; specials (+-0, +-inf, NaN, subnormals) are always in.
FLOAT_SMALL = [0.0, -0.0, 1.0, -1.0, 2.0, -2.0, 3.0, 0.5]
FLOAT_POOL = FLOAT_SMALL + [
    -2.5,
    1 + 2**-23,
    1 - 2**-24,
    1 + 2**-8,
    1 - 2**-8,
    1 + 2**-7,
    2.0**-133,
    2.0**-149,
    16777216.0,
    16777218.0,
    2147483648.0,
    -2147483648.0,
    300.5,
    1e-3,
    math.inf,
    -math.inf,
    math.nan,
    3.3895313892515355e38,
    3.4028234663852886e38,
    -3.4028234663852886e38,
]
INT_SMALL = [0, 1, -1, 2, -2, 3, -3, 7]
INT_POOL = INT_SMALL + [
    256,
    257,
    2**24,
    2**24 + 1,
    2**24 + 2,
    2**25 + 1,
    -(2**24 + 1),
    INT32_MAX,
    INT32_MIN,
    INT32_MAX - 1,
    INT32_MIN + 1,
    2**30 + 1,
    0x7FC00000,
    0x7F800000,
    65536,
]


def pool_tensor(pool, td):
    """`pool` in torch dtype `td`, converted as torch converts (float64 -> float32 -> bfloat16, each to nearest even)."""
    if td.is_floating_point:
        return torch.tensor(pool, dtype=torch.float64).to(torch.float32).to(td)
    return torch.tensor(pool, dtype=torch.int64).to(td)


def _pick(pool_t, n, g):
    return pool_t[torch.randint(0, pool_t.numel(), (n,), generator=g)]


def random_values(n, td, g):
    """n random values: floats are random finite bit patterns (every exponent, both signs, subnormals); int32 is
    uniform over its range."""
    if not td.is_floating_point:
        return torch.randint(INT32_MIN, INT32_MAX + 1, (n,), generator=g, dtype=torch.int64).to(td)
    width, mantissa = (16, 7) if td == torch.bfloat16 else (32, 23)
    bits = torch.randint(0, 1 << width, (n,), generator=g, dtype=torch.int64)
    top = ((bits >> mantissa) & 0xFF) == 0xFF
    bits = torch.where(top, bits ^ (1 << mantissa), bits)
    bits = torch.where(bits >= 1 << (width - 1), bits - (1 << width), bits)
    return bits.to(torch.int16 if width == 16 else torch.int32).view(td)


def neighbours(t):
    """The values one step away on each side: floats one ULP (bit pattern +-1), integers +-1 clamped to int32."""
    t = t.reshape(-1).contiguous()
    if t.dtype.is_floating_point:
        view = torch.int16 if t.dtype == torch.bfloat16 else torch.int32
        b = t.view(view)
        return torch.cat([(b + 1).view(t.dtype), (b - 1).view(t.dtype)])
    w = t.to(torch.int64)
    return torch.cat([(w + 1).clamp(INT32_MIN, INT32_MAX), (w - 1).clamp(INT32_MIN, INT32_MAX)]).to(t.dtype)


def values(spec, g):
    """A torch operand for `spec` = dict(shape, holder, kind[, value, start]):

    - mixed (default): 1/2 small values (ties across operands), 1/4 the holder's pool, 1/4 random bit patterns;
    - truth: 3/8 zeros (+-0.0), 3/8 random, 1/4 pool (what a logical op reads);
    - mask: 0 / 1 (a bool mask held in BFLOAT16; an int mask holds 0 / a nonzero value);
    - randn: finite normal values with planted +-0 and a subnormal;
    - arange: positions from `start` (kv / q indices);
    - value: every element equal to `value`.
    """
    shape, td = tuple(spec["shape"]), TORCH_DTYPE[spec["holder"]]
    n = math.prod(shape)
    kind = spec.get("kind", "mixed")
    if "value" in spec:
        return torch.full(shape, spec["value"], dtype=torch.float64 if td.is_floating_point else torch.int64).to(td)
    if kind == "arange":
        return (torch.arange(n, dtype=torch.int64) + spec.get("start", 0)).reshape(shape).to(td)
    if kind == "mask":
        m = torch.rand(n, generator=g) < 0.5
        if td.is_floating_point:
            return m.to(td).reshape(shape)
        nonzero = _pick(pool_tensor([1, 7, INT32_MIN, INT32_MAX, 65536], td), n, g)
        return torch.where(m, nonzero, torch.zeros_like(nonzero)).reshape(shape)
    if kind == "randn":
        out = (torch.randn(n, generator=g, dtype=torch.float32) * 4).to(td)
        planted = pool_tensor([0.0, -0.0, 2.0**-133, -(2.0**-133)], td)
        pick = torch.rand(n, generator=g) < 1 / 32
        return torch.where(pick, _pick(planted, n, g), out).reshape(shape)
    floats = td.is_floating_point
    small = _pick(pool_tensor(FLOAT_SMALL if floats else INT_SMALL, td), n, g)
    pool = _pick(pool_tensor(FLOAT_POOL if floats else INT_POOL, td), n, g)
    rnd = random_values(n, td, g)
    k = torch.randint(0, 8, (n,), generator=g)
    if kind == "truth":
        zero = pool_tensor([0.0, -0.0] if floats else [0], td)
        out = torch.where(k < 3, _pick(zero, n, g), torch.where(k < 6, rnd, pool))
    elif kind == "mixed":
        out = torch.where(k < 4, small, torch.where(k < 6, pool, rnd))
    else:
        raise ValueError(f"values kind {kind!r}")
    return out.reshape(shape)


def T(shape, holder="bf16", kind="mixed", **kw):
    """A tensor-operand spec."""
    return {"shape": tuple(shape), "holder": HOLDERS[holder], "kind": kind, **kw}


def make_operands(a_spec, b_spec, seed):
    """(a, b) torch operands: b is a Python number when `b_spec` is one; kind "rowmax" makes b = a.amax(-1)."""
    g = torch.Generator().manual_seed(seed)
    a = values(a_spec, g)
    if is_number(b_spec):
        return a, b_spec
    if b_spec.get("kind") == "rowmax":
        return a, a.amax(dim=-1, keepdim=True).to(TORCH_DTYPE[b_spec["holder"]])
    return a, values(b_spec, g)


# --------------------------------------------------------------------------- reference


def reference(a, b, op):
    """torch's own result on the CPU (torch.bool). b is a tensor or a Python number. An int32 holder holds int64
    values: against an int number it is widened to int64 (exact), so a number past int32's range compares as an
    integer (torch's int64). torch's logical ops take no number: a 0-dim tensor of it."""
    if is_number(b):
        if not a.dtype.is_floating_point and not isinstance(b, float):
            a = a.to(torch.int64)
        if op in LOGICAL_OPS:
            b = torch.tensor(b)
    return getattr(torch, op)(a, b)


_POISON_FLOAT = [math.nan, -(2.0**30), 2.0**30, 0.0, 3.0]
_POISON_INT = [-(2**30), 2**30, 0, 3]


def _one(v, t):
    return torch.tensor([v], dtype=torch.float64 if t.dtype.is_floating_point else torch.int64).to(t.dtype)


def poison(op, a, b):
    """(pad_a, pad_b): tile-padding fills for which torch's op is true, so a kernel that computes over the padding
    and leaves the result there writes 1.0 into the output's padding (the check catches it). pad_b is None for a
    number."""

    def cands(t):
        return _POISON_FLOAT if t.dtype.is_floating_point else _POISON_INT

    if is_number(b):
        extra = []
        if a.dtype.is_floating_point:
            extra = [float(b)]
        elif not isinstance(b, float) and INT32_MIN <= int(b) <= INT32_MAX:
            extra = [int(b)]
        for pa in cands(a) + extra:
            if bool(reference(_one(pa, a), b, op)[0]):
                return pa, None
        return cands(a)[0], None
    for pa in cands(a):
        for pb in cands(b):
            if bool(reference(_one(pa, a), _one(pb, b), op)[0]):
                return pa, pb
    return cands(a)[0], cands(b)[0]


# --------------------------------------------------------------------------- device side


def upload(t, device, *, pad=None, memory_config=None):
    """A torch operand on the device in its holder, TILE, every bit kept, its tile padding = `pad`."""
    return ttnn.from_torch(
        t,
        dtype=TTNN_DTYPE[t.dtype],
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=memory_config or ttnn.DRAM_MEMORY_CONFIG,
        pad_value=pad,
        preserve_nan_values=True,
    )


def device_operands(a, b, op, device, *, memory_config=None):
    """(ta, tb) on the device, with poisoned tile padding; tb is the number itself for a Python number."""
    pa, pb = poison(op, a, b)
    ta = upload(a, device, pad=pa, memory_config=memory_config)
    tb = b if is_number(b) else upload(b, device, pad=pb, memory_config=memory_config)
    return ta, tb


def _bits(t):
    t = t.contiguous()
    return t.view(torch.int16) if t.dtype == torch.bfloat16 else t.view(torch.int32)


def check_output(out, expected, *, memory_config=None, a=None, b=None, op=""):
    """The exact check: the output's spec, every element's bits equal torch's bool as bfloat16, and zeros in its tile
    padding. `a` / `b` / `op` only enrich the failure message."""
    want_mc = memory_config or ttnn.DRAM_MEMORY_CONFIG
    assert isinstance(out, ttnn.Tensor), f"the result must be a ttnn.Tensor, got {type(out).__name__}"
    assert list(out.shape) == list(expected.shape), f"shape {list(out.shape)} != {list(expected.shape)}"
    assert out.dtype == ttnn.bfloat16, f"dtype {out.dtype} != BFLOAT16"
    assert out.layout == ttnn.TILE_LAYOUT, f"layout {out.layout} != TILE"
    assert ttnn.is_tensor_storage_on_device(out), "the result must be on device"
    assert out.memory_config() == want_mc, f"memory_config {out.memory_config()} != {want_mc}"

    got = ttnn.to_torch(out)
    assert got.dtype == torch.bfloat16, f"readback dtype {got.dtype}"
    got = got.reshape(expected.shape)
    want = expected.to(torch.bfloat16)
    wrong = _bits(got) != _bits(want)
    if bool(wrong.any()):
        shown = []
        for idx in torch.nonzero(wrong)[:4]:
            i = tuple(int(v) for v in idx)
            xa = torch.broadcast_to(a, expected.shape)[i].item() if isinstance(a, torch.Tensor) else None
            xb = torch.broadcast_to(b, expected.shape)[i].item() if isinstance(b, torch.Tensor) else b
            shown.append(f"at {i}: {op}({xa!r}, {xb!r}) got {got[i].item()!r}, torch {bool(expected[i])}")
        raise AssertionError(
            f"{int(wrong.sum())} of {wrong.numel()} elements differ from torch's bool as bfloat16: " + "; ".join(shown)
        )

    padded = out.cpu().to_torch_with_padded_shape()
    logical = list(expected.shape)
    logical = [1] * (padded.dim() - len(logical)) + logical
    inside = torch.zeros(padded.shape, dtype=torch.bool)
    inside[tuple(slice(0, d) for d in logical)] = True
    padding = padded[~inside]
    nonzero = padding != 0  # NaN != 0 too; -0.0 counts as zero
    assert not bool(nonzero.any()), (
        f"{int(nonzero.sum())} of {padding.numel()} tile-padding elements of the output are not zero, "
        f"e.g. {padding[nonzero][:4].tolist()}"
    )


def host_bits(t):
    """A device tensor's logical values on the host, as raw bits (for exact "untouched" checks)."""
    return _bits(ttnn.to_torch(t))
