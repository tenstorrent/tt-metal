# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Pre-migration acceptance suite for ``ttnn.operations.aten_where:aten_where``.

Every test calls the operation through the ``aten_where_op`` fixture. The same file runs before the port
(``source``: the Python ``ttnn.generic_op`` route) and after it (``native``: the registered C++ op that the
public path then aliases).

Contract under test (``aten_where(cond, a, b, *, dtype=None, memory_config=None) -> ttnn.Tensor``):
    out = a where cond != 0 else b, over torch's broadcast shape of the tensor operands, as ONE device program per call,
    with torch's bits for every element (float32 NaN as any NaN) and zeros in the output's tile padding.
    - cond: a device ttnn.Tensor held in BFLOAT16 (a bool mask, or any value), FLOAT32 or INT32, read as cond != 0
      (-0.0 false; NaN, +-inf, subnormals true; int32 by its bits).
    - a, b: device tensors of the result dtype's holder, or Python bool / int / float numbers converted as torch
      converts a scalar (float32 / bfloat16: torch.where's rule; int32: truncation; bool: v != 0).
    - dtype: "float32" | "bfloat16" | "int32" | "bool" | None (None: the tensor operands' holder name; required when a
      and b are both numbers). Holders: float32 FLOAT32, bfloat16 and bool (1.0 / 0.0) BFLOAT16, int32 INT32.
    - memory_config: interleaved DRAM or L1, default DRAM interleaved. The output is always a new TILE buffer.
    - Refusals: ValueError for a malformed call (the contract checks run first), then UnsupportedAxisValue (a
      NotImplementedError) for a valid call outside SUPPORTED (ROW_MAJOR operands, an "outer" output larger than every
      operand). EXCLUSIONS is empty, so ExcludedCell is unreachable.
    - Program cache: shapes, dtypes, operand kinds (tensor / one-element tensor / number, broadcast kind) and memory
      configs select the program; buffer addresses, tensor data and the numbers' values are per-call (cache hits).

Route selection (test-only, read at test setup):
    TT_PRE_MIGRATION_MODE   ``source`` (default) | ``native``
    TT_PRE_MIGRATION_ENTRY  ``module.path:callable``. Source mode accepts only the declared source entry.
                            Native mode requires it, requires a different entry *string* (the op's
                            registered name) and a registered C++ op (``is_cpp_operation``).
"""

from __future__ import annotations

import contextlib
import importlib
import os
import sys

import pytest
import ttnn
from loguru import logger

# --------------------------------------------------------------------------- route selection (written by the driver)

SOURCE_ENTRY = "ttnn.operations.aten_where:aten_where"
MODE_ENV = "TT_PRE_MIGRATION_MODE"
ENTRY_ENV = "TT_PRE_MIGRATION_ENTRY"


def _resolve(spec):
    module_name, sep, name = spec.partition(":")
    if not sep or not module_name or not name:
        raise pytest.UsageError(f"{ENTRY_ENV} must be module.path:callable, got {spec!r}")
    module = importlib.import_module(module_name)
    fn = getattr(module, name, None)
    if fn is None or not callable(fn):
        raise pytest.UsageError(f"{spec} does not resolve to a callable")
    return module, fn


def _selection():
    mode = os.environ.get(MODE_ENV, "source") or "source"
    entry = os.environ.get(ENTRY_ENV, "")
    if mode == "source":
        if entry and entry != SOURCE_ENTRY:
            raise pytest.UsageError(f"source mode runs {SOURCE_ENTRY} only, but {ENTRY_ENV}={entry!r}")
        return mode, SOURCE_ENTRY
    if mode == "native":
        if not entry:
            raise pytest.UsageError(f"native mode requires {ENTRY_ENV}=module.path:callable")
        if entry == SOURCE_ENTRY:
            raise pytest.UsageError(f"native mode needs the op's registered entry, not the source path {SOURCE_ENTRY}")
        return mode, entry
    raise pytest.UsageError(f"{MODE_ENV} must be 'source' or 'native', got {mode!r}")


def _generic_op_owners():
    """Every (owner, attribute) through which the tested call path can reach ``ttnn.generic_op``."""
    original = ttnn.generic_op
    owners = [(ttnn, "generic_op")]
    for name, module in list(sys.modules.items()):
        if module is None or module is ttnn:
            continue
        if name.startswith("ttnn.operations.aten_where") or name.startswith("ttnn._ttnn.operations.generic"):
            if getattr(module, "generic_op", None) is original:
                owners.append((module, "generic_op"))
    return original, owners


@contextlib.contextmanager
def _patched_generic_op(replacement):
    original, owners = _generic_op_owners()
    patched = []
    try:
        for owner, attr in owners:
            try:
                setattr(owner, attr, replacement(original))
            except (AttributeError, TypeError):
                continue
            patched.append((owner, attr))
        yield
    finally:
        for owner, attr in reversed(patched):
            setattr(owner, attr, original)


class _Entry:
    """The single call point for the operation under test. ``last_dispatches`` is how many
    ``ttnn.generic_op`` calls the last source call made (0 on the native route)."""

    def __init__(self, mode, spec, module, fn):
        self.mode = mode
        self.spec = spec
        self.module = module
        self.fn = fn
        self.calls = 0
        self.generic_dispatches = 0
        self.last_dispatches = 0

    def __call__(self, *args, **kwargs):
        self.calls += 1
        if self.mode == "native":
            return self._call_native(*args, **kwargs)
        return self._call_source(*args, **kwargs)

    def _call_source(self, *args, **kwargs):
        seen = []

        def spy(original):
            def forward(*a, **k):
                seen.append(1)
                return original(*a, **k)

            return forward

        with _patched_generic_op(spy):
            try:
                return self.fn(*args, **kwargs)
            finally:
                self.last_dispatches = len(seen)
                self.generic_dispatches += len(seen)

    def _call_native(self, *args, **kwargs):
        def forbid(_original):
            def raise_(*_a, **_k):
                raise AssertionError("native aten_where must not fall back to ttnn.generic_op")

            return raise_

        self.last_dispatches = 0
        with _patched_generic_op(forbid):
            return self.fn(*args, **kwargs)


_SESSION = {"calls": 0}


@pytest.fixture
def aten_where_op():
    mode, spec = _selection()
    module, fn = _resolve(spec)
    if mode == "native" and not getattr(fn, "is_cpp_operation", False):
        raise pytest.UsageError(f"native entry {spec} is not a registered C++ operation (is_cpp_operation unset)")
    entry = _Entry(mode, spec, module, fn)
    yield entry
    _SESSION["calls"] += entry.calls
    logger.info(
        f"aten_where acceptance: mode={mode} entry={spec} module={getattr(module, '__file__', module.__name__)} "
        f"calls={entry.calls} generic_dispatches={entry.generic_dispatches} session_calls={_SESSION['calls']}"
    )


# --------------------------------------------------------------------------- cases (written by the test writer)

import math
from dataclasses import dataclass

import numpy as np
import torch

from ttnn.operations._op_contract import UnsupportedAxisValue

NAN, INF = float("nan"), float("inf")
F32_MAX = 3.4028234663852886e38
F32_MIN = -F32_MAX  # torch.finfo(torch.float32).min
BF16_MIN = -3.3895313892515355e38  # torch.finfo(torch.bfloat16).min

HOLDER = {"float32": ttnn.float32, "bfloat16": ttnn.bfloat16, "int32": ttnn.int32, "bool": ttnn.bfloat16}
TORCH_DTYPE = {"float32": torch.float32, "bfloat16": torch.bfloat16, "int32": torch.int32, "bool": torch.bool}
COND_HOLDER = {"bfloat16": ttnn.bfloat16, "float32": ttnn.float32, "int32": ttnn.int32}
COND_TORCH = {"bfloat16": torch.bfloat16, "float32": torch.float32, "int32": torch.int32}
# Tile padding of a and b holds a poison (NaN, or a nonzero integer): padding read as data, or copied into the output,
# shows. cond's padding is 0 (false): a cond read past its broadcast row / column picks b.
POISON = {ttnn.float32: NAN, ttnn.bfloat16: NAN, ttnn.int32: -(2.0**30)}
MEMORY = {"dram": ttnn.DRAM_MEMORY_CONFIG, "l1": ttnn.L1_MEMORY_CONFIG}
_BITS_VIEW = {torch.float32: torch.int32, torch.bfloat16: torch.int16, torch.int32: torch.int32}

# Specials mixed into value tensors (every 7th element): +-0, +-inf, the smallest subnormal (and negative), the largest
# subnormal, the smallest normal, the largest finite (and negative), 1 + one ULP; NaN in float32 only.
F32_SPECIALS = [
    0.0,
    -0.0,
    INF,
    -INF,
    2.0**-149,
    -(2.0**-149),
    2.0**-126 - 2.0**-149,
    2.0**-126,
    F32_MAX,
    F32_MIN,
]
F32_SPECIALS += [1 + 2.0**-23, NAN]
BF16_SPECIALS = [0.0, -0.0, INF, -INF, 2.0**-133, -(2.0**-133), 2.0**-126, 1 + 2.0**-7, -BF16_MIN, BF16_MIN]
I32_SPECIALS = [-(2**31), 2**31 - 1, 0, -1, 1, 2**24 + 1, -(2**24 + 1)]
# What a non-bool cond holds where it is true (its false elements are +0.0 / -0.0, or 0).
COND_TRUE_VALUES = {
    "bfloat16": [1.0, -1.0, 0.5, NAN, INF, -INF, 2.0**-133, -(2.0**-133), -3e38],
    "float32": [1.0, -1.0, 0.5, NAN, INF, -INF, 2.0**-149, -(2.0**-149), -3e38],
    "int32": [1, -1, -(2**31), 2**31 - 1, 0x80, 0x8000, 0x7FC00000, -256],
}


@dataclass(frozen=True)
class Num:
    """A Python-number operand."""

    value: object


@dataclass(frozen=True)
class Case:
    """One call: cond's shape, a and b as shapes or Num, the result dtype name (reference and holder)."""

    cond: tuple
    a: object
    b: object
    dtype: str
    cond_dtype: str = "bfloat16"
    cond_kind: str = "mask"  # mask: 1 / 0 (a bool mask); values: any value where true, +-0 where false
    pattern: str = "random"  # random | true | false | causal | future | keys
    dtype_arg: object = None  # passed as dtype= when not None
    inputs_in: str = "dram"
    out: object = None  # None: no memory_config argument; else the MEMORY key passed as memory_config


@dataclass
class Built:
    host: tuple  # cond (torch), a, b (torch or Python numbers)
    args: tuple  # device tensors / numbers, as passed
    kwargs: dict
    expected: torch.Tensor  # in the holder's torch dtype
    holder: object
    memory_config: object  # the output's expected memory config

    @property
    def tensors(self):
        return [t for t in self.args if isinstance(t, ttnn.Tensor)]


def is_number(v):
    return type(v) in (bool, int, float)


def to_holder(t):
    return t.to(torch.bfloat16) if t.dtype == torch.bool else t


def to_number(v, dtype):
    """Python number v as torch converts it to the result dtype (0-dim tensor of TORCH_DTYPE[dtype])."""
    td = TORCH_DTYPE[dtype]
    true = torch.ones(1, dtype=torch.bool)
    if dtype in ("float32", "bfloat16"):
        return torch.where(true, v, torch.zeros(1, dtype=td))[0]
    return torch.zeros(1, dtype=td).masked_fill(true, v)[0]


def reference(cond, a, b, dtype):
    """torch's selection on the CPU, in the result dtype's holder (bool as bfloat16 1.0 / 0.0)."""
    va = to_number(a, dtype) if is_number(a) else a
    vb = to_number(b, dtype) if is_number(b) else b
    return to_holder(torch.where(cond != 0, va, vb))


def make_values(shape, dtype, g, *, specials=True):
    n = math.prod(shape)
    if dtype == "bool":
        return (torch.rand(n, generator=g) < 0.5).reshape(shape)
    if dtype == "int32":
        v = torch.randint(-(2**31), 2**31, (n,), generator=g, dtype=torch.int64).to(torch.int32)
        pool = torch.tensor(I32_SPECIALS, dtype=torch.int64).to(torch.int32)
    else:
        v = (torch.randn(n, generator=g, dtype=torch.float32) * 64).to(TORCH_DTYPE[dtype])
        pool = torch.tensor(F32_SPECIALS if dtype == "float32" else BF16_SPECIALS, dtype=torch.float64)
        pool = pool.to(TORCH_DTYPE[dtype])
    if specials and n >= 8:
        idx = torch.arange(3, n, 7)
        v[idx] = pool[torch.arange(idx.numel()) % pool.numel()]
    return v.reshape(shape)


def truth(shape, pattern, g):
    """Where a cond of `shape` is true, over its last two dims (T, S) (rank 1: (1, S))."""
    n = math.prod(shape)
    if pattern == "random":
        return (torch.rand(n, generator=g) < 0.5).reshape(shape)
    if pattern == "true":
        return torch.ones(shape, dtype=torch.bool)
    if pattern == "false":
        return torch.zeros(shape, dtype=torch.bool)
    T, S = (shape[-2], shape[-1]) if len(shape) > 1 else (1, shape[0])
    t = torch.arange(T).reshape(T, 1)
    s = torch.arange(S).reshape(1, S)
    if pattern in ("causal", "future"):
        m = s <= t + (S - T)
        m = m if pattern == "causal" else ~m
    elif pattern == "keys":
        m = (s < max(1, S * 25 // 32)).expand(T, S)
    else:
        raise ValueError(f"cond pattern {pattern!r}")
    return m.expand(*shape[:-2], T, S).clone() if len(shape) > 1 else m.reshape(shape).clone()


def make_cond(shape, cond_dtype, kind, pattern, g):
    t = truth(tuple(shape), pattern, g)
    if kind == "mask":
        return t.to(COND_TORCH[cond_dtype])
    n = t.numel()
    trues = COND_TRUE_VALUES[cond_dtype]
    if cond_dtype == "int32":
        pool = torch.tensor(trues, dtype=torch.int64).to(torch.int32)
        zeros = torch.zeros(n, dtype=torch.int32)
    else:
        pool = torch.tensor(trues, dtype=torch.float64).to(COND_TORCH[cond_dtype])
        zeros = torch.tensor([-0.0, 0.0], dtype=torch.float64).to(COND_TORCH[cond_dtype])[torch.arange(n) % 2]
    picked = pool[torch.randint(0, len(trues), (n,), generator=g)]
    return torch.where(t.reshape(n), picked, zeros).reshape(shape)


def upload(t, holder, device, memory_config=ttnn.DRAM_MEMORY_CONFIG, pad_value=None):
    """torch -> device tensor in TILE, every bit kept, tile padding filled with pad_value."""
    if pad_value is None:
        pad_value = 0.0 if holder not in POISON else POISON[holder]
    return ttnn.from_torch(
        to_holder(t),
        dtype=holder,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=memory_config,
        pad_value=pad_value,
        preserve_nan_values=True,
    )


def assemble(case, device, cond, a, b):
    """Device operands (numbers passed as they are), the call's kwargs and the expected output."""
    mem_in = MEMORY[case.inputs_in]
    holder = HOLDER[case.dtype]
    tc = upload(cond, COND_HOLDER[case.cond_dtype], device, mem_in, pad_value=0.0)
    ta, tb = (v if is_number(v) else upload(v, holder, device, mem_in, pad_value=POISON[holder]) for v in (a, b))
    kwargs = {}
    if case.dtype_arg is not None:
        kwargs["dtype"] = case.dtype_arg
    if case.out is not None:
        kwargs["memory_config"] = MEMORY[case.out]
    out_mc = MEMORY[case.out] if case.out is not None else ttnn.DRAM_MEMORY_CONFIG
    return Built((cond, a, b), (tc, ta, tb), kwargs, reference(cond, a, b, case.dtype), holder, out_mc)


def build(case, device, seed=0):
    g = torch.Generator().manual_seed(seed)
    cond = make_cond(case.cond, case.cond_dtype, case.cond_kind, case.pattern, g)
    a, b = (v.value if isinstance(v, Num) else make_values(tuple(v), case.dtype, g) for v in (case.a, case.b))
    return assemble(case, device, cond, a, b)


def _bits(t):
    return t.contiguous().view(_BITS_VIEW[t.dtype])


def assert_same_bits(actual, expected, what="output"):
    assert tuple(actual.shape) == tuple(
        expected.shape
    ), f"{what}: shape {tuple(actual.shape)} != {tuple(expected.shape)}"
    assert actual.dtype == expected.dtype, f"{what}: readback dtype {actual.dtype} != {expected.dtype}"
    same = _bits(actual) == _bits(expected)
    if expected.dtype.is_floating_point:
        same = same | (torch.isnan(actual) & torch.isnan(expected))
    if not bool(same.all()):
        wrong = torch.nonzero(~same)
        first = tuple(int(i) for i in wrong[0])
        raise AssertionError(
            f"{what}: {wrong.shape[0]} of {same.numel()} elements differ in their bits; first at {first}: "
            f"got {actual[first].item()!r}, expected {expected[first].item()!r}"
        )


def assert_zero_padding(out, shape):
    """Every element of the output's padded readback outside the logical shape is zero (rank 1: one row of 2-D)."""
    padded = out.cpu().to_torch_with_padded_shape()
    logical = [1] + list(shape) if len(shape) == 1 else list(shape)
    assert padded.dim() == len(logical), f"padded readback rank {padded.dim()} for logical shape {list(shape)}"
    inside = torch.zeros(padded.shape, dtype=torch.bool)
    inside[tuple(slice(0, d) for d in logical)] = True
    pad = padded[~inside]
    nonzero = pad != 0  # NaN != 0 too; -0.0 counts as zero
    assert not bool(nonzero.any()), f"{int(nonzero.sum())} of {pad.numel()} tile-padding elements are not zero"


def _where(t):
    return (t.memory_config().buffer_type, t.buffer_address())


def check(op, out, built):
    """The returned tensor: one program dispatched, spec, a fresh buffer, torch's bits, zero padding."""
    assert isinstance(out, ttnn.Tensor), f"aten_where must return one ttnn.Tensor, got {type(out)}"
    assert op.last_dispatches == (1 if op.mode == "source" else 0), f"dispatches {op.last_dispatches}"
    assert list(out.shape) == list(built.expected.shape)
    assert out.dtype == built.holder
    assert out.layout == ttnn.TILE_LAYOUT
    assert ttnn.is_tensor_storage_on_device(out)
    assert out.memory_config() == built.memory_config, f"{out.memory_config()} != {built.memory_config}"
    assert _where(out) not in {_where(t) for t in built.tensors}, "the output must be a new buffer, never an operand"
    assert_same_bits(ttnn.to_torch(out), built.expected)
    assert_zero_padding(out, list(built.expected.shape))


def fresh_cache(device):
    ttnn.synchronize_device(device)
    device.clear_program_cache()
    assert device.num_program_cache_entries() == 0


def counted(device, op, built):
    """Call the op on built's operands; returns (output, new program cache entries), counted around the call only."""
    before = device.num_program_cache_entries()
    out = op(*built.args, **built.kwargs)
    return out, device.num_program_cache_entries() - before


# --------------------------------------------------------------------------- planner branches
#
# One case per program variant reachable from the public inputs. What selects the program (op_design.md, the
# documented contract): each operand's mode (stream: the output's shape; batch / row / col / scalar broadcast; a
# one-element tensor; a Python number), the compute path (value width 32 / 16 x cond width 32 / 16), the walk order
# (the broadcast reuse axis innermost, which matters once a core holds several tiles), the work split (plain; the
# bank-affine split of an all-DRAM masked_fill; start de-clustering at 440 DRAM tiles; L1 operands switch both off),
# the block count per core (the per-core range against the L1 block cap: 32-128 tiles) and the writer's edge-tile
# zeroing for non-tile-aligned outputs. Every case runs twice: a miss, then a hit on fresh buffers and fresh data
# (descriptor parity on every variant), and the first output is re-read after the second call.

X = (2, 4, 128, 256)  # 256 tiles: 2-3 tiles per core, so the walk order decides broadcast reuse
_C = Case

BRANCHES = [
    # compute paths, every operand streamed
    pytest.param(_C((2, 3, 64, 96), (2, 3, 64, 96), (2, 3, 64, 96), "float32"), id="v32c16-float32"),
    pytest.param(
        _C((2, 3, 64, 96), (2, 3, 64, 96), (2, 3, 64, 96), "float32", cond_kind="values"), id="v32c16-anycond"
    ),
    pytest.param(_C((64, 128), (64, 128), (64, 128), "int32"), id="v32c16-int32"),
    pytest.param(
        _C((64, 128), (64, 128), (64, 128), "float32", cond_dtype="float32", cond_kind="values"), id="v32c32-f32cond"
    ),
    pytest.param(
        _C((64, 128), (64, 128), (64, 128), "int32", cond_dtype="int32", cond_kind="values"), id="v32c32-i32cond"
    ),
    pytest.param(_C((64, 128), (64, 128), (64, 128), "bfloat16", cond_kind="values"), id="v16c16-bfloat16"),
    pytest.param(_C((64, 128), (64, 128), (64, 128), "bool", dtype_arg="bool"), id="v16c16-bool"),
    pytest.param(
        _C((64, 128), (64, 128), (64, 128), "bfloat16", cond_dtype="int32", cond_kind="values"), id="v16c32-i32cond"
    ),
    pytest.param(
        _C((64, 128), (64, 128), (64, 128), "bool", cond_dtype="float32", cond_kind="values", dtype_arg="bool"),
        id="v16c32-bool-f32cond",
    ),
    # broadcast modes of each operand position
    pytest.param(_C((2, 1, 128, 256), X, X, "float32"), id="cond-batch"),
    pytest.param(_C((2, 1, 1, 256), X, X, "float32", pattern="keys"), id="cond-row"),
    pytest.param(_C((2, 4, 128, 1), X, X, "bfloat16"), id="cond-col"),
    pytest.param(_C((2, 1, 1, 1), X, X, "float32"), id="cond-scalar-per-matrix"),
    pytest.param(_C((1,), X, X, "float32", pattern="true"), id="cond-element-true"),
    pytest.param(_C((1, 1), (64, 96), (64, 96), "int32", cond_kind="values", pattern="false"), id="cond-element-false"),
    pytest.param(_C(X, (2, 1, 128, 256), X, "float32"), id="a-batch"),
    pytest.param(_C(X, (256,), X, "float32"), id="a-row"),
    pytest.param(_C(X, (2, 1, 1, 1), X, "bfloat16"), id="a-scalar-per-matrix"),
    pytest.param(_C(X, X, (1, 4, 128, 256), "int32"), id="b-batch-outer-dim"),
    pytest.param(_C(X, X, (2, 4, 128, 1), "float32"), id="b-col"),
    pytest.param(_C((64, 96), (64, 96), (1, 1), "float32"), id="b-element"),
    pytest.param(_C((2, 4, 128, 256), (2, 4, 128, 1), (256,), "float32"), id="a-col-b-row"),
    # Python numbers (converted on the host as torch converts a scalar)
    pytest.param(_C((1, 1, 64, 128), Num(-INF), (1, 4, 64, 128), "float32", pattern="future"), id="a-number"),
    pytest.param(_C((64, 128), (64, 128), Num(-1e9), "float32"), id="b-number-two-streams"),
    pytest.param(
        _C((64, 96), Num(0.0), Num(-INF), "float32", dtype_arg="float32", pattern="causal"), id="two-numbers-float32"
    ),
    pytest.param(_C((64, 96), Num(0.5), Num(-0.0), "bool", dtype_arg="bool"), id="two-numbers-bool"),
    pytest.param(_C((64, 96), Num(-2.7), Num(True), "int32", dtype_arg="int32"), id="two-numbers-int32-truncated"),
    pytest.param(
        _C((64, 64), Num(-(2**31)), Num(2**31 - 1), "int32", dtype_arg="int32"), id="two-numbers-int32-extremes"
    ),
    pytest.param(_C((32, 1024), Num(2**24 + 1), (32, 1024), "int32", pattern="random"), id="number-int32-2pow24p1"),
    pytest.param(
        _C((64, 64), Num(F32_MAX), Num(True), "float32", dtype_arg="float32"), id="two-numbers-float32-limits"
    ),
    pytest.param(
        _C((64, 64), Num(NAN), Num(2.0**-149), "float32", dtype_arg="float32"), id="two-numbers-nan-subnormal"
    ),
    pytest.param(_C((64, 64), Num(1 + 2.0**-8 + 2.0**-30), (64, 64), "bfloat16"), id="number-bf16-two-roundings"),
    pytest.param(_C((64, 64), (64, 64), Num(F32_MIN), "bfloat16"), id="number-bf16-f32min-to-inf"),
    pytest.param(
        _C((1, 1, 64, 64), (1, 4, 64, 64), Num(BF16_MIN), "bfloat16", cond_dtype="int32", cond_kind="values"),
        id="number-v16c32-bfloat16",
    ),
    pytest.param(
        _C((64, 64), Num(False), (64, 64), "bool", cond_dtype="float32", cond_kind="values", dtype_arg="bool"),
        id="number-v16c32-bool",
    ),
    pytest.param(
        _C((1, 1, 64, 64), (1, 1, 1, 1), Num(F32_MIN), "float32", pattern="causal"), id="element-and-number-f32"
    ),
    pytest.param(
        _C((64, 64), (1, 1), (64, 64), "bfloat16", cond_dtype="float32", cond_kind="values"), id="element-v16c32"
    ),
    # non-tile-aligned outputs: zeros in the tile padding (the operands' padding holds NaN / a nonzero integer)
    pytest.param(_C((2, 45, 64), (2, 45, 64), (2, 45, 64), "float32"), id="nonaligned-rows"),
    pytest.param(_C((3, 50, 15), (3, 50, 15), (3, 50, 1), "bfloat16"), id="nonaligned-odd-cols-bf16-col"),
    pytest.param(_C((1000,), (1000,), Num(7), "int32"), id="nonaligned-rank1"),
    pytest.param(_C((1, 1, 1, 46), Num(-INF), (1, 16, 1, 46), "float32"), id="nonaligned-decode-masked-fill"),
    pytest.param(_C((1,), (1,), (1,), "float32"), id="one-element-output"),
    # work split, memory placement and blocking
    pytest.param(_C((32, 32), (32, 32), (32, 32), "float32"), id="single-tile"),
    pytest.param(_C((2, 3, 64, 512), (2, 3, 64, 512), (2, 3, 64, 512), "float32"), id="uneven-192-tiles"),
    pytest.param(
        _C((1, 1, 128, 128), Num(-INF), (1, 16, 128, 128), "bfloat16", pattern="future"), id="bank-affine-masked-fill"
    ),
    pytest.param(_C((1, 128, 3520), (1, 128, 3520), (1, 128, 3520), "bfloat16"), id="declustered-440-tiles"),
    pytest.param(_C((1, 128, 3072), (1, 128, 3072), (1, 128, 3072), "float32", inputs_in="l1", out="l1"), id="all-l1"),
    pytest.param(
        _C((1, 1, 128, 128), Num(-INF), (1, 16, 128, 128), "float32", pattern="future", inputs_in="l1"),
        id="l1-inputs-dram-out-masked-fill",
    ),
    pytest.param(
        _C((1, 1, 128, 128), Num(-INF), (1, 16, 128, 128), "bfloat16", pattern="future", out="l1"),
        id="dram-inputs-l1-out-masked-fill",
    ),
    pytest.param(
        _C((1, 1, 128, 128), (1, 1, 1, 1), Num(BF16_MIN), "bfloat16", pattern="causal", out="l1"),
        id="eager-mask-bf16-l1-out",
    ),
    pytest.param(_C((8, 1024, 1024), (8, 1024, 1024), (8, 1024, 1024), "float32"), id="multi-block-float32"),
    pytest.param(_C((8, 1024, 1024), (8, 1024, 1024), (1024,), "bfloat16"), id="multi-block-bf16-row"),
]


@pytest.mark.parametrize("case", BRANCHES)
def test_branch(device, aten_where_op, case):
    fresh_cache(device)
    first = build(case, device, seed=0)
    out1, new1 = counted(device, aten_where_op, first)
    assert new1 == 1, f"the first call must build one program (caching enabled), built {new1}"
    check(aten_where_op, out1, first)

    second = build(case, device, seed=1)  # same spec, fresh buffers and data; `first` stays alive
    for t_new, t_old in zip(second.tensors, first.tensors):
        assert _where(t_new) != _where(t_old)
    out2, new2 = counted(device, aten_where_op, second)
    assert new2 == 0, f"the same spec on fresh buffers must reuse the program, built {new2}"
    check(aten_where_op, out2, second)
    assert _where(out2) != _where(out1)
    assert_same_bits(ttnn.to_torch(out1), first.expected, "the first output after the second call")


# --------------------------------------------------------------------------- program cache sequences


def test_cache_fresh_buffers_and_data(device, aten_where_op):
    # A -> new A -> new A: addresses and data are per-call; every output uses the current inputs and its own buffer.
    case = Case((1, 1, 64, 128), (1, 4, 64, 128), Num(-1e9), "float32")
    fresh_cache(device)
    kept = []
    for step, seed in enumerate((10, 11, 12)):
        built = build(case, device, seed)
        for prev, _ in kept:
            for t_new, t_old in zip(built.tensors, prev.tensors):
                assert _where(t_new) != _where(t_old), "a live buffer was handed out twice"
        out, new = counted(device, aten_where_op, built)
        assert new == (1 if step == 0 else 0), f"step {step}: {new} new programs"
        check(aten_where_op, out, built)
        assert all(_where(out) != _where(o) for _, o in kept)
        kept.append((built, out))
    for built, out in kept:
        assert_same_bits(ttnn.to_torch(out), built.expected, "an earlier output")


NUMBER_SEQUENCES = [
    # Numbers are per-call values (the source passes their bits as runtime args): changing one never builds a program.
    pytest.param(
        Case((1, 1, 64, 128), Num(-INF), (1, 4, 64, 128), "float32"),
        [(-INF, None), (0.0, None), (-1e9, None), (NAN, None), (2.0**-149, None), (-INF, None)],
        id="float32-a",
    ),
    pytest.param(
        Case((1, 1, 64, 64), (1, 4, 64, 64), Num(BF16_MIN), "bfloat16", cond_dtype="int32", cond_kind="values"),
        [
            (None, BF16_MIN),
            (None, -0.0),
            (None, 1 + 2.0**-8 + 2.0**-30),
            (None, 257),
            (None, -1e9),
            (None, BF16_MIN),
        ],
        id="bfloat16-v16c32-b",
    ),
    pytest.param(
        Case((32, 1024), Num(151645), (32, 1024), "int32"),
        [(151645, None), (-(2**31), None), (2**31 - 1, None), (-2.7, None), (True, None), (151645, None)],
        id="int32-a",
    ),
    pytest.param(
        Case((64, 96), Num(True), Num(False), "bool", dtype_arg="bool"),
        [(True, False), (False, True), (0.5, NAN), (0, -0.0), (True, False)],
        id="bool-both",
    ),
    pytest.param(
        Case((64, 96), Num(0.0), Num(-INF), "float32", dtype_arg="float32", pattern="causal"),
        [(0.0, -INF), (F32_MIN, 1.5), (NAN, -0.0), (0.0, -INF)],
        id="float32-both",
    ),
]


@pytest.mark.parametrize(("case", "values"), NUMBER_SEQUENCES)
def test_cache_number_values_follow(device, aten_where_op, case, values):
    fresh_cache(device)
    base = build(case, device, seed=20)
    cond, a, b = base.host
    for step, (va, vb) in enumerate(values):
        na = a if va is None else va
        nb = b if vb is None else vb
        args = tuple(n if is_number(n) else t for n, t in zip((cond, na, nb), base.args))
        built = Built(
            (cond, na, nb), args, base.kwargs, reference(cond, na, nb, case.dtype), base.holder, base.memory_config
        )
        out, new = counted(device, aten_where_op, built)
        assert new == (1 if step == 0 else 0), f"step {step} (a={na!r}, b={nb!r}): {new} new programs"
        check(aten_where_op, out, built)


ELEMENT_SEQUENCES = [
    # A one-element tensor's value is read on device from its buffer: a fresh one-element tensor is a cache hit.
    pytest.param(
        Case((1,), (2, 4, 64, 128), (2, 4, 64, 128), "float32", cond_kind="values"),
        "cond",
        [1.0, -0.0, NAN, 0.0, 2.0**-133, -1.0],
        id="cond-element-flips",
    ),
    pytest.param(
        Case((1, 1, 64, 64), (1, 1, 1, 1), Num(F32_MIN), "float32", pattern="causal"),
        "a",
        [0.0, -0.0, -INF, 1.5, NAN, 2.0**-149],
        id="value-element",
    ),
    pytest.param(
        Case((64, 64), (64, 64), (1, 1), "bfloat16", cond_dtype="int32", cond_kind="values"),
        "b",
        [0.0, BF16_MIN, -0.0, 2.0**-133, INF],
        id="value-element-v16c32",
    ),
]


@pytest.mark.parametrize(("case", "which", "values"), ELEMENT_SEQUENCES)
def test_cache_one_element_values_follow(device, aten_where_op, case, which, values):
    fresh_cache(device)
    base = build(case, device, seed=30)
    kept = []
    for step, value in enumerate(values):
        host = list(base.host)
        pos = ("cond", "a", "b").index(which)
        dt = COND_TORCH[case.cond_dtype] if pos == 0 else TORCH_DTYPE[case.dtype]
        shape = case.cond if pos == 0 else (case.a, case.b)[pos - 1]
        host[pos] = torch.full(shape, value, dtype=torch.float64).to(dt)
        built = assemble(case, device, *host)
        # the other operands keep their buffers; the one-element operand is new each step (the old one stays alive)
        args = tuple(built.args[i] if i == pos else base.args[i] for i in range(3))
        built = Built(built.host, args, built.kwargs, built.expected, built.holder, built.memory_config)
        out, new = counted(device, aten_where_op, built)
        assert new == (1 if step == 0 else 0), f"step {step} ({which}={value!r}): {new} new programs"
        check(aten_where_op, out, built)
        kept.append(built)


AB_PAIRS = [
    # A -> B -> A: B changes one program-defining field (B builds a program), the return to A reuses A's.
    pytest.param(
        Case((64, 256), (64, 256), (64, 256), "float32"),
        Case((64, 256), (64, 256), (64, 256), "float32", out="l1"),
        id="output-memory-config",
    ),
    pytest.param(
        Case((1, 1, 128, 128), Num(-INF), (1, 16, 128, 128), "float32", pattern="future"),
        Case((1, 1, 128, 128), Num(-INF), (1, 16, 128, 128), "float32", pattern="future", inputs_in="l1"),
        id="input-memory",
    ),
    pytest.param(
        Case((64, 128), (64, 128), (64, 128), "float32"),
        Case((64, 128), (64, 128), (64, 128), "float32", cond_dtype="float32", cond_kind="values"),
        id="cond-dtype",
    ),
    pytest.param(
        Case((64, 128), (64, 128), (64, 128), "float32"),
        Case((64, 128), (64, 128), (64, 128), "bfloat16"),
        id="value-dtype",
    ),
    pytest.param(
        Case((64, 128), (64, 128), (64, 128), "float32"),
        Case((128, 64), (128, 64), (128, 64), "float32"),
        id="shape",
    ),
    pytest.param(
        Case((64, 128), (64, 128), (64, 128), "float32"),
        Case((64, 120), (64, 120), (64, 120), "float32"),
        id="alignment",
    ),
    pytest.param(
        Case((64, 128), (64, 128), (64, 128), "float32"),
        Case((64, 128), (64, 128), Num(-1.5), "float32"),
        id="tensor-vs-number",
    ),
    pytest.param(
        Case((64, 128), Num(-1.5), (64, 128), "float32"),
        Case((64, 128), (64, 128), Num(-1.5), "float32"),
        id="number-position",
    ),
    pytest.param(
        Case((64, 128), (64, 128), (1, 1), "float32"),
        Case((64, 128), (64, 128), Num(-1.5), "float32"),
        id="element-vs-number",
    ),
    pytest.param(
        Case((64, 128), (64, 128), (128,), "float32"),
        Case((64, 128), (64, 128), (64, 1), "float32"),
        id="broadcast-kind",
    ),
]


@pytest.mark.parametrize(("case_a", "case_b"), AB_PAIRS)
def test_cache_program_field_a_b_a(device, aten_where_op, case_a, case_b):
    fresh_cache(device)
    for step, (case, seed, expected_new) in enumerate(((case_a, 40, 1), (case_b, 41, 1), (case_a, 42, 0))):
        built = build(case, device, seed)
        out, new = counted(device, aten_where_op, built)
        assert new == expected_new, f"step {step}: {new} new programs, expected {expected_new}"
        check(aten_where_op, out, built)


SPELLINGS = [
    # Two spellings of one call. The source builds the same program for both; a port may key them apart, so B may
    # build at most one program, but the return to A must reuse A's and both must give the same result.
    pytest.param(
        Case((64, 128), (64, 128), (64, 128), "float32"),
        Case((64, 128), (64, 128), (64, 128), "float32", out="dram"),
        id="memory-config-absent-vs-dram",
    ),
    pytest.param(
        Case((64, 128), (64, 128), (64, 128), "float32"),
        Case((64, 128), (64, 128), (64, 128), "float32", dtype_arg="float32"),
        id="dtype-absent-vs-holder-name",
    ),
    pytest.param(
        Case((64, 128), (64, 128), (64, 128), "bool", dtype_arg="bool"),
        Case((64, 128), (64, 128), (64, 128), "bool"),  # 0 / 1 values in bfloat16, dtype absent: a bfloat16 result
        id="bool-vs-bfloat16",
    ),
]


@pytest.mark.parametrize(("case_a", "case_b"), SPELLINGS)
def test_cache_equivalent_spellings(device, aten_where_op, case_a, case_b):
    fresh_cache(device)
    for step, case in enumerate((case_a, case_b, case_a)):
        built = build(case, device, seed=50 + step)
        out, new = counted(device, aten_where_op, built)
        assert new <= 1 if step == 1 else new == (1 if step == 0 else 0), f"step {step}: {new} new programs"
        check(aten_where_op, out, built)


def test_cache_shared_operand_buffers(device, aten_where_op):
    # separate <-> shared, starting shared: an operand may be passed twice (the op only reads it). The sharing does
    # not change the program: every step after the first is a hit, and the output is always a new buffer.
    fresh_cache(device)
    g = torch.Generator().manual_seed(60)
    shape = (64, 128)
    x = make_values(shape, "bfloat16", g)
    y = make_values(shape, "bfloat16", g)
    c = make_cond(shape, "bfloat16", "mask", "random", g)
    dx, dy = (upload(t, ttnn.bfloat16, device) for t in (x, y))
    dc = upload(c, ttnn.bfloat16, device, pad_value=0.0)
    padded = {id(t): t.cpu().to_torch_with_padded_shape() for t in (dx, dy, dc)}
    steps = [
        ("a is b", (dc, dx, dx), (c, x, x)),
        ("separate", (dc, dx, dy), (c, x, y)),
        ("a is b again", (dc, dy, dy), (c, y, y)),
        ("cond is a", (dx, dx, dy), (x, x, y)),
        ("cond is b", (dy, dx, dy), (y, x, y)),
        ("all three", (dx, dx, dx), (x, x, x)),
        ("separate again", (dc, dx, dy), (c, x, y)),
    ]
    for step, (what, args, host) in enumerate(steps):
        expected = reference(*host, "bfloat16")
        built = Built(host, args, {}, expected, ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG)
        out, new = counted(device, aten_where_op, built)
        assert new == (1 if step == 0 else 0), f"{what}: {new} new programs"
        check(aten_where_op, out, built)
        for t in (dx, dy, dc):
            assert_same_bits(t.cpu().to_torch_with_padded_shape(), padded[id(t)], f"{what}: an operand")


def test_cache_invalid_between_valid(device, aten_where_op, expect_error):
    # valid -> invalid -> valid: a warmed program does not let an invalid call through; the refusal dispatches
    # nothing and builds no program; the next valid call reuses the warmed program.
    case = Case((64, 128), (64, 128), (64, 128), "float32")
    fresh_cache(device)
    built = build(case, device, seed=70)
    out, new = counted(device, aten_where_op, built)
    assert new == 1
    check(aten_where_op, out, built)
    tc, ta, tb = built.args
    g = torch.Generator().manual_seed(71)
    bf = upload(make_values((64, 128), "bfloat16", g), ttnn.bfloat16, device)
    narrow = upload(make_values((64, 64), "float32", g), ttnn.float32, device)
    col_c = upload(make_cond((64, 1), "bfloat16", "mask", "random", g), ttnn.bfloat16, device, pad_value=0.0)
    row = upload(make_values((1, 128), "float32", g), ttnn.float32, device)
    sharded = ttnn.create_sharded_memory_config(
        (64, 128), core_grid=ttnn.CoreGrid(y=2, x=1), strategy=ttnn.ShardStrategy.HEIGHT
    )
    invalid = [
        ((tc, ta, bf), {}, ValueError, r"(?i)dtype"),
        ((tc, narrow, tb), {}, ValueError, r"(?i)broadcast"),
        ((col_c, row, row), {}, UnsupportedAxisValue, r"(?i)output|outer"),
        ((tc, ta, tb), {"memory_config": sharded}, ValueError, r"(?i)interleaved|shard"),
    ]
    for args, kwargs, error, message in invalid:
        before = device.num_program_cache_entries()
        with expect_error(error, message):
            aten_where_op(*args, **kwargs)
        assert aten_where_op.last_dispatches == 0
        assert device.num_program_cache_entries() == before
    again = build(case, device, seed=72)
    out, new = counted(device, aten_where_op, again)
    assert new == 0
    check(aten_where_op, out, again)


# --------------------------------------------------------------------------- memory effects and integration

UNTOUCHED = [
    pytest.param(Case((2, 45, 64), (2, 45, 64), (2, 45, 64), "float32"), id="stream-nonaligned"),
    pytest.param(Case((2, 1, 1, 256), X, (2, 4, 128, 1), "bfloat16"), id="row-cond-col-b"),
    pytest.param(Case((1,), (64, 96), (1, 1), "int32", pattern="true"), id="elements"),
    pytest.param(Case((1, 1, 64, 64), (1, 4, 64, 64), Num(-INF), "float32", inputs_in="l1", out="l1"), id="l1-number"),
]


@pytest.mark.parametrize("case", UNTOUCHED)
def test_operands_untouched(device, aten_where_op, case):
    built = build(case, device, seed=80)
    before = [t.cpu().to_torch_with_padded_shape() for t in built.tensors]
    out = aten_where_op(*built.args, **built.kwargs)
    check(aten_where_op, out, built)
    for i, (t, saved) in enumerate(zip(built.tensors, before)):
        assert_same_bits(t.cpu().to_torch_with_padded_shape(), saved, f"operand {i} (padding included)")


def test_output_feeds_the_next_call(device, aten_where_op):
    # HF's eager mask (a bool selection of two numbers) feeds a masked_fill as its cond: a non-aligned output whose
    # padding the next call must read as false, broadcast over the heads.
    g = torch.Generator().manual_seed(90)
    causal = truth((1, 1, 45, 45), "causal", g).to(torch.bfloat16)
    dcausal = upload(causal, ttnn.bfloat16, device, pad_value=0.0)
    mask = aten_where_op(dcausal, 0.0, 1.0, dtype="bool")  # True where a future key: masked_fill's mask
    mask_ref = reference(causal, 0.0, 1.0, "bool")
    check(
        aten_where_op, mask, Built((causal, 0.0, 1.0), (dcausal,), {}, mask_ref, ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG)
    )
    scores = make_values((1, 4, 45, 45), "bfloat16", g)
    dscores = upload(scores, ttnn.bfloat16, device)
    out = aten_where_op(mask, -INF, dscores)
    expected = reference(mask_ref, -INF, scores, "bfloat16")
    check(
        aten_where_op,
        out,
        Built((mask_ref, -INF, scores), (mask, dscores), {}, expected, ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG),
    )


# --------------------------------------------------------------------------- refusals


def _refusal_operands(device):
    g = torch.Generator().manual_seed(100)
    shape = (32, 64)
    ops = {
        "c": upload(make_cond(shape, "bfloat16", "mask", "random", g), ttnn.bfloat16, device, pad_value=0.0),
        "x32": upload(make_values(shape, "float32", g), ttnn.float32, device),
        "xbf": upload(make_values(shape, "bfloat16", g), ttnn.bfloat16, device),
        "xi": upload(make_values(shape, "int32", g), ttnn.int32, device),
        "narrow": upload(make_values((32, 32), "float32", g), ttnn.float32, device),
        "u16": ttnn.from_torch(
            torch.randint(0, 2, shape, generator=g, dtype=torch.int32),
            dtype=ttnn.uint16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
        ),
        "host_c": ttnn.from_torch(
            torch.ones(shape, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT
        ),
        "host_x": ttnn.from_torch(make_values(shape, "float32", g), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT),
        "rm_c": ttnn.from_torch(
            torch.ones(shape, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device
        ),
        "rm_x": ttnn.from_torch(
            make_values(shape, "float32", g), dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device
        ),
        "col_c": upload(make_cond((32, 1), "bfloat16", "mask", "random", g), ttnn.bfloat16, device, pad_value=0.0),
        "row_x": upload(make_values((1, 64), "float32", g), ttnn.float32, device),
        "row_xbf": upload(make_values((1, 64), "bfloat16", g), ttnn.bfloat16, device),
    }
    shard = ttnn.create_sharded_memory_config(
        shape, core_grid=ttnn.CoreGrid(y=1, x=1), strategy=ttnn.ShardStrategy.HEIGHT
    )
    ops["shard_mc"] = shard
    ops["sharded_x"] = ttnn.from_torch(
        make_values(shape, "float32", g),
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=shard,
    )
    ops["torch_x"] = torch.ones(shape)
    return ops


def _r(name, call, error, message):
    return pytest.param(call, error, message, id=name)


REFUSALS = [
    # ValueError: the contract (checked first, in this order in the source)
    _r(
        "dtype-name-outside-the-four",
        lambda o: ((o["c"], o["x32"], o["x32"]), {"dtype": "float16"}),
        ValueError,
        r"(?i)dtype",
    ),
    _r(
        "dtype-not-a-string",
        lambda o: ((o["c"], o["x32"], o["x32"]), {"dtype": ttnn.float32}),
        ValueError,
        r"(?i)dtype",
    ),
    _r("cond-python-bool", lambda o: ((True, o["x32"], o["x32"]), {}), ValueError, r"(?i)cond"),
    _r("cond-torch-tensor", lambda o: ((torch.ones(32, 64), o["x32"], o["x32"]), {}), ValueError, r"(?i)cond"),
    _r("cond-uint16", lambda o: ((o["u16"], o["x32"], o["x32"]), {}), ValueError, r"(?i)cond"),
    _r("a-torch-tensor", lambda o: ((o["c"], o["torch_x"], o["x32"]), {}), ValueError, r"(?i)\ba\b"),
    _r("a-none", lambda o: ((o["c"], None, o["x32"]), {}), ValueError, r"(?i)\ba\b"),
    _r("b-numpy-scalar", lambda o: ((o["c"], o["x32"], np.float64(1.0)), {}), ValueError, r"(?i)\bb\b"),
    _r("two-numbers-without-dtype", lambda o: ((o["c"], 0.0, -1.0), {}), ValueError, r"(?i)dtype"),
    _r("value-holder-uint16", lambda o: ((o["c"], o["u16"], 1), {}), ValueError, r"(?i)dtype"),
    _r("a-b-dtypes-differ", lambda o: ((o["c"], o["x32"], o["xbf"]), {}), ValueError, r"(?i)dtype"),
    _r(
        "float32-tensor-bfloat16-result",
        lambda o: ((o["c"], o["x32"], 1.0), {"dtype": "bfloat16"}),
        ValueError,
        r"(?i)bfloat16",
    ),
    _r("bfloat16-tensor-int32-result", lambda o: ((o["c"], o["xbf"], 1), {"dtype": "int32"}), ValueError, r"(?i)int32"),
    _r("int32-tensor-bool-result", lambda o: ((o["c"], 1, o["xi"]), {"dtype": "bool"}), ValueError, r"(?i)bool"),
    _r("cond-on-host", lambda o: ((o["host_c"], o["x32"], o["x32"]), {}), ValueError, r"(?i)device"),
    _r("value-on-host", lambda o: ((o["c"], o["x32"], o["host_x"]), {}), ValueError, r"(?i)device"),
    _r("shapes-do-not-broadcast", lambda o: ((o["c"], o["narrow"], o["x32"]), {}), ValueError, r"(?i)broadcast"),
    _r("float32-number-overflow", lambda o: ((o["c"], 1e39, o["x32"]), {}), ValueError, r"(?i)float32"),
    _r("float32-int-too-big", lambda o: ((o["c"], 2**70, o["x32"]), {}), ValueError, r"(?i)float32"),
    _r("bfloat16-int-too-big", lambda o: ((o["c"], o["xbf"], 2**70), {}), ValueError, r"(?i)bfloat16"),
    _r("bool-int-too-big", lambda o: ((o["c"], 2**70, 0), {"dtype": "bool"}), ValueError, r"(?i)bool"),
    _r("int32-nan", lambda o: ((o["c"], NAN, o["xi"]), {}), ValueError, r"(?i)int32"),
    _r("int32-inf", lambda o: ((o["c"], o["xi"], -INF), {}), ValueError, r"(?i)int32"),
    _r("int32-2pow31", lambda o: ((o["c"], 2**31, o["xi"]), {}), ValueError, r"(?i)int32"),
    _r("int32-float-out-of-range", lambda o: ((o["c"], -3e9, o["xi"]), {}), ValueError, r"(?i)int32"),
    _r("int32-float-past-max", lambda o: ((o["c"], 2147483647.9, o["xi"]), {}), ValueError, r"(?i)int32"),
    _r("sharded-operand", lambda o: ((o["c"], o["sharded_x"], o["x32"]), {}), ValueError, r"(?i)shard|interleaved"),
    _r(
        "sharded-output",
        lambda o: ((o["c"], o["x32"], o["x32"]), {"memory_config": o["shard_mc"]}),
        ValueError,
        r"(?i)shard|interleaved",
    ),
    # the contract before the support gate: a ROW_MAJOR call with mismatched dtypes is a ValueError, not a refusal
    _r("contract-before-support", lambda o: ((o["rm_c"], o["x32"], o["xbf"]), {}), ValueError, r"(?i)dtype"),
    # UnsupportedAxisValue (a NotImplementedError: torch-tt falls back): valid calls outside SUPPORTED
    _r("row-major-cond", lambda o: ((o["rm_c"], o["x32"], o["x32"]), {}), UnsupportedAxisValue, r"(?i)layout"),
    _r("row-major-value", lambda o: ((o["c"], o["rm_x"], 0.5), {}), UnsupportedAxisValue, r"(?i)layout"),
    _r("outer-output", lambda o: ((o["col_c"], o["row_x"], o["row_x"]), {}), UnsupportedAxisValue, r"(?i)output|outer"),
    _r(
        "outer-output-numbers",
        lambda o: ((o["col_c"], o["row_xbf"], -INF), {}),
        UnsupportedAxisValue,
        r"(?i)output|outer",
    ),
]


@pytest.mark.parametrize(("call", "error", "message"), REFUSALS)
def test_refusal(device, aten_where_op, expect_error, call, error, message):
    args, kwargs = call(_refusal_operands(device))
    before = device.num_program_cache_entries()
    with expect_error(error, message):
        aten_where_op(*args, **kwargs)
    assert aten_where_op.last_dispatches == 0, "a refused call must dispatch nothing"
    assert device.num_program_cache_entries() == before, "a refused call must build no program"
