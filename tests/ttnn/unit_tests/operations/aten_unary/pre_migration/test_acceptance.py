# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Pre-migration acceptance suite for ``ttnn.operations.aten_unary:aten_unary``.

Every test calls the operation through the ``aten_unary_op`` fixture. The same file runs before the port
(``source``: the Python ``ttnn.generic_op`` route) and after it (``native``: the registered C++ op that the
public path then aliases).

Route selection (test-only, read at test setup):
    TT_PRE_MIGRATION_MODE   ``source`` (default) | ``native``
    TT_PRE_MIGRATION_ENTRY  ``module.path:callable``. Source mode accepts only the declared source entry.
                            Native mode requires it, requires a different entry *string* (the op's
                            registered name) and a registered C++ op (``is_cpp_operation``).

Contract under test (the public callable and its support contract only):
    aten_unary(x, *, op, memory_config=None) -> ttnn.Tensor
    - y = torch's ``op`` of x per element, in a new tensor: x's shape, dtype and padded shape, TILE with 32x32 tiles,
      interleaved in memory_config's buffer type (DRAM when None), zeros in its tile padding. x is not modified.
    - op: neg, abs, relu, square, rsqrt, sqrt, reciprocal, exp, log, sigmoid, silu, tanh, gelu, gelu_tanh, erf, cos,
      sin. dtype: bfloat16, float32, int32 (int32 with neg, abs, relu, square only).
    - Values: the golden rule (eval/golden_tests/aten_unary/helpers.py, the independent torch reference): the exact
      ops and int32 exactly, the others within the op's tolerance of torch's float32 result (bfloat16: rounded once).
    - x: on device, interleaved (DRAM or L1), TILE with 32x32 tiles and the default tile padding of its shape, any rank,
      tile-aligned or not; whatever x's padding holds (the suite poisons it) never reaches the output.
    - Refusals, before any dispatch: ValueError for an op name outside the 17 (TypeError also accepted for a non-string
      op, the native binding's argument conversion), another dtype, int32 with a float-only op, a host x, a sharded x,
      a sharded output memory_config, a tile shape other than 32x32, a non-default tile padding; NotImplementedError
      (UnsupportedAxisValue) for a layout outside SUPPORTED (ROW_MAJOR). EXCLUSIONS is empty: no ExcludedCell case.
    - One program per call (the source dispatches one ttnn.generic_op). op and dtype are compile-time (a new program);
      buffer addresses are per-call runtime values (fresh buffers hit); shape, alignment and buffer types may or may
      not be keyed, but returning to a configuration seen before must hit.

Files: this one (API, planner branches, memory effects, cache sequences, refusals, a consumer) and test_golden_cut.py
(every SUPPORTED axis value, the smallest and the largest golden shapes, with the golden reference and tolerances).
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

SOURCE_ENTRY = "ttnn.operations.aten_unary:aten_unary"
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
        if name.startswith("ttnn.operations.aten_unary") or name.startswith("ttnn._ttnn.operations.generic"):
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
                raise AssertionError("native aten_unary must not fall back to ttnn.generic_op")

            return raise_

        self.last_dispatches = 0
        with _patched_generic_op(forbid):
            return self.fn(*args, **kwargs)


_SESSION = {"calls": 0}


@pytest.fixture
def aten_unary_op():
    mode, spec = _selection()
    module, fn = _resolve(spec)
    if mode == "native" and not getattr(fn, "is_cpp_operation", False):
        raise pytest.UsageError(f"native entry {spec} is not a registered C++ operation (is_cpp_operation unset)")
    entry = _Entry(mode, spec, module, fn)
    yield entry
    _SESSION["calls"] += entry.calls
    logger.info(
        f"aten_unary acceptance: mode={mode} entry={spec} module={getattr(module, '__file__', module.__name__)} "
        f"calls={entry.calls} generic_dispatches={entry.generic_dispatches} session_calls={_SESSION['calls']}"
    )


# --------------------------------------------------------------------------- cases (written by the test writer)

import re

import torch

from tests.ttnn.unit_tests.operations.aten_unary.pre_migration import aten_unary_checks as chk

BF16, F32, I32 = ttnn.bfloat16, ttnn.float32, ttnn.int32
DRAM, L1 = ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG
_ABSENT = object()  # memory_config not passed at all


def _cores(device):
    grid = device.compute_with_storage_grid_size()
    return grid.x * grid.y


def _kwargs(op, memory_config=_ABSENT):
    return {"op": op} if memory_config is _ABSENT else {"op": op, "memory_config": memory_config}


# ---- planner branches: one representative call each, checked on the first call (a miss) and a repeat (a hit)
#
# The source streams tiles reader -> compute -> writer over the compute grid. Its regimes, reached through x's shape:
# full tiles (tile_aligned), edge tiles read face by face with the output's padding zero-filled (non_aligned: partial
# height, partial width, both, at and past the 16-row / 16-column face boundary, rank 0 and 1), and the work split
# around the core count N of the device's compute grid (one tile, N - 1, N + 1, 3N, 3N + 7, many tiles per core).
# A shape given as a function takes N.
BRANCHES = [
    pytest.param((32, 32), "relu", BF16, "random", id="one_tile-bf16-relu"),
    pytest.param((1, 1), "rsqrt", F32, "random", id="one_value-f32-rsqrt"),
    pytest.param((100,), "neg", BF16, "random", id="rank1-bf16-neg"),
    pytest.param((), "exp", F32, "random", id="rank0-f32-exp"),
    pytest.param((64, 100), "sigmoid", BF16, "random", id="w_edge_4cols-bf16-sigmoid"),
    pytest.param((2, 1, 40, 64), "tanh", F32, "random", id="h_edge_8rows-f32-tanh"),
    pytest.param((16, 48), "abs", BF16, "random", id="hw_edge_at_face-bf16-abs"),
    pytest.param((50, 50), "log", F32, "random", id="hw_edge_past_face-f32-log"),
    pytest.param((5, 33, 33), "cos", BF16, "random", id="one_past_tile-bf16-cos"),
    pytest.param((64, 96), "neg", I32, "coords", id="coords-i32-neg"),
    pytest.param((3, 7, 45), "square", I32, "random", id="hw_edge-i32-square"),
    pytest.param((1, 1, 1024), "relu", I32, "random", id="decode_row-i32-relu"),
    pytest.param((1, 33, 64), "abs", I32, "coords", id="coords_h_edge-i32-abs"),
    pytest.param(lambda n: (32, 32 * (n - 1)), "square", BF16, "random", id="cores_minus_1-bf16-square"),
    pytest.param(lambda n: (32 * (n + 1), 32), "reciprocal", F32, "random", id="cores_plus_1-f32-reciprocal"),
    pytest.param(lambda n: (3, 32, 32 * n), "erf", BF16, "random", id="cores_x3-bf16-erf"),
    pytest.param(lambda n: (32 * (3 * n + 7) - 5, 20), "sin", F32, "random", id="cores_x3_plus_7_edges-f32-sin"),
    pytest.param((1, 4, 512, 1024), "silu", BF16, "random", id="many_tiles_per_core-bf16-silu"),
    pytest.param((2, 2, 96, 160), "gelu_tanh", F32, "random", id="rank4-f32-gelu_tanh"),
    pytest.param((7, 30, 62), "gelu", BF16, "random", id="hw_edge_rank3-bf16-gelu"),
    pytest.param((256, 64), "sqrt", F32, "random", id="tall-f32-sqrt"),
]


@pytest.mark.parametrize("shape, op, dtype, values", BRANCHES)
def test_planner_branch(aten_unary_op, device, shape, op, dtype, values):
    if callable(shape):
        shape = shape(_cores(device))
    x = chk.make_x(shape, op, dtype, values=values)
    x_tt = chk.upload(x, device, dtype)
    out = chk.call(aten_unary_op, x_tt, op=op)
    chk.check(out, x, op=op, dtype=dtype, x_tt=x_tt)
    again = chk.call(aten_unary_op, x_tt, op=op)
    chk.check(again, x, op=op, dtype=dtype, x_tt=x_tt)
    assert again.buffer_address() != out.buffer_address(), "every call allocates its own output"
    chk.assert_untouched(x_tt, x, dtype)


# ---- memory: the input in DRAM or L1, the output in memory_config's buffer type (DRAM when absent or None)

MEMORY = [
    pytest.param(DRAM, _ABSENT, id="dram_in-absent_out"),
    pytest.param(L1, _ABSENT, id="l1_in-absent_out"),
    pytest.param(DRAM, None, id="dram_in-none_out"),
    pytest.param(DRAM, DRAM, id="dram_in-dram_out"),
    pytest.param(DRAM, L1, id="dram_in-l1_out"),
    pytest.param(L1, DRAM, id="l1_in-dram_out"),
    pytest.param(L1, L1, id="l1_in-l1_out"),
]


@pytest.mark.parametrize("mem_in, mem_out", MEMORY)
def test_memory_config(aten_unary_op, device, mem_in, mem_out):
    shape, op, dtype = (2, 40, 96), "abs", BF16  # non_aligned; abs is exact
    x = chk.make_x(shape, op, dtype, seed=7)
    x_tt = chk.upload(x, device, dtype, mem_in)
    assert x_tt.memory_config().buffer_type == mem_in.buffer_type
    out = chk.call(aten_unary_op, x_tt, **_kwargs(op, mem_out))
    chk.check(out, x, op=op, dtype=dtype, memory_config=None if mem_out is _ABSENT else mem_out, x_tt=x_tt)
    chk.assert_untouched(x_tt, x, dtype)


# ---- output and memory effects: a new tensor of x's spec; x (values and poisoned padding) untouched


@pytest.mark.parametrize(
    "shape, op, dtype",
    [
        pytest.param((2, 64, 96), "exp", BF16, id="aligned-bf16-exp"),
        pytest.param((3, 50, 70), "neg", F32, id="nonaligned-f32-neg"),
        pytest.param((40, 33), "square", I32, id="nonaligned-i32-square"),
    ],
)
def test_output_is_new_and_x_is_untouched(aten_unary_op, device, shape, op, dtype):
    x = chk.make_x(shape, op, dtype, seed=11)
    x_tt = chk.upload(x, device, dtype)
    out = chk.call(aten_unary_op, x_tt, op=op)
    assert out.dtype == x_tt.dtype and out.layout == ttnn.TILE_LAYOUT
    assert list(out.shape) == list(x_tt.shape)
    chk.check(out, x, op=op, dtype=dtype, x_tt=x_tt)
    chk.assert_untouched(x_tt, x, dtype)
    # The output owns its buffer: freeing x leaves it readable and unchanged.
    expected = ttnn.to_torch(out)
    ttnn.deallocate(x_tt)
    assert torch.equal(ttnn.to_torch(out), expected)


# ---- an output consumed by the next call: its zero padding is the next call's input padding


@pytest.mark.parametrize(
    "shape, dtype",
    [
        pytest.param((1, 16, 1, 64), BF16, id="decode_nonaligned-bf16"),
        pytest.param((2, 64, 96), F32, id="aligned-f32"),
    ],
)
def test_output_feeds_the_next_call(aten_unary_op, device, shape, dtype):
    # neg is exact and silu's golden inputs (N(0, 9)) are symmetric, so silu(neg(x)) is checked as torch's silu of -x.
    x = chk.make_x(shape, "silu", dtype, seed=21)
    x_tt = chk.upload(x, device, dtype)
    y = chk.call(aten_unary_op, x_tt, op="neg")
    z = chk.call(aten_unary_op, y, op="silu")
    chk.check(y, x, op="neg", dtype=dtype, x_tt=x_tt)
    chk.check(z, -x, op="silu", dtype=dtype, x_tt=y)


# ---- refusals (validate rows 1-7): each before any dispatch, with the source's exception type


def _x(device, shape=(32, 64), dtype=BF16, memory_config=None, op="exp"):
    return chk.upload(chk.make_x(shape, op, dtype), device, dtype, memory_config)


def _refused(entry):
    assert entry.last_dispatches == 0, "a refused call must not dispatch"


@pytest.mark.parametrize("op", ["softplus", "Exp", "tanh_gelu", "gelu_erf", ""])
def test_unknown_op_name_is_a_value_error(aten_unary_op, device, expect_error, op):
    x_tt = _x(device)
    with expect_error(ValueError, re.escape(op) if op else "op"):
        aten_unary_op(x_tt, op=op)
    _refused(aten_unary_op)


@pytest.mark.parametrize("op", [None, 3], ids=["none", "int"])
def test_non_string_op_is_refused(aten_unary_op, device, expect_error, op):
    # The source raises ValueError; a typed native binding rejects the argument as TypeError. Neither is
    # NotImplementedError, which torch-tt on ttnn reads as "not supported yet" and falls back on.
    x_tt = _x(device)
    with expect_error((ValueError, TypeError), "op"):
        aten_unary_op(x_tt, op=op)
    _refused(aten_unary_op)


@pytest.mark.parametrize("op", chk.FLOAT_ONLY_OPS)
def test_int32_with_a_float_only_op_is_a_value_error(aten_unary_op, device, expect_error, op):
    x_tt = _x(device, dtype=I32, op="neg")
    with expect_error(ValueError, "int32"):
        aten_unary_op(x_tt, op=op)
    _refused(aten_unary_op)


@pytest.mark.parametrize("dtype", [ttnn.bfloat8_b, ttnn.uint32], ids=["bfloat8_b", "uint32"])
def test_another_dtype_is_a_value_error(aten_unary_op, device, expect_error, dtype):
    if dtype == ttnn.bfloat8_b:
        host = torch.randn((32, 64), dtype=torch.float32)
    else:
        host = torch.randint(0, 1000, (32, 64), dtype=torch.int32)
    x_tt = ttnn.from_torch(host, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)
    with expect_error(ValueError, "dtype"):
        aten_unary_op(x_tt, op="neg")
    _refused(aten_unary_op)


def test_a_host_x_is_a_value_error(aten_unary_op, expect_error):
    x = chk.make_x((32, 64), "exp", BF16)
    x_host = ttnn.from_torch(x, dtype=BF16, layout=ttnn.TILE_LAYOUT)
    with expect_error(ValueError, "device"):
        aten_unary_op(x_host, op="exp")
    _refused(aten_unary_op)


def _height_sharded(shape):
    return ttnn.create_sharded_memory_config(
        shape=(32, shape[-1]),
        core_grid=ttnn.CoreGrid(y=1, x=shape[-2] // 32),
        strategy=ttnn.ShardStrategy.HEIGHT,
        use_height_and_width_as_shard_shape=True,
    )


def test_a_sharded_x_is_a_value_error(aten_unary_op, device, expect_error):
    shape = (128, 64)
    x = chk.make_x(shape, "relu", BF16)
    x_tt = ttnn.from_torch(x, dtype=BF16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=_height_sharded(shape))
    assert x_tt.memory_config().is_sharded()
    with expect_error(ValueError, "(?i)shard"):
        aten_unary_op(x_tt, op="relu")
    _refused(aten_unary_op)


def test_a_sharded_output_memory_config_is_a_value_error(aten_unary_op, device, expect_error):
    shape = (128, 64)
    x_tt = _x(device, shape=shape, op="relu")
    with expect_error(ValueError, "(?i)shard"):
        aten_unary_op(x_tt, op="relu", memory_config=_height_sharded(shape))
    _refused(aten_unary_op)


def test_a_16x32_tile_is_a_value_error(aten_unary_op, device, expect_error):
    x = chk.make_x((32, 64), "exp", BF16)
    x_tt = ttnn.from_torch(x, dtype=BF16, layout=ttnn.TILE_LAYOUT, device=device, tile=ttnn.Tile([16, 32]))
    assert list(x_tt.tile.tile_shape) == [16, 32]
    with expect_error(ValueError, "(?i)tile"):
        aten_unary_op(x_tt, op="exp")
    _refused(aten_unary_op)


def test_a_non_default_tile_padding_is_a_value_error(aten_unary_op, device, expect_error):
    # A (32, 64) view of a (64, 64) buffer: its padded shape (64, 64) is not the default padding (32, 64) of its shape.
    base = _x(device, shape=(64, 64))
    x_tt = ttnn.reshape(base, ttnn.Shape([32, 64]), ttnn.Shape([64, 64]))
    assert list(x_tt.shape) == [32, 64] and list(x_tt.padded_shape) == [64, 64]
    with expect_error(ValueError, "(?i)padd"):
        aten_unary_op(x_tt, op="exp")
    _refused(aten_unary_op)


@pytest.mark.parametrize("dtype", [BF16, F32], ids=["bf16", "f32"])
def test_row_major_is_a_support_refusal(aten_unary_op, device, expect_error, dtype):
    # Not a contract error: ROW_MAJOR is outside SUPPORTED["layout"], refused as UnsupportedAxisValue, a
    # NotImplementedError (torch-tt on ttnn falls back on it).
    x = chk.make_x((32, 64), "exp", dtype)
    x_rm = ttnn.from_torch(x, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    with expect_error(NotImplementedError, "(?i)layout"):
        aten_unary_op(x_rm, op="exp")
    _refused(aten_unary_op)


# ---- program cache: sequences measured around the call only, from an empty cache

FRESH = [
    pytest.param((2, 3, 64, 512), "exp", BF16, id="aligned_multicore-bf16-exp"),
    pytest.param((1, 128, 16, 1), "rsqrt", F32, id="nonaligned_column-f32-rsqrt"),
    pytest.param((3, 50, 70), "square", I32, id="nonaligned-i32-square"),
]


@pytest.mark.parametrize("shape, op, dtype", FRESH)
def test_cache_hits_on_fresh_buffers_and_data(aten_unary_op, device, shape, op, dtype):
    # A -> new A -> new A. The program depends on op, dtype, layout and shape only; buffer addresses are per-call
    # runtime values. Every call gets a new input (new data, kept alive so no address is reused) and allocates a new
    # output: the first call misses (one program), the others hit and must read their own input and write their own
    # output. Outputs are read back only after the last call, so a hit writing an earlier call's buffer shows too.
    chk.fresh_program_cache(device)
    xs, x_tts, outs = [], [], []
    for i in range(3):
        x = chk.make_x(shape, op, dtype, seed=100 + i)
        x_tt = chk.upload(x, device, dtype)
        out, added = chk.call_counted(device, aten_unary_op, x_tt, op=op)
        assert added == (1 if i == 0 else 0), f"call {i} added {added} program-cache entries"
        xs.append(x)
        x_tts.append(x_tt)
        outs.append(out)
    assert not torch.equal(xs[0], xs[1]) and not torch.equal(xs[1], xs[2])
    addresses = [t.buffer_address() for t in x_tts + outs]
    assert len(set(addresses)) == len(addresses), f"live buffers share addresses: {addresses}"
    for x, x_tt, out in zip(xs, x_tts, outs):
        chk.check(out, x, op=op, dtype=dtype, x_tt=x_tt)


# (A, the one field B changes, whether B must be a new program). A and B are each checked on every call.
TRANSITIONS = [
    # op selects the compute kernel's SFPU function at compile time: a new program.
    pytest.param({"shape": (64, 128), "op": "exp", "dtype": BF16}, {"op": "sigmoid"}, True, id="op"),
    # dtype sets the data format of every circular buffer: a new program.
    pytest.param({"shape": (64, 128), "op": "abs", "dtype": BF16}, {"dtype": F32}, True, id="dtype_bf16_f32"),
    pytest.param({"shape": (64, 128), "op": "neg", "dtype": F32}, {"dtype": I32}, True, id="dtype_f32_i32"),
    # non_aligned adds edge-tile handling; the source may or may not key on it. The return to A must hit.
    pytest.param({"shape": (64, 128), "op": "relu", "dtype": BF16}, {"shape": (64, 120)}, False, id="alignment"),
    # the tile count changes the work split. The return to A must hit.
    pytest.param({"shape": (64, 128), "op": "square", "dtype": F32}, {"shape": (4, 256, 512)}, False, id="shape"),
    # buffer types of the output and of x.
    pytest.param({"shape": (64, 128), "op": "tanh", "dtype": BF16}, {"mem_out": L1}, False, id="output_buffer"),
    pytest.param({"shape": (64, 128), "op": "cos", "dtype": F32}, {"mem_in": L1}, False, id="input_buffer"),
]


@pytest.mark.parametrize("a, change, b_is_new", TRANSITIONS)
def test_cache_a_b_a(aten_unary_op, device, a, change, b_is_new):
    b = {**a, **change}
    chk.fresh_program_cache(device)
    live = []

    def run(cfg, seed):
        cfg = {"mem_in": None, "mem_out": _ABSENT, **cfg}
        x = chk.make_x(cfg["shape"], cfg["op"], cfg["dtype"], seed=seed)
        x_tt = chk.upload(x, device, cfg["dtype"], cfg["mem_in"])
        out, added = chk.call_counted(device, aten_unary_op, x_tt, **_kwargs(cfg["op"], cfg["mem_out"]))
        mem_out = None if cfg["mem_out"] is _ABSENT else cfg["mem_out"]
        chk.check(out, x, op=cfg["op"], dtype=cfg["dtype"], memory_config=mem_out, x_tt=x_tt)
        live.append((x_tt, out))
        return added

    assert run(a, 1) == 1, "the first call must build one program"
    added = run(b, 2)
    if b_is_new:
        assert added == 1, f"changing {list(change)} must build a new program, added {added}"
    else:
        assert added in (0, 1), f"changing {list(change)} added {added} programs"
    assert run(a, 3) == 0, "returning to A must reuse its program"
    assert run(b, 4) == 0, "returning to B must reuse its program"


def test_cache_valid_invalid_valid(aten_unary_op, device, expect_error):
    # A warmed call still rejects invalid input, builds nothing for it, and the next valid call hits and is correct.
    shape, op, dtype = (96, 64), "silu", BF16
    chk.fresh_program_cache(device)
    x = chk.make_x(shape, op, dtype, seed=5)
    x_tt = chk.upload(x, device, dtype)
    out, added = chk.call_counted(device, aten_unary_op, x_tt, op=op)
    assert added == 1
    before = device.num_program_cache_entries()
    with expect_error(ValueError, "softplus"):
        aten_unary_op(x_tt, op="softplus")
    _refused(aten_unary_op)
    with expect_error(ValueError, "int32"):
        aten_unary_op(_x(device, shape=shape, dtype=I32, op="neg"), op=op)
    _refused(aten_unary_op)
    with expect_error(ValueError, "(?i)shard"):
        aten_unary_op(x_tt, op=op, memory_config=_height_sharded(shape))
    _refused(aten_unary_op)
    assert device.num_program_cache_entries() == before, "a refused call must not build a program"
    x2 = chk.make_x(shape, op, dtype, seed=6)
    x2_tt = chk.upload(x2, device, dtype)
    out2, added = chk.call_counted(device, aten_unary_op, x2_tt, op=op)
    assert added == 0, "the valid call after the refusals must hit"
    chk.check(out, x, op=op, dtype=dtype, x_tt=x_tt)
    chk.check(out2, x2, op=op, dtype=dtype, x_tt=x2_tt)
