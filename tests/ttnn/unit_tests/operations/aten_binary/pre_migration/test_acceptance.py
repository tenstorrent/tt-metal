# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Pre-migration acceptance suite for ``ttnn.operations.aten_binary:aten_binary``.

Every test calls the operation through the ``aten_binary_op`` fixture. The same file runs before the port
(``source``: the Python ``ttnn.generic_op`` route) and after it (``native``: the registered C++ op that the
public path then aliases).

Contract under test (from ``ttnn/ttnn/operations/aten_binary/aten_binary.py`` and its op_requirements.md):
    aten_binary(a, b, *, op, alpha=1, memory_config=None) -> ttnn.Tensor
    op "add": a + alpha*b, "sub": a - alpha*b, "mul": a*b, "div": a/b (true division), with torch's CPU results:
    bfloat16 = float32 compute rounded to nearest even, float32 = IEEE (div within one ULP), int32 = exact with
    two's-complement wraparound (no int32 div).
    a: a device ttnn.Tensor of rank >= 1, TILE layout with 32x32 tiles, interleaved (DRAM or L1), dtype bfloat16,
       float32 or int32.
    b: a ttnn.Tensor of a's dtype, layout and device, right-aligned broadcastable to a.shape (rank <= a's, every dim
       equal or 1, at most 4 merged leading broadcast groups), or a Python number (int32: integral, in int32 range;
       floats: representable as a double).
    alpha: add/sub only. int32: integral, in [-2^31, 2^31), and sub refuses -2^31. Floats: a finite alpha beyond
       the dtype's largest value is refused (inf and nan pass), as torch does.
    Output: one new tensor of a's shape and dtype, TILE, interleaved in ``memory_config`` (default DRAM, whatever
       a's placement). Inputs are never written.
    Errors: contract errors raise ValueError; support refusals (dtype or layout outside SUPPORTED, a sharded a, b or
       output, a tile other than 32x32, more than 4 merged leading broadcast groups) raise NotImplementedError
       (``UnsupportedAxisValue``). A wrong Python type of a or b may raise TypeError on the native route (its
       binding rejects it before the op runs).
    Program: one device program per call (source: exactly one ``ttnn.generic_op`` dispatch). Program-defining: op,
       dtype, shapes (core split), broadcast regime, tensor vs Python-number b, alpha == 1 vs alpha != 1, the output
       buffer type. Runtime values (a cache hit): buffer addresses, the Python-number b, the alpha value.

Test map: ``test_planner_branch`` (one case per regime x dtype x alpha variant, each a cold miss then two hits on
fresh buffers and data), ``test_program_defining_field_switch`` (A -> B -> A -> B), ``test_runtime_value_changes``
(scalar a -> b -> c), ``test_input_aliasing`` (separate <-> shared inputs), ``test_refusal_after_warm_call``
(valid -> invalid -> valid), ``test_refusals`` (every raise of the source), ``test_memory_configs``,
``test_defaults_spelled_out``, the IEEE / overflow / wraparound numerics and ``test_output_feeds_the_next_call``.
``test_golden_cut.py`` holds the golden coverage cut through this file's ``aten_binary_op`` fixture.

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

SOURCE_ENTRY = "ttnn.operations.aten_binary:aten_binary"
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
        if name.startswith("ttnn.operations.aten_binary") or name.startswith("ttnn._ttnn.operations.generic"):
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
                raise AssertionError("native aten_binary must not fall back to ttnn.generic_op")

            return raise_

        self.last_dispatches = 0
        with _patched_generic_op(forbid):
            return self.fn(*args, **kwargs)


_SESSION = {"calls": 0}


@pytest.fixture
def aten_binary_op():
    mode, spec = _selection()
    module, fn = _resolve(spec)
    if mode == "native" and not getattr(fn, "is_cpp_operation", False):
        raise pytest.UsageError(f"native entry {spec} is not a registered C++ operation (is_cpp_operation unset)")
    entry = _Entry(mode, spec, module, fn)
    yield entry
    _SESSION["calls"] += entry.calls
    logger.info(
        f"aten_binary acceptance: mode={mode} entry={spec} module={getattr(module, '__file__', module.__name__)} "
        f"calls={entry.calls} generic_dispatches={entry.generic_dispatches} session_calls={_SESSION['calls']}"
    )


# --------------------------------------------------------------------------- cases (written by the test writer)

import torch  # noqa: E402

from eval.golden_tests.aten_binary.helpers import DIV_TOLERANCES, TOLERANCES  # noqa: E402
from eval.metrics import check_output  # noqa: E402

OPS = ("add", "sub", "mul", "div")
TILE = ttnn.TILE_LAYOUT
DRAM = ttnn.DRAM_MEMORY_CONFIG
L1 = ttnn.L1_MEMORY_CONFIG
BF16, FP32, INT32 = ttnn.bfloat16, ttnn.float32, ttnn.int32
_TORCH_DTYPE = {BF16: torch.bfloat16, FP32: torch.float32, INT32: torch.int32}
INF, NAN = float("inf"), float("nan")


# --------------------------------------------------------------------------- helpers


def _expected_dispatches(entry):
    """The source is one program dispatched once through ttnn.generic_op; the native route dispatches none."""
    return 1 if entry.mode == "source" else 0


def _data(shape, dtype, seed, *, divisor=False):
    """Seeded operand data. Floats: normal; a divisor keeps |b| >= 0.25. int32: [-1000, 1000), so products never wrap
    unless a test means them to."""
    g = torch.Generator().manual_seed(seed)
    if dtype == INT32:
        return torch.randint(-1000, 1000, shape, generator=g, dtype=torch.int32)
    x = torch.randn(shape, generator=g)
    if divisor:
        x = torch.where(x >= 0, x + 0.25, x - 0.25)
    return x.to(_TORCH_DTYPE[dtype])


def _dev(x, device, dtype, *, memory_config=DRAM, layout=TILE, tile=None):
    return ttnn.from_torch(x, dtype=dtype, layout=layout, device=device, memory_config=memory_config, tile=tile)


def _operands(device, a_shape, b_spec, dtype, op, seed, *, a_mem=DRAM, b_mem=DRAM):
    """(a, b, ta, tb): torch operands and what the op receives. A tuple ``b_spec`` is b's shape; anything else is the
    Python-number b itself."""
    a = _data(a_shape, dtype, seed)
    ta = _dev(a, device, dtype, memory_config=a_mem)
    if isinstance(b_spec, tuple):
        b = _data(b_spec, dtype, seed + 1, divisor=op == "div")
        return a, b, ta, _dev(b, device, dtype, memory_config=b_mem)
    return a, b_spec, ta, b_spec


def _reference(a, b, op, alpha=1):
    """torch's result in the inputs' dtype. int32 is computed in int64 and wrapped (two's complement), so the
    reference never depends on C++ signed overflow."""
    if a.dtype == torch.int32:
        a64 = a.to(torch.int64)
        b64 = b.to(torch.int64) if isinstance(b, torch.Tensor) else int(b)
        r = {"add": lambda: a64 + int(alpha) * b64, "sub": lambda: a64 - int(alpha) * b64, "mul": lambda: a64 * b64}
        return (torch.remainder(r[op]() + 2**31, 2**32) - 2**31).to(torch.int32)
    if op in ("add", "sub"):
        return getattr(torch, op)(a, b, alpha=alpha)
    return getattr(torch, op)(a, b)


def _kwargs(op, alpha=1, memory_config=None):
    """The call's keywords; the defaults (alpha=1, memory_config=None) are left out."""
    kw = {"op": op}
    if alpha != 1:
        kw["alpha"] = alpha
    if memory_config is not None:
        kw["memory_config"] = memory_config
    return kw


def _check_placement(out, expected_shape, dtype, memory_config=DRAM):
    assert isinstance(out, ttnn.Tensor), f"expected one ttnn.Tensor, got {type(out).__name__}"
    assert ttnn.is_tensor_storage_on_device(out), "the output must be a device tensor"
    assert list(out.shape) == list(expected_shape), f"shape {list(out.shape)} != {list(expected_shape)}"
    assert out.dtype == dtype, f"dtype {out.dtype} != {dtype}"
    assert out.layout == TILE, f"layout {out.layout} != TILE"
    assert tuple(out.tile.tile_shape) == (32, 32), f"tile {out.tile.tile_shape} != 32x32"
    mc = out.memory_config()
    assert mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED, f"output memory layout {mc.memory_layout}"
    assert mc.buffer_type == memory_config.buffer_type, f"output buffer type {mc.buffer_type}"


def _check(out, expected, *, dtype, op, memory_config=DRAM):
    """Placement, then values against the independent torch reference with the golden suite's own tolerances
    (helpers.TOLERANCES / DIV_TOLERANCES: bf16 99 % bit-exact and all within one ULP, fp32 within one ULP at p99,
    int32 exact)."""
    _check_placement(out, expected.shape, dtype, memory_config)
    if dtype == INT32:
        got = ttnn.to_torch(out)
        mismatches = int((got != expected).sum())
        assert torch.equal(got, expected), f"int32 differs from torch in {mismatches} elements"
        return
    tol = (DIV_TOLERANCES if op == "div" else TOLERANCES)[dtype]
    check_output(out, expected, shape=list(expected.shape), dtype=dtype, expected_layout=TILE, tolerance=tol)


def _check_exact_specials(out, expected, what):
    """IEEE specials: the same NaN positions, every other element equal (inf included; -0 == +0)."""
    got = ttnn.to_torch(out).to(expected.dtype)
    nan_got, nan_exp = torch.isnan(got), torch.isnan(expected)
    assert torch.equal(nan_got, nan_exp), f"{what}: NaN pattern differs: got {got.flatten()[:8].tolist()}"
    keep = ~nan_exp
    assert torch.equal(got[keep], expected[keep]), f"{what}: {got[keep][:8].tolist()} != {expected[keep][:8].tolist()}"


def _assert_unchanged(t, original, what):
    got = ttnn.to_torch(t)
    assert torch.equal(got.to(original.dtype), original), f"the op changed its input {what}"


# --------------------------------------------------------------------------- planner branches


# (a_shape, b, op, dtype, alpha). A tuple b is b's shape; anything else is a Python-number b. The regime names follow
# op_design.md's shape-only selection: stream_none (b's padded shape == a's), stream_bcast_index (only leading dims
# broadcast, or a's H / W is 1), the intra-tile ROW / COL / SCALAR broadcasts, scalar_arg (a Python number).
PLANNER_BRANCHES = [
    # stream_none
    pytest.param((1, 1, 64, 128), (1, 1, 64, 128), "add", FP32, 1, id="none-fp32-add-8t"),
    pytest.param((1, 15, 1024), (1, 15, 1024), "mul", BF16, 1, id="none-bf16-mul-h15-row-trimmed"),
    pytest.param((1, 1, 1024, 1056), (1, 1, 1024, 1056), "add", BF16, 1, id="none-bf16-add-1056t-multiblock"),
    pytest.param((2, 3, 64, 96), (2, 3, 64, 96), "sub", INT32, 1, id="none-int32-sub"),
    pytest.param((100,), (100,), "div", FP32, 1, id="none-fp32-div-rank1"),
    pytest.param((2, 3, 4, 32, 64), (2, 3, 4, 32, 64), "sub", BF16, 1, id="none-bf16-sub-rank5"),
    pytest.param((1, 7, 33), (1, 7, 33), "div", BF16, 1, id="none-bf16-div-unaligned-hw"),
    pytest.param((1, 64, 128), (64, 128), "mul", FP32, 1, id="none-fp32-mul-b-lower-rank"),
    pytest.param((1, 32), (1, 32), "mul", INT32, 1, id="none-int32-mul-1tile-1core"),
    # stream_bcast_index
    pytest.param((2, 8, 64, 128), (1, 8, 64, 128), "mul", BF16, 1, id="index-bf16-mul-lead"),
    pytest.param((1, 16, 1, 128), (1, 1, 1, 128), "mul", BF16, 1, id="index-bf16-mul-decode-h1"),
    pytest.param((6, 5, 4, 32, 64), (6, 1, 4, 32, 64), "add", FP32, 1, id="index-fp32-add-3-lead-groups"),
    pytest.param((4, 3, 4, 3, 32, 96), (1, 3, 1, 3, 32, 96), "mul", INT32, 1, id="index-int32-mul-4-lead-groups"),
    pytest.param((3, 40, 50), (40, 50), "div", FP32, 1, id="index-fp32-div-unaligned-lower-rank"),
    # stream_bcast_expanded ROW
    pytest.param((1, 32, 1024), (1024,), "add", BF16, 1, id="row-bf16-add-bias"),
    pytest.param((2, 64, 64), (1, 1, 64), "sub", FP32, 1, id="row-fp32-sub-2-tile-rows"),
    pytest.param((3, 40, 50), (50,), "add", INT32, 1, id="row-int32-add-unaligned"),
    pytest.param((1, 1, 15, 1024), (1, 1, 1, 1024), "div", BF16, 1, id="row-bf16-div-h15-row-trimmed"),
    # stream_bcast_expanded COL
    pytest.param((2, 8, 64, 128), (1, 8, 64, 1), "mul", BF16, 1, id="col-bf16-mul-golden"),
    pytest.param((3, 40, 50), (3, 40, 1), "div", FP32, 1, id="col-fp32-div-unaligned"),
    pytest.param((1, 128, 96), (1, 128, 1), "sub", INT32, 1, id="col-int32-sub"),
    pytest.param((1, 1, 1024), (1, 1, 1), "mul", BF16, 1, id="col-bf16-mul-h1-one-element"),
    pytest.param((1, 1, 1, 128), (1,), "sub", FP32, 1, id="col-fp32-sub-h1-one-element-rank1-b"),
    # stream_bcast_expanded SCALAR
    pytest.param((2, 64, 96), (1,), "add", BF16, 1, id="scalar-tensor-bf16-add"),
    pytest.param((2, 3, 64, 64), (2, 1, 1, 1), "mul", FP32, 1, id="scalar-tensor-fp32-mul-per-image"),
    pytest.param((3, 40, 50), (1, 1, 1), "mul", INT32, 1, id="scalar-tensor-int32-mul-unaligned"),
    pytest.param((2, 64, 96), (1, 1, 1), "div", BF16, 1, id="scalar-tensor-bf16-div"),
    # scalar_arg (Python number)
    pytest.param((4, 64, 64), 0.08838834764831845, "mul", BF16, 1, id="python-bf16-mul-scale"),
    pytest.param((1, 15, 1024), 0.1, "add", BF16, 1, id="python-bf16-add-rounded-to-bf16"),
    pytest.param((2, 40, 50), 3.0, "div", FP32, 1, id="python-fp32-div-unaligned"),
    pytest.param((1, 32), 1, "add", INT32, 1, id="python-int32-add-1tile"),
    pytest.param((2, 64, 64), -3, "mul", INT32, 1, id="python-int32-mul"),
    pytest.param((1, 64, 64), 3, "sub", FP32, 1, id="python-int-b-on-fp32-sub"),
    pytest.param((1, 1, 1024, 1056), -1.5, "mul", BF16, 1, id="python-bf16-mul-1056t-multiblock"),
    # alpha != 1 (the alpha chain)
    pytest.param((1, 15, 1024), (1, 15, 1024), "add", FP32, 2.5, id="alpha-fp32-add-tensor"),
    pytest.param((1, 64, 128), (1, 64, 128), "sub", BF16, 0.1, id="alpha-bf16-sub-tensor-alpha-rounded"),
    pytest.param((2, 64, 64), (2, 64, 64), "add", INT32, 3, id="alpha-int32-add-tensor"),
    pytest.param((2, 8, 64, 128), (1, 8, 64, 1), "add", BF16, 2, id="alpha-bf16-add-col"),
    pytest.param((1, 32, 1024), (1024,), "sub", FP32, -0.5, id="alpha-fp32-sub-row"),
    pytest.param((2, 64, 96), (1,), "add", INT32, -4, id="alpha-int32-add-scalar-tensor"),
    pytest.param((1, 64, 64), 5, "sub", INT32, -7, id="alpha-int32-sub-python"),
    pytest.param((1, 64, 64), 3.0, "add", FP32, 0.5, id="alpha-fp32-add-python"),
    pytest.param((1, 64, 64), 0.1, "sub", BF16, 3, id="alpha-bf16-sub-python"),
    pytest.param((1, 64, 64), (1, 64, 64), "add", INT32, -(2**31), id="alpha-int32-add-min-accepted"),
    pytest.param((1, 64, 64), (1, 64, 64), "sub", INT32, 2**31 - 1, id="alpha-int32-sub-max-accepted"),
]


@pytest.mark.parametrize(("a_shape", "b_spec", "op", "dtype", "alpha"), PLANNER_BRANCHES)
def test_planner_branch(aten_binary_op, device, program_cache, a_shape, b_spec, op, dtype, alpha):
    # A -> new A -> new A. One program per configuration: the cold call compiles it (one entry; the output
    # allocation launches no program), and two more calls on fresh live buffers with new data reuse it. A stale
    # address or a stale runtime value would read the previous call's data and miss the reference.
    live = []
    for step in range(3):
        a, b, ta, tb = _operands(device, a_shape, b_spec, dtype, op, seed=1000 + 10 * step)
        expected = _reference(a, b, op, alpha)
        out, new = program_cache.delta(aten_binary_op, ta, tb, **_kwargs(op, alpha))
        assert new == (1 if step == 0 else 0), f"call {step}: {new} new program cache entries"
        assert aten_binary_op.last_dispatches == _expected_dispatches(aten_binary_op)
        _check(out, expected, dtype=dtype, op=op)
        _assert_unchanged(ta, a, "a")
        if isinstance(tb, ttnn.Tensor):
            _assert_unchanged(tb, b, "b")
        live.append([t for t in (ta, tb, out) if isinstance(t, ttnn.Tensor)])
    addresses = [t.buffer_address() for group in live for t in group]
    assert len(set(addresses)) == len(addresses), "live buffers share an address: the hits are not on fresh buffers"


# --------------------------------------------------------------------------- program-defining fields


def _call_spec(a_shape=(1, 1, 64, 128), b_spec=(1, 1, 64, 128), op="add", dtype=BF16, alpha=1, out_mem=None):
    return {"a_shape": a_shape, "b_spec": b_spec, "op": op, "dtype": dtype, "alpha": alpha, "out_mem": out_mem}


# Each B differs from A in one field that selects a different program: the op (compute chain), the dtype (CB formats
# and chain), the tile count (core split), the broadcast regime (reader b source and unpack broadcast), a Python
# number for a tensor b (no b buffer), alpha != 1 (the alpha chain), the output buffer type (its accessor).
TRANSITIONS = [
    pytest.param(_call_spec(op="add"), _call_spec(op="mul"), id="op-add-mul"),
    pytest.param(_call_spec(op="sub"), _call_spec(op="div"), id="op-sub-div"),
    pytest.param(_call_spec(dtype=BF16), _call_spec(dtype=FP32), id="dtype-bf16-fp32"),
    pytest.param(_call_spec(dtype=FP32, op="mul"), _call_spec(dtype=INT32, op="mul"), id="dtype-fp32-int32"),
    pytest.param(_call_spec(), _call_spec(a_shape=(1, 3, 64, 128), b_spec=(1, 3, 64, 128)), id="shape-8t-24t"),
    pytest.param(_call_spec(), _call_spec(b_spec=(1, 1, 64, 1)), id="broadcast-none-col"),
    pytest.param(_call_spec(b_spec=(1, 1, 1, 128)), _call_spec(b_spec=(1,)), id="broadcast-row-scalar"),
    pytest.param(_call_spec(), _call_spec(b_spec=1.5), id="b-tensor-python-number"),
    pytest.param(_call_spec(), _call_spec(alpha=2), id="alpha-1-to-2"),
    pytest.param(_call_spec(), _call_spec(out_mem=L1), id="output-dram-l1"),
]


@pytest.mark.parametrize(("first", "second"), TRANSITIONS)
def test_program_defining_field_switch(aten_binary_op, device, program_cache, first, second):
    # A -> B -> A -> B: B misses once, then both programs are reused, and every output follows its own call.
    live = []
    for step, (spec, expect_new) in enumerate([(first, 1), (second, 1), (first, 0), (second, 0)]):
        a, b, ta, tb = _operands(device, spec["a_shape"], spec["b_spec"], spec["dtype"], spec["op"], seed=50 + step)
        expected = _reference(a, b, spec["op"], spec["alpha"])
        kwargs = _kwargs(spec["op"], spec["alpha"], spec["out_mem"])
        out, new = program_cache.delta(aten_binary_op, ta, tb, **kwargs)
        assert new == expect_new, f"call {step} ({kwargs}): {new} new program cache entries, expected {expect_new}"
        _check(out, expected, dtype=spec["dtype"], op=spec["op"], memory_config=spec["out_mem"] or DRAM)
        live.append((ta, tb, out))


# --------------------------------------------------------------------------- runtime values


# (a_shape, dtype, op, field, values). The Python-number b and alpha travel as runtime words (op_design.md "Scalar /
# alpha transport"): changing them reuses the program, and every output must follow the current value.
RUNTIME_VALUES = [
    pytest.param((4, 64, 64), BF16, "mul", "b", [0.08838834764831845, -3.5, 1024.0], id="python-b-bf16-mul"),
    pytest.param((1, 15, 1024), BF16, "add", "b", [0.1, -2.7, 1e-3], id="python-b-bf16-add"),
    pytest.param((2, 40, 50), FP32, "div", "b", [3.0, -0.125, 7.0], id="python-b-fp32-div"),
    pytest.param((1, 64, 64), INT32, "add", "b", [1, -123456, 2**31 - 1], id="python-b-int32-add-wraps"),
    pytest.param((1, 15, 1024), FP32, "add", "alpha", [2.5, -0.75, 3.0], id="alpha-fp32-add"),
    pytest.param((2, 64, 64), INT32, "sub", "alpha", [2, -9, 65536], id="alpha-int32-sub"),
    pytest.param((1, 64, 128), BF16, "sub", "alpha", [0.1, 3.0, -1.5], id="alpha-bf16-sub"),
]


@pytest.mark.parametrize(("a_shape", "dtype", "op", "field", "values"), RUNTIME_VALUES)
def test_runtime_value_changes(aten_binary_op, device, program_cache, a_shape, dtype, op, field, values):
    live = []
    for step, value in enumerate(values):
        b_spec = value if field == "b" else a_shape
        alpha = value if field == "alpha" else 1
        a, b, ta, tb = _operands(device, a_shape, b_spec, dtype, op, seed=200 + step)
        expected = _reference(a, b, op, alpha)
        out, new = program_cache.delta(aten_binary_op, ta, tb, **_kwargs(op, alpha))
        assert new == (1 if step == 0 else 0), f"{field}={value!r}: {new} new program cache entries"
        _check(out, expected, dtype=dtype, op=op)
        live.append((ta, tb, out))


# --------------------------------------------------------------------------- aliasing


@pytest.mark.parametrize(
    "pattern",
    [
        pytest.param((False, True, False), id="separate-shared-separate"),
        pytest.param((True, False, True), id="shared-separate-shared"),
    ],
)
@pytest.mark.parametrize(("op", "dtype"), [("mul", BF16), ("div", FP32), ("sub", INT32), ("add", BF16)])
def test_input_aliasing(aten_binary_op, device, program_cache, pattern, op, dtype):
    # b may be a itself (x*x, x/x): one buffer read through both operands. Same program as separate inputs (only the
    # b address differs), in both directions; the output is always a buffer of its own.
    shape = (1, 2, 64, 96)
    live = []
    for step, shared in enumerate(pattern):
        a = _data(shape, dtype, 300 + step, divisor=op == "div")
        ta = _dev(a, device, dtype)
        if shared:
            b, tb = a, ta
        else:
            b = _data(shape, dtype, 400 + step, divisor=op == "div")
            tb = _dev(b, device, dtype)
        out, new = program_cache.delta(aten_binary_op, ta, tb, op=op)
        assert new == (1 if step == 0 else 0), f"call {step} (shared={shared}): {new} new program cache entries"
        _check(out, _reference(a, b, op), dtype=dtype, op=op)
        assert out.buffer_address() not in {ta.buffer_address(), tb.buffer_address()}
        _assert_unchanged(ta, a, "a")
        live.append((ta, tb, out))


# --------------------------------------------------------------------------- valid -> invalid -> valid


def test_refusal_after_warm_call(aten_binary_op, device, program_cache, expect_error):
    shape = (1, 1, 64, 128)
    a, b, ta, tb = _operands(device, shape, shape, BF16, "add", seed=11)
    out, new = program_cache.delta(aten_binary_op, ta, tb, op="add")
    assert new == 1
    _check(out, _reference(a, b, "add"), dtype=BF16, op="add")

    # A warmed program never lets an invalid call through: neither a b of the wrong shape nor alpha on mul.
    wrong = _dev(_data((1, 1, 64, 96), BF16, 12), device, BF16)
    before = program_cache.entries()
    with expect_error(ValueError, "not broadcastable"):
        aten_binary_op(ta, wrong, op="add")
    with expect_error(ValueError, "alpha is only defined for add/sub"):
        aten_binary_op(ta, tb, op="mul", alpha=2)
    assert program_cache.entries() == before, "a refused call must not build a program"

    a2, b2, ta2, tb2 = _operands(device, shape, shape, BF16, "add", seed=13)
    out2, new = program_cache.delta(aten_binary_op, ta2, tb2, op="add")
    assert new == 0, "the valid call after the refusals must reuse the warm program"
    _check(out2, _reference(a2, b2, "add"), dtype=BF16, op="add")


# --------------------------------------------------------------------------- refusals

_S = (1, 1, 64, 128)


def _t(device, shape=_S, dtype=BF16, **kw):
    x = _data(shape, BF16 if dtype not in _TORCH_DTYPE else dtype, 7)
    return _dev(x, device, dtype, **kw)


def _sharded(shape):
    return ttnn.create_sharded_memory_config(
        shape, core_grid=ttnn.CoreGrid(y=1, x=2), strategy=ttnn.ShardStrategy.HEIGHT
    )


_CONTRACT = ValueError
_SUPPORT = NotImplementedError  # the base of UnsupportedAxisValue / ExcludedCell
_ARG_TYPE = (ValueError, TypeError)  # source: ValueError; a native binding rejects a wrong Python type with TypeError
_BINDING = "|incompatible function arguments"

# (builder(device) -> (args, kwargs), exception, message regex). Every raise of the source's validate() except
# ExcludedCell (EXCLUSIONS is empty: no cell inside SUPPORTED is refused).
REFUSALS = [
    pytest.param(lambda d: ((_t(d), _t(d)), {"op": "pow"}), _CONTRACT, "op must be one of", id="op-unknown"),
    pytest.param(lambda d: ((_t(d), _t(d)), {"op": "ADD"}), _CONTRACT, "op must be one of", id="op-case-sensitive"),
    pytest.param(
        lambda d: ((torch.ones(_S), _t(d)), {"op": "add"}),
        _ARG_TYPE,
        r"a must be a ttnn\.Tensor" + _BINDING,
        id="a-torch-tensor",
    ),
    pytest.param(
        lambda d: ((2.0, _t(d)), {"op": "add"}), _ARG_TYPE, r"a must be a ttnn\.Tensor" + _BINDING, id="a-number"
    ),
    pytest.param(lambda d: ((_dev(torch.tensor(2.0), d, FP32), 1.0), {"op": "add"}), _CONTRACT, "rank", id="a-rank-0"),
    pytest.param(
        lambda d: ((_t(d), _t(d)), {"op": "mul", "alpha": 2}),
        _CONTRACT,
        "alpha is only defined for add/sub",
        id="alpha-with-mul",
    ),
    pytest.param(
        lambda d: ((_t(d), 2.0), {"op": "div", "alpha": 0.5}),
        _CONTRACT,
        "alpha is only defined for add/sub",
        id="alpha-with-div-python-b",
    ),
    pytest.param(lambda d: ((_t(d), _t(d, dtype=FP32)), {"op": "add"}), _CONTRACT, "dtype", id="b-dtype-mismatch"),
    pytest.param(
        lambda d: ((_t(d), _t(d, layout=ttnn.ROW_MAJOR_LAYOUT)), {"op": "add"}),
        _CONTRACT,
        "layout",
        id="b-layout-mismatch",
    ),
    pytest.param(
        lambda d: ((_t(d), ttnn.from_torch(_data(_S, BF16, 7), dtype=BF16, layout=TILE)), {"op": "add"}),
        _CONTRACT,
        "device",
        id="b-on-host",
    ),
    pytest.param(
        lambda d: ((_t(d, (64, 128)), _t(d, (1, 1, 64, 128))), {"op": "add"}),
        _CONTRACT,
        "rank",
        id="b-rank-exceeds-a",
    ),
    pytest.param(
        lambda d: ((_t(d), _t(d, (1, 1, 64, 96))), {"op": "add"}),
        _CONTRACT,
        "not broadcastable",
        id="b-not-broadcastable-w",
    ),
    pytest.param(
        lambda d: ((_t(d, (2, 3, 32, 32)), _t(d, (3, 1, 32, 32))), {"op": "mul"}),
        _CONTRACT,
        "not broadcastable",
        id="b-not-broadcastable-lead",
    ),
    pytest.param(
        lambda d: ((_t(d, (1, 64, 128)), _t(d, (2, 64, 128))), {"op": "add"}),
        _CONTRACT,
        "not broadcastable",
        id="b-would-broadcast-a",
    ),
    pytest.param(
        lambda d: ((_t(d), "1.0"), {"op": "add"}),
        _ARG_TYPE,
        r"b must be a ttnn\.Tensor or a Python number" + _BINDING,
        id="b-string",
    ),
    pytest.param(
        lambda d: ((_t(d), None), {"op": "add"}),
        _ARG_TYPE,
        r"b must be a ttnn\.Tensor or a Python number" + _BINDING,
        id="b-none",
    ),
    pytest.param(
        lambda d: ((_t(d), 1 + 2j), {"op": "mul"}),
        _ARG_TYPE,
        r"b must be a ttnn\.Tensor or a Python number" + _BINDING,
        id="b-complex",
    ),
    pytest.param(
        lambda d: ((_t(d), torch.ones(_S)), {"op": "add"}),
        _ARG_TYPE,
        r"b must be a ttnn\.Tensor or a Python number" + _BINDING,
        id="b-torch-tensor",
    ),
    pytest.param(
        lambda d: ((_t(d, dtype=INT32), _t(d, dtype=INT32)), {"op": "div"}), _CONTRACT, "int32 div", id="int32-div"
    ),
    pytest.param(lambda d: ((_t(d, dtype=INT32), 2), {"op": "div"}), _CONTRACT, "int32 div", id="int32-div-python-b"),
    pytest.param(
        lambda d: ((_t(d, dtype=INT32), _t(d, dtype=INT32)), {"op": "add", "alpha": 2.5}),
        _CONTRACT,
        "integral alpha",
        id="int32-alpha-fractional",
    ),
    pytest.param(
        lambda d: ((_t(d, dtype=INT32), _t(d, dtype=INT32)), {"op": "add", "alpha": 1.0}),
        _CONTRACT,
        "integral alpha",
        id="int32-alpha-float-one",
    ),
    pytest.param(
        lambda d: ((_t(d, dtype=INT32), _t(d, dtype=INT32)), {"op": "add", "alpha": 2**31}),
        _CONTRACT,
        "outside the int32 range",
        id="int32-alpha-above-range",
    ),
    pytest.param(
        lambda d: ((_t(d, dtype=INT32), _t(d, dtype=INT32)), {"op": "sub", "alpha": -(2**31) - 1}),
        _CONTRACT,
        "outside the int32 range",
        id="int32-alpha-below-range",
    ),
    pytest.param(
        lambda d: ((_t(d, dtype=INT32), _t(d, dtype=INT32)), {"op": "sub", "alpha": -(2**31)}),
        _CONTRACT,
        "overflows",
        id="int32-sub-alpha-min",
    ),
    pytest.param(
        lambda d: ((_t(d, dtype=INT32), 2.5), {"op": "add"}),
        _CONTRACT,
        "integral Python b",
        id="int32-python-b-fractional",
    ),
    pytest.param(
        lambda d: ((_t(d, dtype=INT32), 2**31), {"op": "mul"}),
        _CONTRACT,
        "outside the int32 range",
        id="int32-python-b-above-range",
    ),
    pytest.param(
        lambda d: ((_t(d, dtype=INT32), -(2**31) - 1), {"op": "sub"}),
        _CONTRACT,
        "outside the int32 range",
        id="int32-python-b-below-range",
    ),
    pytest.param(
        lambda d: ((_t(d), 10**400), {"op": "add"}),
        _ARG_TYPE,
        "does not fit a double" + _BINDING,
        id="float-python-b-beyond-double",
    ),
    pytest.param(
        lambda d: ((_t(d), _t(d)), {"op": "add", "alpha": 1e39}), _CONTRACT, "overflows", id="bf16-alpha-overflow"
    ),
    pytest.param(
        lambda d: ((_t(d, dtype=FP32), _t(d, dtype=FP32)), {"op": "sub", "alpha": -3.5e38}),
        _CONTRACT,
        "overflows",
        id="fp32-alpha-overflow",
    ),
    pytest.param(
        lambda d: ((_t(d, dtype=FP32), 2.0), {"op": "add", "alpha": 10**400}),
        _ARG_TYPE,
        "overflows" + _BINDING,
        id="fp32-alpha-int-beyond-double",
    ),
    pytest.param(
        lambda d: ((_t(d, dtype=ttnn.bfloat8_b), _t(d, dtype=ttnn.bfloat8_b)), {"op": "add"}),
        _SUPPORT,
        "dtype",
        id="dtype-bfloat8_b",
    ),
    pytest.param(
        lambda d: ((_t(d, layout=ttnn.ROW_MAJOR_LAYOUT), _t(d, layout=ttnn.ROW_MAJOR_LAYOUT)), {"op": "add"}),
        _SUPPORT,
        "layout",
        id="layout-row-major",
    ),
    pytest.param(
        lambda d: ((_t(d, memory_config=_sharded(_S)), _t(d)), {"op": "add"}), _SUPPORT, "sharded", id="a-sharded"
    ),
    pytest.param(
        lambda d: ((_t(d), _t(d, memory_config=_sharded(_S))), {"op": "mul"}), _SUPPORT, "sharded", id="b-sharded"
    ),
    pytest.param(
        lambda d: ((_t(d), _t(d)), {"op": "add", "memory_config": _sharded(_S)}),
        _SUPPORT,
        "sharded",
        id="output-sharded",
    ),
    pytest.param(
        lambda d: ((_t(d, tile=ttnn.Tile((16, 32))), _t(d, tile=ttnn.Tile((16, 32)))), {"op": "add"}),
        _SUPPORT,
        "32x32",
        id="tile-16x32",
    ),
    pytest.param(
        lambda d: ((_t(d, (2, 2, 2, 2, 2, 32, 32)), _t(d, (1, 2, 1, 2, 1, 32, 32))), {"op": "add"}),
        _SUPPORT,
        "leading broadcast groups",
        id="five-lead-groups",
    ),
]


@pytest.mark.parametrize(("build", "error", "message"), REFUSALS)
def test_refusals(aten_binary_op, device, program_cache, expect_error, build, error, message):
    args, kwargs = build(device)
    before = program_cache.entries()
    with expect_error(error, message):
        aten_binary_op(*args, **kwargs)
    assert aten_binary_op.last_dispatches == 0, "a refused call must not dispatch"
    assert program_cache.entries() == before, "a refused call must not build a program"


# --------------------------------------------------------------------------- memory configs


@pytest.mark.parametrize(
    ("a_mem", "b_mem", "out_mem", "expected_mem"),
    [
        pytest.param(DRAM, DRAM, None, DRAM, id="dram-inputs-default-output"),
        pytest.param(L1, L1, None, DRAM, id="l1-inputs-default-output-is-dram"),
        pytest.param(DRAM, DRAM, L1, L1, id="l1-output"),
        pytest.param(L1, DRAM, L1, L1, id="mixed-inputs-l1-output"),
        pytest.param(DRAM, L1, DRAM, DRAM, id="explicit-dram-output"),
    ],
)
@pytest.mark.parametrize(
    "b_spec",
    [pytest.param((2, 64, 96), id="b-none"), pytest.param((2, 64, 1), id="b-col"), pytest.param(-0.75, id="b-python")],
)
def test_memory_configs(aten_binary_op, device, a_mem, b_mem, out_mem, expected_mem, b_spec):
    a, b, ta, tb = _operands(device, (2, 64, 96), b_spec, BF16, "mul", seed=500, a_mem=a_mem, b_mem=b_mem)
    out = aten_binary_op(ta, tb, **_kwargs("mul", memory_config=out_mem))
    _check(out, _reference(a, b, "mul"), dtype=BF16, op="mul", memory_config=expected_mem)
    _assert_unchanged(ta, a, "a")


def test_defaults_spelled_out(aten_binary_op, device, program_cache):
    # alpha=1 and memory_config=None are the defaults: spelling them out (alpha=1, alpha=1.0, memory_config=None,
    # memory_config=DRAM_MEMORY_CONFIG) is the same call, through the same program.
    shape = (1, 2, 64, 64)
    for step, extra in enumerate([{}, {"alpha": 1}, {"alpha": 1.0}, {"memory_config": None}, {"memory_config": DRAM}]):
        a, b, ta, tb = _operands(device, shape, shape, BF16, "sub", seed=600 + step)
        out, new = program_cache.delta(aten_binary_op, ta, tb, op="sub", **extra)
        assert new == (1 if step == 0 else 0), f"{extra}: {new} new program cache entries"
        _check(out, _reference(a, b, "sub"), dtype=BF16, op="sub")


# --------------------------------------------------------------------------- numerics


def test_float32_ieee_specials(aten_binary_op, device):
    # inf and nan propagate as in IEEE arithmetic; x/0 = +-inf, 0/0 = nan. Every value here is exact in every op.
    a = torch.tensor([[1.0, INF, -INF, NAN, 0.0, -2.0, 0.0, 4.0] * 4], dtype=torch.float32)
    b = torch.tensor([[INF, INF, 1.0, 2.0, 0.0, 0.0, -0.0, 2.0] * 4], dtype=torch.float32)
    for op in OPS:
        out = aten_binary_op(_dev(a, device, FP32), _dev(b, device, FP32), op=op)
        _check_placement(out, a.shape, FP32)
        _check_exact_specials(out, _reference(a, b, op), f"tensor {op}")


@pytest.mark.parametrize(
    ("op", "value", "alpha"),
    [("mul", INF, 1), ("div", 0.0, 1), ("div", -0.0, 1), ("add", NAN, 1), ("sub", -INF, 1), ("add", 2.0, INF)],
    ids=["mul-inf", "div-zero", "div-negative-zero", "add-nan", "sub-minus-inf", "alpha-inf"],
)
def test_float32_python_specials(aten_binary_op, device, op, value, alpha):
    # A Python-number b and alpha may be inf or nan (torch accepts them); the results follow IEEE.
    a = torch.tensor([[1.0, -2.0, 0.0, 0.5, -INF, 8.0, -0.25, 3.0] * 4], dtype=torch.float32)
    out = aten_binary_op(_dev(a, device, FP32), value, **_kwargs(op, alpha))
    _check_placement(out, a.shape, FP32)
    _check_exact_specials(out, _reference(a, value, op, alpha), f"{op} {value} alpha={alpha}")


def test_bfloat16_overflow_to_inf(aten_binary_op, device):
    # bf16 computes in fp32 then rounds: a product or sum beyond the fp32 range is inf, not a flushed 0.
    a = torch.tensor([[3e38, -3e38, 2e38, 1.0] * 8], dtype=torch.bfloat16)
    b = torch.tensor([[3e38, 3e38, 2e38, 1.0] * 8], dtype=torch.bfloat16)
    for op in ("add", "mul"):
        out = aten_binary_op(_dev(a, device, BF16), _dev(b, device, BF16), op=op)
        _check_placement(out, a.shape, BF16)
        _check_exact_specials(out, _reference(a, b, op), f"bf16 {op}")


def test_int32_wraparound(aten_binary_op, device):
    # Two's-complement wraparound, tensor and Python-number b, as torch on the CPU.
    a = torch.tensor([[2**31 - 1, -(2**31), 46341, -7] * 8], dtype=torch.int32)
    b = torch.tensor([[1, -1, 46341, 3] * 8], dtype=torch.int32)
    for op in ("add", "sub", "mul"):
        out = aten_binary_op(_dev(a, device, INT32), _dev(b, device, INT32), op=op)
        _check(out, _reference(a, b, op), dtype=INT32, op=op)
    for op, value, alpha in [
        ("add", 1, 1),
        ("sub", 1, 1),
        ("mul", 2, 1),
        ("add", 3, 2**30),
        ("sub", -5, 2**31 - 1),
    ]:
        out = aten_binary_op(_dev(a, device, INT32), value, **_kwargs(op, alpha))
        _check(out, _reference(a, value, op, alpha), dtype=INT32, op=op)


# --------------------------------------------------------------------------- integration


def test_output_feeds_the_next_call(aten_binary_op, device, program_cache):
    # A residual add, a per-row scale and a bias: each output is the next call's input. Each step is checked against
    # torch applied to the previous step's device result, so a one-ULP difference cannot carry over.
    x = _data((1, 32, 1024), BF16, 700)
    r = _data((1, 32, 1024), BF16, 701)
    s = _data((1, 32, 1), BF16, 702)
    h = aten_binary_op(_dev(x, device, BF16), _dev(r, device, BF16), op="add")
    _check(h, _reference(x, r, "add"), dtype=BF16, op="add")
    y = aten_binary_op(h, _dev(s, device, BF16), op="mul")
    _check(y, _reference(ttnn.to_torch(h), s, "mul"), dtype=BF16, op="mul")
    z = aten_binary_op(y, 0.5, op="sub", alpha=2)
    _check(z, _reference(ttnn.to_torch(y), 0.5, "sub", 2), dtype=BF16, op="sub")

    # A position counter: the same program, fed its own output three times.
    pos = torch.arange(32, dtype=torch.int32).reshape(1, 32)
    t = _dev(pos, device, INT32)
    entries = []
    for _ in range(3):
        t, new = program_cache.delta(aten_binary_op, t, 1, op="add")
        entries.append(new)
    assert entries == [1, 0, 0], f"program cache entries per step: {entries}"
    _check(t, pos + 3, dtype=INT32, op="add")
