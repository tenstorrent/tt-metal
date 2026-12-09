# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Pre-migration acceptance suite for ``ttnn.operations.aten_compare:aten_compare``.

Every test calls the operation through the ``aten_compare_op`` fixture. The same file runs before the port
(``source``: the Python ``ttnn.generic_op`` route) and after it (``native``: the registered C++ op that the
public path then aliases).

Route selection (test-only, read at test setup):
    TT_PRE_MIGRATION_MODE   ``source`` (default) | ``native``
    TT_PRE_MIGRATION_ENTRY  ``module.path:callable``. Source mode accepts only the declared source entry.
                            Native mode requires it, requires a different entry *string* (the op's
                            registered name) and a registered C++ op (``is_cpp_operation``).

Contract under test (the public callable and its support contract only; the planner is never read):
    aten_compare(a, b, *, op, memory_config=None) -> ttnn.Tensor
    - op: eq, ne, lt, le, gt, ge, logical_and, logical_or, logical_xor. a: a device ttnn.Tensor; b: a device
      ttnn.Tensor or a Python bool / int / float. Tensor operands are BFLOAT16 / FLOAT32 / INT32 holders, TILE,
      interleaved (DRAM or L1), rank 1..5, broadcasting as torch (either operand, or an outer output larger than both).
    - The comparison runs in torch's promoted dtype (bfloat16 / float32 / int32; mixed holders convert as torch does;
      a number converts as torch converts a scalar: float32 once, bfloat16 through float32, an int exactly, an int past
      int32's range above / below every int32 element). Logical ops read x != 0 on each operand's own holder.
    - Result: torch.bool as BFLOAT16, bit for bit (0x3f80 / 0x0000), the broadcast shape, TILE, interleaved with
      `memory_config` (DRAM by default), always a new buffer, zeros in its tile padding, the inputs untouched,
      exactly one device program per call (one ``ttnn.generic_op`` on the source).
    - Refusals: ValueError for a malformed call (unknown op, a not a tensor, b not a tensor / number, a dtype other
      than the three holders, a host tensor, rank outside 1..5, shapes that do not broadcast, an int outside int64,
      a sharded operand, a sharded output memory_config); NotImplementedError (UnsupportedAxisValue) for an axis value
      outside SUPPORTED (a ROW_MAJOR operand). A refused call compiles nothing.
    - Program cache: a Python number is a runtime value (another number, including another number class, hits);
      fresh buffers, fresh data and a shared a / b buffer hit; a change of holder, promotion, tensor-vs-number b, op,
      broadcast kind, shape, alignment, regime (out_H == 1) or output buffer type is another program (measured on the
      source), and returning to the first call hits.

Files: this one (route, planner branches, numbers, cache sequences, refusals); test_golden_cut.py (the golden cut);
compare_support.py (independent torch reference and the exact output check).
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

SOURCE_ENTRY = "ttnn.operations.aten_compare:aten_compare"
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
        if name.startswith("ttnn.operations.aten_compare") or name.startswith("ttnn._ttnn.operations.generic"):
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
                raise AssertionError("native aten_compare must not fall back to ttnn.generic_op")

            return raise_

        self.last_dispatches = 0
        with _patched_generic_op(forbid):
            return self.fn(*args, **kwargs)


_SESSION = {"calls": 0}


@pytest.fixture
def aten_compare_op():
    mode, spec = _selection()
    module, fn = _resolve(spec)
    if mode == "native" and not getattr(fn, "is_cpp_operation", False):
        raise pytest.UsageError(f"native entry {spec} is not a registered C++ operation (is_cpp_operation unset)")
    entry = _Entry(mode, spec, module, fn)
    yield entry
    _SESSION["calls"] += entry.calls
    logger.info(
        f"aten_compare acceptance: mode={mode} entry={spec} module={getattr(module, '__file__', module.__name__)} "
        f"calls={entry.calls} generic_dispatches={entry.generic_dispatches} session_calls={_SESSION['calls']}"
    )


# --------------------------------------------------------------------------- cases (written by the test writer)

import math  # noqa: E402

import torch  # noqa: E402

from tests.ttnn.unit_tests.operations.aten_compare.pre_migration.compare_support import (  # noqa: E402
    FLOAT_POOL,
    HOLDERS,
    INT32_MAX,
    INT32_MIN,
    INT_POOL,
    T,
    TORCH_DTYPE,
    check_output,
    device_operands,
    host_bits,
    make_operands,
    neighbours,
    pool_tensor,
    poison,
    random_values,
    reference,
    seed_of,
    upload,
    values,
)

DRAM = ttnn.DRAM_MEMORY_CONFIG
L1 = ttnn.L1_MEMORY_CONFIG


def _call(entry, a, b, **kwargs):
    """One call through the selected route. The source makes exactly one ttnn.generic_op per call (its contract: one
    device program per call); the native route none."""
    out = entry(a, b, **kwargs)
    want = 1 if entry.mode == "source" else 0
    assert entry.last_dispatches == want, f"{entry.last_dispatches} ttnn.generic_op calls in one call, expected {want}"
    return out


def _entries(device):
    return device.num_program_cache_entries()


def _measured(device, fn):
    """fn() and the program-cache entries it added, measured around the call only (setup and readback stay out)."""
    before = _entries(device)
    out = fn()
    return out, _entries(device) - before


def _fresh_cache(device):
    """A known cache state: empty and enabled (the module-scoped device shares its cache across tests)."""
    device.clear_program_cache()
    device.enable_program_cache()
    assert _entries(device) == 0


class _Call:
    """One prepared call: torch operands, the torch reference, device operands with poisoned tile padding. run()
    measures the cache entries the call adds, then checks the output exactly."""

    def __init__(self, device, a_spec, op, b_spec, *, seed, memory_config=None, input_memory_config=None):
        self.device, self.op, self.memory_config = device, op, memory_config
        self.a, self.b = make_operands(a_spec, b_spec, seed)
        self.expected = reference(self.a, self.b, op)
        self.ta, self.tb = device_operands(self.a, self.b, op, device, memory_config=input_memory_config)
        self.outs = []

    @property
    def out(self):
        return self.outs[-1]

    def kwargs(self):
        return {"op": self.op} if self.memory_config is None else {"op": self.op, "memory_config": self.memory_config}

    def run(self, entry):
        out, delta = _measured(self.device, lambda: _call(entry, self.ta, self.tb, **self.kwargs()))
        self.outs.append(out)
        check_output(out, self.expected, memory_config=self.memory_config, a=self.a, b=self.b, op=self.op)
        return delta


def P(case_id, a, op, b, **opts):
    """A case: a spec, op, b spec or Python number, options (memory_config, input_memory_config)."""
    return pytest.param(a, op, b, opts, id=case_id)


# --------------------------------------------------------------------------- planner branches
# One case per branch reached through the public inputs: minimum work (one tile, one element), idle cores (fewer
# tiles than cores), an uneven split, a long stream (several blocks per core), a DRAM-bound 4096-tile stream; each
# holder (16-bit and 32-bit DEST); partial tiles along both dims; the one-row output regime (out_H == 1: row-0 gather,
# partial last gather) for every holder, a scalar b, a number, mixed and logical; every broadcast kind of either
# operand (batch, row, col, scalar, number); outer outputs (row x col, col x row, batch x batch at rank 5,
# batch x row); the logical ops on masks, truth values, numbers; every mixed promotion (bf16 -> f32, i32 -> f32,
# i32 -> bf16); L1 inputs and an L1 output. Every op value appears.

PLANNER_CASES = [
    P("one_tile_bf16_eq", T((32, 32)), "eq", T((32, 32))),
    P("rank1_one_elem_i32_eq_number", T((1,), "i32", value=0), "eq", 0),
    P("idle_cores_96t_bf16_ne", T((6, 64, 256)), "ne", T((6, 64, 256))),
    P("uneven_150t_bf16_lt", T((5, 96, 320)), "lt", T((5, 96, 320))),
    P("long_stream_1024t_bf16_ge", T((8, 256, 512)), "ge", T((8, 256, 512))),
    P("dram_bound_4096t_bf16_eq", T((4, 1024, 1024)), "eq", T((4, 1024, 1024))),
    P("same_shape_128t_f32_le", T((2, 64, 1024), "f32"), "le", T((2, 64, 1024), "f32")),
    P("same_shape_45t_i32_gt", T((3, 96, 160), "i32"), "gt", T((3, 96, 160), "i32")),
    P("partial_tiles_bf16_lt", T((2, 33, 65)), "lt", T((2, 33, 65))),
    P("row1_157t_bf16_ge", T((1, 1, 5000)), "ge", T((1, 1, 5000))),
    P("row1_94t_f32_lt_b_scalar", T((1, 3000), "f32"), "lt", T((1, 1), "f32", value=0.5)),
    P("row1_63t_i32_le_number", T((1, 1, 1, 2000), "i32"), "le", 7),
    P("b_batch_bf16_ge", T((2, 4, 64, 96)), "ge", T((4, 64, 96))),
    P("a_batch_f32_lt", T((3, 64, 64), "f32"), "lt", T((2, 3, 64, 64), "f32")),
    P("b_row_i32_lt", T((2, 96, 160), "i32"), "lt", T((1, 160), "i32")),
    P("a_row_partial_bf16_gt", T((1, 1, 200)), "gt", T((3, 70, 200))),
    P("b_col_f32_eq_rowmax", T((2, 64, 96), "f32", "randn"), "eq", T((2, 64, 1), "f32", "rowmax")),
    P("a_col_i32_ne", T((64, 1), "i32"), "ne", T((64, 128), "i32")),
    P("b_scalar_bf16_lt", T((3, 64, 64)), "lt", T((1, 1), value=1.0)),
    P("a_scalar_partial_f32_ge", T((1,), "f32", value=0.5), "ge", T((2, 40, 70), "f32")),
    P("outer_row_col_i32_le", T((1, 1, 1, 96), "i32", "arange"), "le", T((1, 1, 64, 1), "i32", "arange", start=20)),
    P("outer_col_row_partial_bf16_gt", T((1, 37, 1)), "gt", T((1, 1, 50))),
    P("outer_batch_batch_rank5_bf16_ne", T((2, 1, 3, 32, 64)), "ne", T((1, 2, 1, 32, 64))),
    P("outer_batch_row_logical_or_masks", T((1, 3, 20, 20), kind="mask"), "logical_or", T((2, 1, 1, 20), kind="mask")),
    P("b_row_logical_and_masks", T((1, 1, 64, 256), kind="mask"), "logical_and", T((1, 1, 1, 256), kind="mask")),
    P("logical_xor_f32_truth", T((2, 64, 64), "f32", "truth"), "logical_xor", T((2, 64, 64), "f32", "truth")),
    P("b_col_logical_and_i32_truth", T((64, 96), "i32", "truth"), "logical_and", T((64, 1), "i32", "truth")),
    P("logical_or_i32_number_zero", T((64, 64), "i32", "truth"), "logical_or", 0),
    P("logical_xor_partial_bf16_number_nan", T((40, 40), kind="truth"), "logical_xor", math.nan),
    P("mixed_bf16_f32_lt", T((2, 64, 128)), "lt", T((2, 64, 128), "f32")),
    P("mixed_b_col_i32_f32_eq", T((64, 96), "i32"), "eq", T((64, 1), "f32")),
    P("mixed_i32_bf16_ge", T((64, 64), "i32"), "ge", T((64, 64))),
    P("mixed_b_row_f32_i32_gt", T((2, 32, 64), "f32"), "gt", T((1, 64), "i32")),
    P("mixed_logical_and_bf16_i32_row", T((64, 128), kind="truth"), "logical_and", T((1, 128), "i32", "truth")),
    P("mixed_i32_float_number_lt", T((64, 64), "i32"), "lt", 16777216.5),
    P("mixed_row1_f32_bf16_le", T((1, 2048), "f32"), "le", T((1, 2048))),
    P("row1_logical_or_i32", T((1, 1500), "i32", "truth"), "logical_or", T((1, 1500), "i32", "truth")),
    P("l1_output_bf16_gt", T((64, 128)), "gt", T((64, 128)), memory_config=L1),
    P("l1_inputs_f32_eq_number", T((96, 64), "f32"), "eq", 1.0, input_memory_config=L1),
    P("l1_all_row1_partial_bf16_ne", T((1, 700)), "ne", T((1, 700)), memory_config=L1, input_memory_config=L1),
]


@pytest.mark.parametrize("a_spec, op, b_spec, opts", PLANNER_CASES)
def test_planner_branch(aten_compare_op, device, a_spec, op, b_spec, opts, request):
    call = _Call(device, a_spec, op, b_spec, seed=seed_of(request.node.callspec.id), **opts)
    call.run(aten_compare_op)
    n = call.expected.numel()
    if n >= 64:  # inputs that give one answer everywhere cannot catch a constant output
        true = int(call.expected.sum())
        assert 0 < true < n, f"the case's inputs must give both results ({true} of {n} true)"
    out_type = call.out.memory_config().buffer_type
    for t in (call.ta, call.tb):
        if isinstance(t, ttnn.Tensor) and t.memory_config().buffer_type == out_type:
            assert call.out.buffer_address() != t.buffer_address(), "the output must be a new buffer"


# --------------------------------------------------------------------------- API


def test_keyword_defaults_and_signature(aten_compare_op, device, expect_error):
    # memory_config=None and an explicit DRAM interleaved config are the default; `op` is keyword-only and required.
    call = _Call(device, T((64, 96)), "le", T((64, 96)), seed=3)
    call.run(aten_compare_op)
    out = _call(aten_compare_op, call.ta, call.tb, op="le", memory_config=None)
    check_output(out, call.expected, a=call.a, b=call.b, op="le")
    out = _call(aten_compare_op, call.ta, call.tb, op="le", memory_config=DRAM)
    check_output(out, call.expected, memory_config=DRAM, a=call.a, b=call.b, op="le")
    with expect_error(TypeError, "argument"):
        aten_compare_op(call.ta, call.tb, "le")
    with expect_error(TypeError, "argument"):
        aten_compare_op(call.ta, call.tb)


def test_inputs_untouched_and_output_new(aten_compare_op, device):
    # Partial tiles and a broadcast b: the inputs (their padding too) are read only; each call returns a new buffer.
    call = _Call(device, T((2, 33, 65), "f32"), "ne", T((2, 1, 65), "f32"), seed=5)
    before = [host_bits(t) for t in (call.ta, call.tb)]
    padded = [t.cpu().to_torch_with_padded_shape() for t in (call.ta, call.tb)]
    call.run(aten_compare_op)
    call.run(aten_compare_op)
    first, second = call.outs
    assert first.buffer_address() != second.buffer_address(), "every call allocates its own output"
    for t, bits, pad in zip((call.ta, call.tb), before, padded):
        assert t.buffer_address() not in (first.buffer_address(), second.buffer_address())
        assert torch.equal(host_bits(t), bits), "an input changed"
        after = t.cpu().to_torch_with_padded_shape()
        assert torch.equal(after.view(torch.int32), pad.view(torch.int32)), "an input's tile padding changed"


def test_output_feeds_another_call(aten_compare_op, device):
    # The bool-as-bfloat16 result is an ordinary operand: masks combine with a logical op and compare as values.
    g = torch.Generator().manual_seed(21)
    x = values(T((64, 96), "f32", "randn"), g)
    y = values(T((64, 96), "f32", "randn"), g)
    tx, ty = upload(x, device), upload(y, device)
    m1 = _call(aten_compare_op, tx, ty, op="lt")
    m2 = _call(aten_compare_op, tx, 0.0, op="ge")
    m = _call(aten_compare_op, m1, m2, op="logical_and")
    want = torch.logical_and(x < y, x >= 0)
    check_output(m, want, op="logical_and")
    check_output(_call(aten_compare_op, m, 1.0, op="eq"), want, op="eq")


# --------------------------------------------------------------------------- numbers (converted on the host)
# The port re-implements the number conversion in C++: a float to float32 once, to bfloat16 through float32, an int
# exactly (an int past int32's range is above / below every int32 element), a bool as 0 / 1, an int32 tensor against
# a float number in float32. A number is a runtime value (op_requirements.md: never a CB, a define or a CT arg): every
# number of one compared dtype shares one program, so after the first call of an (op, dtype) every call hits.

NUMBER_GROUPS = [
    pytest.param(
        "bf16",
        ("le", "eq"),
        [
            1 + 2**-8 + 2**-30,
            1.001,
            0.999,
            257,
            16777217,
            3.4e38,
            1e39,
            2.0**-134,
            2.0**-133,
            -0.0,
            0,
            True,
            False,
        ]
        + [math.nan, math.inf, -math.inf, -3, 2**63 - 1, -(2**63)],
        id="bf16_compare",
    ),
    pytest.param(
        "f32",
        ("lt", "eq"),
        [
            1 - 0.95,
            0.1,
            16777217,
            1e39,
            1e-46,
            2.0**-149,
            -0.0,
            True,
            math.nan,
            -math.inf,
            5,
            -(2**40),
            2**63 - 1,
        ],
        id="f32_compare",
    ),
    pytest.param(
        "i32",
        ("le", "ne"),
        [
            INT32_MIN,
            INT32_MAX,
            2**24 + 1,
            -(2**24 + 1),
            0,
            True,
            False,
            2**31,
            -(2**31) - 1,
            2**40,
            -(2**63),
            2**63 - 1,
        ],
        id="i32_int_numbers",
    ),
    pytest.param(
        "i32",
        ("eq", "lt"),
        [16777216.5, 3.5, -3.5, 2147483648.0, -2147483904.0, math.nan, math.inf, -math.inf, -0.0, 7.0],
        id="i32_float_numbers",
    ),
    pytest.param(
        "bf16",
        ("logical_and", "logical_xor"),
        [0, 1, True, False, 0.5, math.nan, -0.0, math.inf, 2**40],
        id="bf16_logical",
    ),
    pytest.param(
        "i32",
        ("logical_and", "logical_or"),
        [0, 7, -1, True, False, 2**40, -(2**40), 0.5, 0.0],
        id="i32_logical",
    ),
]


def _number_operand(holder, numbers, g, shape=(32, 64)):
    """a for a number group: every number as the holder holds it, its one-step neighbours, the holder's pool and
    random values, shuffled over `shape`."""
    td = TORCH_DTYPE[holder]
    if td.is_floating_point:
        held = pool_tensor([float(v) for v in numbers], td)
    else:
        ints = [int(v) for v in numbers if not (isinstance(v, float) and not math.isfinite(v))]
        held = pool_tensor([max(INT32_MIN, min(INT32_MAX, v)) for v in ints], td)
    pieces = [held, neighbours(held), pool_tensor(FLOAT_POOL if td.is_floating_point else INT_POOL, td)]
    pieces.append(random_values(256, td, g))
    flat = torch.cat(pieces)
    n = math.prod(shape)
    flat = flat.repeat(-(-n // flat.numel()))[:n]
    return flat[torch.randperm(n, generator=g)].reshape(shape)


def _compared_dtype(td, number):
    """The dtype the comparison runs in for a tensor of torch dtype `td` against a Python number (promote())."""
    if td.is_floating_point:
        return td
    return torch.float32 if isinstance(number, float) else torch.int32


@pytest.mark.parametrize("holder, ops, numbers", NUMBER_GROUPS)
def test_numbers_converted_as_torch(aten_compare_op, device, holder, ops, numbers, request):
    g = torch.Generator().manual_seed(seed_of(request.node.callspec.id))
    a = _number_operand(HOLDERS[holder], numbers, g)
    _fresh_cache(device)
    programs, wrong = set(), []
    for op in ops:
        for number in numbers:
            ta, _ = device_operands(a, number, op, device)
            out, delta = _measured(device, lambda: _call(aten_compare_op, ta, number, op=op))
            program = (op, _compared_dtype(a.dtype, number))
            want = 0 if program in programs else 1
            programs.add(program)
            if delta != want:
                wrong.append(f"{op} {number!r}: {delta} new program-cache entries, expected {want}")
            try:
                check_output(out, reference(a, number, op), a=a, b=number, op=op)
            except AssertionError as exc:
                wrong.append(f"{op} {number!r}: {exc}")
    assert not wrong, f"{len(wrong)} wrong calls: " + " | ".join(wrong)


# --------------------------------------------------------------------------- program cache sequences

CACHE_VARIANTS = [
    P("stream_bf16_eq", T((64, 128)), "eq", T((64, 128))),
    P("b_col_f32_lt", T((2, 64, 96), "f32"), "lt", T((2, 64, 1), "f32")),
    P("outer_i32_le", T((1, 1, 1, 96), "i32"), "le", T((1, 1, 64, 1), "i32")),
    P("row1_f32_number_le", T((1, 3000), "f32"), "le", 0.25),
    P("partial_logical_xor_bf16", T((2, 33, 65), kind="truth"), "logical_xor", T((2, 33, 65), kind="truth")),
    P("mixed_i32_bf16_ge", T((64, 64), "i32"), "ge", T((64, 64))),
    P("l1_out_a_scalar_bf16_gt", T((1,), value=0.5), "gt", T((2, 40, 70)), memory_config=L1),
]


@pytest.mark.parametrize("a_spec, op, b_spec, opts", CACHE_VARIANTS)
def test_cache_fresh_buffers_hit(aten_compare_op, device, a_spec, op, b_spec, opts, request):
    # A -> new A -> new A: the same metadata on new data in new live buffers reuses the program (buffer addresses are
    # runtime state), and each output follows its own inputs. One program per call: the first call adds one entry.
    # Then A -> A: the first call's inputs again hit and give a new output buffer.
    seed = seed_of(request.node.callspec.id)
    _fresh_cache(device)
    calls = [_Call(device, a_spec, op, b_spec, seed=seed + i, **opts) for i in range(3)]
    deltas = [c.run(aten_compare_op) for c in calls]
    assert deltas == [1, 0, 0], f"cache entries added per call: {deltas}"
    for name in ("ta", "tb", "out"):
        live = [getattr(c, name) for c in calls if isinstance(getattr(c, name), ttnn.Tensor)]
        addresses = [t.buffer_address() for t in live]
        assert len(set(addresses)) == len(addresses), f"{name}: the live buffers must be distinct: {addresses}"
    assert calls[0].run(aten_compare_op) == 0, "the same inputs again must hit"
    assert calls[0].outs[0].buffer_address() != calls[0].outs[1].buffer_address()


_BASE = (T((64, 128)), "lt", T((64, 128)), {})

FIELD_CHANGES = [
    # (A, B, B's cache delta). Every B is another program on the source (measured: each B added one entry), each for a
    # reason the unchanged kernels fix at compile time; returning to A always hits.
    # Another holder: other CB data formats and DEST width.
    pytest.param(_BASE, (T((64, 128), "f32"), "lt", T((64, 128), "f32"), {}), 1, id="holder_bf16_to_f32"),
    # A mixed promotion: b's CB format changes (int32 -> float32) and a conversion element is added.
    pytest.param(
        (T((64, 128), "i32"), "lt", T((64, 128), "i32"), {}),
        (T((64, 128), "i32"), "lt", T((64, 128), "f32"), {}),
        1,
        id="promotion_none_to_mixed",
    ),
    # A number b: the program has no b operand at all.
    pytest.param(_BASE, (T((64, 128)), "lt", 0.5, {}), 1, id="b_tensor_to_number"),
    # The op picks the compute element (CompareBits variant / LogicalBits) at compile time.
    pytest.param(_BASE, (T((64, 128)), "eq", T((64, 128)), {}), 1, id="op_lt_to_eq"),
    pytest.param(_BASE, (T((64, 128)), "logical_and", T((64, 128)), {}), 1, id="op_compare_to_logical"),
    # The broadcast kind picks the reader's index map and the compute's broadcast load.
    pytest.param(_BASE, (T((64, 128)), "lt", T((1, 128)), {}), 1, id="b_none_to_row"),
    # The shape sets the work split over cores (kernel core ranges) and the per-core walk.
    pytest.param(_BASE, (T((96, 256)), "lt", T((96, 256)), {}), 1, id="shape_64x128_to_96x256"),
    # Partial tiles add the padding zero-fill and valid-row reads.
    pytest.param(_BASE, (T((64, 100)), "lt", T((64, 100)), {}), 1, id="aligned_to_partial"),
    # out_H == 1 selects the row-0 gather regime (other kernels).
    pytest.param(
        (T((2, 2048)), "lt", T((2, 2048)), {}), (T((1, 2048)), "lt", T((1, 2048)), {}), 1, id="stream_to_row1"
    ),
    # memory_config absent -> present -> absent: the output buffer type (DRAM / L1) specializes the writer.
    pytest.param(_BASE, (T((64, 128)), "lt", T((64, 128)), {"memory_config": L1}), 1, id="output_dram_to_l1"),
]


@pytest.mark.parametrize("a_case, b_case, b_delta", FIELD_CHANGES)
def test_cache_field_change_then_return(aten_compare_op, device, a_case, b_case, b_delta, request):
    # A -> B -> A: B changes one field; A again (new data, new buffers) reuses A's program.
    seed = seed_of(request.node.callspec.id)
    _fresh_cache(device)

    def prepared(case, s):
        a_spec, op, b_spec, opts = case
        return _Call(device, a_spec, op, b_spec, seed=s, **opts)

    first = prepared(a_case, seed)
    assert first.run(aten_compare_op) == 1
    other = prepared(b_case, seed + 1)
    delta = other.run(aten_compare_op)
    assert delta == b_delta, f"B added {delta} cache entries, expected {b_delta}"
    again = prepared(a_case, seed + 2)
    assert again.run(aten_compare_op) == 0, "returning to A must hit"


SCALAR_SEQUENCES = [
    pytest.param(T((64, 64)), "lt", [0.5, -1.25, 0.5, True], id="bf16"),
    pytest.param(T((1, 3000), "f32"), "le", [0.05, 1e-46, -math.inf, 0.05], id="row1_f32"),
    # in range -> above every int32 -> below every int32 -> in range -> bool: the number class is a runtime word too.
    pytest.param(T((64, 64), "i32"), "gt", [3, 2**40, -(2**40), 3, True], id="i32_number_classes"),
]


@pytest.mark.parametrize("a_spec, op, numbers", SCALAR_SEQUENCES)
def test_cache_number_values_follow(aten_compare_op, device, a_spec, op, numbers, request):
    # scalar a -> b -> a on one live input: every call after the first hits and its output follows its number.
    g = torch.Generator().manual_seed(seed_of(request.node.callspec.id))
    a = values(a_spec, g)
    ta = upload(a, device, pad=poison(op, a, numbers[0])[0])
    _fresh_cache(device)
    deltas = []
    for number in numbers:
        out, delta = _measured(device, lambda: _call(aten_compare_op, ta, number, op=op))
        check_output(out, reference(a, number, op), a=a, b=number, op=op)
        deltas.append(delta)
    assert deltas == [1] + [0] * (len(numbers) - 1), f"cache entries added per call: {deltas}"


def test_cache_shared_operand_both_directions(aten_compare_op, device):
    # a and b in one buffer (x op x) is allowed: shared -> separate -> shared -> shared, starting with sharing. The
    # buffers are runtime state, so after the first call every call hits; x le x is true except where x is NaN.
    g = torch.Generator().manual_seed(31)
    x, y = values(T((64, 96)), g), values(T((64, 96)), g)
    pad, _ = poison("le", x, y)
    tx, ty = upload(x, device, pad=pad), upload(y, device, pad=pad)
    _fresh_cache(device)
    deltas = []
    for ta, tb, a, b in ((tx, tx, x, x), (tx, ty, x, y), (tx, tx, x, x), (ty, ty, y, y)):
        out, delta = _measured(device, lambda: _call(aten_compare_op, ta, tb, op="le"))
        check_output(out, reference(a, b, "le"), a=a, b=b, op="le")
        deltas.append(delta)
    assert deltas == [1, 0, 0, 0], f"cache entries added per call: {deltas}"


def _height_sharded(rows, cols, cores=2):
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, cores - 1))})
    spec = ttnn.ShardSpec(grid, [rows // cores, cols], ttnn.ShardOrientation.ROW_MAJOR)
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)


def test_refused_call_between_valid_calls(aten_compare_op, device, expect_error):
    # valid -> invalid -> valid: a warmed call still refuses (before compiling anything), and the next valid calls hit.
    _fresh_cache(device)
    first = _Call(device, T((64, 128)), "gt", T((64, 128)), seed=11)
    assert first.run(aten_compare_op) == 1
    row_major = ttnn.from_torch(first.b, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    refused = [
        ((first.ta, first.tb), {"op": "greater"}, ValueError, r"\bop\b"),
        ((first.ta, first.tb), {"op": "gt", "memory_config": _height_sharded(64, 128)}, ValueError, "shard"),
        ((first.ta, row_major), {"op": "gt"}, NotImplementedError, "layout"),
        ((first.ta, 2**64), {"op": "gt"}, ValueError, "int64"),
    ]
    for args, kwargs, error, message in refused:
        before = _entries(device)
        with expect_error(error, message):
            aten_compare_op(*args, **kwargs)
        assert _entries(device) == before, "a refused call must not compile a program"
        assert aten_compare_op.last_dispatches == 0
    second = _Call(device, T((64, 128)), "gt", T((64, 128)), seed=12)
    assert second.run(aten_compare_op) == 0
    assert first.run(aten_compare_op) == 0


# --------------------------------------------------------------------------- refusals


def _bf16(device, shape, *, layout=ttnn.TILE_LAYOUT, memory_config=None, on_device=True, seed=0):
    t = torch.randn(shape, generator=torch.Generator().manual_seed(seed)).to(torch.bfloat16)
    if not on_device:
        return ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=layout)
    return ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=layout, device=device, memory_config=memory_config or DRAM)


def _x(d, shape=(64, 128), **kw):
    return _bf16(d, shape, **kw)


def _uint16(d):
    t = torch.randint(0, 2, (64, 128), dtype=torch.int32)
    return ttnn.from_torch(t, dtype=ttnn.uint16, layout=ttnn.TILE_LAYOUT, device=d)


def _bfloat8_b(d):
    return ttnn.from_torch(torch.randn((64, 128)), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=d)


REFUSALS = [
    # (id, build(device) -> (a, b, kwargs), error, message regex). ValueError: a malformed call (never
    # NotImplementedError, which tells torch-tt "not supported yet"); NotImplementedError: outside SUPPORTED.
    ("unknown_op", lambda d: (_x(d), _x(d), {"op": "lessthan"}), ValueError, r"\bop\b"),
    ("bitwise_op_name", lambda d: (_x(d), _x(d), {"op": "bitwise_and"}), ValueError, r"\bop\b"),
    ("unary_logical_not", lambda d: (_x(d), _x(d), {"op": "logical_not"}), ValueError, r"\bop\b"),
    ("a_python_number", lambda d: (1.0, _x(d), {"op": "lt"}), ValueError, r"\ba\b.*Tensor"),
    ("b_torch_tensor", lambda d: (_x(d), torch.ones((64, 128)), {"op": "eq"}), ValueError, r"\bb\b.*Tensor"),
    ("b_string", lambda d: (_x(d), "0", {"op": "eq"}), ValueError, r"\bb\b.*Tensor"),
    ("a_uint16", lambda d: (_uint16(d), 1, {"op": "eq"}), ValueError, "dtype"),
    ("b_bfloat8_b", lambda d: (_x(d), _bfloat8_b(d), {"op": "eq"}), ValueError, "dtype"),
    ("a_on_host", lambda d: (_x(d, on_device=False), _x(d), {"op": "lt"}), ValueError, "device"),
    ("b_on_host", lambda d: (_x(d), _x(d, on_device=False), {"op": "lt"}), ValueError, "device"),
    ("a_rank6", lambda d: (_x(d, (1, 1, 1, 1, 1, 32)), 1.0, {"op": "gt"}), ValueError, "rank"),
    ("b_rank6", lambda d: (_x(d, (1, 32)), _x(d, (1, 1, 1, 1, 1, 32)), {"op": "gt"}), ValueError, "rank"),
    ("no_broadcast_last_dim", lambda d: (_x(d, (32, 64)), _x(d, (32, 32)), {"op": "ne"}), ValueError, "broadcast"),
    (
        "no_broadcast_lead_dim",
        lambda d: (_x(d, (2, 32, 32)), _x(d, (3, 32, 32)), {"op": "ne"}),
        ValueError,
        "broadcast",
    ),
    ("int_above_int64", lambda d: (_x(d), 2**63, {"op": "lt"}), ValueError, "int64"),
    ("int_below_int64", lambda d: (_x(d), -(2**63) - 1, {"op": "lt"}), ValueError, "int64"),
    ("a_sharded", lambda d: (_x(d, memory_config=_height_sharded(64, 128)), _x(d), {"op": "le"}), ValueError, "shard"),
    ("b_sharded", lambda d: (_x(d), _x(d, memory_config=_height_sharded(64, 128)), {"op": "le"}), ValueError, "shard"),
    (
        "output_sharded",
        lambda d: (_x(d), _x(d), {"op": "le", "memory_config": _height_sharded(64, 128)}),
        ValueError,
        r"shard.*(output|memory_config)",
    ),
    (
        "a_row_major",
        lambda d: (_x(d, layout=ttnn.ROW_MAJOR_LAYOUT), _x(d), {"op": "ge"}),
        NotImplementedError,
        "layout",
    ),
    (
        "b_row_major",
        lambda d: (_x(d), _x(d, layout=ttnn.ROW_MAJOR_LAYOUT), {"op": "ge"}),
        NotImplementedError,
        "layout",
    ),
]


@pytest.mark.parametrize("build, error, message", [pytest.param(*r[1:], id=r[0]) for r in REFUSALS])
def test_refusal(aten_compare_op, device, expect_error, build, error, message):
    a, b, kwargs = build(device)
    before = _entries(device)
    with expect_error(error, message):
        aten_compare_op(a, b, **kwargs)
    assert _entries(device) == before, "a refused call must not compile a program"
    assert aten_compare_op.last_dispatches == 0, "a refused call must not dispatch"
