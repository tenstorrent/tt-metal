# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Pre-migration acceptance suite for ``ttnn.operations.aten_typecast:aten_typecast``.

Every test calls the operation through the ``aten_typecast_op`` fixture. The same file runs before the port
(``source``: the Python ``ttnn.generic_op`` route) and after it (``native``: the registered C++ op that the
public path then aliases).

Route selection (test-only, read at test setup):
    TT_PRE_MIGRATION_MODE   ``source`` (default) | ``native``
    TT_PRE_MIGRATION_ENTRY  ``module.path:callable``. Source mode accepts only the declared source entry.
                            Native mode requires it, requires a different entry *string* (the op's
                            registered name) and a registered C++ op (``is_cpp_operation``).

Contract under test (the public callable ``aten_typecast(x, *, src, dst, memory_config=None) -> ttnn.Tensor``):
- torch's ``x.to(dst)``. x holds src's values in src's holder (float32 in FLOAT32; bfloat16, bool and float8_e4m3fn in
  BFLOAT16; int64, int32, int16, int8, uint8 in INT32); the result holds ``x.to(dst)``'s values in dst's holder, with
  x's shape, TILE layout, in a newly allocated buffer (also for src == dst), DRAM interleaved unless memory_config says
  otherwise. x is never modified. src and dst are keyword-only, each one of the nine torch dtype names.
- Values exactly as torch (the golden check_exact: any NaN matches any NaN, -0.0 equals +0.0): float -> float rounds
  to nearest even, float -> integer truncates toward zero, integer -> float rounds to nearest even (to bfloat16 and
  float8 through float32), integer -> narrower integer wraps, anything -> bool is x != 0.
- Refusals, in this order: src or dst not one of the nine names, or x.dtype not src's holder -> ValueError (contract
  violations); x.layout not TILE -> NotImplementedError (support refusal; SUPPORTED["layout"] is TILE only). Any rank
  and either alignment (tile_aligned / non_aligned) is supported; EXCLUSIONS is empty.
- One program per call (the source makes exactly one ttnn.generic_op dispatch). The program depends on the
  conversion recipe that (src, dst) selects; buffers and data are per-call values, so fresh inputs reuse it.

Not covered here: sharded or L1 inputs and sharded outputs (the signature promises a DRAM-interleaved TILE input and
names memory_config only as the output's placement); aliasing (the op takes no output tensor; the port's preallocated
output is test_aten_typecast_output_tensor.py's); NaN / inf / above-464 inputs outside the golden contract except the
x != 0 and round-to-inf cases the golden numerics tests pin.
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

SOURCE_ENTRY = "ttnn.operations.aten_typecast:aten_typecast"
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
        if name.startswith("ttnn.operations.aten_typecast") or name.startswith("ttnn._ttnn.operations.generic"):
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
                raise AssertionError("native aten_typecast must not fall back to ttnn.generic_op")

            return raise_

        self.last_dispatches = 0
        with _patched_generic_op(forbid):
            return self.fn(*args, **kwargs)


_SESSION = {"calls": 0}


@pytest.fixture
def aten_typecast_op():
    mode, spec = _selection()
    module, fn = _resolve(spec)
    if mode == "native" and not getattr(fn, "is_cpp_operation", False):
        raise pytest.UsageError(f"native entry {spec} is not a registered C++ operation (is_cpp_operation unset)")
    entry = _Entry(mode, spec, module, fn)
    yield entry
    _SESSION["calls"] += entry.calls
    logger.info(
        f"aten_typecast acceptance: mode={mode} entry={spec} module={getattr(module, '__file__', module.__name__)} "
        f"calls={entry.calls} generic_dispatches={entry.generic_dispatches} session_calls={_SESSION['calls']}"
    )


# --------------------------------------------------------------------------- cases (written by the test writer)

import torch

from tests.ttnn.unit_tests.operations.aten_typecast.pre_migration.aten_typecast_cases import (
    BOOL_BF16,
    BOOL_F32,
    DTYPES,
    F8,
    INT32_MAX,
    INT32_MIN,
    INT_RANGE,
    TORCH_DTYPE,
    WRAP,
    assert_converted,
    assert_tile_padding_zero,
    f32_bf16_ties,
    fill,
    float8_grid,
    float8_values,
    float_to_int_truncation,
    from_bits,
    int32_bf16_ties,
    int32_f32_ties,
    ints,
    make_input,
    to_device,
)

DRAM = ttnn.DRAM_MEMORY_CONFIG
L1 = ttnn.L1_MEMORY_CONFIG

# Work-split regimes of the plan, reached through the input's shape. The source puts contiguous ranges of the flattened
# tile axis on the fewest cores that reach the full-grid makespan, converts them in blocks of at most 32 tiles, each in
# DEST groups (a float32 DEST holds 4 tiles), and orders a core's pages by DRAM column from 2 tiles per core.
MULTI_BLOCK = (1, 1, 2048, 4096)  # 8192 tiles: > 32 per core on any grid up to 130 cores; several blocks, ragged last
MULTI_DEST = (1, 1, 1024, 1024)  # 1024 tiles: ~8-10 per core, several DEST groups per block


def _dispatched_once(op):
    """The source plans one fused program per call: exactly one ttnn.generic_op dispatch. (The native route's guard
    already fails any generic_op call, and counts 0.)"""
    if op.mode == "source":
        assert op.last_dispatches == 1, f"one call made {op.last_dispatches} ttnn.generic_op dispatches, expected 1"


def _convert(op, x, src, dst, device, memory_config=None):
    """Upload x in src's holder and convert it; returns (input tensor, output)."""
    tx = to_device(x, src, device)
    kwargs = {} if memory_config is None else {"memory_config": memory_config}
    out = op(tx, src=src, dst=dst, **kwargs)
    _dispatched_once(op)
    return tx, out


def _non_aligned(shape):
    h = shape[-2] if len(shape) >= 2 else 1
    return h % 32 != 0 or shape[-1] % 32 != 0


# --------------------------------------------------------------------------- conversions: recipe x plan regime

# One case per plan regime, each on another recipe (the per-element map (src, dst) selects), so every regime and the
# recipes with their own DEST setup (trunc + wrap re-initialises per DEST group) meet the multi-block / multi-DEST
# shapes. Shapes mix ranks 1-4, tile-aligned and non-aligned (partial tiles along H, W or both), and page sizes
# (2 KB BFLOAT16 against 4 KB FLOAT32 / INT32 pages, equal and unequal between input and output).
CONVERSIONS = [
    pytest.param("float32", "float32", (1, 1, 32, 32), None, id="copy-f32-single_tile"),
    pytest.param("bfloat16", "bfloat16", (7,), None, id="copy-bf16-rank1_partial_tile"),
    pytest.param("bfloat16", "float32", (1, 1, 224, 992), None, id="widen-bf16-f32-uneven_split"),  # 217 tiles
    pytest.param("float32", "bfloat16", MULTI_BLOCK, None, id="rne-f32-bf16-multi_block"),
    pytest.param("float32", "bfloat16", MULTI_BLOCK, L1, id="rne-f32-bf16-multi_block-l1_out"),
    pytest.param("float32", "int32", (3, 50, 200), None, id="trunc-f32-int32-one_tile_per_core"),  # 42 tiles
    pytest.param("bfloat16", "int64", (4, 96, 160), None, id="trunc-bf16-int64-rank3"),  # 60 tiles
    pytest.param("bool", "float32", (1, 1, 64, 64), L1, id="widen-bool-f32-l1_out"),
    pytest.param("int32", "float32", MULTI_DEST, None, id="i2f-int32-f32-multi_dest_group"),
    pytest.param("int32", "bfloat16", (1, 128, 1024), L1, id="i2f_rne-int32-bf16-prefill-l1_out"),  # 128 tiles
    pytest.param("int16", "bfloat16", (1, 1, 16, 128), None, id="i2f_rne-int16-bf16-decode_heads"),  # 4 tiles
    pytest.param("int32", "int16", (70, 70), None, id="wrap16-int32-int16-rank2_partial"),  # 9 tiles
    pytest.param("int8", "uint8", (2, 2, 32, 96), None, id="wrapu8-int8-uint8-batched"),
    pytest.param("float32", "int16", MULTI_DEST, None, id="trunc_wrap16-f32-int16-multi_dest_group"),
    pytest.param("bfloat16", "int8", MULTI_BLOCK, None, id="trunc_wrap8-bf16-int8-multi_block"),
    pytest.param("float32", "uint8", (1, 1, 33, 65), None, id="trunc_wrapu8-f32-uint8-partial_tiles"),  # 6 tiles
    pytest.param("int64", "bool", (1, 1, 32, 3200), None, id="nonzero_i-int64-bool-one_tile_row"),  # 100 tiles
    pytest.param(F8, "bool", (1, 1, 1024), None, id="nonzero_f-f8-bool-decode_hidden"),  # 32 one-row tiles
    pytest.param("float32", F8, MULTI_DEST, None, id="e4m3-f32-f8-multi_dest_group"),
    pytest.param("int32", F8, MULTI_BLOCK, None, id="i2f_e4m3-int32-f8-multi_block"),
]


@pytest.mark.parametrize("src,dst,shape,memory_config", CONVERSIONS)
def test_conversion(aten_typecast_op, device, src, dst, shape, memory_config):
    x = make_input(shape, src, dst, seed=1)
    tx, out = _convert(aten_typecast_op, x, src, dst, device, memory_config)
    assert_converted(out, x, dst, memory_config)
    if len(shape) >= 2 and _non_aligned(shape):
        assert_tile_padding_zero(out)


# The host maps every (src, dst) to one recipe in one table, which the port re-implements: each of the 81 pairs once,
# on a small shape with partial tiles along both dims (6 tiles). Pairs sharing a recipe and holders share a program.
PAIRS = [pytest.param(s, d, id=f"{s}-{d}") for s in DTYPES for d in DTYPES]


@pytest.mark.parametrize("src,dst", PAIRS)
def test_every_pair(aten_typecast_op, device, src, dst):
    shape = (1, 40, 72)
    x = make_input(shape, src, dst, seed=2)
    _, out = _convert(aten_typecast_op, x, src, dst, device)
    assert_converted(out, x, dst)
    assert_tile_padding_zero(out)


# --------------------------------------------------------------------------- numerics edges (golden regression kinds)

EDGE_SHAPE = (32, 64)


def _f8_fitting(dst):
    v = float8_values()
    lo, hi = INT_RANGE[dst]
    t = v.double().trunc()
    return v[(t >= lo) & (t <= hi)]


EDGES = [
    pytest.param("float32", "bfloat16", f32_bf16_ties, id="f32-bf16-ties_to_even-tie_past_max_to_inf"),
    pytest.param("int32", "bfloat16", int32_bf16_ties, id="int32-bf16-two_roundings"),
    pytest.param("int32", "float32", int32_f32_ties, id="int32-f32-ties_above_2^24"),
    pytest.param("float32", "int32", lambda: float_to_int_truncation("float32", "int32"), id="f32-int32-truncation"),
    pytest.param("bfloat16", "int32", lambda: float_to_int_truncation("bfloat16", "int32"), id="bf16-int32-truncation"),
    pytest.param("float32", "int16", lambda: float_to_int_truncation("float32", "int16"), id="f32-int16-trunc_limits"),
    pytest.param(
        "bfloat16", "uint8", lambda: float_to_int_truncation("bfloat16", "uint8"), id="bf16-uint8-trunc_limits"
    ),
    pytest.param("int32", "int8", lambda: ints(WRAP), id="int32-int8-wraparound"),
    pytest.param("int32", "uint8", lambda: ints(WRAP), id="int32-uint8-wraparound"),
    pytest.param("int64", "int16", lambda: ints(WRAP, torch.int64), id="int64-int16-wraparound"),
    pytest.param("int8", "uint8", lambda: ints(range(-128, 128), torch.int8), id="int8-uint8-every_value"),
    pytest.param("uint8", "int8", lambda: ints(range(256), torch.uint8), id="uint8-int8-every_value"),
    pytest.param(
        "int32",
        "int32",
        lambda: ints([INT32_MIN, INT32_MAX, -1, 0, 1, 0x7F800000, 0x7FC00001, -0x00800000, 0x12345678, -0x12345678]),
        id="int32-int32-raw_bits",  # values whose bits read as float NaN / inf / -0.0 copy unchanged
    ),
    pytest.param("float32", "bool", lambda: from_bits(BOOL_F32, torch.float32), id="f32-bool-nan_signed_zero_inf"),
    pytest.param("bfloat16", "bool", lambda: from_bits(BOOL_BF16, torch.bfloat16), id="bf16-bool-nan_signed_zero_inf"),
    pytest.param(
        "int32",
        "bool",
        lambda: ints([0, 1, -1, 2, 255, INT32_MIN, INT32_MAX, 0x7FFFFF, 0x800000, 0, 0]),
        id="int32-bool",
    ),  # INT32_MIN's bits read as float -0.0, low patterns as float subnormals: != 0 on the integer
    pytest.param("float32", F8, lambda: float8_grid("float32"), id="f32-f8-grid_and_ties"),
    pytest.param("bfloat16", F8, lambda: float8_grid("bfloat16"), id="bf16-f8-grid_and_ties"),
    pytest.param("int32", F8, lambda: ints(range(-464, 465)), id="int32-f8-every_integer_to_464"),
    pytest.param(F8, "float32", float8_values, id="f8-f32-every_value"),
    pytest.param(F8, "int8", lambda: _f8_fitting("int8"), id="f8-int8-every_fitting_value"),
]


@pytest.mark.parametrize("src,dst,values", EDGES)
def test_edge_values(aten_typecast_op, device, src, dst, values):
    v = values()
    if v.dtype == torch.float8_e4m3fn:
        x = fill(v.view(torch.uint8), EDGE_SHAPE).view(torch.float8_e4m3fn)
    else:
        x = fill(v, EDGE_SHAPE)
    assert x.dtype == TORCH_DTYPE[src]
    _, out = _convert(aten_typecast_op, x, src, dst, device)
    assert_converted(out, x, dst)


# --------------------------------------------------------------------------- output placement and memory effects


@pytest.mark.parametrize(
    "memory_config", [pytest.param(None, id="default"), pytest.param(DRAM, id="dram"), pytest.param(L1, id="l1")]
)
def test_memory_config_places_the_output(aten_typecast_op, device, memory_config):
    """memory_config is only the output's placement (None: DRAM interleaved); the input stays in DRAM."""
    src, dst, shape = "float32", "bfloat16", (1, 1, 64, 256)
    x = make_input(shape, src, dst, seed=3)
    tx, out = _convert(aten_typecast_op, x, src, dst, device, memory_config)
    assert_converted(out, x, dst, memory_config)
    assert tx.memory_config().buffer_type == ttnn.BufferType.DRAM


COPIES_AND_A_CONVERSION = [
    pytest.param("float32", "float32", id="float32"),
    pytest.param("bfloat16", "bfloat16", id="bfloat16"),
    pytest.param("int32", "int32", id="int32"),
    pytest.param("bool", "bool", id="bool"),
    pytest.param(F8, F8, id="float8_e4m3fn"),
    pytest.param("int64", "int32", id="int64-int32_same_holder"),
    pytest.param("int8", "int16", id="int8-int16_same_holder"),
    pytest.param(F8, "bfloat16", id="f8-bf16_same_holder"),
    pytest.param("float32", "bfloat16", id="f32-bf16_conversion"),
]


@pytest.mark.parametrize("src,dst", COPIES_AND_A_CONVERSION)
def test_output_is_a_new_buffer_and_input_is_untouched(aten_typecast_op, device, src, dst):
    """Every call, a copy (src == dst, or a pair whose holder keeps every value) included, returns a freshly allocated
    tensor, never x; x keeps its values; the output outlives x."""
    shape = (1, 1, 64, 96)
    x = make_input(shape, src, dst, seed=4)
    tx, out = _convert(aten_typecast_op, x, src, dst, device)
    assert out is not tx
    assert out.buffer_address() != tx.buffer_address(), "the output must be a new buffer, not x's"
    assert_converted(out, x, dst)
    assert_converted(tx, x, src)  # x is untouched: still x in src's holder
    ttnn.deallocate(tx)
    assert_converted(out, x, dst)


def test_output_feeds_other_ops(aten_typecast_op, device):
    """The output is an ordinary device tensor: the op's own next call and a ttnn op consume it. int32 -> float32 ->
    bfloat16 is torch's x.to(float32).to(bfloat16), and doubling a bfloat16 is exact."""
    shape = (1, 1, 64, 128)
    x = make_input(shape, "int32", "bfloat16", seed=5)
    tx = to_device(x, "int32", device)
    f = aten_typecast_op(tx, src="int32", dst="float32")
    _dispatched_once(aten_typecast_op)
    b = aten_typecast_op(f, src="float32", dst="bfloat16")
    _dispatched_once(aten_typecast_op)
    assert_converted(f, x, "float32")
    assert_converted(b, x.to(torch.float32), "bfloat16")
    doubled = ttnn.to_torch(ttnn.add(b, b)).reshape(shape)
    assert torch.equal(doubled, x.to(torch.float32).to(torch.bfloat16) * 2)


# --------------------------------------------------------------------------- refusals and the API

HOLDER_MISMATCH = "(?i)holder|dtype"
_TORCH_OF = {ttnn.float32: torch.float32, ttnn.bfloat16: torch.bfloat16, ttnn.int32: torch.int32}


def _tensor(device, dtype, layout=ttnn.TILE_LAYOUT, shape=(32, 64)):
    torch.manual_seed(0)
    v = (torch.randn(shape) * 100).to(_TORCH_OF[dtype])
    return ttnn.from_torch(v, dtype=dtype, layout=layout, device=device, memory_config=DRAM)


TILE, ROW_MAJOR = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT

REFUSALS = [
    # contract violations: ValueError, naming the offending value
    pytest.param("float64", "float32", ttnn.float32, TILE, ValueError, "float64", id="unknown_src"),
    pytest.param("float32", "half", ttnn.float32, TILE, ValueError, "half", id="unknown_dst"),
    pytest.param("Float32", "bfloat16", ttnn.float32, TILE, ValueError, "Float32", id="src_name_is_exact"),
    pytest.param("bfloat16", "float32", ttnn.float32, TILE, ValueError, HOLDER_MISMATCH, id="f32_tensor_as_bf16"),
    pytest.param("float32", "bfloat16", ttnn.bfloat16, TILE, ValueError, HOLDER_MISMATCH, id="bf16_tensor_as_f32"),
    pytest.param("int64", "float32", ttnn.bfloat16, TILE, ValueError, HOLDER_MISMATCH, id="bf16_tensor_as_int64"),
    pytest.param("bool", "int32", ttnn.int32, TILE, ValueError, HOLDER_MISMATCH, id="int32_tensor_as_bool"),
    pytest.param(F8, "float32", ttnn.float32, TILE, ValueError, HOLDER_MISMATCH, id="f32_tensor_as_f8"),
    # support refusal: SUPPORTED["layout"] is TILE only -> NotImplementedError (UnsupportedAxisValue)
    pytest.param("float32", "bfloat16", ttnn.float32, ROW_MAJOR, NotImplementedError, "(?i)layout", id="row_major_f32"),
    pytest.param("int32", "int8", ttnn.int32, ROW_MAJOR, NotImplementedError, "(?i)layout", id="row_major_int32"),
    # contract violations come before the support refusal
    pytest.param("float32", "half", ttnn.float32, ROW_MAJOR, ValueError, "half", id="unknown_dst_before_layout"),
    pytest.param(
        "bfloat16", "float32", ttnn.float32, ROW_MAJOR, ValueError, HOLDER_MISMATCH, id="holder_before_layout"
    ),
]


@pytest.mark.parametrize("src,dst,x_dtype,layout,error,match", REFUSALS)
def test_refusals(aten_typecast_op, device, expect_error, src, dst, x_dtype, layout, error, match):
    x = _tensor(device, x_dtype, layout)
    with expect_error(error, match):
        aten_typecast_op(x, src=src, dst=dst)


def test_src_and_dst_are_keyword_only_and_required(aten_typecast_op, device, expect_error):
    x = _tensor(device, ttnn.float32)
    with expect_error(TypeError, ""):
        aten_typecast_op(x, "float32", "bfloat16")
    with expect_error(TypeError, ""):
        aten_typecast_op(x, dst="bfloat16")
    with expect_error(TypeError, ""):
        aten_typecast_op(x, src="float32")


@pytest.mark.parametrize(
    "src,dst",
    [
        pytest.param(ttnn.float32, "bfloat16", id="ttnn_dtype_src"),
        pytest.param("float32", torch.bfloat16, id="torch_dtype_dst"),
        pytest.param("float32", None, id="none_dst"),
    ],
)
def test_dtype_names_must_be_strings(aten_typecast_op, device, expect_error, src, dst):
    """src and dst are torch dtype *names*. The source refuses anything else with ValueError (not one of the names);
    a binding that types them as strings refuses with TypeError. Either is a refusal; silently converting is not."""
    x = _tensor(device, ttnn.float32)
    with expect_error((ValueError, TypeError), ""):
        aten_typecast_op(x, src=src, dst=dst)


# --------------------------------------------------------------------------- program cache sequences


@contextlib.contextmanager
def _misses_forbidden(device):
    device.set_program_cache_misses_allowed(False)
    try:
        yield
    finally:
        device.set_program_cache_misses_allowed(True)


def _start_cold(device):
    """A known cache state: caching on, no entries (the module shares one device)."""
    device.enable_program_cache()
    device.clear_program_cache()
    assert device.num_program_cache_entries() == 0


def _call(op, device, tx, *, hit, **kwargs):
    """One call; returns (output, program-cache entries it added), counted around the call only (uploads and readbacks
    stay outside). hit=True forbids cache misses during the call, so a miss raises instead of compiling: the call
    provably reused a program."""
    before = device.num_program_cache_entries()
    if hit:
        with _misses_forbidden(device):
            out = op(tx, **kwargs)
    else:
        out = op(tx, **kwargs)
    _dispatched_once(op)
    return out, device.num_program_cache_entries() - before


FRESH = [
    pytest.param("float32", "bfloat16", (1, 1, 96, 320), id="rne-30_tiles"),
    pytest.param("int32", "int8", (3, 50, 200), id="wrap8-one_tile_per_core-partial_tiles"),
    pytest.param("bfloat16", "float32", MULTI_BLOCK, id="widen-multi_block"),
    pytest.param("bfloat16", "bfloat16", (1, 1, 64, 64), id="copy"),
]


@pytest.mark.parametrize("src,dst,shape", FRESH)
def test_cache_fresh_buffers_and_data_reuse_the_program(aten_typecast_op, device, src, dst, shape):
    """A -> new A -> new A. The first call compiles one program (one fused program per call); the next two, on fresh
    inputs (new buffers, new data) with every earlier tensor still alive, must hit it and still read their own input and
    write their own output: a buffer address frozen at the miss would read stale data or overwrite an earlier output."""
    _start_cold(device)
    kept = []
    for i in range(3):
        x = make_input(shape, src, dst, seed=100 + i)
        tx = to_device(x, src, device)
        out, added = _call(aten_typecast_op, device, tx, hit=i > 0, src=src, dst=dst)
        assert added == (1 if i == 0 else 0), f"call {i} added {added} program-cache entries"
        assert_converted(out, x, dst)
        kept.append((x, tx, out))
    addresses = [t.buffer_address() for _, tx, out in kept for t in (tx, out)]
    assert len(set(addresses)) == len(addresses), f"live buffers share addresses: {addresses}"
    for x, tx, out in kept:  # nothing a later call did changed an earlier call's output or input
        assert_converted(out, x, dst)
        assert_converted(tx, x, src)


RECIPE_GROUPS = [
    # (src, input distribution's dst, dsts that share the output holder but not the recipe)
    pytest.param("int32", "int16", ("int16", "int8", "uint8", "int32"), id="int32_to_int32_holder"),
    pytest.param("float32", F8, ("bfloat16", F8, "bool"), id="f32_to_bf16_holder"),
    pytest.param("bfloat16", F8, ("bfloat16", F8, "bool"), id="bf16_to_bf16_holder"),
]


@pytest.mark.parametrize("src,dist,dsts", RECIPE_GROUPS)
def test_cache_recipe_is_part_of_the_program(aten_typecast_op, device, src, dist, dsts):
    """A -> B -> C -> A -> B -> C on one input spec, dsts whose output holder is the same: only the recipe (wrap16 /
    wrap8 / wrapu8 / copy; rne_bf16 or copy / e4m3 / nonzero_f) differs, and it is compiled into the program, so each
    dst needs its own program (a reused one would give another dst's values) and each is reused on return."""
    shape = (1, 1, 64, 128)
    _start_cold(device)
    for rnd in range(2):
        x = make_input(shape, src, dist, seed=200 + rnd)
        for dst in dsts:
            tx = to_device(x, src, device)
            out, added = _call(aten_typecast_op, device, tx, hit=rnd > 0, src=src, dst=dst)
            assert added == (1 if rnd == 0 else 0), f"round {rnd}, {src} -> {dst} added {added} entries"
            assert_converted(out, x, dst)


def test_cache_output_placement(aten_typecast_op, device):
    """absent -> explicit DRAM -> L1 -> absent -> L1. None means DRAM interleaved, so explicit DRAM reuses its program;
    L1 may need its own (the writer's buffer type) or not; every placement is reused on return and honoured."""
    src, dst, shape = "bfloat16", "float32", (1, 1, 128, 256)
    _start_cold(device)
    steps = [(None, 1), (DRAM, 0), (L1, None), (None, 0), (L1, 0)]  # (memory_config, entries added; None: 0 or 1)
    for i, (memory_config, want) in enumerate(steps):
        x = make_input(shape, src, dst, seed=300 + i)
        tx = to_device(x, src, device)
        kwargs = {} if memory_config is None else {"memory_config": memory_config}
        out, added = _call(aten_typecast_op, device, tx, hit=want == 0, src=src, dst=dst, **kwargs)
        if want is None:
            assert added in (0, 1), f"step {i} added {added} entries"
        else:
            assert added == want, f"step {i} ({memory_config}) added {added} entries, expected {want}"
        assert_converted(out, x, dst, memory_config)


def test_cache_shape_changes(aten_typecast_op, device):
    """S1 -> S2 -> S3 -> S4 -> S1 -> S2 -> S4, one pair. S2 has S1's 8 tiles but partial ones, S3 S1's tiles over two
    batches, S4 two more tiles. A new shape may need its own program or reuse one (the source's program depends on the
    work split, not on the logical shape); each is reused on return, and every output has its own shape and values."""
    src, dst = "float32", "bfloat16"
    s1, s2, s3, s4 = (1, 1, 64, 128), (1, 1, 50, 100), (2, 1, 32, 128), (1, 1, 64, 160)
    _start_cold(device)
    steps = [(s1, 1), (s2, None), (s3, None), (s4, None), (s1, 0), (s2, 0), (s4, 0)]
    for i, (shape, want) in enumerate(steps):
        x = make_input(shape, src, dst, seed=400 + i)
        tx = to_device(x, src, device)
        out, added = _call(aten_typecast_op, device, tx, hit=want == 0, src=src, dst=dst)
        if want is None:
            assert added in (0, 1), f"step {i} {shape} added {added} entries"
        else:
            assert added == want, f"step {i} {shape} added {added} entries, expected {want}"
        assert_converted(out, x, dst)
        if _non_aligned(shape):
            assert_tile_padding_zero(out)


def test_cache_refusals_leave_a_warm_program_usable(aten_typecast_op, device, expect_error):
    """valid -> invalid (x3) -> valid. A warmed (src, dst, shape) still refuses a wrong holder, an unknown dst and a
    ROW_MAJOR input with their own exceptions, adds no program for them, and the next valid call hits and is correct."""
    src, dst, shape = "float32", "int16", (1, 1, 64, 64)
    _start_cold(device)
    x = make_input(shape, src, dst, seed=500)
    out, added = _call(aten_typecast_op, device, to_device(x, src, device), hit=False, src=src, dst=dst)
    assert added == 1
    assert_converted(out, x, dst)

    before = device.num_program_cache_entries()
    wrong_holder = to_device(make_input(shape, "bfloat16", dst, seed=501), "bfloat16", device)
    with expect_error(ValueError, HOLDER_MISMATCH):
        aten_typecast_op(wrong_holder, src=src, dst=dst)
    with expect_error(ValueError, "half"):
        aten_typecast_op(to_device(x, src, device), src=src, dst="half")
    with expect_error(NotImplementedError, "(?i)layout"):
        aten_typecast_op(to_device(x, src, device, layout=ROW_MAJOR), src=src, dst=dst)
    assert device.num_program_cache_entries() == before, "a refused call added a program-cache entry"

    x2 = make_input(shape, src, dst, seed=502)
    out2, added = _call(aten_typecast_op, device, to_device(x2, src, device), hit=True, src=src, dst=dst)
    assert added == 0
    assert_converted(out2, x2, dst)
