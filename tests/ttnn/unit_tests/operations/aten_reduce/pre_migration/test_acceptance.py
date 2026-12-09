# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Pre-migration acceptance suite for ``ttnn.operations.aten_reduce:aten_reduce``.

Every test calls the operation through the ``aten_reduce_op`` fixture. The same file runs before the port
(``source``: the Python ``ttnn.generic_op`` route) and after it (``native``: the registered C++ op that the
public path then aliases).

Route selection (test-only, read at test setup):
    TT_PRE_MIGRATION_MODE   ``source`` (default) | ``native``
    TT_PRE_MIGRATION_ENTRY  ``module.path:callable``. Source mode accepts only the declared source entry.
                            Native mode requires it, requires a different entry *string* (the op's
                            registered name) and a registered C++ op (``is_cpp_operation``).

Contract under test (``ttnn/ttnn/operations/aten_reduce/aten_reduce.py``, ``op_requirements.md``):
    aten_reduce(x, dims, *, op, keepdim=False, src=None, memory_config=None) -> Tensor | (values, indices)
    - torch's ``op`` in {sum, mean, prod, amax, amin, max, min, argmax, argmin, all, any} over ``dims`` (an int, a
      sequence, or None for every dim; torch's rule for negative dims), giving torch's result shape (a 0-dim result as
      [1]) and torch's result dtype in its holder: float32; bfloat16 and bool (0 / 1) in bfloat16; every integer in
      int32 (sum / prod of an integer or bool wrap modulo 2^32; all / any give bool, or uint8 for a uint8 x). max / min
      return the tuple (values, indices); argmax / argmin return int32 indices (dims None: the row-major flat index).
    - x: a float32 / bfloat16 / int32 holder, TILE layout, interleaved in DRAM or L1; ``src`` names x's torch dtype
      (bool, int64, int16, int8, uint8 cannot be told from the holder). Every output: TILE, interleaved in
      ``memory_config`` (default DRAM), zeros in its tile padding, a fresh buffer; x is never written.
    - Refusals, in validate order: ValueError for an unknown op or src, a non-holder x dtype or one that is not src's
      holder, a rank-0 x or a dim of size 0, empty / out-of-range / repeated dims, max / min without exactly one dim,
      argmax / argmin over several dims, mean of an integer or bool x, argmax / argmin of a bool x, a sharded x or a
      sharded memory_config; ``UnsupportedAxisValue`` (a NotImplementedError) for a ROW_MAJOR x, the only SUPPORTED axis
      a call can miss. EXCLUSIONS is empty, so ``ExcludedCell`` cannot be reached.
    - One program per call (one ``ttnn.generic_op`` dispatch on the source). The program depends on x's shape, the
      dims, keepdim, op, dtypes and placement; buffer addresses are per-call values (a fresh x on a warm cache hits).
      There is no other per-call scalar: mean's 1/n follows the shape.

Files: this one (planner branches with their miss-then-hit cache sequence, API, refusals, cache transitions,
integration) and ``test_golden_cut.py`` (the golden coverage cut). Every output is checked against the golden suite's
independent CPU reference and comparison (``reduce_cases.py``).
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

SOURCE_ENTRY = "ttnn.operations.aten_reduce:aten_reduce"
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
        if name.startswith("ttnn.operations.aten_reduce") or name.startswith("ttnn._ttnn.operations.generic"):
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
                raise AssertionError("native aten_reduce must not fall back to ttnn.generic_op")

            return raise_

        self.last_dispatches = 0
        with _patched_generic_op(forbid):
            return self.fn(*args, **kwargs)


_SESSION = {"calls": 0}


@pytest.fixture
def aten_reduce_op():
    mode, spec = _selection()
    module, fn = _resolve(spec)
    if mode == "native" and not getattr(fn, "is_cpp_operation", False):
        raise pytest.UsageError(f"native entry {spec} is not a registered C++ operation (is_cpp_operation unset)")
    entry = _Entry(mode, spec, module, fn)
    yield entry
    _SESSION["calls"] += entry.calls
    logger.info(
        f"aten_reduce acceptance: mode={mode} entry={spec} module={getattr(module, '__file__', module.__name__)} "
        f"calls={entry.calls} generic_dispatches={entry.generic_dispatches} session_calls={_SESSION['calls']}"
    )


# --------------------------------------------------------------------------- cases (written by the test writer)

import re

import torch

from tests.ttnn.unit_tests.operations.aten_reduce.pre_migration.reduce_cases import (
    Case,
    assert_untouched,
    check,
    outputs,
    upload,
)
from ttnn.operations._op_contract import UnsupportedAxisValue

# One device for the module (no device_params). Every cache test clears the program cache first and counts entries
# around the operation's call only, so the shared device gives each of them a known state.
pytestmark = pytest.mark.use_module_device

F32, BF16, I32 = "float32", "bfloat16", "int32"


def _fresh_cache(device):
    device.enable_program_cache()
    device.clear_program_cache()
    assert device.num_program_cache_entries() == 0, "the program cache did not clear"


def _call(op, device, tx, case, **extra):
    """One call of the operation on tx: (result, program-cache entries the call added). Counted around the call only,
    after the upload and before any readback. One program per call: on the source, exactly one generic_op."""
    before = device.num_program_cache_entries()
    result = op(tx, case.dims_arg, **case.kwargs(**extra))
    added = device.num_program_cache_entries() - before
    if op.mode == "source":
        assert op.last_dispatches == 1, f"one generic_op dispatch per call, got {op.last_dispatches}"
    return result, added


def _buffer(t):
    """t's buffer: (DRAM or L1, address); the two address spaces are separate."""
    return (t.memory_config().buffer_type, t.buffer_address())


def _distinct_buffers(live):
    """live: (x, result) pairs all still alive. Every x and every output has a buffer of its own."""
    ins = [_buffer(tx) for tx, _ in live]
    outs = [_buffer(out) for _, result in live for out in outputs(result)]
    assert len(set(ins)) == len(ins), f"the inputs share buffers: {ins}"
    assert len(set(outs)) == len(outs), f"outputs of different calls share buffers: {outs}"
    assert not set(ins) & set(outs), "an output shares an input's buffer"


# --------------------------------------------------------------------------- planner branches: miss, then fresh hits

# One case per program variant the public inputs reach (op_requirements.md / op_design.md regimes). Each runs as a
# cache sequence on a cleared cache: a first call that misses (one new program), then two calls on fresh x with other
# data and other live buffers that hit (no new program) and still give their own x's result.
BRANCHES = [
    # --- the last-dim keepdim variant: float sum / mean over the last dim with keepdim=True
    # one tile row of 2 tiles: the minimum work
    pytest.param(Case((32, 64), (-1,), "sum", F32, True), id="lastdim_sum_min_one_tile_row"),
    # 64 tile rows of 4 tiles: row split (whole tile rows per core)
    pytest.param(Case((1, 16, 128, 128), (-1,), "sum", F32, True), id="lastdim_sum_row_split"),
    # 111 tile rows (uneven over the grid: a partial last core); the last tile row holds 20 valid rows
    pytest.param(Case((3540, 64), (-1,), "mean", F32, True, "square"), id="lastdim_mean_row_split_uneven_h_masked"),
    # 4 tile rows of 64 tiles: each row split over a group of cores, partials gathered on its root
    pytest.param(Case((2, 64, 2048), (-1,), "sum", F32, True), id="lastdim_sum_w_split_gather"),
    # W split with a 1-column last tile (masked) and 8 valid rows (face-sparse reads)
    pytest.param(Case((1, 40, 4001), (-1,), "mean", F32, True, "square"), id="lastdim_mean_w_split_w_masked"),
    # bfloat16 x (float32 accumulation, one rounding), 8 rows in the tile, 8 columns in the last tile
    pytest.param(Case((1, 8, 1000), (-1,), "mean", BF16, True), id="lastdim_mean_bf16_face_sparse"),
    # --- the general stream: sums and means over any dims, keepdim either way
    # last dim, keepdim=False: each batch's results move from a tile column into a row
    pytest.param(Case((5, 40, 300), (-1,), "mean", F32, False), id="general_mean_row_collapse_drop"),
    # second-last dim (column collapse), keepdim
    pytest.param(Case((2, 96, 200), (1,), "sum", F32, True), id="general_sum_col_collapse_keep"),
    # both tile dims (row then column collapse) -> (3,)
    pytest.param(Case((3, 70, 50), (-2, -1), "sum", F32, False), id="general_sum_last_two_drop"),
    # an outer dim only: no collapse within the tile
    pytest.param(Case((4, 3, 64, 33), (0,), "mean", F32, True), id="general_mean_outer_keep"),
    # an outer dim with the last one (mixed)
    pytest.param(Case((2, 5, 40, 36), (1, 3), "sum", F32, False), id="general_sum_mixed_drop"),
    # every dim: one output tile fed by a 512-tile stream, split over a group of cores
    pytest.param(Case((4, 256, 512), None, "sum", F32, False), id="general_sum_all_dims_long_stream"),
    # 2 output tiles fed by 128-tile streams down the columns, split over groups
    pytest.param(Case((4096, 64), (0,), "sum", F32, False), id="general_sum_col_long_stream"),
    # bfloat16, a reduced H of 13 rows (face-sparse reads on the general stream)
    pytest.param(Case((3, 13, 256), (1,), "sum", BF16, True), id="general_sum_bf16_face_sparse_col"),
    # rank 1 -> (1,)
    pytest.param(Case((1000,), (0,), "sum", F32, False), id="general_sum_rank1"),
    # --- selections: values exact, the first index of tied extremes
    # the last-dim keepdim geometry
    pytest.param(Case((64, 256), (-1,), "amax", F32, True), id="select_amax_lastdim_keep"),
    # values and indices down the columns
    pytest.param(Case((3, 45, 70), (1,), "max", F32, False, "ties"), id="select_max_col_ties"),
    # values and indices over an outer dim, keepdim
    pytest.param(Case((5, 3, 40), (0,), "min", F32, True, "ties"), id="select_min_outer_ties_keep"),
    pytest.param(Case((6, 100), (-1,), "argmin", BF16, False, "ties"), id="select_argmin_bf16_ties"),
    # dims None: the row-major flat index over x's logical shape
    pytest.param(Case((3, 35, 50), None, "argmax", F32, False, "ties"), id="select_argmax_flat_ties"),
    # H = 1 and the stream is x's W: row-0 reads, single-element output (point gather); a 1-column last tile
    pytest.param(Case((1, 20001), (-1,), "argmax", F32, False), id="select_argmax_row_packed"),
    pytest.param(Case((1, 5000), (-1,), "max", BF16, True, "ties"), id="select_max_bf16_row_packed_keep"),
    # ties far apart along 4096 rows: the members of a group merge (value, index) partials in order
    pytest.param(Case((4096, 40), (0,), "argmax", F32, False, "ties"), id="select_argmax_col_long_stream_ties"),
    # int32 order keys, -2^31 in the padding
    pytest.param(Case((7, 300), (-1,), "amin", I32, True, "int"), id="select_amin_int32"),
    # an int8 x in its int32 holder, 2^31 - 128 in the padding
    pytest.param(Case((4, 33, 20), (0,), "amax", "int8", False, "int"), id="select_amax_int8_outer"),
    # --- elementwise folds: prod, all, any, the bool sum
    pytest.param(Case((40, 24), (0,), "prod", F32, False, "near_one"), id="fold_prod_f32_col"),
    pytest.param(Case((8, 50), (-1,), "prod", BF16, True, "near_one"), id="fold_prod_bf16_lastdim"),
    pytest.param(Case((5, 3, 40), (0,), "prod", I32, False, "small_int"), id="fold_prod_int32_outer"),
    # rows with a zero; the padding holds 0 (false), which must not count
    pytest.param(Case((12, 70), (-1,), "all", F32, False, "nonzero"), id="fold_all_f32_lastdim"),
    # bool x (bfloat16 0 / 1), one column with no True at all
    pytest.param(Case((3, 4, 40), (0, 2), "any", "bool", True, "mask"), id="fold_any_bool_mixed_keep"),
    # a uint8 x: the result is uint8 (int32 holder)
    pytest.param(Case((70, 40), (0,), "all", "uint8", False, "nonzero"), id="fold_all_uint8_col"),
    # a bool count: int64 (int32 holder)
    pytest.param(Case((6, 50), (0,), "sum", "bool", True, "mask"), id="fold_sum_bool_col_keep"),
    # --- integer sums: exact, wrapping modulo 2^32
    pytest.param(Case((5, 300), (-1,), "sum", "int64", True, "int"), id="int_sum_int64_lastdim_keep"),
    pytest.param(Case((6, 32, 40), (0,), "sum", "int16", False, "int"), id="int_sum_int16_outer"),
]


@pytest.mark.parametrize("case", BRANCHES)
def test_branch_miss_then_fresh_hits(aten_reduce_op, device, case):
    _fresh_cache(device)
    live = []
    for call, seed in enumerate((0, 1, 2)):
        x = case.make_x(seed)
        tx = upload(x, device, case)
        result, added = _call(aten_reduce_op, device, tx, case)
        expected = 1 if call == 0 else 0
        assert added == expected, f"call {call}: {added} new programs, expected {expected}"
        check(result, x, case)
        assert_untouched(tx, x)
        live.append((tx, result))
    _distinct_buffers(live)


# --------------------------------------------------------------------------- API


def test_dims_forms_agree(aten_reduce_op, device):
    # dims as an int, a tuple or a list, negative or not, in any order: torch's rule names the same reduction.
    last = Case((4, 40, 96), (2,), "sum", F32, True)
    x = last.make_x(0)
    tx = upload(x, device, last)
    for dims in (-1, 2, (2,), [-1]):
        check(aten_reduce_op(tx, dims, op="sum", keepdim=True), x, last)
    mixed = Case((4, 40, 96), (0, 2), "amax", F32, False)
    x = mixed.make_x(1)
    tx = upload(x, device, mixed)
    for dims in ((0, 2), [-1, 0], [2, -3]):
        check(aten_reduce_op(tx, dims, op="amax"), x, mixed)


def test_defaults(aten_reduce_op, device):
    # keepdim False, src None (x's holder names its dtype), memory_config None (DRAM interleaved).
    mean = Case((6, 50, 70), (1,), "mean", F32, False)
    x = mean.make_x(0)
    check(aten_reduce_op(upload(x, device, mean), [1], op="mean"), x, mean)
    int_sum = Case((5, 60), (-1,), "sum", I32, False, "int")
    x = int_sum.make_x(1)
    check(aten_reduce_op(upload(x, device, int_sum), [-1], op="sum"), x, int_sum)
    # src naming the holder's own dtype is the default spelled out
    bf16_max = Case((4, 70), (0,), "max", BF16, False, "ties")
    x = bf16_max.make_x(2)
    check(aten_reduce_op(upload(x, device, bf16_max), [0], op="max", src="bfloat16"), x, bf16_max)


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(Case((3, 40, 64), (-3,), "sum", F32, False), id="dim_minus_rank"),
        pytest.param(Case((3, 40, 64), (2,), "amax", F32, True), id="dim_rank_minus_one"),
        pytest.param(Case((3, 40, 64), None, "argmax", F32, False, "ties"), id="argmax_dims_none"),
        pytest.param(Case((3, 40, 64), (1,), "max", F32, True, "ties"), id="max_one_dim"),
        pytest.param(Case((1,), (0,), "sum", F32, True), id="rank1_one_element"),
        pytest.param(Case((2, 77), (-1,), "argmax", BF16, False), id="argmax_bf16"),
        pytest.param(Case((4, 64), (-1,), "sum", "bool", False, "mask"), id="bool_sum_src"),
    ],
)
def test_valid_just_inside_the_limits(aten_reduce_op, device, case):
    x = case.make_x(0)
    tx = upload(x, device, case)
    check(aten_reduce_op(tx, case.dims_arg, **case.kwargs()), x, case)


L1, DRAM = ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG


@pytest.mark.parametrize(
    ("x_memory", "out_memory"),
    [
        pytest.param(DRAM, L1, id="x_dram_out_l1"),
        pytest.param(L1, None, id="x_l1_out_default"),
        pytest.param(L1, L1, id="x_l1_out_l1"),
        pytest.param(DRAM, DRAM, id="x_dram_out_dram_explicit"),
    ],
)
def test_memory_configs(aten_reduce_op, device, x_memory, out_memory):
    # x in DRAM or L1, the outputs where memory_config says (DRAM by default); both outputs of max follow it.
    for case in (
        Case((64, 2048), (-1,), "mean", F32, True, "square"),  # the last-dim keepdim variant
        Case((2, 50, 70), (1,), "max", F32, False, "ties"),  # the general stream, two outputs
        Case((8, 300), (-1,), "sum", "int64", False, "int"),  # the int32 sum
    ):
        x = case.make_x(0)
        tx = upload(x, device, case, memory_config=x_memory)
        result = aten_reduce_op(tx, case.dims_arg, **case.kwargs(memory_config=out_memory))
        check(result, x, case, memory_config=out_memory)
        assert_untouched(tx, x)


def test_same_input_twice_gives_fresh_outputs(aten_reduce_op, device):
    # The same live x twice: the second call hits and writes new output buffers; the first outputs keep their values.
    case = Case((3, 45, 70), (1,), "max", F32, False, "ties")
    _fresh_cache(device)
    x = case.make_x(0)
    tx = upload(x, device, case)
    first, added_first = _call(aten_reduce_op, device, tx, case)
    second, added_second = _call(aten_reduce_op, device, tx, case)
    assert (added_first, added_second) == (1, 0)
    check(first, x, case)
    check(second, x, case)
    assert_untouched(tx, x)
    outs = [_buffer(out) for out in outputs(first) + outputs(second)]
    assert len(set(outs)) == len(outs) and _buffer(tx) not in outs


# --------------------------------------------------------------------------- refusals


def _tensor(device, shape, *, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, memory_config=None, torch_dtype=None):
    t = torch.ones(shape, dtype=torch_dtype or (torch.int32 if dtype == ttnn.int32 else torch.float32))
    return ttnn.from_torch(t, dtype=dtype, layout=layout, device=device, memory_config=memory_config)


def _height_sharded():
    # (64, 64) as two 32 x 64 shards on two cores
    return ttnn.create_sharded_memory_config(
        shape=(32, 64),
        core_grid=ttnn.CoreGrid(y=1, x=2),
        strategy=ttnn.ShardStrategy.HEIGHT,
        use_height_and_width_as_shard_shape=True,
    )


def _f32(shape):
    return lambda device: _tensor(device, shape)


# (make x, dims, kwargs, error, message). Each input breaks exactly one rule, so validate's order does not decide which
# message it gets; a callable kwarg value is built at test time.
REFUSALS = [
    pytest.param(_f32((32, 64)), [-1], {"op": "median"}, ValueError, "op 'median' is not one of", id="op_unknown"),
    pytest.param(
        _f32((32, 64)),
        [-1],
        {"op": "sum", "src": "float64"},
        ValueError,
        "src 'float64' is not one of",
        id="src_unknown",
    ),
    pytest.param(
        lambda device: _tensor(device, (32, 64), dtype=ttnn.bfloat8_b),
        [-1],
        {"op": "sum"},
        ValueError,
        "is not a holder",
        id="x_dtype_not_a_holder",
    ),
    pytest.param(
        _f32((32, 64)),
        [-1],
        {"op": "sum", "src": "int64"},
        ValueError,
        "is not src int64's holder",
        id="x_dtype_not_src_holder",
    ),
    pytest.param(
        lambda device: ttnn.from_torch(torch.tensor(1.5), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device),
        None,
        {"op": "sum"},
        ValueError,
        "x is rank 0",
        id="x_rank_0",
    ),
    pytest.param(_f32((2, 0, 32)), [-1], {"op": "sum"}, ValueError, "has a dim of size 0", id="x_dim_of_size_0"),
    pytest.param(_f32((2, 32, 64)), [], {"op": "sum"}, ValueError, "dims is empty", id="dims_empty"),
    pytest.param(
        _f32((2, 32, 64)), [3], {"op": "sum"}, ValueError, "dim 3 out of range for a rank-3 x", id="dim_above_range"
    ),
    pytest.param(
        _f32((2, 32, 64)), [-4], {"op": "sum"}, ValueError, "dim -4 out of range for a rank-3 x", id="dim_below_range"
    ),
    pytest.param(_f32((2, 32, 64)), [1, -2], {"op": "sum"}, ValueError, "name a dim twice", id="dims_name_a_dim_twice"),
    pytest.param(_f32((32, 64)), None, {"op": "max"}, ValueError, "max takes exactly one dim", id="max_dims_none"),
    pytest.param(_f32((2, 32, 64)), [1, 2], {"op": "min"}, ValueError, "min takes exactly one dim", id="min_two_dims"),
    pytest.param(
        _f32((2, 32, 64)), [0, 2], {"op": "argmax"}, ValueError, "argmax takes one dim or None", id="argmax_two_dims"
    ),
    pytest.param(
        lambda device: _tensor(device, (32, 64), dtype=ttnn.int32),
        [-1],
        {"op": "mean"},
        ValueError,
        "mean of a int32 x is undefined",
        id="mean_of_int32",
    ),
    pytest.param(
        lambda device: _tensor(device, (32, 64), dtype=ttnn.int32),
        [-1],
        {"op": "mean", "src": "uint8"},
        ValueError,
        "mean of a uint8 x is undefined",
        id="mean_of_uint8_src",
    ),
    pytest.param(
        lambda device: _tensor(device, (32, 64), dtype=ttnn.bfloat16),
        [-1],
        {"op": "mean", "src": "bool"},
        ValueError,
        "mean of a bool x is undefined",
        id="mean_of_bool",
    ),
    pytest.param(
        lambda device: _tensor(device, (32, 64), dtype=ttnn.bfloat16),
        [-1],
        {"op": "argmin", "src": "bool"},
        ValueError,
        "argmin of a bool x is undefined",
        id="argmin_of_bool",
    ),
    pytest.param(
        lambda device: _tensor(device, (64, 64), memory_config=_height_sharded()),
        [-1],
        {"op": "sum"},
        ValueError,
        "x must be interleaved, not sharded",
        id="x_sharded",
    ),
    pytest.param(
        _f32((64, 64)),
        [-1],
        {"op": "sum", "memory_config": _height_sharded},
        ValueError,
        "memory_config must be interleaved, not sharded",
        id="memory_config_sharded",
    ),
    pytest.param(
        lambda device: _tensor(device, (32, 64), layout=ttnn.ROW_MAJOR_LAYOUT),
        [-1],
        {"op": "sum"},
        UnsupportedAxisValue,
        "layout=",
        id="layout_row_major",
    ),
]


@pytest.mark.parametrize(("make_x", "dims", "kwargs", "error", "message"), REFUSALS)
def test_refusal(aten_reduce_op, device, expect_error, make_x, dims, kwargs, error, message):
    x = make_x(device)
    kwargs = {name: (value() if callable(value) else value) for name, value in kwargs.items()}
    with expect_error(error, re.escape(message)):
        aten_reduce_op(x, dims, **kwargs)


def test_unsupported_axis_value_is_a_not_implemented_error():
    # The registry contract: a support refusal is caught by `except NotImplementedError` too.
    assert issubclass(UnsupportedAxisValue, NotImplementedError)


# --------------------------------------------------------------------------- cache transitions

BASE = Case((64, 128), (-1,), "sum", F32, True)


@pytest.mark.parametrize(
    "change",
    [
        pytest.param({"shape": (96, 128)}, id="shape"),  # 2 -> 3 tile rows: another geometry and core split
        pytest.param({"dims": (0,)}, id="dims"),  # last dim -> second-last: another stream and collapse
        pytest.param({"keepdim": False}, id="keepdim"),  # the last-dim keepdim variant -> the general stream
        pytest.param({"op": "mean"}, id="op_mean"),  # sum -> mean: the 1/n scale
        pytest.param({"op": "amax"}, id="op_select"),  # sum -> a selection: another compute variant
        pytest.param({"src": BF16}, id="dtype"),  # float32 -> bfloat16 x and result: other data formats
    ],
)
def test_cache_program_field_a_b_a(aten_reduce_op, device, change):
    # A -> B -> A, B changing one field that needs another program (a miss), then A again on a fresh x: a hit.
    other = BASE.replace(**change)
    _fresh_cache(device)
    live = []
    for step, (case, seed, expected) in enumerate(((BASE, 0, 1), (other, 1, 1), (BASE, 2, 0))):
        x = case.make_x(seed)
        tx = upload(x, device, case)
        result, added = _call(aten_reduce_op, device, tx, case)
        assert added == expected, f"step {step} ({case}): {added} new programs, expected {expected}"
        check(result, x, case)
        live.append((tx, result))
    _distinct_buffers(live)


INT_SUM = Case((8, 200), (-1,), "sum", I32, False, "int")


@pytest.mark.parametrize(
    ("a", "a_extra", "b", "b_extra", "b_x_memory"),
    [
        # memory_config absent -> present (L1) -> absent: the outputs follow it each time
        pytest.param(BASE, {}, BASE, {"memory_config": L1}, None, id="memory_config_absent_l1_absent"),
        # src absent -> naming x's own holder dtype -> absent: the same reduction spelled out
        pytest.param(BASE, {}, BASE, {"src": F32}, None, id="src_absent_named_absent"),
        # an int32 x as int32, then as int64 (the same holder and result holder), then as int32 again
        pytest.param(INT_SUM, {}, INT_SUM.replace(src="int64"), {}, None, id="int_src_int32_int64_int32"),
        # x in DRAM -> x in L1 -> x in DRAM
        pytest.param(BASE, {}, BASE, {}, L1, id="x_dram_l1_dram"),
    ],
)
def test_cache_per_call_values_a_b_a(aten_reduce_op, device, a, a_extra, b, b_extra, b_x_memory):
    # Per-call values that may or may not need another program (the source and a port may key them differently): B
    # adds at most one program, the return to A always hits, and every output follows its own call.
    _fresh_cache(device)
    live = []
    steps = ((a, a_extra, None, 0, (1,)), (b, b_extra, b_x_memory, 1, (0, 1)), (a, a_extra, None, 2, (0,)))
    for step, (case, extra, x_memory, seed, allowed) in enumerate(steps):
        x = case.make_x(seed)
        tx = upload(x, device, case, memory_config=x_memory)
        result, added = _call(aten_reduce_op, device, tx, case, **extra)
        assert added in allowed, f"step {step}: {added} new programs, expected one of {allowed}"
        check(result, x, case, memory_config=extra.get("memory_config"))
        live.append((tx, result))
    _distinct_buffers(live)


def test_cache_invalid_call_between_valid_calls(aten_reduce_op, device, expect_error):
    # valid -> invalid -> invalid -> valid: a warm cache still refuses, adds nothing, and the next valid call hits.
    _fresh_cache(device)
    x0 = BASE.make_x(0)
    tx0 = upload(x0, device, BASE)
    result0, added = _call(aten_reduce_op, device, tx0, BASE)
    assert added == 1
    check(result0, x0, BASE)
    warm = device.num_program_cache_entries()
    with expect_error(ValueError, re.escape("dim 2 out of range for a rank-2 x")):
        aten_reduce_op(tx0, [2], op="sum", keepdim=True)
    with expect_error(ValueError, re.escape("memory_config must be interleaved, not sharded")):
        aten_reduce_op(tx0, [-1], op="sum", keepdim=True, memory_config=_height_sharded())
    assert device.num_program_cache_entries() == warm, "a refused call changed the program cache"
    x1 = BASE.make_x(1)
    tx1 = upload(x1, device, BASE)
    result1, added = _call(aten_reduce_op, device, tx1, BASE)
    assert added == 0
    check(result1, x1, BASE)
    assert_untouched(tx0, x0)
    _distinct_buffers([(tx0, result0), (tx1, result1)])


def test_cache_invalid_call_on_a_cold_cache(aten_reduce_op, device, expect_error):
    # A sequence that starts with a refusal: nothing is cached, then the valid call misses and the next one hits.
    case = Case((3, 45, 70), (1,), "max", F32, False, "ties")
    _fresh_cache(device)
    x0 = case.make_x(0)
    tx0 = upload(x0, device, case)
    with expect_error(ValueError, re.escape("max takes exactly one dim")):
        aten_reduce_op(tx0, None, op="max")
    assert device.num_program_cache_entries() == 0
    live = []
    for seed, expected in ((1, 1), (2, 0)):
        x = case.make_x(seed)
        tx = upload(x, device, case)
        result, added = _call(aten_reduce_op, device, tx, case)
        assert added == expected
        check(result, x, case)
        live.append((tx, result))
    _distinct_buffers(live)


# --------------------------------------------------------------------------- integration


def test_outputs_feed_the_next_reduction(aten_reduce_op, device):
    # RMSNorm's mean (keepdim) feeds a sum over every dim; max's values feed argmax and its int32 indices feed amax.
    mean = Case((2, 64, 1024), (-1,), "mean", F32, True, "square")
    x = mean.make_x(0)
    m = aten_reduce_op(upload(x, device, mean), [-1], op="mean", keepdim=True)
    check(m, x, mean)
    host_m = ttnn.to_torch(m)
    check(aten_reduce_op(m, None, op="sum"), host_m, Case(tuple(host_m.shape), None, "sum", F32, False))

    pair = Case((4, 50, 70), (1,), "max", F32, False, "ties")
    x = pair.make_x(1)
    values, indices = aten_reduce_op(upload(x, device, pair), [1], op="max")
    check((values, indices), x, pair)
    host_values, host_indices = ttnn.to_torch(values), ttnn.to_torch(indices)
    check(aten_reduce_op(values, [-1], op="argmax"), host_values, Case((4, 70), (-1,), "argmax", F32, False))
    check(aten_reduce_op(indices, None, op="amax"), host_indices, Case((4, 70), None, "amax", I32, False))
