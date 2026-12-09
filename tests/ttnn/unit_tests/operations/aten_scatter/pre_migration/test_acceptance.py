# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Pre-migration acceptance suite for ``ttnn.operations.aten_scatter:aten_scatter``.

Every test calls the operation through the ``aten_scatter_op`` fixture. The same file runs before the port
(``source``: the Python ``ttnn.generic_op`` route) and after it (``native``: the registered C++ op that the
public path then aliases).

Route selection (test-only, read at test setup):
    TT_PRE_MIGRATION_MODE   ``source`` (default) | ``native``
    TT_PRE_MIGRATION_ENTRY  ``module.path:callable``. Source mode accepts only the declared source entry.
                            Native mode requires it, requires a different entry *string* (the op's
                            registered name) and a registered C++ op (``is_cpp_operation``).

Contract under test, ``aten_scatter(x, dim, index, src, *, mode, reduce=None, include_self=True, memory_config=None)``:
- In place: the call writes x's own buffer and returns x (same buffer, shape, dtype, layout, memory config); the index
  and src (and their tile padding) are never written. index_copy: a 1-D index along dim, src x's shape with len(index)
  at dim. scatter: an index of x's rank, no larger than x along the other dims, src no smaller than the index (only its
  index-shaped corner is read). src may be a Python bool / int / float: torch's conversion into x's dtype.
- reduce None (a plain write, bit-exact; duplicate entries leave one of the colliding values, never a mix) | "sum" |
  "prod" | "mean" | "amax" | "amin", include_self either way (meaningless without a reduce). Untouched elements keep
  their bits; x's tile padding keeps its fill or becomes zero. An empty index is a no-op: nothing is dispatched.
- Supported: x bfloat16 / float32 / int32, index int32, src x's dtype; TILE, interleaved; rank 1..8; every dim_kind
  (rows, cols, outer) and alignment (tile_aligned, non_aligned). Accuracy: the golden helpers' reference and bounds.
- Refusals: ValueError for every malformed call (argument types, dtypes, host storage, rank, a size-0 dim, dim, shapes
  per mode, a number x's dtype cannot hold, the index or src being x's own buffer, sharded placement, a memory_config
  other than x's). NotImplementedError (the source's UnsupportedAxisValue) for a non-TILE x, index or src. EXCLUSIONS
  is empty, so no call reaches ExcludedCell. A refused call builds no program and leaves x as it was.
- Program cache: one program per call. Fresh buffers, new data (x, index, src) and a new number src value hit the
  cached program; dtype, reduce and mode select another one.

Files: this one (planner branches, every case a miss and then a hit on fresh buffers, cache sequences, aliasing,
refusals); ``test_golden_cut.py`` (the golden coverage cut); ``scatter_cases.py`` (the shared golden reference and
checks).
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

SOURCE_ENTRY = "ttnn.operations.aten_scatter:aten_scatter"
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
        if name.startswith("ttnn.operations.aten_scatter") or name.startswith("ttnn._ttnn.operations.generic"):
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
                raise AssertionError("native aten_scatter must not fall back to ttnn.generic_op")

            return raise_

        self.last_dispatches = 0
        with _patched_generic_op(forbid):
            return self.fn(*args, **kwargs)


_SESSION = {"calls": 0}


@pytest.fixture
def aten_scatter_op():
    mode, spec = _selection()
    module, fn = _resolve(spec)
    if mode == "native" and not getattr(fn, "is_cpp_operation", False):
        raise pytest.UsageError(f"native entry {spec} is not a registered C++ operation (is_cpp_operation unset)")
    entry = _Entry(mode, spec, module, fn)
    yield entry
    _SESSION["calls"] += entry.calls
    logger.info(
        f"aten_scatter acceptance: mode={mode} entry={spec} module={getattr(module, '__file__', module.__name__)} "
        f"calls={entry.calls} generic_dispatches={entry.generic_dispatches} session_calls={_SESSION['calls']}"
    )


# --------------------------------------------------------------------------- cases (written by the test writer)

import re

import torch

from eval.golden_tests.aten_scatter import helpers as golden
from tests.ttnn.unit_tests.operations.aten_scatter.pre_migration import scatter_cases as sc

# One device for the module: every test that counts cache entries starts from sc.fresh_cache (enabled and empty).
pytestmark = pytest.mark.use_module_device

BF16, F32, I32 = sc.BF16, sc.F32, sc.I32
TILE, ROW_MAJOR = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT


def _spec(inputs, dtype, reduce=None, include_self=True, **extras):
    """One call: inputs = (mode, x_shape, dim, index_shape, src_shape), src_shape None for a number src."""
    return {"inputs": inputs, "dtype": dtype, "reduce": reduce, "include_self": include_self, "extras": extras}


# One representative call per planner branch, reached through the public inputs (op_requirements' regimes):
# index_copy rows (a src-tile split; one position, whole tile rows, unsorted slots over an uneven split), cols (the
# destination-owned read-modify-write), outer (whole-tile moves); scatter (cross-core routing; dense permutations,
# sparse touched-only writes, the index-shaped corner of a larger src); a number src on every dim kind; partial tiles
# (non_aligned); the 4-byte dtypes; every reduction, include_self either way, duplicates included. Plain writes use the
# golden "random" bit patterns (NaN payloads, +-inf, -0.0, subnormals), so every case also checks bit-exact copies.
CASES = {
    # --- index_copy along rows
    "ic_rows_one_position_bf16": _spec(("index_copy", (1, 4, 512, 64), 2, (1,), (1, 4, 1, 64)), BF16, index="random1"),
    "ic_rows_tile_rows_neg_dim_bf16": _spec(
        ("index_copy", (1, 4, 256, 128), -2, (96,), (1, 4, 96, 128)), BF16, index="range:32"
    ),
    "ic_rows_unsorted_uneven_bf16": _spec(("index_copy", (3, 5, 100, 64), 2, (37,), (3, 5, 37, 64)), BF16),
    "ic_rows_head_dim_48_f32": _spec(("index_copy", (2, 4, 64, 48), 2, (9,), (2, 4, 9, 48)), F32),
    "ic_rows_rank8_bf16": _spec(("index_copy", (1, 1, 1, 1, 1, 2, 64, 32), -2, (5,), (1, 1, 1, 1, 1, 2, 5, 32)), BF16),
    # --- index_copy along cols (inside tiles) and outer dims (whole matrices)
    "ic_cols_tile_columns_bf16": _spec(
        ("index_copy", (1, 4, 64, 256), -1, (64,), (1, 4, 64, 64)), BF16, index="range:96"
    ),
    "ic_cols_sparse_f32": _spec(("index_copy", (2, 64, 512), 2, (5,), (2, 64, 5)), F32),
    "ic_cols_1d_int32": _spec(("index_copy", (300,), 0, (45,), (45,)), I32),
    "ic_outer_whole_tiles_bf16": _spec(("index_copy", (4, 2, 64, 96), 0, (2,), (2, 2, 64, 96)), BF16),
    "ic_outer_partial_dim1_int32": _spec(("index_copy", (2, 6, 40, 50), 1, (3,), (2, 3, 40, 50)), I32),
    # --- index_copy with a number (index_fill_)
    "ic_value_rows_bf16": _spec(("index_copy", (1, 4, 128, 64), 2, (10,), None), BF16, value=-2.5),
    "ic_value_cols_int32": _spec(("index_copy", (64, 96), 1, (7,), None), I32, value=-7),
    "ic_value_outer_f32": _spec(("index_copy", (5, 32, 64), 0, (2,), None), F32, value=float("inf")),
    # --- scatter
    "sc_cols_perm_bf16": _spec(("scatter", (32, 512), -1, (32, 512), (32, 512)), BF16, index="perm"),
    "sc_cols_sparse_value_bf16": _spec(
        ("scatter", (2, 16384), 1, (2, 64), None), BF16, index="sorted", x="bool", value=True
    ),
    "sc_rows_corner_f32": _spec(("scatter", (64, 128), 0, (32, 96), (48, 128)), F32),
    "sc_rows_value_int32": _spec(("scatter", (64, 40), 0, (10, 40), None), I32, value=2**31 - 1),
    "sc_outer_bf16": _spec(("scatter", (4, 2, 64, 64), 0, (3, 2, 64, 64), (3, 2, 64, 64)), BF16),
    "sc_1d_perm_int32": _spec(("scatter", (2000,), 0, (2000,), (2000,)), I32, index="perm", src="arange"),
    "sc_value_partial_f32": _spec(("scatter", (5, 700), 1, (5, 3), None), F32, value=float("-inf")),
    # --- reductions (duplicates on purpose: every entry takes part)
    "ic_sum_rows_repeat_bf16": _spec(("index_copy", (64, 512), 0, (128,), (128, 512)), BF16, "sum", index="repeat:4"),
    "ic_sum_cols_excl_f32": _spec(("index_copy", (16, 256), 1, (40,), (16, 40)), F32, "sum", False),
    "ic_mean_rows_bf16": _spec(("index_copy", (64, 128), 0, (96,), (96, 128)), BF16, "mean"),
    "ic_amax_cols_excl_bf16": _spec(("index_copy", (8, 128), 1, (50,), (8, 50)), BF16, "amax", False),
    "ic_amin_outer_int32": _spec(("index_copy", (6, 32, 64), 0, (20,), (20, 32, 64)), I32, "amin"),
    "ic_prod_value_f32": _spec(("index_copy", (32, 64), 0, (12,), None), F32, "prod", x="near_one", value=-1.5),
    "sc_sum_rows_bf16": _spec(("scatter", (96, 64), -2, (200, 64), (200, 64)), BF16, "sum"),
    "sc_sum_hist_excl_f32": _spec(("scatter", (256,), 0, (2048,), (2048,)), F32, "sum", False),
    "sc_sum_value_int32": _spec(("scatter", (32, 128), 1, (32, 64), None), I32, "sum", value=3),
    "sc_prod_cols_f32": _spec(
        ("scatter", (32, 64), 1, (32, 200), (32, 200)), F32, "prod", x="near_one", src="near_one"
    ),
    "sc_mean_1d_excl_f32": _spec(("scatter", (64,), 0, (1000,), (1000,)), F32, "mean", False),
    "sc_mean_cols_int32": _spec(("scatter", (16, 64), 1, (16, 100), (16, 100)), I32, "mean"),
    "sc_amax_rows_excl_bf16": _spec(
        ("scatter", (2, 8, 96), 1, (2, 40, 96), (2, 40, 96)), BF16, "amax", False, x="zeros", index="monotone"
    ),
    "sc_amin_outer_f32": _spec(("scatter", (3, 2, 32, 64), 0, (6, 2, 32, 64), (6, 2, 32, 64)), F32, "amin"),
}


def _run(op, device, spec, **kw):
    return sc.run(
        op,
        device,
        spec["inputs"],
        spec["dtype"],
        reduce=spec["reduce"],
        include_self=spec["include_self"],
        extras=spec["extras"],
        **kw,
    )


@pytest.mark.parametrize("case_id", list(CASES))
def test_case(aten_scatter_op, device, case_id):
    """Each planner branch: the first call misses (one program), the second runs on fresh buffers (all kept alive, so
    every address differs) with new data and must hit; both match torch."""
    spec = CASES[case_id]
    sc.fresh_cache(device)
    first = _run(aten_scatter_op, device, spec, seed=0)
    assert first.delta == 1, f"the first call must build one program, built {first.delta}"
    second = _run(aten_scatter_op, device, spec, seed=1)
    assert second.delta == 0, "a call with fresh buffers and new data must reuse the program"
    for a, b, name in zip(sc.addresses(first), sc.addresses(second), ("x", "index", "src")):
        assert a is None or a != b, f"{name}: the second call must run on a fresh buffer"


def test_rows_streamed_regime(aten_scatter_op, device):
    """index_copy along rows with more than 128 bfloat16 src tiles per core on the whole grid: several streamed blocks
    per core (op_requirements: MAX_BLOCK_BYTES), split unevenly over the cores; then a hit on fresh buffers."""
    grid = device.compute_with_storage_grid_size()
    cores = grid.x * grid.y
    width = 1024  # 32 tile columns: one tile row of src is 32 tiles
    n = 32 * -(-136 * cores // 32)  # >= 136 src tiles per core
    inputs = ("index_copy", (1, 1, n + 39, width), 2, (n,), (1, 1, n, width))
    sc.fresh_cache(device)
    first = sc.run(aten_scatter_op, device, inputs, BF16, seed=0)
    assert first.delta == 1
    second = sc.run(aten_scatter_op, device, inputs, BF16, seed=1)
    assert second.delta == 0
    assert sc.addresses(first)[0] != sc.addresses(second)[0]


@pytest.mark.parametrize(
    "inputs,dtype,reduce,pattern",
    [
        # torch-tt's decode: a KV-cache write at the next position on the same cache, step after step
        pytest.param(("index_copy", (1, 4, 256, 64), 2, (1,), (1, 4, 1, 64)), BF16, None, "random1", id="ic_decode"),
        # an accumulation into the same x: scatter_add_ with a new index and new src each step
        pytest.param(("scatter", (32, 128), 1, (32, 16), (32, 16)), F32, "sum", "uniform", id="sc_sum_accumulate"),
    ],
)
def test_steps_on_one_x(aten_scatter_op, device, inputs, dtype, reduce, pattern):
    """Calls on the same x with the next positions and new src: program-cache hits must read the new index and src and
    see what the previous call wrote."""
    sc.fresh_cache(device)
    extras = {"index": pattern}
    x, index, _ = sc.make_call(inputs, dtype, reduce=reduce, extras=extras)
    tx = sc.upload_x(device, dtype, x)
    deltas = []
    for step in range(3):
        step_index = ((index.to(torch.int64) + step) % golden.index_size(inputs)).to(torch.int32)
        kind = "random" if reduce is None else "normal"
        step_src = golden.make_values(inputs[4], dtype, kind, seed=10 + step)
        result = sc.run(
            aten_scatter_op, device, inputs, dtype, reduce=reduce, x=x, index=step_index, src=step_src, tx=tx
        )
        deltas.append(result.delta)
        x = result.x
    assert deltas == [1, 0, 0], f"program-cache entries per step: {deltas}"


@pytest.mark.parametrize(
    "inputs,dtype,reduce,values",
    [
        # the second value needs torch's two roundings (float64 -> float32 -> bfloat16: 1.0, not 1.0078125)
        pytest.param(
            ("index_copy", (1, 4, 128, 64), 2, (10,), None),
            BF16,
            None,
            [-2.5, 1 + 2**-8 + 2**-30, -2.5],
            id="ic_bf16",
        ),
        pytest.param(("scatter", (32, 256), 1, (32, 16), None), I32, None, [5, -(2**31), 5], id="sc_int32"),
        pytest.param(("scatter", (32, 128), 1, (32, 64), None), F32, "sum", [0.5, -3.25, 0.5], id="sc_sum_f32"),
    ],
)
def test_number_src_changes_hit(aten_scatter_op, device, inputs, dtype, reduce, values):
    """A number src a -> b -> a on fresh x: the value is a runtime argument of the source's program, so every call after
    the first hits, and each result follows its own value."""
    sc.fresh_cache(device)
    deltas = []
    for seed, value in enumerate(values):
        result = sc.run(aten_scatter_op, device, inputs, dtype, reduce=reduce, src=value, seed=seed)
        deltas.append(result.delta)
    assert deltas == [1, 0, 0], f"program-cache entries per call: {deltas}"


_A = _spec(("index_copy", (1, 4, 128, 64), 2, (8,), (1, 4, 8, 64)), BF16)
_A_SUM = _spec(("index_copy", (1, 4, 128, 64), 2, (8,), (1, 4, 8, 64)), BF16, "sum")


@pytest.mark.parametrize(
    "a,b,b_delta",
    [
        # program-defining fields: B builds exactly one new program
        pytest.param(_A, _spec(_A["inputs"], F32), 1, id="dtype"),
        pytest.param(_A, _spec(_A["inputs"], BF16, "sum"), 1, id="reduce"),
        pytest.param(_A, _spec(("scatter", (1, 4, 128, 64), 2, (1, 4, 8, 64), (1, 4, 8, 64)), BF16), 1, id="mode"),
        # fields whose program role the contract leaves open: B may or may not build one, A's return must hit
        pytest.param(_A, _spec(("index_copy", (1, 4, 128, 64), 2, (8,), None), BF16, value=3.0), None, id="number_src"),
        pytest.param(_A, _spec(("index_copy", (1, 4, 128, 64), 2, (64,), (1, 4, 64, 64)), BF16), None, id="index_len"),
        pytest.param(_A, _spec(("index_copy", (1, 4, 256, 64), 2, (8,), (1, 4, 8, 64)), BF16), None, id="x_shape"),
        pytest.param(_A_SUM, _spec(_A_SUM["inputs"], BF16, "sum", False), None, id="include_self"),
    ],
)
def test_a_b_a(aten_scatter_op, device, a, b, b_delta):
    """A -> B -> A, every call on fresh buffers: A misses once, B as its field demands, A's return hits."""
    sc.fresh_cache(device)
    first = _run(aten_scatter_op, device, a, seed=0)
    assert first.delta == 1
    other = _run(aten_scatter_op, device, b, seed=1)
    if b_delta is None:
        assert other.delta in (0, 1), f"B built {other.delta} programs"
    else:
        assert other.delta == b_delta, f"B built {other.delta} programs, expected {b_delta}"
    back = _run(aten_scatter_op, device, a, seed=2)
    assert back.delta == 0, "returning to A must reuse A's program"


def test_invalid_call_between_valid_calls(aten_scatter_op, device, expect_error):
    """valid -> invalid -> valid: a warmed call still refuses a bad src (no program, x untouched), and the next valid
    call hits and is correct."""
    spec = CASES["ic_rows_unsorted_uneven_bf16"]
    sc.fresh_cache(device)
    first = _run(aten_scatter_op, device, spec, seed=0)
    assert first.delta == 1
    x_bits = sc.padded_bits(first.tx)
    mode, _, dim, _, src_shape = spec["inputs"]
    wrong_dtype = ttnn.from_torch(torch.zeros(src_shape), dtype=F32, layout=TILE, device=device)
    wrong_shape = ttnn.from_torch(torch.zeros(src_shape[:-1] + (32,)), dtype=BF16, layout=TILE, device=device)
    for wrong, fragment in ((wrong_dtype, "src's dtype"), (wrong_shape, "index_copy's src must have shape")):
        before = sc.entries(device)
        with expect_error(ValueError, re.escape(fragment)):
            aten_scatter_op(first.tx, dim, first.ti, wrong, mode=mode)
        assert sc.entries(device) == before, "a refused call must build no program"
        assert torch.equal(sc.padded_bits(first.tx), x_bits), "a refused call must leave x as it was"
    second = _run(aten_scatter_op, device, spec, seed=1)
    assert second.delta == 0


def test_explicit_defaults_and_memory_config(aten_scatter_op, device):
    """The keyword defaults written out, x's own memory_config, and include_self False on a plain write (canonically
    the same call: include_self only matters with a reduce) all give torch's plain write on the cached program."""
    spec = _spec(("scatter", (32, 256), 1, (32, 64), (32, 64)), BF16)
    sc.fresh_cache(device)
    assert _run(aten_scatter_op, device, spec, seed=0).delta == 1
    explicit = _run(
        aten_scatter_op, device, spec, seed=1, explicit_defaults=True, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    assert explicit.delta == 0
    assert _run(aten_scatter_op, device, spec, seed=2, memory_config=None).delta == 0
    canonical = sc.run(aten_scatter_op, device, spec["inputs"], BF16, include_self=False, seed=3)
    assert canonical.delta in (0, 1)


@pytest.mark.parametrize(
    "inputs,dtype,reduce,value",
    [
        pytest.param(("index_copy", (1, 8, 64, 128), 2, (0,), (1, 8, 0, 128)), BF16, None, None, id="index_copy"),
        pytest.param(("scatter", (4, 64), 1, (4, 0), None), BF16, None, 1.0, id="scatter_value"),
        pytest.param(("scatter", (64,), 0, (0,), (0,)), F32, "sum", None, id="scatter_add"),
    ],
)
def test_empty_index_is_a_no_op(aten_scatter_op, device, inputs, dtype, reduce, value):
    """An index with no elements: x (and its padding) keeps every bit, x is returned, nothing is dispatched."""
    mode, x_shape, dim, index_shape, src_shape = inputs
    x = golden.make_values(x_shape, dtype, "random", seed=0)
    tx = sc.upload_x(device, dtype, x)
    ti = sc.upload_index(device, inputs, torch.zeros(index_shape, dtype=torch.int32))
    ts = value if src_shape is None else sc.upload_src(device, dtype, golden.make_values(src_shape, dtype, "normal"))
    x_bits = sc.padded_bits(tx)
    before = sc.entries(device)
    out = aten_scatter_op(tx, dim, ti, ts, **sc.call_kwargs(mode, reduce))
    assert sc.entries(device) == before, "an empty index must build no program"
    assert aten_scatter_op.last_dispatches == 0, "an empty index must dispatch nothing"
    assert out.buffer_address() == tx.buffer_address(), "the result must be x"
    assert list(out.shape) == list(x_shape) and out.dtype == dtype and out.layout == TILE
    assert torch.equal(sc.padded_bits(tx), x_bits), "an empty index must leave x's bits and padding as they were"


@pytest.mark.parametrize(
    "inputs,pattern",
    [
        # x[index[k]] = index[k]
        pytest.param(("index_copy", (64,), 0, (16,), (16,)), "distinct", id="index_copy_1d"),
        # x[i][index[i][j]] = index[i][j]: every row becomes 0, 1, ..., 63
        pytest.param(("scatter", (4, 64), 1, (4, 64), (4, 64)), "perm", id="scatter_perm"),
    ],
)
def test_index_and_src_may_share_a_buffer(aten_scatter_op, device, inputs, pattern):
    """int32 x: the index may also be src (only x may not alias them). shared -> separate -> shared, every call on fresh
    tensors: the sharing changes no program and each result is torch's."""
    sc.fresh_cache(device)
    deltas = []
    for seed, shared in enumerate((True, False, True)):
        x, index, src = sc.make_call(inputs, I32, extras={"index": pattern}, seed=seed)
        ti = sc.upload_index(device, inputs, index)
        if shared:
            result = sc.run(aten_scatter_op, device, inputs, I32, x=x, index=index, src=index, ti=ti, ts=ti)
        else:
            result = sc.run(aten_scatter_op, device, inputs, I32, x=x, index=index, src=src, ti=ti)
        deltas.append(result.delta)
    assert deltas == [1, 0, 0], f"program-cache entries per call: {deltas}"


@pytest.mark.parametrize(
    "inputs,dtype,pattern",
    [
        pytest.param(("scatter", (16, 256), 1, (16, 128), (16, 128)), BF16, "uniform", id="scatter_cols_bf16"),
        pytest.param(
            ("index_copy", (1, 2, 64, 64), 2, (24,), (1, 2, 24, 64)), F32, "repeat:3", id="index_copy_rows_f32"
        ),
        pytest.param(
            ("scatter", (3, 2, 32, 64), 0, (6, 2, 32, 64), (6, 2, 32, 64)), I32, "uniform", id="scatter_outer_i32"
        ),
    ],
)
def test_plain_duplicates_keep_one_colliding_value(aten_scatter_op, device, inputs, dtype, pattern):
    """A plain write whose entries collide (torch leaves the winner undefined): every written element holds the bits of
    one of the src values aimed at it, never a mix; untouched elements keep theirs."""
    mode, x_shape, dim, index_shape, src_shape = inputs
    d = golden.norm_dim(dim, len(x_shape))
    x = golden.make_values(x_shape, dtype, "random", seed=0)
    index = golden.make_index(inputs, pattern, seed=1)
    src = golden.make_values(src_shape, dtype, "normal", seed=2)
    tx = sc.upload_x(device, dtype, x)
    out = aten_scatter_op(tx, dim, sc.upload_index(device, inputs, index), sc.upload_src(device, dtype, src), mode=mode)
    assert out.buffer_address() == tx.buffer_address()
    actual = ttnn.to_torch(tx).reshape(x_shape)
    if mode == "index_copy":  # as a scatter: the 1-D index spread over src's shape along dim
        view = [1] * len(x_shape)
        view[d] = index.numel()
        idx = index.to(torch.int64).reshape(view).expand(src_shape)
        values = src
    else:
        idx = index.to(torch.int64)
        values = src[tuple(slice(0, s) for s in index_shape)]
    landed = sc.bits(actual.gather(d, idx)) == sc.bits(values)  # entry k's value is what its target holds
    hit = torch.zeros(x_shape, dtype=torch.int64).scatter_reduce_(d, idx, landed.to(torch.int64), "amax")
    touched = golden.contributions(x_shape, dim, index, mode) > 0
    assert bool((hit[touched] == 1).all()), f"{int((hit[touched] == 0).sum())} written elements hold no colliding value"
    assert torch.equal(sc.bits(actual)[~touched], sc.bits(x)[~touched]), "untouched elements changed"


@pytest.mark.parametrize(
    "inputs,dtype,value",
    [
        pytest.param(("index_copy", (2, 64, 64), 1, (3,), None), BF16, 1 + 2**-8 + 2**-30, id="bf16_two_roundings"),
        pytest.param(("scatter", (32, 64), 1, (32, 8), None), BF16, -0.0, id="bf16_negative_zero"),
        pytest.param(("scatter", (32, 64), 1, (32, 8), None), BF16, 3.3895313892515355e38, id="bf16_largest_finite"),
        pytest.param(("index_copy", (2, 64, 64), 2, (3,), None), BF16, False, id="bf16_bool"),
        pytest.param(("index_copy", (2, 64, 64), 1, (3,), None), BF16, 7, id="bf16_int"),
        pytest.param(("index_copy", (2, 64, 64), 1, (3,), None), F32, 0.1, id="f32_tenth"),
        pytest.param(("scatter", (32, 64), 1, (32, 8), None), F32, float("nan"), id="f32_nan"),
        pytest.param(("index_copy", (2, 64, 64), 1, (3,), None), I32, 2.7, id="int32_float_truncates"),
        pytest.param(("scatter", (32, 64), 1, (32, 8), None), I32, -2.7, id="int32_negative_float_truncates"),
        pytest.param(("index_copy", (2, 64, 64), 2, (3,), None), I32, True, id="int32_bool"),
        pytest.param(("scatter", (32, 64), 1, (32, 8), None), I32, 2**31 - 1, id="int32_max"),
        pytest.param(("index_copy", (2, 64, 64), 1, (3,), None), I32, -(2**31), id="int32_min"),
    ],
)
def test_number_src_conversion(aten_scatter_op, device, inputs, dtype, value):
    """A number src is written as torch converts it into x's dtype (bit for bit), at the limits the contract accepts."""
    sc.run(aten_scatter_op, device, inputs, dtype, src=value)


# --------------------------------------------------------------------------- refusals


def _dev(device, shape, dtype=BF16, *, layout=TILE, on_device=True, memory_config=None):
    torch_dtype = {BF16: torch.bfloat16, F32: torch.float32}.get(dtype, torch.int32)
    host = torch.zeros(shape, dtype=torch_dtype)
    if not on_device:
        return ttnn.from_torch(host, dtype=dtype, layout=layout)
    return ttnn.from_torch(
        host, dtype=dtype, layout=layout, device=device, memory_config=memory_config or ttnn.DRAM_MEMORY_CONFIG
    )


def _sharded(device, shape, dtype):
    """A 2-D tensor height-sharded in L1 over two cores."""
    rows, cols = shape
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))})
    spec = ttnn.ShardSpec(grid, [rows // 2, -(-cols // 32) * 32], ttnn.ShardOrientation.ROW_MAJOR)
    config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)
    return _dev(device, shape, dtype, memory_config=config)


def _x(d, dtype=BF16):
    return _dev(d, (32, 64), dtype)


def _i(d, shape=(32, 8)):
    return _dev(d, shape, I32)


def _s(d, shape=(32, 8), dtype=BF16):
    return _dev(d, shape, dtype)


def _number(dtype, value):
    return lambda d: ((_x(d, dtype), 1, _i(d), value), _SC)


def _index_is_x(d):
    x = _dev(d, (64,), I32)
    return (x, 0, x, _dev(d, (64,), I32)), _IC


def _src_is_x(d):
    x = _x(d)
    return (x, 1, _i(d), x), _SC


_SC, _IC = {"mode": "scatter"}, {"mode": "index_copy"}
_RANK9 = (1,) * 7

# id -> (builder(device) -> (args, kwargs), a fragment the ValueError's message carries)
INVALID = {
    "mode_unknown": (lambda d: ((_x(d), 1, _i(d), _s(d)), {"mode": "index_put"}), "mode"),
    "mode_not_a_string": (lambda d: ((_x(d), 1, _i(d), _s(d)), {"mode": 1}), "mode"),
    "reduce_max": (lambda d: ((_x(d), 1, _i(d), _s(d)), {"mode": "scatter", "reduce": "max"}), "reduce"),
    "include_self_int": (
        lambda d: ((_x(d), 1, _i(d), _s(d)), {"mode": "scatter", "reduce": "sum", "include_self": 1}),
        "include_self",
    ),
    "x_torch_tensor": (
        lambda d: ((torch.zeros(32, 64, dtype=torch.bfloat16), 1, _i(d), _s(d)), _SC),
        "x must be a ttnn.Tensor",
    ),
    "x_on_host": (lambda d: ((_dev(d, (32, 64), on_device=False), 1, _i(d), _s(d)), _SC), "x must be on device"),
    "x_uint32": (
        lambda d: ((_dev(d, (32, 64), ttnn.uint32), 1, _i(d), _dev(d, (32, 8), ttnn.uint32)), _SC),
        "x's dtype",
    ),
    "index_torch_tensor": (
        lambda d: ((_x(d), 1, torch.zeros(32, 8, dtype=torch.int64), _s(d)), _SC),
        "index must be a ttnn.Tensor",
    ),
    "index_on_host": (
        lambda d: ((_x(d), 1, _dev(d, (32, 8), I32, on_device=False), _s(d)), _SC),
        "index must be on device",
    ),
    "index_uint32": (lambda d: ((_x(d), 1, _dev(d, (32, 8), ttnn.uint32), _s(d)), _SC), "index must be int32"),
    "index_bfloat16": (lambda d: ((_x(d), 1, _dev(d, (32, 8), BF16), _s(d)), _SC), "index must be int32"),
    "src_none": (lambda d: ((_x(d), 1, _i(d), None), _SC), "src must be a ttnn.Tensor or a Python"),
    "src_string": (lambda d: ((_x(d), 1, _i(d), "1.0"), _SC), "src must be a ttnn.Tensor or a Python"),
    "src_torch_tensor": (
        lambda d: ((_x(d), 1, _i(d), torch.zeros(32, 8, dtype=torch.bfloat16)), _SC),
        "src must be a ttnn.Tensor or a Python",
    ),
    "src_float32_into_bfloat16": (lambda d: ((_x(d), 1, _i(d), _s(d, dtype=F32)), _SC), "src's dtype"),
    "src_on_host": (
        lambda d: ((_x(d), 1, _i(d), _dev(d, (32, 8), on_device=False)), _SC),
        "src must be on device",
    ),
    "int32_number_2pow31": (_number(I32, 2**31), "int32's range"),
    "int32_number_below_range": (_number(I32, -(2**31) - 1), "int32's range"),
    "int32_number_nan": (_number(I32, float("nan")), "int32"),
    "int32_number_inf": (_number(I32, float("-inf")), "int32"),
    "bfloat16_number_1e39": (_number(BF16, 1e39), "largest finite"),
    "float32_number_3p5e38": (_number(F32, -3.5e38), "largest finite"),
    "number_beyond_any_float": (_number(BF16, 10**400), "too large"),
    "x_rank_9": (
        lambda d: ((_dev(d, _RANK9 + (32, 32)), 7, _dev(d, _RANK9 + (32, 8), I32), 1.0), _SC),
        "rank",
    ),
    "x_dim_of_size_0": (
        lambda d: ((_dev(d, (2, 0, 64)), 1, _dev(d, (2, 0, 8), I32), _dev(d, (2, 0, 8))), _SC),
        "size 0",
    ),
    "dim_bool": (lambda d: ((_x(d), True, _i(d), _s(d)), _SC), "dim must be an int"),
    "dim_float": (lambda d: ((_x(d), 1.0, _i(d), _s(d)), _SC), "dim must be an int"),
    "dim_2_for_rank_2": (lambda d: ((_x(d), 2, _i(d), _s(d)), _SC), "outside"),
    "dim_minus_3_for_rank_2": (lambda d: ((_x(d), -3, _i(d), _s(d)), _SC), "outside"),
    "index_copy_2d_index": (lambda d: ((_x(d), 1, _i(d), _s(d)), _IC), "1-D index"),
    "index_copy_src_rows": (
        lambda d: ((_dev(d, (1, 2, 64, 64)), 2, _i(d, (4,)), _dev(d, (1, 2, 5, 64))), _IC),
        "index_copy's src must have shape",
    ),
    "index_copy_src_width": (
        lambda d: ((_dev(d, (1, 2, 64, 64)), 2, _i(d, (4,)), _dev(d, (1, 2, 4, 32))), _IC),
        "index_copy's src must have shape",
    ),
    "scatter_index_rank": (lambda d: ((_dev(d, (1, 2, 64, 64)), 2, _i(d), _s(d)), _SC), "index of x's rank"),
    "scatter_index_larger_than_x": (
        lambda d: ((_x(d), 1, _i(d, (40, 8)), _s(d, (40, 8))), _SC),
        "larger than x",
    ),
    "scatter_src_rank": (lambda d: ((_x(d), 1, _i(d), _s(d, (1, 32, 8))), _SC), "src of x's rank"),
    "scatter_src_smaller_than_index": (
        lambda d: ((_x(d), 1, _i(d), _s(d, (32, 4))), _SC),
        "smaller than the index",
    ),
    "index_is_x": (_index_is_x, "index is x's own buffer"),
    "src_is_x": (_src_is_x, "src is x's own buffer"),
    "x_sharded": (
        lambda d: ((_sharded(d, (64, 64), BF16), 1, _i(d, (64, 8)), _s(d, (64, 8))), _SC),
        "interleaved",
    ),
    "index_sharded": (
        lambda d: ((_dev(d, (64, 64)), 1, _sharded(d, (64, 8), I32), _s(d, (64, 8))), _SC),
        "interleaved",
    ),
    "src_sharded": (
        lambda d: ((_dev(d, (64, 64)), 1, _i(d, (64, 8)), _sharded(d, (64, 8), BF16)), _SC),
        "interleaved",
    ),
    "memory_config_l1": (
        lambda d: ((_x(d), 1, _i(d), _s(d)), {"mode": "scatter", "memory_config": ttnn.L1_MEMORY_CONFIG}),
        "memory_config",
    ),
}


@pytest.mark.parametrize("case_id", list(INVALID))
def test_invalid_call_raises_value_error(aten_scatter_op, device, expect_error, case_id):
    """Every contract check raises ValueError (never NotImplementedError, which tells torch-tt "not supported yet"),
    before any program is built, and leaves x as it was."""
    build, fragment = INVALID[case_id]
    args, kwargs = build(device)
    x = args[0]
    keep = (
        isinstance(x, ttnn.Tensor)
        and ttnn.is_tensor_storage_on_device(x)
        and x.dtype in (BF16, F32, I32)
        and all(s > 0 for s in x.shape)
    )
    x_bits = sc.padded_bits(x) if keep else None
    before = sc.entries(device)
    with expect_error(ValueError, re.escape(fragment)):
        aten_scatter_op(*args, **kwargs)
    assert sc.entries(device) == before, "a refused call must build no program"
    assert aten_scatter_op.last_dispatches == 0
    if keep:
        assert torch.equal(sc.padded_bits(x), x_bits), "a refused call must leave x as it was"


@pytest.mark.parametrize("operand", ["x", "index", "src"])
def test_row_major_operand_is_refused(aten_scatter_op, device, expect_error, operand):
    """SUPPORTED layout is TILE only: a ROW_MAJOR x, index or src is a support refusal (NotImplementedError; the source
    raises its subclass UnsupportedAxisValue naming the layout axis)."""
    x = _dev(device, (32, 64), layout=ROW_MAJOR if operand == "x" else TILE)
    index = _dev(device, (32, 8), I32, layout=ROW_MAJOR if operand == "index" else TILE)
    src = _dev(device, (32, 8), layout=ROW_MAJOR if operand == "src" else TILE)
    before = sc.entries(device)
    with expect_error(NotImplementedError, "layout"):
        aten_scatter_op(x, 1, index, src, mode="scatter")
    assert sc.entries(device) == before
