# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Pre-migration acceptance suite for ``ttnn.operations.aten_gather:aten_gather``.

Every test calls the operation through the ``aten_gather_op`` fixture. The same file runs before the port
(``source``: the Python ``ttnn.generic_op`` route) and after it (``native``: the registered C++ op that the
public path then aliases).

Route selection (test-only, read at test setup):
    TT_PRE_MIGRATION_MODE   ``source`` (default) | ``native``
    TT_PRE_MIGRATION_ENTRY  ``module.path:callable``. Source mode accepts only the declared source entry.
                            Native mode requires it, requires a different entry *string* (the op's
                            registered name) and a registered C++ op (``is_cpp_operation``).

Contract under test (``aten_gather(x, dim, index, *, mode, memory_config=None) -> ttnn.Tensor``):
- mode "gather" (torch.gather: the output has the index's shape), "index_select" (a 1-D index picks whole slices
  along dim) or "embedding" (F.embedding(index, x): x a 2-D table, dim 0 or -2, output index.shape + (D,)).
- x: bfloat16 | float32 | int32, rank 1..8, TILE, interleaved, on device; index: int32, TILE, interleaved, on device;
  no dim of size 0; dim an int in [-rank, rank); gather: the index of x's rank, no larger than x off dim (any size
  along dim). Output: a new buffer of x's dtype, TILE, ``memory_config`` (interleaved; DRAM by default), every element
  torch's bits (a bfloat16 NaN may be any NaN), zeros in its tile padding; x and index unchanged; one program per
  call. An entry outside [0, x.size(dim)) gives unspecified values at its own positions only (clamped addresses).
- Refusals: a malformed call is a ValueError (an argument of the wrong Python type: ValueError, or TypeError from a
  binding; never NotImplementedError, which tells torch-tt "not supported yet"); a ROW_MAJOR x or index and a gather
  whose staged block (x's tile row / tile column / the x.size(dim) tiles at one position) exceeds the 1-MiB resident
  budget are support refusals (NotImplementedError). Unreachable through the public callable: ExcludedCell
  (EXCLUSIONS is empty) and the "unreachable" AssertionError of the regime selection (validate() guards it).
- Program cache: shapes, dtype, the dim kind and the output memory config define the program; fresh buffers, index
  values (in or out of range) and the dim's spelling (negative or not) reuse it.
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

SOURCE_ENTRY = "ttnn.operations.aten_gather:aten_gather"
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
        if name.startswith("ttnn.operations.aten_gather") or name.startswith("ttnn._ttnn.operations.generic"):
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
                raise AssertionError("native aten_gather must not fall back to ttnn.generic_op")

            return raise_

        self.last_dispatches = 0
        with _patched_generic_op(forbid):
            return self.fn(*args, **kwargs)


_SESSION = {"calls": 0}


@pytest.fixture
def aten_gather_op():
    mode, spec = _selection()
    module, fn = _resolve(spec)
    if mode == "native" and not getattr(fn, "is_cpp_operation", False):
        raise pytest.UsageError(f"native entry {spec} is not a registered C++ operation (is_cpp_operation unset)")
    entry = _Entry(mode, spec, module, fn)
    yield entry
    _SESSION["calls"] += entry.calls
    logger.info(
        f"aten_gather acceptance: mode={mode} entry={spec} module={getattr(module, '__file__', module.__name__)} "
        f"calls={entry.calls} generic_dispatches={entry.generic_dispatches} session_calls={_SESSION['calls']}"
    )


# --------------------------------------------------------------------------- cases (written by the test writer)

from dataclasses import dataclass  # noqa: E402

import torch  # noqa: E402

from tests.ttnn.unit_tests.operations.aten_gather.pre_migration.gather_pm_utils import (  # noqa: E402
    DRAM,
    L1,
    check_exact,
    check_unchanged,
    index_size,
    make_index,
    out_shape,
    random_values,
    reference,
    upload_index,
    upload_x,
)

BF16, F32, I32 = ttnn.bfloat16, ttnn.float32, ttnn.int32


@dataclass(frozen=True)
class Call:
    """One call of the operation: (mode, x shape, dim, index shape), x's dtype, the index pattern, the output memory
    config (None: the default) and where x and the index live."""

    mode: str
    x_shape: tuple
    dim: int
    index_shape: tuple
    dtype: object
    pattern: object = "random"
    memory_config: object = None
    inputs_in: object = None  # memory config of x and index (DRAM interleaved when None)

    @property
    def size(self):
        return index_size(self.mode, self.x_shape, self.dim)

    def build(self, device, seed=0, pattern=None):
        """(x, index) on the host and on device; the data changes with seed."""
        x = random_values(self.x_shape, self.dtype, seed=seed)
        index = make_index(
            self.mode, self.x_shape, self.dim, self.index_shape, pattern or self.pattern, seed=seed + 101
        )
        tx = upload_x(x, device, self.dtype, memory_config=self.inputs_in)
        ti = upload_index(index, device, self.size, memory_config=self.inputs_in)
        return x, index, tx, ti

    def kwargs(self):
        return {"mode": self.mode, **({} if self.memory_config is None else {"memory_config": self.memory_config})}

    def expected(self, x, index):
        return reference(x, self.dim, index, self.mode)


def _one_program(op):
    """One program per call: the source dispatches exactly one ttnn.generic_op (the port none)."""
    if op.mode == "source":
        assert op.last_dispatches == 1, f"expected one generic_op dispatch, got {op.last_dispatches}"


def _counted(device, op, *args, **kwargs):
    """The call's result and how many program-cache entries the call alone added."""
    before = device.num_program_cache_entries()
    out = op(*args, **kwargs)
    return out, device.num_program_cache_entries() - before


def _fresh_cache(device):
    device.enable_program_cache()
    device.clear_program_cache()
    assert device.num_program_cache_entries() == 0


# One representative per planner branch reachable through the public inputs (regime, realization, dtype width,
# alignment, output placement). Each runs as a cache sequence: a miss, then two proven hits on fresh live buffers
# holding other data and other index values (the index values never define the program).
REGIMES = {
    # --- row_gather: rows of x's matrices move (embedding, index_select along rows)
    "row_gather-span-bf16": Call("embedding", (1000, 256), 0, (1, 64), BF16),  # last table tile row holds 8 rows
    "row_gather-direct-f32": Call("embedding", (1009, 256), 0, (1, 40), F32),  # 4-byte direct reads, partial out
    "row_gather-decode_sparse": Call("embedding", (4096, 512), 0, (1, 1), BF16),  # <= 1 valid row per output tile
    "row_gather-batched_decode-int32": Call("embedding", (2048, 128), 0, (4, 1), I32),  # many: 4 matrices of 1 row
    "row_gather-resident_table": Call("embedding", (32, 8), 0, (64, 64), BF16),  # 1-tile table reused, D = 8
    "row_gather-column_reuse": Call("embedding", (2050, 256), 0, (1, 1024), BF16),  # 256 tiles, uneven split
    "row_gather-index_select_rows-f32": Call("index_select", (2, 3, 96, 64), -2, (40,), F32),  # 6 leading matrices
    "row_gather-ids_1d-non_aligned": Call("embedding", (1024, 80), 0, (77,), BF16),  # 1-D ids, rank-2 output
    "row_gather-inputs_l1": Call("embedding", (512, 128), 0, (2, 40), BF16, inputs_in=L1),  # x and ids in L1
    "row_gather-out_l1": Call("embedding", (1000, 256), 0, (1, 64), BF16, memory_config=L1),
    # --- tile_gather: index_select along an outer dim (whole tiles)
    "tile_gather": Call("index_select", (4, 8, 64, 128), 0, (4,), BF16),
    "tile_gather-partial-int32": Call("index_select", (6, 15, 50), 0, (3,), I32),  # padded matrices reassembled
    "tile_gather-inner_dim-f32": Call("index_select", (2, 8, 64, 64), 1, (16,), F32),  # a leading dim before d
    "tile_gather-rank8": Call("index_select", (2, 1, 2, 1, 2, 1, 32, 32), 2, (3,), BF16),  # rank 8, the limit
    "tile_gather-out_l1-f32": Call("index_select", (4, 8, 64, 128), 0, (4,), F32, memory_config=L1),
    # --- col_select: index_select along the last dim (single columns)
    "col_select": Call("index_select", (2, 64, 1024), -1, (256,), BF16),
    "col_select-partial-f32": Call("index_select", (2, 46, 200), -1, (70,), F32),
    "col_select-rank1-int32": Call("index_select", (100,), 0, (37,), I32),  # a 1-D x: its only dim is cols
    "col_select-out_l1-int32": Call("index_select", (2, 64, 256), -1, (96,), I32, memory_config=L1),
    # --- gather along cols: staged x tile row, or one x tile row shared over the rectangle
    "gather_cols-staged": Call("gather", (1, 16, 128, 128), -1, (1, 16, 128, 32), BF16),
    "gather_cols-staged-blocks": Call("gather", (4, 128, 512), -1, (4, 128, 512), BF16, "perm"),  # >1 block/core
    "gather_cols-smaller_index": Call("gather", (2, 4, 64, 96), -1, (1, 3, 40, 50), BF16),  # index < x off dim
    "gather_cols-wider_than_x": Call("gather", (32, 64), -1, (32, 96), BF16),  # index longer than x along dim
    "gather_cols-shared_row-f32": Call("gather", (1, 65536), -1, (1, 65536), F32, "perm"),  # one row, many cores
    "gather_cols-one_tile-f32": Call("gather", (1, 8192), -1, (1, 20), F32, "distinct"),  # one output tile
    "gather_cols-inputs_l1-out_l1": Call("gather", (1, 8192), -1, (1, 8192), F32, "perm", L1, L1),
    "gather-rank1-f32": Call("gather", (100,), -1, (64,), F32),
    # --- gather along rows: staged x tile column
    "gather_rows": Call("gather", (64, 128), 0, (32, 128), BF16),
    "gather_rows-last_token-f32": Call("gather", (2, 128, 1024), -2, (2, 1, 1024), F32),  # one row per matrix
    "gather_rows-budget_edge": Call("gather", (16384, 32), 0, (32, 32), BF16),  # stage exactly 1 MiB: inside
    # --- gather along an outer dim: the x.size(dim) tiles at one tile position staged
    "gather_outer-int32": Call("gather", (4, 2, 64, 64), 0, (3, 2, 64, 64), I32),
    "gather_outer-rank5": Call("gather", (2, 3, 4, 32, 64), 1, (2, 2, 4, 32, 64), BF16),
    "gather_outer-partial-f32": Call("gather", (5, 15, 50), 0, (3, 15, 50), F32),  # <= 16 valid rows, non_aligned
}


@pytest.mark.parametrize("call", list(REGIMES.values()), ids=list(REGIMES))
def test_regime_miss_then_hits_on_fresh_buffers(call, device, aten_gather_op):
    """A -> new A -> new A: the first call builds the program, the next two reuse it (index values and buffers are
    runtime state), and every output follows its own call's inputs and lands in a buffer of its own."""
    _fresh_cache(device)
    kept, deltas = [], []
    for i in range(3):
        x, index, tx, ti = call.build(device, seed=i)
        out, delta = _counted(device, aten_gather_op, tx, call.dim, ti, **call.kwargs())
        deltas.append(delta)
        _one_program(aten_gather_op)
        check_exact(out, call.expected(x, index), call.dtype, memory_config=call.memory_config)
        check_unchanged(tx, x, call.dtype)
        check_unchanged(ti, index, I32)
        assert out.buffer_address() not in (tx.buffer_address(), ti.buffer_address()), "the output must be new"
        kept.append((tx, ti, out))
    assert deltas == [1, 0, 0], f"program-cache entries added per call: {deltas} (expected a miss, then two hits)"
    for k, what in enumerate(("x", "index", "output")):
        addresses = {t[k].buffer_address() for t in kept}
        assert len(addresses) == 3, f"the three calls' {what} buffers must be distinct live allocations"


# Repeated entries (a kernel that reads a source slice once and fans it out must write every copy) and entries at
# tile, face and 16-bit boundaries of the indexed dim.
ENTRIES = {
    "embedding-two_ids": (Call("embedding", (1000, 256), 0, (1, 64), BF16), [7] * 32 + [999] * 32),
    "embedding-tile_row_ends-f32": (
        Call("embedding", (1009, 256), 0, (1, 40), F32),
        [0, 1008, 992, 991, 1007, 1000, 31, 32, 16, 15],
    ),
    "col_select-last_col_48_times": (Call("index_select", (32, 256), -1, (96,), BF16), [255] * 48 + [0] * 48),
    "col_select-past_2_16": (
        Call("index_select", (4, 70000), -1, (32,), BF16),
        [0, 69999, 65535, 65536, 31, 32, 15, 16, 69967, 69968, 1, 69998, 32767, 32768, 65567, 2],
    ),
    "tile_gather-one_matrix_4_times": (Call("index_select", (3, 32, 64), 0, (5,), BF16), [2, 2, 2, 0, 2]),
    "gather_cols-repeats": (Call("gather", (32, 64), -1, (32, 96), BF16), [63, 63, 0]),
    "gather_rows-repeats-int32": (Call("gather", (96, 64), 0, (64, 64), I32), [95, 0, 95, 31, 32, 64]),
    "gather_outer-repeats": (Call("gather", (3, 32, 64), 0, (4, 32, 64), F32), [2, 2, 0, 1, 2]),
}


@pytest.mark.parametrize("call,entries", list(ENTRIES.values()), ids=list(ENTRIES))
def test_repeated_and_boundary_entries(call, entries, device, aten_gather_op):
    x, index, tx, ti = call.build(device, seed=3, pattern=entries)
    out = aten_gather_op(tx, call.dim, ti, **call.kwargs())
    _one_program(aten_gather_op)
    check_exact(out, call.expected(x, index), call.dtype)


def _in_range_mask(call, index):
    """Output positions whose index entry is in [0, x.size(dim))."""
    ok = (index >= 0) & (index < call.size)
    shape = out_shape(call.mode, call.x_shape, call.dim, call.index_shape)
    if call.mode == "embedding":
        return ok.unsqueeze(-1).expand(shape)
    if call.mode == "index_select":
        d = call.dim + len(call.x_shape) if call.dim < 0 else call.dim
        view = [1] * len(shape)
        view[d] = shape[d]
        return ok.reshape(view).expand(shape)
    return ok


# Entries outside [0, x.size(dim)): unspecified values at their own positions, but the call completes, every other
# position is exact and the padding stays zero (addresses are clamped, never out of the buffer).
OUT_OF_RANGE = {
    "embedding": (Call("embedding", (1000, 256), 0, (1, 64), BF16), [5, -1, 1000, 999, -7, 5000, 0, 2**31 - 1]),
    "col_select": (Call("index_select", (2, 64, 256), -1, (64,), BF16), [255, 256, -1, 0, 3, 100000, -(2**31), 7]),
    "tile_gather": (Call("index_select", (4, 32, 64), 0, (4,), F32), [3, 4, -1, 0]),
    "gather_cols": (Call("gather", (64, 128), -1, (64, 128), BF16), [127, 128, -1, 0, 64, 999, -128, 1]),
    "gather_rows": (Call("gather", (64, 128), 0, (32, 128), I32), [63, 64, -1, 0, 31, 32, 70000, -5]),
    "gather_outer": (Call("gather", (4, 2, 64, 64), 0, (3, 2, 64, 64), F32), [3, 4, -1, 0, 2, 9]),
}


@pytest.mark.parametrize("call,entries", list(OUT_OF_RANGE.values()), ids=list(OUT_OF_RANGE))
def test_out_of_range_entries_stay_in_bounds(call, entries, device, aten_gather_op):
    """In range (a miss), then out-of-range entries on the same shapes: the same program (index values are runtime
    state), exact at every in-range position."""
    _fresh_cache(device)
    x, index, tx, ti = call.build(device, seed=4)
    out, first = _counted(device, aten_gather_op, tx, call.dim, ti, **call.kwargs())
    check_exact(out, call.expected(x, index), call.dtype)
    x2, wild, tx2, ti2 = call.build(device, seed=5, pattern=entries)
    out2, second = _counted(device, aten_gather_op, tx2, call.dim, ti2, **call.kwargs())
    _one_program(aten_gather_op)
    mask = _in_range_mask(call, wild)
    check_exact(out2, call.expected(x2, wild.clamp(0, call.size - 1)), call.dtype, mask=mask)
    assert bool(mask.any()) and not bool(mask.all())
    assert (first, second) == (1, 0), f"program-cache entries added: {(first, second)} (expected a miss, then a hit)"


# A -> B -> A: B changes one program-defining field (the work split, the element size, the regime, the output's
# buffer type all come from it), then A again on fresh buffers reuses A's program.
CHANGES = {
    "index_length": (
        Call("embedding", (1000, 256), 0, (1, 64), BF16),
        Call("embedding", (1000, 256), 0, (1, 96), BF16),
    ),
    "dtype": (Call("gather", (64, 128), 0, (32, 128), BF16), Call("gather", (64, 128), 0, (32, 128), F32)),
    "dim_kind": (Call("gather", (64, 128), -1, (64, 128), BF16), Call("gather", (64, 128), 0, (64, 128), BF16)),
    "mode": (Call("gather", (64, 128), -1, (64, 128), BF16), Call("index_select", (64, 128), -1, (128,), BF16)),
    "output_memory_config": (
        Call("index_select", (2, 64, 256), -1, (96,), BF16),
        Call("index_select", (2, 64, 256), -1, (96,), BF16, memory_config=L1),
    ),
}


@pytest.mark.parametrize("a,b", list(CHANGES.values()), ids=list(CHANGES))
def test_program_defining_change_and_return(a, b, device, aten_gather_op):
    _fresh_cache(device)
    kept, deltas = [], []
    for seed, call in enumerate((a, b, a)):
        x, index, tx, ti = call.build(device, seed=seed)
        out, delta = _counted(device, aten_gather_op, tx, call.dim, ti, **call.kwargs())
        deltas.append(delta)
        check_exact(out, call.expected(x, index), call.dtype, memory_config=call.memory_config)
        kept.append((tx, ti, out))
    assert deltas == [1, 1, 0], f"program-cache entries added per call: {deltas} (expected miss, miss, hit)"
    assert kept[0][2].buffer_address() != kept[2][2].buffer_address()


@pytest.mark.parametrize(
    "call,other_dim",
    [
        pytest.param(Call("gather", (2, 64, 128), -1, (2, 64, 32), BF16), 2, id="gather_cols"),
        pytest.param(Call("index_select", (4, 8, 64, 128), -4, (4,), F32), 0, id="tile_gather"),
        pytest.param(Call("embedding", (1000, 256), 0, (1, 64), BF16), -2, id="embedding"),
    ],
)
def test_dim_spelling_shares_the_program(call, other_dim, device, aten_gather_op):
    """scalar a -> b -> a: a negative dim and its non-negative spelling name the same dim, so the same result and the
    same program."""
    _fresh_cache(device)
    deltas = []
    for seed, dim in enumerate((call.dim, other_dim, call.dim)):
        x, index, tx, ti = call.build(device, seed=seed)
        out, delta = _counted(device, aten_gather_op, tx, dim, ti, **call.kwargs())
        deltas.append(delta)
        check_exact(out, call.expected(x, index), call.dtype)
    assert deltas == [1, 0, 0], f"program-cache entries added per call: {deltas}"


def test_valid_invalid_valid(device, aten_gather_op, expect_error):
    """A warmed program does not hide a refusal (contract or support), the refused calls add no program, and the next
    valid call hits and is exact."""
    call = Call("index_select", (2, 64, 256), -1, (96,), BF16)
    _fresh_cache(device)
    x, index, tx, ti = call.build(device, seed=0)
    out, first = _counted(device, aten_gather_op, tx, call.dim, ti, **call.kwargs())
    check_exact(out, call.expected(x, index), call.dtype)
    before = device.num_program_cache_entries()
    with expect_error(ValueError, "dim"):
        aten_gather_op(tx, 3, ti, mode="index_select")
    with expect_error(ValueError, "1-D"):
        aten_gather_op(tx, -1, _index_of(device, (2, 96), 256), mode="index_select")
    too_big = Call("gather", (16416, 32), 0, (32, 32), BF16)
    _, _, bx, bi = too_big.build(device, seed=1)
    with expect_error(NotImplementedError, "budget"):
        aten_gather_op(bx, too_big.dim, bi, mode="gather")
    assert device.num_program_cache_entries() == before, "a refused call must not add a program"
    x2, index2, tx2, ti2 = call.build(device, seed=2)
    out2, last = _counted(device, aten_gather_op, tx2, call.dim, ti2, **call.kwargs())
    check_exact(out2, call.expected(x2, index2), call.dtype)
    assert (first, last) == (1, 0)


def test_output_is_a_new_buffer_per_call(device, aten_gather_op):
    """Two calls on the same inputs give two live outputs; the first is not overwritten by the second."""
    call = Call("gather", (64, 128), 0, (32, 128), F32)
    x, index, tx, ti = call.build(device, seed=0)
    expected = call.expected(x, index)
    out1 = aten_gather_op(tx, call.dim, ti, **call.kwargs())
    out2 = aten_gather_op(tx, call.dim, ti, **call.kwargs())
    assert out1.buffer_address() != out2.buffer_address()
    check_exact(out1, expected, call.dtype)
    check_exact(out2, expected, call.dtype)


# --------------------------------------------------------------------------- API


def test_every_argument_by_keyword(device, aten_gather_op):
    call = Call("embedding", (512, 128), 0, (1, 40), F32)
    x, index, tx, ti = call.build(device, seed=0)
    out = aten_gather_op(x=tx, dim=0, index=ti, mode="embedding", memory_config=L1)
    check_exact(out, call.expected(x, index), call.dtype, memory_config=L1)


def test_memory_config_none_is_dram(device, aten_gather_op):
    call = Call("index_select", (2, 64, 256), -1, (96,), I32)
    x, index, tx, ti = call.build(device, seed=0)
    out = aten_gather_op(tx, call.dim, ti, mode=call.mode, memory_config=None)
    check_exact(out, call.expected(x, index), call.dtype, memory_config=DRAM)


def test_mode_is_a_required_keyword(device, aten_gather_op, expect_error):
    call = Call("embedding", (512, 128), 0, (1, 40), BF16)
    _, _, tx, ti = call.build(device, seed=0)
    with expect_error(TypeError, "argument"):
        aten_gather_op(tx, 0, ti)
    with expect_error(TypeError, "argument"):
        aten_gather_op(tx, 0, ti, "embedding")


def test_output_feeds_a_matmul(device, aten_gather_op):
    """A consumer that reads the tile padding: a matmul over the gathered rows' non-aligned width (K = 80) is correct
    only if the padding columns are zero."""
    torch.manual_seed(0)
    table = torch.randn(2048, 80).to(torch.bfloat16)
    weight = torch.randn(80, 64).to(torch.bfloat16)
    index = make_index("index_select", (2048, 80), 0, (64,), "random", seed=9)
    tx = upload_x(table, device, BF16)
    ti = upload_index(index, device, 2048)
    rows = aten_gather_op(tx, 0, ti, mode="index_select")
    tw = ttnn.from_torch(weight, dtype=BF16, layout=ttnn.TILE_LAYOUT, device=device)
    got = ttnn.to_torch(ttnn.matmul(rows, tw)).float()
    want = table[index.long()].float() @ weight.float()
    pcc = torch.corrcoef(torch.stack([got.flatten(), want.flatten()]))[0, 1].item()
    assert pcc >= 0.995, f"PCC {pcc}"
    assert torch.isfinite(got).all()


# --------------------------------------------------------------------------- refusals


def _x_of(device, shape=(2, 32, 64), dtype=BF16, **kw):
    return upload_x(random_values(shape, dtype, seed=5), device, dtype, **kw)


def _index_of(device, shape, size, **kw):
    return upload_index(torch.zeros(shape, dtype=torch.int32), device, size, **kw)


def _height_sharded(shape_2d, cores):
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(cores - 1, 0))})
    spec = ttnn.ShardSpec(grid, [shape_2d[0] // cores, shape_2d[1]], ttnn.ShardOrientation.ROW_MAJOR)
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)


def _odd_dtype(device, torch_tensor, dtype, layout=ttnn.TILE_LAYOUT):
    return ttnn.from_torch(torch_tensor, dtype=dtype, layout=layout, device=device)


# Each violates exactly one rule of the call's contract: ValueError (TypeError also accepted where a binding refuses
# an argument of the wrong Python type before the op sees it). The message must name what is wrong.
_TYPE = (ValueError, TypeError)
INVALID = {
    "mode-unknown": (lambda d: ((_x_of(d), -1, _index_of(d, (2, 32, 8), 64)), {"mode": "take"}), ValueError, "mode"),
    "x-torch_tensor": (
        lambda d: ((torch.zeros(2, 32, 64), -1, _index_of(d, (2, 32, 8), 64)), {"mode": "gather"}),
        _TYPE,
        "x|argument",
    ),
    "x-dtype-uint32": (
        lambda d: (
            (_odd_dtype(d, torch.zeros(2, 32, 64, dtype=torch.int32), ttnn.uint32), -1, _index_of(d, (2, 32, 8), 64)),
            {"mode": "gather"},
        ),
        ValueError,
        "bfloat16",
    ),
    "x-dtype-bfloat8_b": (
        lambda d: (
            (_odd_dtype(d, torch.zeros(2, 32, 64), ttnn.bfloat8_b), -1, _index_of(d, (2, 32, 8), 64)),
            {"mode": "gather"},
        ),
        ValueError,
        "bfloat16",
    ),
    "index-torch_tensor": (
        lambda d: ((_x_of(d), -1, torch.zeros(2, 32, 8, dtype=torch.int64)), {"mode": "gather"}),
        _TYPE,
        "index|argument",
    ),
    "index-dtype-uint32": (
        lambda d: (
            (_x_of(d), -1, _odd_dtype(d, torch.zeros(2, 32, 8, dtype=torch.int32), ttnn.uint32)),
            {"mode": "gather"},
        ),
        ValueError,
        "int32",
    ),
    "index-dtype-bfloat16": (
        lambda d: ((_x_of(d), -1, _odd_dtype(d, torch.zeros(2, 32, 8), BF16)), {"mode": "gather"}),
        ValueError,
        "int32",
    ),
    "x-on_host": (
        lambda d: (
            (
                ttnn.from_torch(torch.zeros(2, 32, 64), dtype=BF16, layout=ttnn.TILE_LAYOUT),
                -1,
                _index_of(d, (2, 32, 8), 64),
            ),
            {"mode": "gather"},
        ),
        ValueError,
        "device",
    ),
    "index-on_host": (
        lambda d: (
            (
                _x_of(d),
                -1,
                ttnn.from_torch(torch.zeros(2, 32, 8, dtype=torch.int32), dtype=I32, layout=ttnn.TILE_LAYOUT),
            ),
            {"mode": "gather"},
        ),
        ValueError,
        "device",
    ),
    "x-rank9": (
        lambda d: ((_x_of(d, (1, 1, 1, 1, 1, 1, 2, 32, 32)), 0, _index_of(d, (1,), 1)), {"mode": "index_select"}),
        ValueError,
        "rank",
    ),
    "index-zero_size": (
        lambda d: ((_x_of(d), -1, _index_of(d, (0,), 64)), {"mode": "index_select"}),
        ValueError,
        "size 0",
    ),
    "dim-float": (lambda d: ((_x_of(d), 1.0, _index_of(d, (8,), 32)), {"mode": "index_select"}), _TYPE, "dim|argument"),
    "dim-bool": (lambda d: ((_x_of(d), True, _index_of(d, (8,), 32)), {"mode": "index_select"}), _TYPE, "dim|argument"),
    "dim-past_rank": (lambda d: ((_x_of(d), 3, _index_of(d, (2, 32, 8), 64)), {"mode": "gather"}), ValueError, "dim"),
    "dim-before_first": (
        lambda d: ((_x_of(d), -4, _index_of(d, (8,), 32)), {"mode": "index_select"}),
        ValueError,
        "dim",
    ),
    "gather-index_rank": (lambda d: ((_x_of(d), -1, _index_of(d, (2, 8), 64)), {"mode": "gather"}), ValueError, "rank"),
    "gather-index_larger_off_dim": (
        lambda d: ((_x_of(d), -1, _index_of(d, (4, 32, 8), 64)), {"mode": "gather"}),
        ValueError,
        "larger",
    ),
    "index_select-2d_index": (
        lambda d: ((_x_of(d), -1, _index_of(d, (2, 8), 64)), {"mode": "index_select"}),
        ValueError,
        "1-D",
    ),
    "embedding-3d_table": (
        lambda d: ((_x_of(d), 0, _index_of(d, (1, 8), 2)), {"mode": "embedding"}),
        ValueError,
        "2-D",
    ),
    "embedding-dim1": (
        lambda d: ((_x_of(d, (64, 128)), 1, _index_of(d, (1, 8), 64)), {"mode": "embedding"}),
        ValueError,
        "dim",
    ),
    "x-sharded": (
        lambda d: (
            (_x_of(d, (64, 64), memory_config=_height_sharded((64, 64), 2)), -1, _index_of(d, (8,), 64)),
            {"mode": "index_select"},
        ),
        ValueError,
        "sharded",
    ),
    "index-sharded": (
        lambda d: (
            (_x_of(d, (64, 64)), -1, _index_of(d, (64, 32), 64, memory_config=_height_sharded((64, 32), 2))),
            {"mode": "gather"},
        ),
        ValueError,
        "sharded",
    ),
    "memory_config-not_a_config": (
        lambda d: ((_x_of(d), -1, _index_of(d, (8,), 64)), {"mode": "index_select", "memory_config": "dram"}),
        _TYPE,
        "memory_config|argument",
    ),
    "memory_config-sharded": (
        lambda d: (
            (_x_of(d, (64, 64)), -1, _index_of(d, (32,), 64)),
            {"mode": "index_select", "memory_config": _height_sharded((64, 32), 2)},
        ),
        ValueError,
        "sharded",
    ),
}


@pytest.mark.parametrize("build,error,message", list(INVALID.values()), ids=list(INVALID))
def test_invalid_call_is_refused(build, error, message, device, aten_gather_op, expect_error):
    args, kwargs = build(device)
    with expect_error(error, message):
        aten_gather_op(*args, **kwargs)
    assert aten_gather_op.last_dispatches == 0


# Calls inside the contract that the op does not support today: NotImplementedError (a support refusal), never a
# ValueError and never a device error. The budget cells are one tile past the 1-MiB resident stage (the edge just
# inside runs in REGIMES["gather_rows-budget_edge"]).
REFUSED = {
    "layout-x_row_major": (
        lambda d: (
            (_x_of(d, (64, 128), layout=ttnn.ROW_MAJOR_LAYOUT), 0, _index_of(d, (8,), 64)),
            {"mode": "index_select"},
        ),
        "layout",
    ),
    "layout-index_row_major": (
        lambda d: (
            (_x_of(d, (64, 128)), 0, _index_of(d, (8,), 64, layout=ttnn.ROW_MAJOR_LAYOUT)),
            {"mode": "index_select"},
        ),
        "layout",
    ),
    "budget-gather_rows-bf16": (
        lambda d: ((_x_of(d, (16416, 32)), 0, _index_of(d, (32, 32), 16416)), {"mode": "gather"}),
        "budget",
    ),
    "budget-gather_rows-f32": (
        lambda d: ((_x_of(d, (8224, 32), F32), 0, _index_of(d, (32, 32), 8224)), {"mode": "gather"}),
        "budget",
    ),
    "budget-gather_cols": (
        lambda d: ((_x_of(d, (32, 16416)), -1, _index_of(d, (32, 32), 16416)), {"mode": "gather"}),
        "budget",
    ),
    "budget-gather_outer": (
        lambda d: ((_x_of(d, (513, 32, 32)), 0, _index_of(d, (2, 32, 32), 513)), {"mode": "gather"}),
        "budget",
    ),
}


@pytest.mark.parametrize("build,message", list(REFUSED.values()), ids=list(REFUSED))
def test_unsupported_call_is_a_support_refusal(build, message, device, aten_gather_op, expect_error):
    args, kwargs = build(device)
    with expect_error(NotImplementedError, message):
        aten_gather_op(*args, **kwargs)
    assert aten_gather_op.last_dispatches == 0
