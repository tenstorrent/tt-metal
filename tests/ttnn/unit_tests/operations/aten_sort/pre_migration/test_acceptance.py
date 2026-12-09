# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Pre-migration acceptance suite for ``ttnn.operations.aten_sort:aten_sort``.

Every test calls the operation through the ``aten_sort_op`` fixture. The same file runs before the port
(``source``: the Python ``ttnn.generic_op`` route) and after it (``native``: the registered C++ op that the
public path then aliases).

Route selection (test-only, read at test setup):
    TT_PRE_MIGRATION_MODE   ``source`` (default) | ``native``
    TT_PRE_MIGRATION_ENTRY  ``module.path:callable``. Source mode accepts only the declared source entry.
                            Native mode requires it, requires a different entry *string* (the op's
                            registered name) and a registered C++ op (``is_cpp_operation``).

Contract under test (``aten_sort(x, *, mode, dim=-1, k=None, descending=False, largest=True, sorted=True,
memory_config=None) -> (values, indices)``):
- mode "sort": ``torch.sort(x, dim, descending, stable=True)``; mode "topk": ``torch.topk(x, k, dim, largest,
  sorted)`` (tie order and the choice among elements tied at the k-th place free; ``sorted=False`` may return sorted).
  values: x's dtype, x's elements bit for bit; indices: int32. Both: x's shape with k at ``dim`` for topk, TILE,
  interleaved in ``memory_config`` (default DRAM), new buffers, zeros in their tile padding; x is not modified; x's
  tile padding is never sorted in or selected. One ``ttnn.generic_op`` per call on the source.
- Supported: x bfloat16 / float32 / int32, TILE, interleaved, rank 1..8; lines along the last dim, the second-last
  dim (down tile columns) or an outer dim (across tiles), ending on a tile boundary or mid-tile, short (<= 64 tiles)
  or long. Nothing excluded (EXCLUSIONS is empty, so ExcludedCell is unreachable).
- Refusals, in validate()'s order: ValueError for a mode other than sort / topk, x not a ttnn.Tensor, a dtype
  outside the three, rank 0 or > 8, a dim of size 0, dim not an int in [-rank, rank), descending / largest / sorted
  not a bool, the other mode's arguments (sort with k, largest=False or sorted=False; topk with descending=True), topk
  without an int k in [1, x.shape[dim]], sharded x, a sharded memory_config; NotImplementedError
  (UnsupportedAxisValue) for a layout outside SUPPORTED (ROW_MAJOR); ValueError from the planner for a line longer
  than the grid's split holds (second-last / outer dims: more than 2048 tiles) or than the long last-dim L1 budget.
  A refused call dispatches nothing and adds no program.
- Program cache: mode, k, the order, x's dtype, the canonical dim and the line length define the program; a fresh x
  (new buffers, new data) and fresh outputs hit it; ``sorted`` (False takes the sorted program), ``dim`` spelled
  negative or positive and ``memory_config=None`` vs DRAM explicitly change nothing.

Cases: planner branches (one per regime the design names: slab, resident, dense_row, topk_select, tournament,
topk_via_sort, long_line_sort, long_line_topk, down_columns, across_tiles, long_merge_split), numerics (special
values, ties, int32 extremes), outputs in L1, cache sequences and refusals here; the golden cut in
test_golden_cut.py.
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

SOURCE_ENTRY = "ttnn.operations.aten_sort:aten_sort"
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
        if name.startswith("ttnn.operations.aten_sort") or name.startswith("ttnn._ttnn.operations.generic"):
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
                raise AssertionError("native aten_sort must not fall back to ttnn.generic_op")

            return raise_

        self.last_dispatches = 0
        with _patched_generic_op(forbid):
            return self.fn(*args, **kwargs)


_SESSION = {"calls": 0}


@pytest.fixture
def aten_sort_op():
    mode, spec = _selection()
    module, fn = _resolve(spec)
    if mode == "native" and not getattr(fn, "is_cpp_operation", False):
        raise pytest.UsageError(f"native entry {spec} is not a registered C++ operation (is_cpp_operation unset)")
    entry = _Entry(mode, spec, module, fn)
    yield entry
    _SESSION["calls"] += entry.calls
    logger.info(
        f"aten_sort acceptance: mode={mode} entry={spec} module={getattr(module, '__file__', module.__name__)} "
        f"calls={entry.calls} generic_dispatches={entry.generic_dispatches} session_calls={_SESSION['calls']}"
    )


# --------------------------------------------------------------------------- cases (written by the test writer)

import re  # noqa: E402
from dataclasses import replace  # noqa: E402

import torch  # noqa: E402

import aten_sort_pm_helpers as H  # noqa: E402  (this directory, put on sys.path by its conftest.py)
from aten_sort_pm_helpers import ASC, BF16, DESC, DRAM, F32, I32, L1, TILE, Case  # noqa: E402

# Every case runs through H.run_case: x from a seeded golden distribution with its tile padding poisoned (the value
# that wins if read), one call, then H.check_outputs: the golden check_sort against torch on the CPU (sort's indices
# exact and values bit for bit, topk's set and bits, zeros in both outputs' padding), both outputs interleaved in the
# asked buffer type and in new buffers, x unchanged, and one ttnn.generic_op on the source (none on the native route).
# The regime a case's inputs select is the design's (op_design.md "Regimes", changelog "Guard set"); the tests only
# make the public call, so a case is named for the branch its inputs reach, not for a planner function.

PLANNER_CASES = {
    # slab_sort, a line of one real tile plus the sentinel tile: n = 20 (12 padding columns), a partial second tile
    # row, the outputs' DRAM dirtied first.
    "slab_n20_partial_rows": Case("sort", (40, 20), -1, None, F32, ASC, dirty=True),
    # slab_sort, a whole 2-tile slab, descending, three tile rows.
    "slab_n64_desc": Case("sort", (96, 64), -1, None, F32, DESC),
    # topk on a 2-tile line with k > 8: the slab emits ceil(k / 32) tiles, columns >= k zeroed.
    "slab_topk_k20": Case("topk", (64, 64), -1, 20, F32, DESC),
    # resident_sort: 4-tile lines, 32 tile rows over the grid.
    "resident_4_tiles": Case("sort", (1024, 128), -1, None, F32, ASC),
    # resident_sort on lines ending mid-tile (300 = 9 tiles + 12 columns), partial tile rows, bfloat16 descending.
    "resident_bf16_desc_non_aligned": Case("sort", (50, 300), -1, None, BF16, DESC, dirty=True),
    # dense_row: a few 16-tile lines of a 4-D x, one core per line.
    "dense_row_4d_bf16_desc": Case("sort", (3, 2, 32, 512), -1, None, BF16, DESC),
    # topk_select: k <= 8 on a short line; int32, the k smallest, lines ending mid-tile.
    "topk_select_int32_smallest": Case("topk", (256, 200), -1, 5, I32, ASC),
    # topk_tournament: 8 < k <= 64 on 8-tile lines.
    "tournament_k16": Case("topk", (128, 256), -1, 16, F32, DESC),
    # topk_via_sort: k > 64 on a short line, the k smallest.
    "topk_via_sort_k100": Case("topk", (256, 256), -1, 100, F32, ASC),
    # long_line_sort: lines of 128 tiles over a group of cores (splitter exchange).
    "long_sort": Case("sort", (8, 4096), -1, None, F32, ASC),
    # long_line_sort with more lines than groups: several rounds per core.
    "long_sort_multi_round": Case("sort", (64, 4096), -1, None, F32, DESC),
    # long_line_sort on lines ending mid-tile, bfloat16 descending.
    "long_sort_bf16_desc_non_aligned": Case("sort", (2, 5000), -1, None, BF16, DESC, dirty=True),
    # a long topk with k > 64: long_line_sort emitting the first k ranks.
    "long_topk_k100": Case("topk", (2, 5000), -1, 100, F32, DESC),
    # long_line_topk: per-core selects gathered by a collector; int32.
    "long_topk_int32_k8": Case("topk", (64, 4096), -1, 8, I32, DESC),
    # long_line_topk with a small group (the collector core), the 2 smallest.
    "long_topk_k2_smallest": Case("topk", (16, 8192), -1, 2, F32, ASC),
    # down_columns: a sort down 200 rows (the last tile 8 rows), 3 tile columns, rank 3 at dim -2.
    "down_columns_sort_desc": Case("sort", (2, 200, 96), -2, None, F32, DESC, dirty=True),
    # down_columns topk_select: the top 8 down 1024 rows.
    "down_columns_topk_select": Case("topk", (1024, 128), 0, 8, F32, DESC),
    # down_columns, bfloat16, the 16 smallest down 256 rows.
    "down_columns_topk_bf16_k16": Case("topk", (256, 64), -2, 16, BF16, ASC),
    # across_tiles: lines across 5 whole tiles of an outer dim, partial tiles in both last dims (garbage lanes); int32.
    "across_sort_int32": Case("sort", (5, 3, 40, 70), 0, None, I32, ASC, dirty=True),
    # across_tiles topk: the top 3 across 12 tiles.
    "across_topk_k3": Case("topk", (12, 64, 64), 0, 3, F32, DESC),
    # long_merge_split down a column: 4096 rows (128 tiles), 40 columns (a partial tile column).
    "long_merge_down_sort_desc": Case("sort", (4096, 40), 0, None, F32, DESC),
    "long_merge_down_topk_k5": Case("topk", (4096, 40), 0, 5, F32, DESC),
    # long_merge_split across 100 tiles of an outer dim.
    "long_merge_across_sort": Case("sort", (100, 32, 64), 0, None, F32, ASC),
    "long_merge_across_topk_int32": Case("topk", (100, 32, 64), 0, 5, I32, ASC),
    # a short outer line (64 tiles) routed onto the split regime (every unit gets >= 2 cores in one round).
    "short_outer_routed_split": Case("sort", (64, 64, 128), 0, None, F32, DESC),
}

EDGE_CASES = {
    # rank 1 (padded as one row), a topk.
    "rank1_topk": Case("topk", (300,), -1, 7, F32, ASC),
    # rank 8, the largest accepted.
    "rank8": Case("sort", (1, 1, 1, 1, 1, 2, 3, 64), -1, None, F32, ASC),
    # dim = -rank.
    "dim_minus_rank": Case("sort", (64, 96), -2, None, BF16, ASC),
    # k = n on a line ending one column into its second tile: every element selected, no padding.
    "k_equals_n": Case("topk", (2, 33), -1, 33, F32, DESC, dirty=True),
    # k = 1.
    "k1_smallest": Case("topk", (32, 1000), -1, 1, F32, ASC),
    # sorted=False: the right set in any order.
    "unsorted_topk_bf16": Case("topk", (32, 512), -1, 24, BF16, DESC, sorted=False),
    # a line across 2048 tiles of an outer dim: the longest the grid's split holds (32 tiles x 64 cores).
    "outer_line_at_grid_bound": Case("topk", (2048, 32, 32), 0, 4, BF16, DESC),
}

NUMERICS_CASES = {
    # NaN of both signs and payloads, +-inf, -0.0 among +0.0, subnormals (the golden "special" lines).
    "special_f32_sort_asc": Case("sort", (8, 256), -1, None, F32, ASC, values="special"),
    "special_bf16_topk_largest": Case("topk", (8, 256), -1, 40, BF16, DESC, values="special"),
    # few distinct values: stable ties across the slices and exchange of a long line, descending.
    "ties_long_sort_desc": Case("sort", (4, 8192), -1, None, F32, DESC, values="ties"),
    # int32 extremes and neighbours a float32 key cannot tell apart.
    "int32_extremes_topk_smallest": Case("topk", (4, 300), -1, 20, I32, ASC, values="extremes"),
}

MEMORY_CASES = {
    "l1_out_sort": Case("sort", (64, 256), -1, None, F32, ASC, memory_config=L1),
    "l1_out_topk_bf16": Case("topk", (128, 128), -1, 8, BF16, ASC, memory_config=L1),
    "dram_out_explicit_int32": Case("sort", (64, 256), -1, None, I32, DESC, memory_config=DRAM),
    # x interleaved in L1 (validate() refuses only sharded x).
    "x_in_l1": Case("sort", (64, 256), -1, None, F32, DESC, x_memory_config=L1),
}


def _params(table):
    return [pytest.param(case, id=name) for name, case in table.items()]


@pytest.mark.parametrize("case", _params(PLANNER_CASES))
def test_planner_branch(device, aten_sort_op, case):
    H.run_case(aten_sort_op, device, case)


@pytest.mark.parametrize("case", _params(EDGE_CASES))
def test_edge(device, aten_sort_op, case):
    H.run_case(aten_sort_op, device, case)


@pytest.mark.parametrize("case", _params(NUMERICS_CASES))
def test_numerics(device, aten_sort_op, case):
    H.run_case(aten_sort_op, device, case)


@pytest.mark.parametrize("case", _params(MEMORY_CASES))
def test_memory_config(device, aten_sort_op, case):
    H.run_case(aten_sort_op, device, case)


def test_defaults(device, aten_sort_op):
    # mode="sort" alone: a stable ascending sort along the last dim, outputs in DRAM (ties check the stability).
    case = Case("sort", (64, 300), -1, None, F32, ASC, values="ties")
    x, held = H.make_torch(case, seed=3)
    x_dev = H.upload(held, device, case)
    H.check_outputs(aten_sort_op, aten_sort_op(x_dev, mode="sort"), case, x, held, x_dev)
    # mode="topk" with k alone: the k largest along the last dim, sorted.
    case = Case("topk", (64, 300), -1, 12, F32, DESC)
    x, held = H.make_torch(case, seed=4)
    x_dev = H.upload(held, device, case)
    H.check_outputs(aten_sort_op, aten_sort_op(x_dev, mode="topk", k=12), case, x, held, x_dev)


def test_result_is_a_values_indices_pair(device, aten_sort_op):
    # topk down the columns of a rank-3 x: values (3, 10, 100) bfloat16 and indices (3, 10, 100) int32, TILE.
    case = Case("topk", (3, 64, 100), 1, 10, BF16, DESC)
    outs, _ = H.run_case(aten_sort_op, device, case)
    assert isinstance(outs, (tuple, list)) and len(outs) == 2
    values, indices = outs
    assert list(values.shape) == [3, 10, 100] and list(indices.shape) == [3, 10, 100]
    assert values.dtype == BF16 and indices.dtype == I32
    assert values.layout == TILE and indices.layout == TILE


def test_sorted_values_feed_a_second_call(device, aten_sort_op):
    # The values output is a usable input: a stable sort of sorted lines is the identity permutation.
    case = Case("sort", (32, 1000), -1, None, F32, ASC)
    outs, _ = H.run_case(aten_sort_op, device, case)
    values = outs[0]
    again_values, again_indices = aten_sort_op(values, mode="sort")
    assert aten_sort_op.last_dispatches == H.expected_dispatches(aten_sort_op)
    identity = torch.arange(1000, dtype=torch.int32).expand(32, 1000)
    assert torch.equal(ttnn.to_torch(again_indices), identity)
    assert torch.equal(ttnn.to_torch(again_values), ttnn.to_torch(values))


# --------------------------------------------------------------------------- program cache
#
# Measured around the op call only (inputs are built before, readback after), from an empty cache. One successful
# call of a new configuration adds exactly one program (one generic_op dispatch on the source; one device operation on
# the port). Earlier tensors stay alive, so a later call cannot reuse a freed address by chance.

FRESH_BUFFER_CASES = {
    "resident": Case("sort", (1024, 128), -1, None, F32, ASC),
    "topk_select": Case("topk", (1024, 128), -1, 8, F32, DESC),
    "dense_row": Case("sort", (3, 2, 32, 512), -1, None, BF16, DESC),
    "long_line_sort": Case("sort", (8, 4096), -1, None, F32, ASC),
    "long_line_topk": Case("topk", (64, 4096), -1, 8, I32, DESC),
    "long_merge_split": Case("sort", (4096, 40), 0, None, F32, DESC),
    "across_tiles": Case("sort", (5, 3, 40, 70), 0, None, I32, ASC),
}


@pytest.mark.parametrize("case", _params(FRESH_BUFFER_CASES))
def test_cache_hit_with_fresh_buffers(device, aten_sort_op, case):
    # A -> new A -> new A: buffer addresses and data are runtime state; each output follows the current x.
    H.fresh_program_cache(device)
    live, seen = [], []
    for call, seed in enumerate((0, 1, 2)):
        x, held = H.make_torch(case, seed)
        x_dev = H.upload(held, device, case)
        outs, added = H.counted_call(aten_sort_op, device, x_dev, case.kwargs())
        assert added == (1 if call == 0 else 0), f"call {call}: {added} new program-cache entries"
        H.check_outputs(aten_sort_op, outs, case, x, held, x_dev)
        addresses = {x_dev.buffer_address(), outs[0].buffer_address(), outs[1].buffer_address()}
        assert all(not (addresses & earlier) for earlier in seen), f"call {call} got a live buffer's address"
        seen.append(addresses)
        live.append((x_dev, outs))


_SQ = Case("sort", (64, 256), -1, None, F32, ASC)
_TK = Case("topk", (64, 256), -1, 16, F32, DESC)
PROGRAM_DEFINING = {
    # the order is the comparator's direction (a compile-time flag).
    "order": (_SQ, replace(_SQ, order=DESC)),
    # mode: sort vs topk at the same order.
    "mode": (_SQ, Case("topk", (64, 256), -1, 8, F32, ASC)),
    # k: the output's extent and the tournament's emit count (compile time).
    "k": (_TK, replace(_TK, k=32)),
    # x's dtype: the key transform and the CB formats.
    "dtype": (replace(_SQ, order=DESC), replace(_SQ, order=DESC, dtype=BF16)),
    # the canonical dim: the last dim vs down the columns.
    "dim_kind": (_SQ, replace(_SQ, dim=0)),
    # the line length n along dim.
    "line_length": (_SQ, replace(_SQ, shape=(64, 512))),
}


@pytest.mark.parametrize("a,b", [pytest.param(a, b, id=name) for name, (a, b) in PROGRAM_DEFINING.items()])
def test_cache_program_defining_switch(device, aten_sort_op, a, b):
    # A -> B -> A -> B: B needs its own program; returning to either reuses it.
    H.fresh_program_cache(device)
    live = []
    for step, (case, want) in enumerate(((a, 1), (b, 1), (a, 0), (b, 0))):
        x, held = H.make_torch(case, seed=step)
        x_dev = H.upload(held, device, case)
        outs, added = H.counted_call(aten_sort_op, device, x_dev, case.kwargs())
        assert added == want, f"step {step}: {added} new program-cache entries, expected {want}"
        H.check_outputs(aten_sort_op, outs, case, x, held, x_dev)
        live.append((x_dev, outs))


def test_cache_unchanged_by_value_only_arguments(device, aten_sort_op):
    # One program serves: sorted=False (it takes the sorted program and compiles nothing of its own), dim=1 for
    # dim=-1 at rank 2 (dim is canonicalized before any choice), memory_config=DRAM for the default None.
    base = Case("topk", (64, 256), -1, 12, F32, DESC)
    steps = [
        (base, 1),
        (replace(base, sorted=False), 0),
        (replace(base, dim=1), 0),
        (replace(base, memory_config=DRAM), 0),
        (base, 0),
    ]
    H.fresh_program_cache(device)
    live = []
    for step, (case, want) in enumerate(steps):
        x, held = H.make_torch(case, seed=10 + step)
        x_dev = H.upload(held, device, case)
        outs, added = H.counted_call(aten_sort_op, device, x_dev, case.kwargs())
        assert added == want, f"step {step}: {added} new program-cache entries, expected {want}"
        H.check_outputs(aten_sort_op, outs, case, x, held, x_dev)
        live.append((x_dev, outs))


def test_cache_output_memory_config_switch(device, aten_sort_op):
    # None (DRAM) -> L1 -> None -> L1: the outputs land where asked each time. Whether the output buffer type selects
    # another program is the implementation's choice (at most one more); a placement seen before hits.
    dram = Case("sort", (64, 256), -1, None, F32, DESC)
    l1 = replace(dram, memory_config=L1)
    H.fresh_program_cache(device)
    live, added_per_step = [], []
    for step, case in enumerate((dram, l1, dram, l1)):
        x, held = H.make_torch(case, seed=20 + step)
        x_dev = H.upload(held, device, case)
        outs, added = H.counted_call(aten_sort_op, device, x_dev, case.kwargs())
        H.check_outputs(aten_sort_op, outs, case, x, held, x_dev)
        added_per_step.append(added)
        live.append((x_dev, outs))
    assert added_per_step[0] == 1 and added_per_step[1] <= 1 and added_per_step[2:] == [0, 0], added_per_step


_HEIGHT_SHARDED = ttnn.MemoryConfig(
    ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
    ttnn.BufferType.L1,
    ttnn.ShardSpec(
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))}),
        [32, 64],
        ttnn.ShardOrientation.ROW_MAJOR,
    ),
)


def test_cache_refused_calls_between_valid_calls(device, aten_sort_op, expect_error):
    # valid -> invalid -> valid: a warmed program does not let a bad call through; the refused calls dispatch nothing
    # and add no program; the next valid call (a fresh x) hits and is right.
    case = Case("topk", (64, 256), -1, 8, F32, DESC)
    H.fresh_program_cache(device)
    x, held = H.make_torch(case, seed=30)
    x_dev = H.upload(held, device, case)
    outs, added = H.counted_call(aten_sort_op, device, x_dev, case.kwargs())
    assert added == 1
    H.check_outputs(aten_sort_op, outs, case, x, held, x_dev)
    refused = [
        (case.kwargs(k=0), "selected index k out of range"),
        (case.kwargs(k=257), "selected index k out of range"),
        (case.kwargs(descending=True), "descending=True is a sort argument"),
        (case.kwargs(memory_config=_HEIGHT_SHARDED), "sharded output memory_config is not accepted"),
    ]
    for kwargs, message in refused:
        before = device.num_program_cache_entries()
        with expect_error(ValueError, re.escape(message)):
            aten_sort_op(x_dev, **kwargs)
        assert aten_sort_op.last_dispatches == 0
        assert device.num_program_cache_entries() == before
    x2, held2 = H.make_torch(case, seed=31)
    x2_dev = H.upload(held2, device, case)
    outs2, added = H.counted_call(aten_sort_op, device, x2_dev, case.kwargs())
    assert added == 0
    H.check_outputs(aten_sort_op, outs2, case, x2, held2, x2_dev)


# --------------------------------------------------------------------------- refusals


def _tensor(device, shape=(64, 64), dtype=F32, layout=TILE, memory_config=None, data=None):
    if data is None:
        data = torch.randn(shape, generator=torch.Generator().manual_seed(7))
    return ttnn.from_torch(data, dtype=dtype, layout=layout, device=device, memory_config=memory_config or DRAM)


def _x64(device):
    return _tensor(device)


def _ints(dtype):
    return lambda device: _tensor(device, dtype=dtype, data=torch.zeros((64, 64), dtype=torch.int32))


def _zeros_bf16(shape):
    # refused before any element is read: zeros are enough.
    return lambda device: _tensor(device, dtype=BF16, data=torch.zeros(shape, dtype=torch.bfloat16))


REFUSALS = {
    "mode_argsort": (_x64, {"mode": "argsort"}, ValueError, "mode must be 'sort' or 'topk'"),
    "x_torch_tensor": (lambda device: torch.zeros(64, 64), {"mode": "sort"}, ValueError, "x must be a ttnn.Tensor"),
    "x_uint32": (_ints(ttnn.uint32), {"mode": "sort"}, ValueError, "x dtype must be bfloat16, float32 or int32"),
    "x_uint16": (
        _ints(ttnn.uint16),
        {"mode": "topk", "k": 1},
        ValueError,
        "x dtype must be bfloat16, float32 or int32",
    ),
    "x_bfloat8_b": (
        lambda device: _tensor(device, dtype=ttnn.bfloat8_b),
        {"mode": "sort"},
        ValueError,
        "x dtype must be bfloat16, float32 or int32",
    ),
    "rank9": (
        lambda device: _tensor(device, shape=(1,) * 8 + (32,)),
        {"mode": "sort"},
        ValueError,
        "x rank must be 1..8",
    ),
    "dim_of_size_0": (
        lambda device: _tensor(device, data=torch.empty((2, 0), dtype=torch.float32)),
        {"mode": "sort"},
        ValueError,
        "has a dim of size 0",
    ),
    "dim_past_rank": (_x64, {"mode": "sort", "dim": 2}, ValueError, "dim must be an int in [-2, 2)"),
    "dim_before_first": (_x64, {"mode": "topk", "k": 1, "dim": -3}, ValueError, "dim must be an int in [-2, 2)"),
    "dim_float": (_x64, {"mode": "sort", "dim": 1.0}, ValueError, "dim must be an int in [-2, 2)"),
    "dim_bool": (_x64, {"mode": "sort", "dim": True}, ValueError, "dim must be an int in [-2, 2)"),
    "descending_int": (_x64, {"mode": "sort", "descending": 1}, ValueError, "descending must be a bool"),
    "largest_none": (_x64, {"mode": "topk", "k": 2, "largest": None}, ValueError, "largest must be a bool"),
    "sorted_str": (_x64, {"mode": "topk", "k": 2, "sorted": "yes"}, ValueError, "sorted must be a bool"),
    "sort_with_k": (_x64, {"mode": "sort", "k": 3}, ValueError, "k is a topk argument"),
    "sort_largest_false": (_x64, {"mode": "sort", "largest": False}, ValueError, "largest=False is a topk argument"),
    "sort_sorted_false": (_x64, {"mode": "sort", "sorted": False}, ValueError, "sorted=False is a topk argument"),
    "topk_descending": (
        _x64,
        {"mode": "topk", "k": 3, "descending": True},
        ValueError,
        "descending=True is a sort argument",
    ),
    "topk_without_k": (_x64, {"mode": "topk"}, ValueError, "topk needs an int k"),
    "topk_k_float": (_x64, {"mode": "topk", "k": 8.0}, ValueError, "topk needs an int k"),
    "topk_k_bool": (_x64, {"mode": "topk", "k": True}, ValueError, "topk needs an int k"),
    "topk_k_0": (_x64, {"mode": "topk", "k": 0}, ValueError, "selected index k out of range"),
    "topk_k_negative": (_x64, {"mode": "topk", "k": -1}, ValueError, "selected index k out of range"),
    "topk_k_past_line": (_x64, {"mode": "topk", "k": 65}, ValueError, "selected index k out of range"),
    # k is checked against the size of the dim it selects along: 100 fits dim 1 (128) but not dim 0 (64).
    "topk_k_past_dim0": (
        lambda device: _tensor(device, shape=(64, 128)),
        {"mode": "topk", "k": 100, "dim": 0},
        ValueError,
        "selected index k out of range",
    ),
    "sharded_x": (
        lambda device: _tensor(device, memory_config=_HEIGHT_SHARDED),
        {"mode": "sort"},
        ValueError,
        "sharded x is not accepted",
    ),
    "sharded_memory_config": (
        _x64,
        {"mode": "sort", "memory_config": _HEIGHT_SHARDED},
        ValueError,
        "sharded output memory_config is not accepted",
    ),
    # outside SUPPORTED["layout"]: a support refusal (UnsupportedAxisValue, a NotImplementedError), not a ValueError.
    "row_major_layout": (
        lambda device: _tensor(device, layout=ttnn.ROW_MAJOR_LAYOUT),
        {"mode": "sort"},
        NotImplementedError,
        "layout=",
    ),
    # lines longer than the planner holds: past the long last-dim L1 budget (~225K elements), past 32 tiles x 64
    # cores down a column (65536 rows) or across an outer dim (2048 tiles).
    "line_too_long_last": (
        _zeros_bf16((1, 1 << 20)),
        {"mode": "sort"},
        ValueError,
        "a line of 1048576 elements",
    ),
    "line_too_long_second_last": (
        _zeros_bf16((131072, 32)),
        {"mode": "sort", "dim": 0},
        ValueError,
        "a line of 131072 elements",
    ),
    "line_too_long_outer": (
        _zeros_bf16((4096, 32, 32)),
        {"mode": "topk", "k": 4, "dim": 0},
        ValueError,
        "a line of 4096 elements",
    ),
}


@pytest.mark.parametrize(
    "make_x,kwargs,error,message",
    [pytest.param(*row, id=name) for name, row in REFUSALS.items()],
)
def test_refused(device, aten_sort_op, expect_error, make_x, kwargs, error, message):
    x = make_x(device)
    before = device.num_program_cache_entries()
    with expect_error(error, re.escape(message)):
        aten_sort_op(x, **kwargs)
    assert aten_sort_op.last_dispatches == 0, "a refused call must dispatch nothing"
    assert device.num_program_cache_entries() == before, "a refused call must add no program"
