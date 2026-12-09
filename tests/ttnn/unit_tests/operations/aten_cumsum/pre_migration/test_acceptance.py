# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Pre-migration acceptance suite for ``ttnn.operations.aten_cumsum:aten_cumsum``.

Every test calls the operation through the ``aten_cumsum_op`` fixture. The same file runs before the port
(``source``: the Python ``ttnn.generic_op`` route) and after it (``native``: the registered C++ op that the
public path then aliases).

Route selection (test-only, read at test setup):
    TT_PRE_MIGRATION_MODE   ``source`` (default) | ``native``
    TT_PRE_MIGRATION_ENTRY  ``module.path:callable``. Source mode accepts only the declared source entry.
                            Native mode requires it, requires a different entry *string* (the op's
                            registered name) and a registered C++ op (``is_cpp_operation``).

Contract under test (the public callable ``aten_cumsum(x, dim, *, op="sum", src=None, dtype=None,
memory_config=None) -> ttnn.Tensor``):
- An inclusive scan of ``x`` along ``dim`` (either sign, ``-rank <= dim < rank``): ``torch.cumsum`` (``op="sum"``) or
  ``torch.cumprod`` (``op="prod"``), with torch's ``dtype=`` semantics (x converted to the result dtype first).
- ``src`` names x's torch dtype when its holder cannot (holders: float32 -> FLOAT32; bfloat16 and bool (0 / 1) ->
  BFLOAT16; int64 / int32 / int16 / int8 / uint8 -> INT32). ``src=None``: the holder names it (float32, bfloat16,
  int32). The result dtype is ``dtype`` when given, else int64 for bool and integer x, else x's own; it is returned in
  that dtype's holder (int64 / int32 held in INT32 modulo 2^32; int16 / int8 / uint8 wrapped to their width).
- Result: one new device tensor of x's shape, TILE layout, interleaved in ``memory_config`` (default DRAM), its tile
  padding zero; x is not changed. One ``ttnn.generic_op`` dispatch per source call.
- Supported (SUPPORTED, EXCLUSIONS empty): op sum / prod; x classes float32, bfloat16, int32, bool; result classes
  float32, bfloat16, int32; TILE layout only; any dim kind (last, second-to-last, earlier); tile-aligned or not.
- Refusals: ``ValueError`` (named ``aten_cumsum``) for an unknown op, an unknown src or one x's holder does not hold,
  an x dtype that is no holder, an unknown result dtype (bool included), rank 0, a zero-size dim, dim out of range,
  sharded x, a sharded memory_config; ``ttnn.operations._op_contract.UnsupportedAxisValue`` (a NotImplementedError)
  for an axis value outside SUPPORTED: only ``layout`` is reachable (a ROW_MAJOR x). ``ExcludedCell`` is unreachable
  (EXCLUSIONS is empty).
- Planner branches reached through the inputs (dim kind and shape): last dim as whole rows per core (``stream_rows``,
  W-segments past 16 tiles), split over cores when the rows of tiles under-fill the grid (``row_split_exchange``), and
  its row-0 compaction for one valid row per tile with >= 32 W tiles and 32-bit holders (``row0_compact``); down tile
  columns (``stream_columns``); an earlier dim (``stream_outer_slab``, or ``stream_outer`` when the tile positions
  fill the grid at least twice).
- Program cache (generic_op hashes the descriptor's compile-time state, not runtime-argument values): buffer addresses
  and data are runtime state (a hit); op, the (x, result) dtype pair, the dim kind and the regime are compile-time
  variants (a miss each); a dim of either sign names one canonical dim (one program).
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

SOURCE_ENTRY = "ttnn.operations.aten_cumsum:aten_cumsum"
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
        if name.startswith("ttnn.operations.aten_cumsum") or name.startswith("ttnn._ttnn.operations.generic"):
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
                raise AssertionError("native aten_cumsum must not fall back to ttnn.generic_op")

            return raise_

        self.last_dispatches = 0
        with _patched_generic_op(forbid):
            return self.fn(*args, **kwargs)


_SESSION = {"calls": 0}


@pytest.fixture
def aten_cumsum_op():
    mode, spec = _selection()
    module, fn = _resolve(spec)
    if mode == "native" and not getattr(fn, "is_cpp_operation", False):
        raise pytest.UsageError(f"native entry {spec} is not a registered C++ operation (is_cpp_operation unset)")
    entry = _Entry(mode, spec, module, fn)
    yield entry
    _SESSION["calls"] += entry.calls
    logger.info(
        f"aten_cumsum acceptance: mode={mode} entry={spec} module={getattr(module, '__file__', module.__name__)} "
        f"calls={entry.calls} generic_dispatches={entry.generic_dispatches} session_calls={_SESSION['calls']}"
    )


# --------------------------------------------------------------------------- cases (written by the test writer)

import torch  # noqa: E402

from ttnn.operations._op_contract import UnsupportedAxisValue  # noqa: E402

DRAM = ttnn.DRAM_MEMORY_CONFIG
L1 = ttnn.L1_MEMORY_CONFIG


def _uint8_values(shape, g):
    return torch.randint(0, 256, shape, generator=g).to(torch.uint8)


def _int8_values(shape, g):
    return torch.randint(-128, 128, shape, generator=g).to(torch.int8)


def _v(case_id, shape, dim, src="float32", **kw):
    """One value case: x of torch dtype ``src`` (shape, dim) and the call's options (cumsum_util.run_case)."""
    return pytest.param(tuple(shape), dim, src, kw, id=case_id)


# Every case is checked against torch on the CPU with the golden suite's own check (helpers.check_cumsum: integers
# exact, floats within the golden bound and torch's value where every float32 order is exact, NaN / inf as torch's,
# zero output padding), plus memory config, a fresh output buffer and an untouched x. x's tile padding is poisoned.
VALUE_CASES = [
    # --- dim kind "last", stream_rows (whole rows of tiles per core; rows that fill the grid never split)
    _v("rows_one_tile_f32", (32, 32), -1),
    _v("rows_single_element_f32", (1, 1), -1),
    _v("rows_rank1_single_element_f32", (1,), 0),
    _v("rows_fill_grid_uneven_f32", (8, 640, 96), -1),  # 160 rows of tiles: more than any grid, some cores take 2
    _v("rows_w_segments_partial_f32", (4150, 600), -1),  # 130 x 19 tiles: a 16-tile block, then a partial block
    _v("rows_bf16", (256, 200), -1, src="bfloat16"),
    # --- dim kind "last", row_split_exchange (rows of tiles under-fill the grid: a row splits into chunks)
    _v("split_aligned_f32", (32, 4096), -1),
    _v("split_uneven_partial_f32", (40, 3000), -1),  # 2 rows of 94 tiles, partial tiles both ways
    _v("split_positive_dim_partial_f32", (96, 200), 1),
    _v("split_short_row_int32", (32, 96), -1, src="int32"),
    _v("split_h1_bf16_no_compaction", (1, 4096), -1, src="bfloat16"),  # one valid row, 16-bit holder
    _v("split_h1_31_tiles_f32", (1, 992), -1),  # one valid row, one tile below the row-0 compaction
    _v("split_h1_f32_to_bf16", (1, 4096), -1, dtype="bfloat16"),  # 16-bit result holder
    # --- dim kind "last", row0_compact (one valid row per tile, >= 32 W tiles, 32-bit holders)
    _v("row0_32_tiles_f32", (1, 1024), -1),
    _v("row0_rank1_partial_f32", (5000,), 0),
    _v("row0_batched_int32", (3, 1, 2000), -1, src="int32"),
    _v("row0_prod_f32", (1, 2048), -1, op="prod", values="alphas"),
    # --- dim kind "second_last", stream_columns
    _v("cols_one_tile_f32", (32, 32), 0),
    _v("cols_partial_both_f32", (4, 50, 33), -2),
    _v("cols_multi_block_partial_f32", (2, 1000, 70), 1),  # 32 tiles down each column: blocks and a partial tile
    _v("cols_many_columns_f32", (8, 256, 512), -2),
    # --- dim kind "outer", stream_outer_slab / stream_outer
    _v("outer_slab_partial_f32", (5, 3, 20), 0),
    _v("outer_slab_aligned_f32", (8, 4, 32, 64), 0),
    _v("outer_fill_grid_f32", (3, 4, 320, 512), 1),  # 480 tile positions: fills the grid at least twice
    _v("outer_rank5_most_negative_dim_f32", (3, 2, 2, 40, 40), -5),
    # --- dtype pairs (x's torch dtype -> result dtype)
    _v("bf16_to_f32_cols", (3, 50, 200), 1, src="bfloat16", dtype="float32"),
    _v("f32_to_bf16_outer", (6, 40, 72), 0, dtype="bfloat16"),
    _v("f32_to_int32_truncates", (24, 100), -1, dtype="int32"),
    _v("bf16_to_int64", (24, 100), 0, src="bfloat16", dtype="int64"),
    _v("int32_default_int64_cols", (4, 70, 40), -2, src="int32"),
    _v("int32_to_int32_arg", (8, 64), -1, src="int32", dtype="int32"),
    _v("int32_to_int16_wraps", (6, 100), -1, src="int32", dtype="int16"),
    _v("int32_to_uint8_wraps", (6, 100), -1, src="int32", dtype="uint8"),
    _v("int16_to_int8_wraps", (4, 100), -1, src="int16", dtype="int8", values="wrap_narrow"),
    _v("int64_to_f32_cols", (40, 70), 0, src="int64", dtype="float32"),
    _v("int32_to_bf16", (16, 200), -1, src="int32", dtype="bfloat16"),
    _v("int8_default_int64", (4, 3, 50), 0, src="int8", values=_int8_values),
    _v("uint8_default_int64", (20, 130), -1, src="uint8", values=_uint8_values),
    _v("bool_default_int64", (16, 300), -1, src="bool"),
    _v("bool_to_f32_cols", (3, 45, 33), -2, src="bool", dtype="float32"),
    _v("bool_to_bf16", (64, 64), -1, src="bool", dtype="bfloat16"),
    # --- op "prod"
    _v("prod_f32_rows", (64, 64), -1, op="prod", values="transmittance"),
    _v("prod_bf16_cols", (2, 256, 64), 1, src="bfloat16", op="prod", values="gates"),
    _v("prod_f32_outer", (6, 40, 72), 0, op="prod", values="gates"),
    _v("prod_int32_wraps", (8, 40), -1, src="int32", op="prod", values="wrap"),
    _v("prod_int64_small_int", (4, 20), -1, src="int64", op="prod", values="small_int"),
    _v("prod_int32_to_f32", (4, 20), 0, src="int32", op="prod", dtype="float32", values="small_int"),
    _v("prod_bool_running_and", (2, 64), -1, src="bool", op="prod", values="prefix_true"),
    _v("prod_bool_to_f32_cols", (40, 50), 0, src="bool", op="prod", dtype="float32", values="prefix_true"),
    _v("prod_f32_to_bf16", (32, 100), -1, op="prod", dtype="bfloat16", values="gates"),
    # --- numerics: specials, wrapping integers, cancellation
    _v("nan_inf_split_f32", (32, 128), -1, values="nan"),
    _v("nan_inf_cols_f32", (64, 40), 0, values="nan"),
    _v("nan_inf_outer_f32", (6, 32, 64), 0, values="nan"),
    _v("nan_inf_prod_f32", (32, 128), -1, op="prod", values="nan_prod"),
    _v("wrap_sum_int32", (8, 64), -1, src="int32", values="wrap"),
    _v("wrap_sum_cols_int64", (6, 40, 32), 1, src="int64", values="wrap"),
    _v("cancellation_bf16", (32, 1000), -1, src="bfloat16", values="alt_large"),
    # --- API: explicit defaults, keywords
    _v("explicit_op_sum", (40, 70), -1, op="sum"),
    _v("explicit_src_float32", (64, 64), -1, pass_src=True),
    _v("explicit_src_int32", (64, 64), 0, src="int32", pass_src=True),
    _v("dim_as_keyword", (40, 70), -1, dim_as_keyword=True),
    # --- memory: x and the result in DRAM or L1 (interleaved)
    _v("x_l1_out_default_dram", (64, 96), -1, in_memory_config=L1),
    _v("x_dram_out_l1", (2, 1000, 70), 1, memory_config=L1),
    _v("out_explicit_dram", (64, 96), 0, memory_config=DRAM),
    _v(
        "x_l1_out_l1_split_bf16_prod_f32",
        (40, 3000),
        -1,
        src="bfloat16",
        op="prod",
        dtype="float32",
        values="alphas",
        memory_config=L1,
        in_memory_config=L1,
    ),
]


@pytest.mark.parametrize(("shape", "dim", "src", "kw"), VALUE_CASES)
def test_values(aten_cumsum_op, device, cumsum_util, shape, dim, src, kw):
    cumsum_util.run_case(aten_cumsum_op, device, shape, dim, src=src, **kw)


def test_output_feeds_a_second_scan(aten_cumsum_op, device, cumsum_util):
    # A consumer: the result (zero padding, TILE, its holder) is a valid x for the next call.
    _, _, first = cumsum_util.run_case(aten_cumsum_op, device, (40, 70), -1)
    second = aten_cumsum_op(first, 0)
    cumsum_util.check(second, ttnn.to_torch(first).reshape(40, 70), first, 0)


# --------------------------------------------------------------------------- refusals


def _t(device, shape, dtype=ttnn.float32, *, torch_dtype=torch.float32, layout=ttnn.TILE_LAYOUT, memory_config=None):
    return ttnn.from_torch(
        torch.ones(shape, dtype=torch_dtype),
        dtype=dtype,
        layout=layout,
        device=device,
        memory_config=memory_config or DRAM,
    )


def _height_sharded(rows, cols):
    """(rows, cols) height-sharded over two cores, half the rows each."""
    return ttnn.create_sharded_memory_config(
        shape=(rows // 2, cols),
        core_grid=ttnn.CoreGrid(y=1, x=2),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )


def _r(case_id, build, error, message):
    return pytest.param(build, error, message, id=case_id)


# Each input breaks exactly one rule (the order the source checks them in is not part of the contract).
REFUSALS = [
    _r("op_unknown", lambda d: ((_t(d, (64, 64)), -1), {"op": "max"}), ValueError, "op must be one of"),
    _r("src_unknown", lambda d: ((_t(d, (64, 64)), -1), {"src": "float64"}), ValueError, "src must be one of"),
    _r(
        "src_bool_on_float32_x",
        lambda d: ((_t(d, (64, 64)), -1), {"src": "bool"}),
        ValueError,
        "is not the holder of src",
    ),
    _r(
        "src_int64_on_bfloat16_x",
        lambda d: ((_t(d, (64, 64), ttnn.bfloat16, torch_dtype=torch.bfloat16), -1), {"src": "int64"}),
        ValueError,
        "is not the holder of src",
    ),
    _r(
        "src_float32_on_int32_x",
        lambda d: ((_t(d, (64, 64), ttnn.int32, torch_dtype=torch.int32), -1), {"src": "float32"}),
        ValueError,
        "is not the holder of src",
    ),
    _r("x_bfloat8_b_no_holder", lambda d: ((_t(d, (64, 64), ttnn.bfloat8_b), -1), {}), ValueError, "is not a holder"),
    _r(
        "x_uint32_no_holder",
        lambda d: ((_t(d, (64, 64), ttnn.uint32, torch_dtype=torch.int32), -1), {}),
        ValueError,
        "is not a holder",
    ),
    _r("dtype_bool", lambda d: ((_t(d, (64, 64)), -1), {"dtype": "bool"}), ValueError, "dtype must be one of"),
    _r("dtype_float64", lambda d: ((_t(d, (64, 64)), -1), {"dtype": "float64"}), ValueError, "dtype must be one of"),
    # A ttnn dtype object, not a torch dtype name: the source refuses it as an unknown dtype; a typed binding may
    # refuse its type instead.
    _r(
        "dtype_ttnn_object",
        lambda d: ((_t(d, (64, 64)), -1), {"dtype": ttnn.float32}),
        (ValueError, TypeError),
        "dtype must be one of|incompatible function arguments",
    ),
    _r("rank0_x", lambda d: ((_t(d, ()), 0), {}), ValueError, "rank >= 1"),
    _r("zero_size_dim", lambda d: ((_t(d, (0, 64)), -1), {}), ValueError, "dim of size 0"),
    _r("zero_size_inner_dim", lambda d: ((_t(d, (4, 0, 64)), 0), {}), ValueError, "dim of size 0"),
    _r("dim_past_last", lambda d: ((_t(d, (64, 64)), 2), {}), ValueError, "out of range"),
    _r("dim_before_first", lambda d: ((_t(d, (64, 64)), -3), {}), ValueError, "out of range"),
    _r("rank1_dim_1", lambda d: ((_t(d, (64,)), 1), {}), ValueError, "out of range"),
    _r(
        "sharded_x",
        lambda d: ((_t(d, (64, 64), memory_config=_height_sharded(64, 64)), -1), {}),
        ValueError,
        "sharded x is not supported",
    ),
    _r(
        "sharded_memory_config",
        lambda d: ((_t(d, (64, 64)), -1), {"memory_config": _height_sharded(64, 64)}),
        ValueError,
        "memory_config must be interleaved",
    ),
    _r(
        "row_major_x",
        lambda d: ((_t(d, (64, 64), layout=ttnn.ROW_MAJOR_LAYOUT), -1), {}),
        UnsupportedAxisValue,
        "layout",
    ),
    _r(
        "row_major_bf16_x_down_columns",
        lambda d: ((_t(d, (40, 70), ttnn.bfloat16, torch_dtype=torch.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT), 0), {}),
        UnsupportedAxisValue,
        "not in SUPPORTED",
    ),
]


@pytest.mark.parametrize(("build", "error", "message"), REFUSALS)
def test_refusal(aten_cumsum_op, device, expect_error, build, error, message):
    args, kwargs = build(device)
    before = device.num_program_cache_entries()
    with expect_error(error, message):
        aten_cumsum_op(*args, **kwargs)
    assert device.num_program_cache_entries() == before, "a refused call must not build a program"
    assert aten_cumsum_op.last_dispatches == 0, "a refused call must not dispatch"


# --------------------------------------------------------------------------- program cache sequences
#
# generic_op hashes a program's compile-time state (kernels, compile-time args, defines, core ranges, CBs), not its
# runtime-argument values. One call is one device program (the op calls no other ttnn op), so a miss adds exactly one
# entry. Buffer addresses and data are runtime state: a fresh x and a fresh output hit. op, the (x, result) dtype pair
# and the dim kind are separate compile-time compute variants and the regime is chosen from the shape: a change of any
# of them is a miss. Where the source's choice is not fixed by the contract (result width, memory placement, logical
# size inside the same tiles), only the return to the first program is asserted to hit, and every result is checked.
# Counts are read around the operation alone: setup and readback stay outside.


def _fresh_cache(device):
    device.enable_program_cache()
    device.clear_program_cache()
    assert device.num_program_cache_entries() == 0, "the program cache must start empty"


class _Seq:
    """Calls of one cache sequence: every input is new (new data, a new buffer) and stays alive to the end."""

    def __init__(self, entry, device, util):
        self.entry, self.device, self.util = entry, device, util
        self.live = []
        self.seed = 0

    def call(
        self,
        shape,
        dim,
        *,
        src="float32",
        op=None,
        dtype=None,
        memory_config=None,
        in_memory_config=None,
        values=None,
        pass_src=None,
    ):
        self.seed += 1
        util = self.util
        x = util.make_x(shape, dim, op or "sum", src, values=values, seed=self.seed)
        tx = util.upload(x, src, self.device, in_memory_config)
        if pass_src is None:
            pass_src = src not in ("float32", "bfloat16", "int32")
        kwargs = util.call_kwargs(op=op, src=src if pass_src else None, dtype=dtype, memory_config=memory_config)
        before = self.device.num_program_cache_entries()
        out = self.entry(tx, dim, **kwargs)
        delta = self.device.num_program_cache_entries() - before
        util.check(out, x, tx, dim, op=op or "sum", src=src, dtype=dtype, memory_config=memory_config)
        self.live.append((tx, out))
        return delta

    def assert_fresh_buffers(self):
        for k in (0, 1):
            seen = [(t[k].memory_config().buffer_type, t[k].buffer_address()) for t in self.live]
            assert len(set(seen)) == len(seen), f"the sequence must run on distinct live buffers, got {seen}"


def _seq_case(case_id, shape, dim, **kw):
    return pytest.param(tuple(shape), dim, kw, id=case_id)


FRESH_BUFFER_CASES = [
    _seq_case("rows", (8, 640, 96), -1),
    _seq_case("rows_w_segments", (4150, 600), -1),
    _seq_case("split", (40, 3000), -1),
    _seq_case("row0_compact_int32", (3, 1, 2000), -1, src="int32"),
    _seq_case("columns", (2, 1000, 70), 1),
    _seq_case("outer_slab", (5, 3, 20), 0),
    _seq_case("outer", (3, 4, 320, 512), 1),
    _seq_case("prod_bf16_to_f32_columns", (2, 256, 64), 1, src="bfloat16", op="prod", dtype="float32", values="gates"),
    _seq_case("bool_to_int64_l1", (16, 300), -1, src="bool", memory_config=L1, in_memory_config=L1),
]


@pytest.mark.parametrize(("shape", "dim", "kw"), FRESH_BUFFER_CASES)
def test_cache_fresh_buffers_hit(aten_cumsum_op, device, cumsum_util, shape, dim, kw):
    # A -> new A -> new A: the first call builds the program; calls on new x and output buffers with new data reuse
    # it, and every result follows its own inputs (a stale address or value fails the check).
    _fresh_cache(device)
    seq = _Seq(aten_cumsum_op, device, cumsum_util)
    assert seq.call(shape, dim, **kw) == 1, "the first call must build one program (is the program cache enabled?)"
    assert seq.call(shape, dim, **kw) == 0, "the same call on new buffers must reuse the program"
    assert seq.call(shape, dim, **kw) == 0, "the same call on new buffers must reuse the program"
    seq.assert_fresh_buffers()


def _switch(case_id, a, b, b_misses):
    """a, b: (shape, dim, call options). b_misses: True when b is a different compile-time variant, None when the
    contract does not fix it."""
    return pytest.param(a, b, b_misses, id=case_id)


_A2 = ((64, 96), -1, {})
SWITCH_CASES = [
    _switch("op_sum_prod", _A2, ((64, 96), -1, {"op": "prod", "values": "gates"}), True),
    _switch("result_f32_bf16", _A2, ((64, 96), -1, {"dtype": "bfloat16"}), True),
    _switch("x_f32_bf16", _A2, ((64, 96), -1, {"src": "bfloat16"}), True),
    _switch("dim_kind_last_columns", _A2, ((64, 96), 0, {}), True),
    _switch("dim_kind_last_outer", ((4, 64, 96), -1, {}), ((4, 64, 96), 0, {}), True),
    _switch("regime_rows_split", ((8, 640, 96), -1, {}), ((32, 4096), -1, {}), True),
    _switch(
        "prod_int32_bool",
        ((4, 20), -1, {"src": "int32", "op": "prod", "values": "small_int"}),
        ((2, 64), -1, {"src": "bool", "op": "prod", "values": "prefix_true"}),
        True,
    ),
    _switch(
        "result_width_int32_int8",
        ((4, 100), -1, {"src": "int32", "dtype": "int32"}),
        ((4, 100), -1, {"src": "int32", "dtype": "int8"}),
        None,
    ),
    _switch(
        "src_int32_int64",
        ((8, 64), -1, {"src": "int32"}),
        ((8, 64), -1, {"src": "int64"}),
        None,
    ),
    _switch("out_dram_l1", _A2, ((64, 96), -1, {"memory_config": L1}), None),
    _switch("x_dram_l1", _A2, ((64, 96), -1, {"in_memory_config": L1}), None),
    _switch("same_tiles_other_width", ((64, 60), -1, {}), ((64, 61), -1, {}), None),
    _switch("same_tiles_other_height_columns", ((50, 64), 0, {}), ((60, 64), 0, {}), None),
    _switch("same_tiles_other_width_row0", ((1, 1990), -1, {}), ((1, 2000), -1, {}), None),
]


@pytest.mark.parametrize(("a", "b", "b_misses"), SWITCH_CASES)
def test_cache_switch_and_return(aten_cumsum_op, device, cumsum_util, a, b, b_misses):
    # A -> B -> A: B changes one field; every result is checked; the return to A reuses A's program.
    _fresh_cache(device)
    seq = _Seq(aten_cumsum_op, device, cumsum_util)
    assert seq.call(a[0], a[1], **a[2]) == 1, "the first call must build one program (is the program cache enabled?)"
    b_delta = seq.call(b[0], b[1], **b[2])
    if b_misses:
        assert b_delta == 1, f"B is another compile-time variant and must build its own program, added {b_delta}"
    else:
        assert b_delta in (0, 1), f"B added {b_delta} programs; one call is one program"
    assert seq.call(a[0], a[1], **a[2]) == 0, "returning to A must reuse A's program"
    assert seq.call(b[0], b[1], **b[2]) == 0, "returning to B must reuse B's program"
    seq.assert_fresh_buffers()


@pytest.mark.parametrize(
    ("shape", "first", "second"),
    [
        pytest.param((64, 96), -1, 1, id="last_dim"),
        pytest.param((64, 96), -2, 0, id="second_last_dim"),
        pytest.param((4, 64, 96), -3, 0, id="outer_dim"),
        pytest.param((5000,), -1, 0, id="rank1_dim"),
    ],
)
def test_cache_dim_sign_is_one_program(aten_cumsum_op, device, cumsum_util, shape, first, second):
    # A negative dim and its positive twin name one canonical dim: the same program.
    _fresh_cache(device)
    seq = _Seq(aten_cumsum_op, device, cumsum_util)
    assert seq.call(shape, first) == 1
    assert seq.call(shape, second) == 0, f"dim {second} is dim {first}: it must reuse the program"
    seq.assert_fresh_buffers()


@pytest.mark.parametrize(
    ("shape", "dim", "base", "present", "present_delta"),
    [
        # Present with the value its absence means: the same program.
        pytest.param((64, 96), -1, {}, {"memory_config": DRAM}, 0, id="memory_config_dram"),
        pytest.param((64, 96), -1, {}, {"dtype": "float32"}, 0, id="dtype_float32_on_float32_x"),
        pytest.param((64, 96), -1, {}, {"pass_src": True}, 0, id="src_float32_on_float32_x"),
        pytest.param((64, 96), -1, {"src": "int32"}, {"src": "int32", "pass_src": True}, 0, id="src_int32"),
        pytest.param((64, 96), -1, {"src": "int32"}, {"src": "int32", "dtype": "int64"}, 0, id="dtype_int64"),
        pytest.param((64, 96), 0, {"src": "bfloat16"}, {"src": "bfloat16", "dtype": "bfloat16"}, 0, id="dtype_bf16"),
        # Present with another value: a float32 x into a bfloat16 result is another compute variant; L1 placement is
        # not fixed by the contract.
        pytest.param((40, 3000), -1, {}, {"dtype": "bfloat16"}, 1, id="dtype_bf16_on_float32_x_split"),
        pytest.param((40, 3000), -1, {}, {"memory_config": L1}, None, id="memory_config_l1_split"),
    ],
)
def test_cache_optional_absent_present_absent(
    aten_cumsum_op, device, cumsum_util, shape, dim, base, present, present_delta
):
    # absent -> present -> absent: each result is right, and dropping the option returns to the first program.
    _fresh_cache(device)
    seq = _Seq(aten_cumsum_op, device, cumsum_util)
    assert seq.call(shape, dim, **base) == 1
    delta = seq.call(shape, dim, **present)
    if present_delta is None:
        assert delta in (0, 1), f"one call is one program, added {delta}"
    else:
        assert delta == present_delta, f"the call with {present} added {delta} programs, expected {present_delta}"
    assert seq.call(shape, dim, **base) == 0, "dropping the option again must reuse the first program"
    seq.assert_fresh_buffers()


@pytest.mark.parametrize(
    ("bad", "error", "message"),
    [
        pytest.param({"dim": 2}, ValueError, "out of range", id="dim_out_of_range"),
        pytest.param({"op": "max"}, ValueError, "op must be one of", id="op_unknown"),
        pytest.param(
            {"memory_config": _height_sharded(64, 96)},
            ValueError,
            "memory_config must be interleaved",
            id="sharded_memory_config",
        ),
        pytest.param({"src": "bool"}, ValueError, "is not the holder of src", id="src_not_held"),
    ],
)
def test_cache_invalid_between_valid(aten_cumsum_op, device, cumsum_util, expect_error, bad, error, message):
    # valid -> invalid -> valid: a warmed program does not let an invalid call through, and the next valid call reuses
    # the program and is right.
    _fresh_cache(device)
    seq = _Seq(aten_cumsum_op, device, cumsum_util)
    assert seq.call((64, 96), -1) == 1
    x = cumsum_util.make_x((64, 96), -1, seed=100)
    tx = cumsum_util.upload(x, "float32", device)
    kwargs = dict(bad)
    dim = kwargs.pop("dim", -1)
    before = device.num_program_cache_entries()
    with expect_error(error, message):
        aten_cumsum_op(tx, dim, **kwargs)
    assert device.num_program_cache_entries() == before, "a refused call must not build a program"
    assert aten_cumsum_op.last_dispatches == 0, "a refused call must not dispatch"
    assert seq.call((64, 96), -1) == 0, "the valid call after a refusal must reuse the program"
    seq.assert_fresh_buffers()
