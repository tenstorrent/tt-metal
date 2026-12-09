# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Pre-migration acceptance suite for ``ttnn.operations.aten_softmax:aten_softmax``.

Every test calls the operation through the ``aten_softmax_op`` fixture. The same file runs before the port
(``source``: the Python ``ttnn.generic_op`` route) and after it (``native``: the registered C++ op that the
public path then aliases).

Route selection (test-only, read at test setup):
    TT_PRE_MIGRATION_MODE   ``source`` (default) | ``native``
    TT_PRE_MIGRATION_ENTRY  ``module.path:callable``. Source mode accepts only the declared source entry.
                            Native mode requires it, requires a different entry *string* (the op's
                            registered name) and a registered C++ op (``is_cpp_operation``).

Contract under test (the public callable and its support contract; the planner is not read):
    aten_softmax(x, dim, *, mode="softmax", half_to_float=False, memory_config=None) -> ttnn.Tensor
    - torch's ``_softmax(x, dim, False)`` / ``_safe_softmax(x, dim)`` / ``_log_softmax(x, dim, False)``, each row
      (the elements sharing every index but ``dim``) on its own; safe_softmax gives 0 for an all -inf row.
    - Valid: x float32 or bfloat16, TILE, interleaved DRAM or L1, rank >= 1, ``-rank <= dim < rank``; every
      dim_kind (last / second_last / outer), alignment (tile_aligned / non_aligned) and row_length (short: <= 128
      tiles along dim, long). EXCLUSIONS is empty.
    - Output: a new device tensor with x's shape and dtype, TILE, at ``memory_config`` (DRAM interleaved when
      None), its tile padding zeros; x is not written.
    - Errors: ValueError for the contract (mode outside the three, half_to_float=True, rank 0, dim out of range,
      sharded x, sharded output memory_config), raised before the support checks; NotImplementedError
      (``UnsupportedAxisValue``) for a dtype other than float32 / bfloat16 or a layout other than TILE.
    - One program per call (the source: exactly one ``ttnn.generic_op``). The program depends on mode, dtype and the
      (shape, dim) geometry; buffer addresses are per-call, so fresh inputs hit the cache.
Reference and tolerances: the golden suite's (``aten_softmax_pm_helpers``). The golden coverage cut is
``test_golden_cut.py``.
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

SOURCE_ENTRY = "ttnn.operations.aten_softmax:aten_softmax"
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
        if name.startswith("ttnn.operations.aten_softmax") or name.startswith("ttnn._ttnn.operations.generic"):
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
                raise AssertionError("native aten_softmax must not fall back to ttnn.generic_op")

            return raise_

        self.last_dispatches = 0
        with _patched_generic_op(forbid):
            return self.fn(*args, **kwargs)


_SESSION = {"calls": 0}


@pytest.fixture
def aten_softmax_op():
    mode, spec = _selection()
    module, fn = _resolve(spec)
    if mode == "native" and not getattr(fn, "is_cpp_operation", False):
        raise pytest.UsageError(f"native entry {spec} is not a registered C++ operation (is_cpp_operation unset)")
    entry = _Entry(mode, spec, module, fn)
    yield entry
    _SESSION["calls"] += entry.calls
    logger.info(
        f"aten_softmax acceptance: mode={mode} entry={spec} module={getattr(module, '__file__', module.__name__)} "
        f"calls={entry.calls} generic_dispatches={entry.generic_dispatches} session_calls={_SESSION['calls']}"
    )


# --------------------------------------------------------------------------- cases (written by the test writer)

import torch  # noqa: E402

from aten_softmax_pm_helpers import (  # noqa: E402
    BF16,
    DRAM,
    F32,
    L1,
    TILE,
    build_input,
    check_input_untouched,
    check_output,
    entries,
    reset_program_cache,
    to_device,
)
from eval.metrics import check_output as check_pcc_rms  # noqa: E402


def _case(shape, dim, mode, dtype, values="randn", x_mc=None, out_mc=None):
    return {"shape": shape, "dim": dim, "mode": mode, "dtype": dtype, "values": values, "x_mc": x_mc, "out_mc": out_mc}


def _kwargs(c):
    kwargs = {"mode": c["mode"]}
    if c["out_mc"] is not None:
        kwargs["memory_config"] = c["out_mc"]
    return kwargs


def _prepare(device, c, seed):
    x = build_input(c["shape"], c["dtype"], c["dim"], c["mode"], c["values"], seed=seed)
    return x, to_device(x, device, c["dtype"], c["x_mc"])


def _one_dispatch(op):
    """The source plans in Python and dispatches exactly one ttnn.generic_op per call (one program per call)."""
    if op.mode == "source":
        assert op.last_dispatches == 1, f"expected one generic_op dispatch, got {op.last_dispatches}"


def _call(op, device, c, tx):
    """One call; returns (output, new program-cache entries), counted around the call only."""
    before = entries(device)
    out = op(tx, c["dim"], **_kwargs(c))
    delta = entries(device) - before
    _one_dispatch(op)
    return out, delta


def _check(out, x, tx, c):
    check_output(out, x, c["dim"], c["mode"], c["dtype"], memory_config=c["out_mc"], tx=tx)
    check_input_untouched(tx, x)


# One representative case per planner branch, reached through the public inputs. The branch named in each id is the
# documented intent on a Blackhole grid of about 110 cores; the tests assert results and cache behavior only.
#   last_resident:   short rows (<= 128 tiles) on a filled grid, whole tile rows resident on one core.
#   last_split_row:  a row split over a group of cores with a (max, sum) exchange: short rows on an idle grid (one row
#                    per group, or K rows per group: "ragged"), and long rows whose segments fit.
#   last_streaming:  long rows whose segments still exceed 128 tiles: streamed twice (online stats, then emit).
#   second_last_* / outer_*: resident for short columns (<= 128 tiles / n <= 128), streaming for long ones.
# "masked" rows carry -inf (prefix masks, and for safe_softmax whole -inf rows); "large" rows are offset to +-3e4.
BRANCH_CASES = [
    pytest.param(_case((100,), 0, "softmax", F32), id="last_resident-rank1_one_core"),
    pytest.param(_case((1,), -1, "log_softmax", F32), id="last_resident-one_element"),
    pytest.param(_case((1, 16, 128, 128), -1, "softmax", BF16), id="last_resident-one_block_idle_cores"),
    pytest.param(_case((1, 4, 2048, 128), -1, "log_softmax", F32), id="last_resident-blocks_uneven_split"),
    pytest.param(_case((2, 2000, 200), -1, "safe_softmax", BF16, "masked"), id="last_resident-blocks_nonaligned"),
    pytest.param(_case((2, 4096), -1, "softmax", F32), id="last_resident-128_tile_row"),
    pytest.param(_case((1, 1, 32, 1024), -1, "softmax", F32, "ties"), id="last_split_row-one_row_short"),
    pytest.param(_case((2, 20, 2000), -1, "log_softmax", BF16), id="last_split_row-one_row_nonaligned"),
    pytest.param(_case((1, 16, 120, 1000), -1, "softmax", F32), id="last_split_row-ragged_nonaligned"),
    pytest.param(_case((2, 4097), -1, "softmax", F32), id="last_split_row-129_tile_row"),
    pytest.param(_case((3, 4100), -1, "safe_softmax", BF16), id="last_split_row-long_bf16"),
    pytest.param(_case((7, 8192), -1, "log_softmax", F32, "large"), id="last_split_row-long_large"),
    pytest.param(_case((2, 8192), -1, "safe_softmax", F32, "masked"), id="last_split_row-long_masked"),
    pytest.param(_case((1, 64, 1, 4128), -1, "softmax", F32, "large"), id="last_streaming-large"),
    pytest.param(_case((1, 64, 1, 4128), -1, "safe_softmax", BF16, "masked"), id="last_streaming-masked"),
    pytest.param(_case((2, 128, 64), 1, "softmax", F32), id="second_last_resident-aligned"),
    pytest.param(_case((3, 50, 2070), -2, "log_softmax", BF16), id="second_last_resident-lines_cross_batches"),
    pytest.param(_case((2, 70, 64), 1, "safe_softmax", F32, "masked"), id="second_last_resident-masked"),
    pytest.param(_case((4096, 40), 0, "log_softmax", F32), id="second_last_resident-128_tile_column"),
    pytest.param(_case((4100, 40), 0, "safe_softmax", F32), id="second_last_streaming-nonaligned"),
    pytest.param(_case((2, 3, 4, 40, 50), -4, "softmax", BF16), id="outer_resident-rank5_nonaligned"),
    pytest.param(_case((5, 3, 40), 0, "log_softmax", BF16, "masked"), id="outer_resident-masked"),
    pytest.param(_case((128, 32, 32), 0, "safe_softmax", BF16), id="outer_resident-n128"),
    pytest.param(_case((129, 2, 32, 32), 0, "log_softmax", F32), id="outer_streaming-n129"),
    pytest.param(_case((1, 16, 128, 128), -1, "log_softmax", F32, x_mc=L1, out_mc=L1), id="l1_in_l1_out"),
    pytest.param(_case((1, 1, 32, 1024), -1, "safe_softmax", BF16, out_mc=L1), id="last_split_row-l1_out"),
    pytest.param(_case((4, 50, 33), -2, "softmax", F32, x_mc=L1), id="second_last_resident-l1_in"),
    pytest.param(_case((3, 5, 20), 0, "safe_softmax", F32, out_mc=DRAM), id="outer_resident-explicit_dram_out"),
]


@pytest.mark.parametrize("c", BRANCH_CASES)
def test_miss_then_fresh_buffers_hit(device, aten_softmax_op, c):
    # A -> new A -> new A: the first call compiles the case's one program; the next two, with the same metadata but
    # new inputs (other data, other live addresses) and new outputs, reuse it. Every output must follow its own input:
    # a stale address or value on a cache hit shows as a mismatch with that call's reference.
    reset_program_cache(device)
    runs = []
    for seed in (0, 1, 2):
        x, tx = _prepare(device, c, seed)
        out, delta = _call(aten_softmax_op, device, c, tx)
        runs.append((x, tx, out, delta))
    assert [r[3] for r in runs] == [1, 0, 0], "expected one new program, then two cache hits"
    assert len({r[1].buffer_address() for r in runs}) == 3, "the three inputs must be live, distinct buffers"
    assert len({r[2].buffer_address() for r in runs}) == 3, "every call must return a new output buffer"
    for x, tx, out, _ in runs:
        _check(out, x, tx, c)


# A -> B -> A -> B: one field changes. allowed_b: new programs the first B call may add. A field that defines the
# program (mode: the compute's math; dtype: the buffers' formats; shape and dim: the regime and its geometry) adds one.
# A placement or extent that the op may pass per call (the input's buffer type, a row's valid length inside the same
# tiles) may add one or none. Returning to A, and to B again, adds none.
TRANSITIONS = [
    pytest.param(
        _case((1, 16, 128, 128), -1, "softmax", F32), _case((1, 16, 128, 128), -1, "log_softmax", F32), (1,), id="mode"
    ),
    pytest.param(
        _case((7, 8192), -1, "safe_softmax", F32), _case((7, 8192), -1, "softmax", F32), (1,), id="mode_split_row"
    ),
    pytest.param(_case((2, 128, 64), 1, "softmax", F32), _case((2, 128, 64), 1, "softmax", BF16), (1,), id="dtype"),
    pytest.param(_case((2, 64, 96), -1, "softmax", F32), _case((2, 64, 96), 0, "softmax", F32), (1,), id="dim_outer"),
    pytest.param(
        _case((2, 64, 96), -1, "log_softmax", BF16), _case((2, 64, 96), 1, "log_softmax", BF16), (1,), id="dim_column"
    ),
    pytest.param(
        _case((1, 16, 128, 128), -1, "softmax", F32), _case((1, 16, 128, 1024), -1, "softmax", F32), (1,), id="shape"
    ),
    pytest.param(
        _case((1, 16, 1, 46), -1, "safe_softmax", F32),
        _case((1, 16, 1, 50), -1, "safe_softmax", F32),
        (0, 1),
        id="row_extent_same_tiles",
    ),
    pytest.param(
        _case((4, 50, 33), -2, "log_softmax", BF16),
        _case((4, 60, 33), -2, "log_softmax", BF16),
        (0, 1),
        id="column_extent_same_tiles",
    ),
    pytest.param(
        _case((2, 8, 32, 64), 1, "safe_softmax", F32),
        _case((2, 8, 32, 64), 1, "safe_softmax", F32, x_mc=L1),
        (0, 1),
        id="input_dram_to_l1",
    ),
]


@pytest.mark.parametrize("a, b, allowed_b", TRANSITIONS)
def test_program_field_transitions(device, aten_softmax_op, a, b, allowed_b):
    reset_program_cache(device)
    runs = []
    for seed, c in enumerate((a, b, a, b)):
        x, tx = _prepare(device, c, seed)
        out, delta = _call(aten_softmax_op, device, c, tx)
        runs.append((c, x, tx, out, delta))
    deltas = [r[4] for r in runs]
    assert deltas[0] == 1 and deltas[1] in allowed_b and deltas[2:] == [0, 0], f"cache deltas {deltas}"
    for c, x, tx, out, _ in runs:
        _check(out, x, tx, c)


def test_output_memory_config_absent_present_absent(device, aten_softmax_op):
    # memory_config: None (DRAM interleaved) -> L1 -> None -> DRAM given explicitly -> L1. The output lands where each
    # call asks. L1 may need its own program (the writer's buffer type) or none; the explicit DRAM is the default
    # itself, so it reuses the absent call's program.
    reset_program_cache(device)
    base = _case((1, 16, 1, 46), -1, "log_softmax", BF16)
    runs = []
    for seed, out_mc in enumerate((None, L1, None, DRAM, L1)):
        c = dict(base, out_mc=out_mc)
        x, tx = _prepare(device, c, seed)
        out, delta = _call(aten_softmax_op, device, c, tx)
        runs.append((c, x, tx, out, delta))
    deltas = [r[4] for r in runs]
    assert deltas[0] == 1 and deltas[1] in (0, 1) and deltas[2:] == [0, 0, 0], f"cache deltas {deltas}"
    for c, x, tx, out, _ in runs:
        _check(out, x, tx, c)


def test_same_input_twice_gives_new_outputs(device, aten_softmax_op):
    # The same live input twice: a cache hit, and each call returns a buffer of its own (the op never reuses or
    # overwrites an earlier result); the input stays as uploaded.
    reset_program_cache(device)
    c = _case((2, 20, 2000), -1, "safe_softmax", F32, "masked")
    x, tx = _prepare(device, c, 0)
    first, d1 = _call(aten_softmax_op, device, c, tx)
    second, d2 = _call(aten_softmax_op, device, c, tx)
    assert (d1, d2) == (1, 0)
    assert first.buffer_address() != second.buffer_address()
    _check(first, x, tx, c)
    _check(second, x, tx, c)


def test_defaults_and_keywords(device, aten_softmax_op):
    # dim by keyword, mode omitted (softmax), half_to_float=False and memory_config=None given explicitly: all the
    # documented defaults, one program between them.
    reset_program_cache(device)
    c = _case((3, 40, 70), -1, "softmax", F32)
    x, tx = _prepare(device, c, 0)
    plain = aten_softmax_op(tx, dim=-1)
    _one_dispatch(aten_softmax_op)
    spelled = aten_softmax_op(tx, -1, mode="softmax", half_to_float=False, memory_config=None)
    _one_dispatch(aten_softmax_op)
    assert entries(device) == 1
    _check(plain, x, tx, c)
    _check(spelled, x, tx, c)


@pytest.mark.parametrize(
    "shape, dim, mode, dtype",
    [
        pytest.param((2, 8, 32, 64), -4, "log_softmax", BF16, id="dim_minus_rank"),
        pytest.param((2, 8, 32, 64), 3, "safe_softmax", F32, id="dim_rank_minus_1"),
        pytest.param((100,), -1, "softmax", BF16, id="rank1_dim_minus_1"),
    ],
)
def test_dim_at_the_limits(device, aten_softmax_op, shape, dim, mode, dtype):
    c = _case(shape, dim, mode, dtype)
    x, tx = _prepare(device, c, 0)
    out = aten_softmax_op(tx, dim, mode=mode)
    _one_dispatch(aten_softmax_op)
    _check(out, x, tx, c)


# --------------------------------------------------------------------------- refusals


def _host(shape, seed=0):
    return 3 * torch.randn(shape, generator=torch.Generator().manual_seed(seed))


def _tile(device, shape, dtype=F32, memory_config=None):
    return ttnn.from_torch(_host(shape), dtype=dtype, layout=TILE, device=device, memory_config=memory_config or DRAM)


def _height_sharded():
    return ttnn.create_sharded_memory_config(
        (32, 64),
        core_grid=ttnn.CoreGrid(y=1, x=2),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )


def _int32(device, shape):
    host = torch.randint(-5, 5, shape, dtype=torch.int32, generator=torch.Generator().manual_seed(0))
    return ttnn.from_torch(host, dtype=ttnn.int32, layout=TILE, device=device)


def _row_major(device, shape):
    return ttnn.from_torch(_host(shape), dtype=F32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)


# (make x, dim, kwargs, error, message pattern). Contract errors are ValueError and come before the support checks
# (the *_and_* cases: an invalid argument on an unsupported x is still a ValueError); support refusals are
# NotImplementedError (the registry's UnsupportedAxisValue).
REFUSALS = [
    pytest.param(lambda d: _tile(d, (2, 64)), -1, {"mode": "hardmax"}, ValueError, "mode", id="mode_unknown"),
    pytest.param(lambda d: _tile(d, (2, 64)), -1, {"mode": "Softmax"}, ValueError, "mode", id="mode_wrong_case"),
    pytest.param(
        lambda d: _tile(d, (2, 64)), -1, {"half_to_float": True}, ValueError, "half_to_float", id="half_to_float"
    ),
    pytest.param(
        lambda d: ttnn.from_torch(torch.tensor(0.5), dtype=F32, layout=TILE, device=d),
        0,
        {},
        ValueError,
        "rank",
        id="rank0",
    ),
    pytest.param(lambda d: _tile(d, (2, 3, 64)), 3, {}, ValueError, "out of range", id="dim_eq_rank"),
    pytest.param(lambda d: _tile(d, (2, 3, 64)), -4, {}, ValueError, "out of range", id="dim_below_minus_rank"),
    pytest.param(lambda d: _tile(d, (100,)), 1, {}, ValueError, "out of range", id="rank1_dim_1"),
    pytest.param(
        lambda d: _tile(d, (1, 1, 64, 64), memory_config=_height_sharded()),
        -1,
        {},
        ValueError,
        "sharded",
        id="sharded_x",
    ),
    pytest.param(
        lambda d: _tile(d, (1, 1, 64, 64)),
        -1,
        {"memory_config": _height_sharded()},
        ValueError,
        "sharded",
        id="sharded_output_memory_config",
    ),
    pytest.param(
        lambda d: _tile(d, (2, 64), dtype=ttnn.bfloat8_b), -1, {}, NotImplementedError, "dtype", id="dtype_bfloat8_b"
    ),
    pytest.param(lambda d: _int32(d, (2, 64)), -1, {}, NotImplementedError, "dtype", id="dtype_int32"),
    pytest.param(lambda d: _row_major(d, (2, 64)), -1, {}, NotImplementedError, "layout", id="layout_row_major"),
    pytest.param(
        lambda d: _row_major(d, (2, 64)), -1, {"mode": "hardmax"}, ValueError, "mode", id="row_major_and_bad_mode"
    ),
    pytest.param(
        lambda d: _tile(d, (2, 64), dtype=ttnn.bfloat8_b),
        -1,
        {"half_to_float": True},
        ValueError,
        "half_to_float",
        id="bfloat8_b_and_half_to_float",
    ),
    pytest.param(lambda d: _int32(d, (2, 64)), 2, {}, ValueError, "out of range", id="int32_and_dim_out_of_range"),
]


@pytest.mark.parametrize("make_x, dim, kwargs, error, message", REFUSALS)
def test_refusals(device, aten_softmax_op, expect_error, make_x, dim, kwargs, error, message):
    x = make_x(device)
    before = entries(device)
    with expect_error(error, message):
        aten_softmax_op(x, dim, **kwargs)
    assert entries(device) == before, "a refused call must not build a program"
    assert aten_softmax_op.last_dispatches == 0, "a refused call must not dispatch"


def test_refusals_between_valid_calls(device, aten_softmax_op, expect_error):
    # valid -> invalid -> invalid -> valid: a warmed cache still refuses (the contract check and the support check each
    # run on every call), and the next valid call hits the warmed program with its own fresh input.
    reset_program_cache(device)
    c = _case((1, 16, 1, 46), -1, "softmax", F32)
    x0, tx0 = _prepare(device, c, 0)
    out0, d0 = _call(aten_softmax_op, device, c, tx0)
    with expect_error(ValueError, "mode"):
        aten_softmax_op(tx0, -1, mode="hardmax")
    rm = _row_major(device, (1, 16, 1, 46))
    with expect_error(NotImplementedError, "layout"):
        aten_softmax_op(rm, -1)
    assert entries(device) == 1
    x1, tx1 = _prepare(device, c, 1)
    out1, d1 = _call(aten_softmax_op, device, c, tx1)
    assert (d0, d1) == (1, 0)
    _check(out0, x0, tx0, c)
    _check(out1, x1, tx1, c)


# --------------------------------------------------------------------------- a consumer of the output


def test_probabilities_feed_a_matmul(device, aten_softmax_op):
    # Decode attention over a 46-token cache: probs = safe_softmax(scores) then probs @ V. The matmul reads the
    # probabilities' tile padding (columns 46..63 of K), so it must be zero as promised; V's padding is zero too.
    c = _case((1, 16, 1, 46), -1, "safe_softmax", F32, "masked")
    x, tx = _prepare(device, c, 0)
    probs = aten_softmax_op(tx, -1, mode="safe_softmax")
    _one_dispatch(aten_softmax_op)
    v = _host((1, 16, 46, 64), seed=1)
    tv = ttnn.from_torch(v, dtype=F32, layout=TILE, device=device)
    config = ttnn.init_device_compute_kernel_config(
        device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=False
    )
    out = ttnn.matmul(probs, tv, compute_kernel_config=config)
    expected = torch._safe_softmax(x.to(torch.float64), -1) @ v.to(torch.float64)
    check_pcc_rms(out, expected, shape=[1, 16, 1, 64], dtype=F32, expected_layout=TILE)
    check_output(probs, x, -1, "safe_softmax", F32, tx=tx)
