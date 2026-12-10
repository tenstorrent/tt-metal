# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Pre-migration acceptance suite for ``ttnn.operations.aten_group_norm:aten_group_norm``.

Every test calls the operation through the ``aten_group_norm_op`` fixture. The same file runs before the port
(``source``: the Python ``ttnn.generic_op`` route) and after it (``native``: the registered C++ op that the
public path then aliases).

Route selection (test-only, read at test setup):
    TT_PRE_MIGRATION_MODE   ``source`` (default) | ``native``
    TT_PRE_MIGRATION_ENTRY  ``module.path:callable``. Source mode accepts only the declared source entry.
                            Native mode requires it, requires a different entry *string* (the op's
                            registered name) and a registered C++ op (``is_cpp_operation``).

Contract under test (the public callable ``aten_group_norm`` and its support contract only):
    out, mean, rstd = aten_group_norm(x, weight, bias, N, C, HxW, group, eps, *, return_stats=True,
                                      memory_format="contiguous", memory_config=None)
    is torch's ``native_group_norm(x, weight, bias, N, C, HxW, group, eps)``: per sample and group of C / group
    channels, biased variance, rstd = 1 / sqrt(var + eps) (NaN where var + eps < 0), out = (x - mean) * rstd * w + b.
    - x: bfloat16 | float32, TILE, interleaved DRAM or L1; contiguous: (N, C, *) of rank >= 2 with prod(*) = HxW;
      channels_last: the NHWC buffer (N, 1, HxW, C). Tile padding of every input is garbage (NaN here) and never
      enters an output.
    - weight / bias: None or a (C,) TILE device tensor of x's dtype (one tensor may serve as both).
    - Returns a tuple: out (x's shape and dtype, TILE, a new buffer, zeros in its tile padding) and, with
      return_stats=True, mean and rstd ((N, group), x's dtype, TILE, zero tile padding); (out, None, None) without.
      Every output goes to memory_config (DRAM interleaved when None).
    - One program per call (the source dispatches exactly one ttnn.generic_op); trace capture + replay works.
    - Refusals: ValueError for every contract error (option types and values, N / C / HxW / group ints, group > 0,
      a non-empty input, C % group, eps a real number, x / weight / bias allocated on the device with the right
      shapes, TILE weight / bias, nothing sharded) and for a shape whose plan does not fit L1;
      ttnn.operations._op_contract.UnsupportedAxisValue (a NotImplementedError) for a value outside SUPPORTED
      (x dtype, x layout, a weight / bias dtype that differs from x's). Contract errors come first.
    - Program branches reached through the inputs: NCHW (contiguous rank >= 4, aligned or padded, resident or
      streamed), lanes (rank 3 ROWS, rank 2 GRID, channels_last with tile padding COLS; resident or streamed) and the
      channels_last engine (tile-aligned: row split, straddling groups, banked split, streamed two pass).
Accuracy: the pipeline defaults (out bf16 PCC 0.995 / relative RMS 0.04, float32 0.999 / 0.01; mean / rstd relative
RMS 0.01) against torch's float64 result rounded once (gn_common.py). Golden coverage cut: test_golden_cut.py.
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

SOURCE_ENTRY = "ttnn.operations.aten_group_norm:aten_group_norm"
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
        if name.startswith("ttnn.operations.aten_group_norm") or name.startswith("ttnn._ttnn.operations.generic"):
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
                raise AssertionError("native aten_group_norm must not fall back to ttnn.generic_op")

            return raise_

        self.last_dispatches = 0
        with _patched_generic_op(forbid):
            return self.fn(*args, **kwargs)


_SESSION = {"calls": 0}


@pytest.fixture
def aten_group_norm_op():
    mode, spec = _selection()
    module, fn = _resolve(spec)
    if mode == "native" and not getattr(fn, "is_cpp_operation", False):
        raise pytest.UsageError(f"native entry {spec} is not a registered C++ operation (is_cpp_operation unset)")
    entry = _Entry(mode, spec, module, fn)
    yield entry
    _SESSION["calls"] += entry.calls
    logger.info(
        f"aten_group_norm acceptance: mode={mode} entry={spec} module={getattr(module, '__file__', module.__name__)} "
        f"calls={entry.calls} generic_dispatches={entry.generic_dispatches} session_calls={_SESSION['calls']}"
    )


# --------------------------------------------------------------------------- cases (written by the test writer)

import importlib.util  # noqa: E402  (the cases' own imports; the route selection above is the driver's)

import torch  # noqa: E402
from ttnn.operations._op_contract import UnsupportedAxisValue  # noqa: E402


def _load_common():
    name = "aten_group_norm_pre_migration_gn_common"
    if name not in sys.modules:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gn_common.py")
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


gn = _load_common()
Case = gn.Case

# One device per module, opened with a trace region. Cache tests clear the program cache before their sequence.
pytestmark = pytest.mark.use_module_device({"trace_region_size": gn.TRACE_REGION_SIZE})


def _params(cases):
    return [pytest.param(case, id=name) for name, case in cases.items()]


def _run(op, device, case, seed=0):
    inp = gn.build(case, device, seed)
    result = op(*inp.args, **inp.kwargs)
    gn.check_one_dispatch(op)
    return inp, result, gn.verify(case, inp, result)


# --------------------------------------------------------------------------- program branches
# One representative call per program and regime, reached through the public inputs only. The golden cells
# (test_golden_cut.py) add the SDXL shapes and the golden suite's own small cells.

BRANCH_CASES = {
    # NCHW program (contiguous, rank >= 4): flat tile runs over the grid, one combine per group.
    "nchw_min_work_one_core": Case((1, 4, 32, 32), 2),
    "nchw_groups_straddle_core_runs": Case((1, 6, 64, 96), 2, affine="weight"),
    "nchw_uneven_runs_many_cores": Case((3, 10, 32, 96), 5, affine="bias"),
    "nchw_one_channel_per_group": Case((2, 32, 32, 32), 32, affine="weight"),
    "nchw_h_non_aligned_x_l1_out_l1": Case((1, 16, 50, 64), 4, affine="bias", x_memory="l1", out_memory="l1"),
    "nchw_rank6_w_non_aligned": Case((1, 8, 2, 3, 20, 40), 4),
    "nchw_rank5_padded_out_only": Case((2, 16, 3, 10, 20), 8, affine="none", return_stats=False),
    "nchw_f32_both_non_aligned": Case((1, 12, 33, 65), 3, dtype="f32"),
    "nchw_unet_mid_resident": Case((2, 640, 64, 64), 32),
    # Lanes program, ROWS (contiguous rank 3: channels are tile rows).
    "rows_one_unit_eps_half": Case((1, 6, 3), 3, eps=0.5, affine="none"),
    "rows_units_of_one_tile_row": Case((3, 96, 40), 12, affine="bias"),
    "rows_group_spans_tile_rows": Case((2, 64, 100), 1),
    "rows_group_straddles_tile_rows": Case((2, 48, 70), 4, affine="weight", return_stats=False),
    "rows_streamed": Case((1, 32, 40000), 4),
    "rows_f32": Case((2, 40, 50), 5, dtype="f32"),
    # Lanes program, GRID (contiguous rank 2 (N, C): samples are tile rows, groups column ranges).
    "grid_one_tile": Case((5, 7), 1, affine="bias"),
    "grid_group_straddles_tile_cols": Case((3, 96), 2),
    "grid_multi_core": Case((1024, 512), 32),
    "grid_f32_out_only": Case((33, 40), 8, dtype="f32", affine="none", return_stats=False),
    # Lanes program, COLS (channels_last with tile padding: channels are tile columns).
    "cols_c_non_aligned": Case((2, 40, 8, 8), 5, memory_format="channels_last"),
    "cols_hw_non_aligned": Case((1, 64, 7, 7), 8, memory_format="channels_last", affine="weight"),
    "cols_streamed": Case((1, 320, 60, 60), 32, memory_format="channels_last"),
    "cols_f32_x_l1_out_l1": Case(
        (2, 24, 5, 5), 3, dtype="f32", memory_format="channels_last", x_memory="l1", out_memory="l1"
    ),
    # The engine (channels_last, tile-aligned).
    "engine_straddling_groups": Case((1, 96, 32, 32), 2, memory_format="channels_last"),
    "engine_many_samples": Case((8, 64, 16, 16), 16, memory_format="channels_last", affine="bias"),
    "engine_unet_resident": Case((2, 320, 64, 64), 32, memory_format="channels_last"),
    "engine_banked_one_sample": Case((1, 256, 128, 128), 32, memory_format="channels_last"),
    "engine_streamed_two_pass": Case((1, 256, 512, 512), 32, eps=1e-6, memory_format="channels_last"),
    "engine_f32": Case((1, 128, 32, 32), 4, dtype="f32", memory_format="channels_last"),
    "engine_x_l1_out_l1": Case(
        (2, 64, 32, 32),
        8,
        memory_format="channels_last",
        affine="weight",
        return_stats=False,
        x_memory="l1",
        out_memory="l1",
    ),
}


@pytest.mark.parametrize("case", _params(BRANCH_CASES))
def test_program_branch(device, aten_group_norm_op, case, record_property):
    _, _, found = _run(aten_group_norm_op, device, case, seed=3)
    for key, value in found.items():
        record_property(key, value)


# --------------------------------------------------------------------------- numerics patterns
# Data that exposes the statistics' form on every program: groups far from zero (a one-pass variance loses them),
# constant groups (out must be bias: a centred form), negative eps (torch's NaN where var + eps < 0, finite mean).

_PATTERN_SHAPES = {
    "nchw": Case((2, 32, 32, 64), 4),
    "nchw_padded": Case((1, 16, 50, 40), 4),
    "rows": Case((2, 32, 100), 4),
    "grid": Case((8, 64), 4),
    "cols": Case((2, 40, 8, 8), 5, memory_format="channels_last"),
    "engine": Case((2, 64, 32, 32), 4, memory_format="channels_last"),
}

PATTERN_CASES = {}
for _name, _case in _PATTERN_SHAPES.items():
    PATTERN_CASES[f"{_name}-large_mean"] = _case.replace(data="large_mean")
    PATTERN_CASES[f"{_name}-constant_groups"] = _case.replace(data="constant_groups")
    PATTERN_CASES[f"{_name}-negative_eps"] = _case.replace(data="negative_eps", eps=-0.5, group=2)
for _name in ("nchw", "rows", "engine"):
    PATTERN_CASES[f"{_name}-large_mean-f32"] = _PATTERN_SHAPES[_name].replace(data="large_mean", dtype="f32")
    PATTERN_CASES[f"{_name}-negative_eps-f32"] = _PATTERN_SHAPES[_name].replace(
        data="negative_eps", eps=-0.5, group=2, dtype="f32"
    )
# torch-tt's own GPU golden: rank 3 (2, 6, 3), 2 groups, eps -0.5.
PATTERN_CASES["rows_torch_sample-negative_eps"] = Case((2, 6, 3), 2, eps=-0.5, data="negative_eps")


@pytest.mark.parametrize("case", _params(PATTERN_CASES))
def test_numerics_pattern(device, aten_group_norm_op, case, record_property):
    _, _, found = _run(aten_group_norm_op, device, case, seed=5)
    for key, value in found.items():
        record_property(key, value)


# --------------------------------------------------------------------------- API: defaults, keywords, scalars


def test_defaults(device, aten_group_norm_op):
    # Positional arguments only: return_stats=True, memory_format="contiguous", outputs in DRAM interleaved.
    case = Case((2, 32, 32, 32), 4)
    inp = gn.build(case, device, seed=7)
    result = aten_group_norm_op(*inp.args)
    gn.check_one_dispatch(aten_group_norm_op)
    gn.verify(case, inp, result)


def test_keyword_arguments(device, aten_group_norm_op):
    case = Case((2, 48, 9, 9), 4, memory_format="channels_last", return_stats=False, out_memory="dram")
    inp = gn.build(case, device, seed=8)
    result = aten_group_norm_op(
        x=inp.x_t,
        weight=inp.w_t,
        bias=inp.b_t,
        N=case.N,
        C=case.C,
        HxW=case.HxW,
        group=case.group,
        eps=case.eps,
        return_stats=False,
        memory_format="channels_last",
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    gn.verify(case, inp, result)


def test_integer_eps_is_accepted(device, aten_group_norm_op):
    # eps is any real number: an int converts (eps = 1 visibly shrinks rstd).
    case = Case((2, 16, 32, 32), 4, eps=1.0)
    inp = gn.build(case, device, seed=9)
    args = inp.args[:-1] + (1,)
    result = aten_group_norm_op(*args, **inp.kwargs)
    gn.verify(case, inp, result)


def test_options_are_keyword_only(device, aten_group_norm_op, expect_error):
    inp = gn.build(Case((2, 16, 32, 32), 4), device, seed=10)
    with expect_error(TypeError, "argument"):
        aten_group_norm_op(*inp.args, True)


# --------------------------------------------------------------------------- refusals
# Every refusal the public callable reaches, with its exception type. The call starts from a valid one and changes
# one thing. No program is built (no generic_op dispatch, no program-cache entry).

_NAMES = ("x", "weight", "bias", "N", "C", "HxW", "group", "eps")
_REFUSAL_BASE = Case((2, 8, 32, 32), 2)
_REFUSAL_BASE_CL = Case((2, 8, 32, 32), 2, memory_format="channels_last")


def _sharded_l1(shard_shape, cores):
    return ttnn.create_sharded_memory_config(
        shape=shard_shape,
        core_grid=ttnn.CoreGrid(y=1, x=cores),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )


def _deallocated(t):
    ttnn.deallocate(t)
    return t


def _vector(device, n, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG, rank=1):
    torch_dtype = torch.float32 if dtype == ttnn.float32 else torch.bfloat16
    shape = (n,) if rank == 1 else (1, n)
    return ttnn.from_torch(
        torch.ones(shape, dtype=torch_dtype), dtype=dtype, layout=layout, device=device, memory_config=memory_config
    )


# (base case, {argument: value or f(inp, device)}, exception type, message fragment)
REFUSALS = {
    "memory_format_unknown": (_REFUSAL_BASE, {"memory_format": "nchw"}, ValueError, "memory_format must be one of"),
    "memory_format_none": (_REFUSAL_BASE, {"memory_format": None}, ValueError, "memory_format must be one of"),
    "return_stats_int": (_REFUSAL_BASE, {"return_stats": 1}, ValueError, "return_stats must be a bool"),
    "return_stats_none": (_REFUSAL_BASE, {"return_stats": None}, ValueError, "return_stats must be a bool"),
    "n_bool": (_REFUSAL_BASE, {"N": True}, ValueError, "N must be an int"),
    "c_float": (_REFUSAL_BASE, {"C": 8.0}, ValueError, "C must be an int"),
    "hxw_float": (_REFUSAL_BASE, {"HxW": 1024.0}, ValueError, "HxW must be an int"),
    "group_float": (_REFUSAL_BASE, {"group": 2.0}, ValueError, "group must be an int"),
    "group_zero": (_REFUSAL_BASE, {"group": 0}, ValueError, "number of groups to be greater than 0"),
    "group_negative": (_REFUSAL_BASE, {"group": -2}, ValueError, "number of groups to be greater than 0"),
    "empty_n": (_REFUSAL_BASE, {"N": 0}, ValueError, "empty input"),
    "empty_hxw": (_REFUSAL_BASE, {"HxW": 0}, ValueError, "empty input"),
    "c_not_divisible_by_group": (_REFUSAL_BASE, {"group": 3}, ValueError, "divisible by num_groups"),
    "group_above_c": (_REFUSAL_BASE, {"group": 16}, ValueError, "divisible by num_groups"),
    "eps_str": (_REFUSAL_BASE, {"eps": "1e-5"}, ValueError, "eps must be a real number"),
    "eps_bool": (_REFUSAL_BASE, {"eps": True}, ValueError, "eps must be a real number"),
    "eps_none": (_REFUSAL_BASE, {"eps": None}, ValueError, "eps must be a real number"),
    "x_on_host": (_REFUSAL_BASE, {"x": lambda inp, d: ttnn.from_device(inp.x_t)}, ValueError, "x must be an allocated"),
    "x_deallocated": (_REFUSAL_BASE, {"x": lambda inp, d: _deallocated(inp.x_t)}, ValueError, "x must be an allocated"),
    "x_n_mismatch": (_REFUSAL_BASE, {"N": 1}, ValueError, "Expected x of shape"),
    "x_c_mismatch": (_REFUSAL_BASE, {"C": 16}, ValueError, "Expected x of shape"),
    "x_hxw_mismatch": (_REFUSAL_BASE, {"HxW": 512}, ValueError, "Expected x of shape"),
    "x_rank1": (
        _REFUSAL_BASE,
        {"x": lambda inp, d: _vector(d, 8), "N": 1, "C": 8, "HxW": 1},
        ValueError,
        "Expected x of shape",
    ),
    "contiguous_given_nhwc_buffer": (
        _REFUSAL_BASE_CL,
        {"memory_format": "contiguous"},
        ValueError,
        "Expected x of shape",
    ),
    "channels_last_given_nchw": (
        _REFUSAL_BASE,
        {"memory_format": "channels_last"},
        ValueError,
        "channels_last x must be",
    ),
    "x_height_sharded": (
        _REFUSAL_BASE,
        {
            "x": lambda inp, d: ttnn.from_torch(
                inp.x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=d, memory_config=_sharded_l1((64, 32), 8)
            )
        },
        ValueError,
        "a sharded x is not valid",
    ),
    "out_memory_config_sharded": (
        _REFUSAL_BASE,
        {"memory_config": _sharded_l1((64, 32), 8)},
        ValueError,
        "sharded output memory_config",
    ),
    "weight_on_host": (
        _REFUSAL_BASE,
        {"weight": lambda inp, d: ttnn.from_device(inp.w_t)},
        ValueError,
        "weight must be None or an allocated tensor",
    ),
    "bias_deallocated": (
        _REFUSAL_BASE,
        {"bias": lambda inp, d: _deallocated(inp.b_t)},
        ValueError,
        "bias must be None or an allocated tensor",
    ),
    "weight_wrong_length": (
        _REFUSAL_BASE,
        {"weight": lambda inp, d: _vector(d, 16)},
        ValueError,
        "Expected weight to be a vector of size equal to the number of channels",
    ),
    "weight_rank2": (
        _REFUSAL_BASE,
        {"weight": lambda inp, d: _vector(d, 8, rank=2)},
        ValueError,
        "Expected weight to be a vector of size equal to the number of channels",
    ),
    "bias_wrong_length": (
        _REFUSAL_BASE_CL,
        {"bias": lambda inp, d: _vector(d, 4)},
        ValueError,
        "Expected bias to be a vector of size equal to the number of channels",
    ),
    "weight_row_major": (
        _REFUSAL_BASE,
        {"weight": lambda inp, d: _vector(d, 8, layout=ttnn.ROW_MAJOR_LAYOUT)},
        ValueError,
        "weight must be a TILE tensor",
    ),
    "weight_sharded": (
        _REFUSAL_BASE,
        {"weight": lambda inp, d: _vector(d, 8, memory_config=_sharded_l1((32, 32), 1))},
        ValueError,
        "a sharded weight is not valid",
    ),
    # Support refusals (SUPPORTED): UnsupportedAxisValue, a NotImplementedError.
    "weight_dtype_differs": (
        _REFUSAL_BASE,
        {"weight": lambda inp, d: _vector(d, 8, dtype=ttnn.float32)},
        UnsupportedAxisValue,
        "mixed precision is not supported",
    ),
    "bias_dtype_differs": (
        _REFUSAL_BASE.replace(dtype="f32"),
        {"bias": lambda inp, d: _vector(d, 8, dtype=ttnn.bfloat16)},
        UnsupportedAxisValue,
        "mixed precision is not supported",
    ),
    "x_bfloat8_b": (
        _REFUSAL_BASE.replace(affine="none"),
        {"x": lambda inp, d: ttnn.from_torch(inp.x.float(), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=d)},
        UnsupportedAxisValue,
        "dtype=.* not in SUPPORTED",
    ),
    "x_row_major": (
        _REFUSAL_BASE.replace(affine="none"),
        {"x": lambda inp, d: ttnn.from_torch(inp.x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=d)},
        UnsupportedAxisValue,
        "layout=.* not in SUPPORTED",
    ),
    # Contract errors come before support refusals.
    "contract_before_support": (
        _REFUSAL_BASE.replace(affine="none"),
        {
            "x": lambda inp, d: ttnn.from_torch(inp.x.float(), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=d),
            "group": 0,
        },
        ValueError,
        "number of groups to be greater than 0",
    ),
}


def _refusal_call(inp, device, changes):
    args = dict(zip(_NAMES, inp.args))
    kwargs = dict(inp.kwargs)
    for key, value in changes.items():
        value = value(inp, device) if callable(value) else value
        if key in args:
            args[key] = value
        else:
            kwargs[key] = value
    return tuple(args[n] for n in _NAMES), kwargs


@pytest.mark.parametrize("name", list(REFUSALS))
def test_refusal(device, aten_group_norm_op, expect_error, name):
    base, changes, error, message = REFUSALS[name]
    inp = gn.build(base, device, seed=12)
    args, kwargs = _refusal_call(inp, device, changes)
    before = device.num_program_cache_entries()
    with expect_error(error, message):
        aten_group_norm_op(*args, **kwargs)
    assert device.num_program_cache_entries() == before, "a refused call must not build a program"
    assert aten_group_norm_op.last_dispatches == 0, "a refused call must not dispatch"


# Shapes inside SUPPORTED whose plan does not fit L1 are refused on the host (ValueError), before any program.
CAPACITY_REFUSALS = {
    # channels_last, tile-aligned, one 128-channel group (four tile columns): no resident plan holds 256 MB, and the
    # streamed two pass needs groups inside one tile column.
    "engine_l1_capacity": (
        Case((1, 128, 1024, 1024), 1, memory_format="channels_last", affine="none", return_stats=False),
        "more L1 per core than the op may use",
    ),
    # rank 2 (GRID) with hundreds of groups: its per-unit tables do not fit L1.
    "grid_l1_capacity": (Case((32, 4096), 256, affine="none", return_stats=False), "B of L1 per core"),
}


@pytest.mark.parametrize("name", list(CAPACITY_REFUSALS))
def test_capacity_refusal(device, aten_group_norm_op, expect_error, name):
    case, message = CAPACITY_REFUSALS[name]
    # The plan is refused before any data is read: x needs a device buffer of the right spec, not its contents.
    x = ttnn.allocate_tensor_on_device(
        ttnn.Shape(list(case.x_shape)), case.ttnn_dtype, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    before = device.num_program_cache_entries()
    with expect_error(ValueError, message):
        aten_group_norm_op(
            x,
            None,
            None,
            case.N,
            case.C,
            case.HxW,
            case.group,
            case.eps,
            return_stats=case.return_stats,
            memory_format=case.memory_format,
        )
    assert device.num_program_cache_entries() == before, "a refused call must not build a program"
    assert aten_group_norm_op.last_dispatches == 0, "a refused call must not dispatch"
    ttnn.deallocate(x)


# --------------------------------------------------------------------------- memory effects


FAMILIES = {
    "nchw": Case((2, 64, 32, 64), 4),
    "nchw_padded": Case((1, 16, 50, 40), 4),
    "rows": Case((2, 64, 100), 8),
    "grid": Case((40, 64), 16),
    "cols": Case((2, 48, 9, 9), 4, memory_format="channels_last"),
    "engine": Case((2, 64, 32, 32), 4, memory_format="channels_last"),
}
# Another shape of the same program family (a program-defining change).
ALT_SHAPE = {
    "nchw": (2, 64, 64, 64),
    "nchw_padded": (1, 16, 50, 72),
    "rows": (2, 64, 300),
    "grid": (72, 64),
    "cols": (2, 48, 11, 9),
    "engine": (2, 64, 64, 32),
}


def _families(*names):
    return [pytest.param(FAMILIES[n], id=n) for n in (names or FAMILIES)]


@pytest.mark.parametrize("case", _families())
def test_inputs_untouched_and_outputs_in_new_buffers(device, aten_group_norm_op, case):
    inp = gn.build(case, device, seed=13)
    before = [gn.bits(gn.read_padded(t)) for t in inp.tensors()]
    result = aten_group_norm_op(*inp.args, **inp.kwargs)
    after = [gn.bits(gn.read_padded(t)) for t in inp.tensors()]
    for name, b, a in zip(("x", "weight", "bias"), before, after):
        assert torch.equal(b, a), f"{name} (logical data or tile padding) changed"
    gn.verify(case, inp, result)
    outputs = [t.buffer_address() for t in result]
    inputs = {t.buffer_address() for t in inp.tensors()}
    assert len(set(outputs)) == 3, "out, mean and rstd need buffers of their own"
    assert not set(outputs) & inputs, "an output shares an input's buffer"


@pytest.mark.parametrize("case", _families())
def test_weight_and_bias_may_be_one_tensor(device, aten_group_norm_op, case):
    inp = gn.build(case, device, seed=14, shared_affine=True)
    assert inp.w_t is inp.b_t
    result = aten_group_norm_op(*inp.args, **inp.kwargs)
    gn.check_one_dispatch(aten_group_norm_op)
    gn.verify(case, inp, result)


# --------------------------------------------------------------------------- program cache
# Each sequence starts from an empty program cache and counts the entries the selected call adds (measured around the
# call only). A miss is a call whose program is new: the first call, and a change of a program-defining field (shape,
# dtype, affine presence, return_stats: other kernels, CBs or io tensors). A hit is a call whose program exists: fresh
# buffers at other addresses and new data (runtime values), a shared weight / bias, a memory_config of None or the
# DRAM default. Every output is checked against its own call's reference, also after the later calls ran.


def _counted(counter, op, inp):
    result, added = counter.call(op, inp)
    gn.check_one_dispatch(op)
    return result, added


@pytest.mark.parametrize("case", _families())
def test_cache_fresh_buffers_hit(device, aten_group_norm_op, case):
    counter = gn.CacheCounter(device)
    counter.reset()
    calls = []
    for i, seed in enumerate((101, 102, 103)):
        inp = gn.build(case, device, seed)  # earlier inputs and outputs stay alive: new addresses
        if calls:
            assert inp.x_t.buffer_address() not in {c[0].x_t.buffer_address() for c in calls}
            assert inp.w_t.buffer_address() not in {c[0].w_t.buffer_address() for c in calls}
        result, added = _counted(counter, aten_group_norm_op, inp)
        assert added == (1 if i == 0 else 0), f"call {i}: {added} program-cache entries added"
        calls.append((inp, result))
    outs = [r[0].buffer_address() for _, r in calls]
    assert len(set(outs)) == len(outs), "every call needs a new output buffer"
    for inp, result in calls:  # each output holds its own call's result: no stale input, no shared output
        gn.verify(case, inp, result)


@pytest.mark.parametrize("case", _families())
def test_cache_eps_change(device, aten_group_norm_op, case, record_property):
    counter = gn.CacheCounter(device)
    counter.reset()
    a = gn.build(case, device, 111)
    ra, added = _counted(counter, aten_group_norm_op, a)
    assert added == 1
    b_case = case.replace(eps=0.25)
    b = gn.build(b_case, device, 111)  # same data, another eps
    rb, added_b = _counted(counter, aten_group_norm_op, b)
    # eps reaches the kernels as a value; whether it is part of the program is the implementation's choice.
    assert added_b <= 1
    record_property("eps_change_added", added_b)
    a2 = gn.build(case, device, 112)
    ra2, added = _counted(counter, aten_group_norm_op, a2)
    assert added == 0, "eps back to a cached value must hit"
    gn.verify(case, a, ra)
    gn.verify(b_case, b, rb)
    gn.verify(case, a2, ra2)
    assert not torch.equal(gn.read(ra[0]), gn.read(rb[0])), "eps changed nothing in out"


@pytest.mark.parametrize("case", _families())
def test_cache_affine_transitions(device, aten_group_norm_op, case):
    counter = gn.CacheCounter(device)
    counter.reset()
    steps = [("none", 1), ("weight_bias", 1), ("none", 0), ("weight", 1), ("bias", 1), ("weight_bias", 0), ("bias", 0)]
    done = []
    for i, (affine, expected) in enumerate(steps):
        c = case.replace(affine=affine)
        inp = gn.build(c, device, 120 + i)
        result, added = _counted(counter, aten_group_norm_op, inp)
        assert added == expected, f"step {i} ({affine}): {added} entries added, expected {expected}"
        done.append((c, inp, result))
    for c, inp, result in done:
        gn.verify(c, inp, result)


@pytest.mark.parametrize("case", _families())
def test_cache_return_stats_transitions(device, aten_group_norm_op, case):
    counter = gn.CacheCounter(device)
    counter.reset()
    for i, (stats, expected) in enumerate([(True, 1), (False, 1), (True, 0), (False, 0)]):
        c = case.replace(return_stats=stats)
        inp = gn.build(c, device, 130 + i)
        result, added = _counted(counter, aten_group_norm_op, inp)
        assert added == expected, f"step {i} (return_stats={stats}): {added} entries added, expected {expected}"
        gn.verify(c, inp, result)


@pytest.mark.parametrize("case", _families())
def test_cache_shared_weight_bias_transitions(device, aten_group_norm_op, case):
    # Starts shared: one (C,) tensor as weight and bias, then separate tensors, then shared again; one program.
    counter = gn.CacheCounter(device)
    counter.reset()
    for i, (shared, expected) in enumerate([(True, 1), (False, 0), (True, 0), (False, 0)]):
        inp = gn.build(case, device, 140 + i, shared_affine=shared)
        result, added = _counted(counter, aten_group_norm_op, inp)
        assert added == expected, f"step {i} (shared={shared}): {added} entries added, expected {expected}"
        gn.verify(case, inp, result)


@pytest.mark.parametrize("family", list(ALT_SHAPE))
def test_cache_shape_change(device, aten_group_norm_op, family):
    case = FAMILIES[family]
    other = case.replace(shape=ALT_SHAPE[family])
    counter = gn.CacheCounter(device)
    counter.reset()
    for i, (c, expected) in enumerate([(case, 1), (other, 1), (case, 0), (other, 0)]):
        inp = gn.build(c, device, 150 + i)
        result, added = _counted(counter, aten_group_norm_op, inp)
        assert added == expected, f"step {i} ({c.shape}): {added} entries added, expected {expected}"
        gn.verify(c, inp, result)


@pytest.mark.parametrize("case", _families("nchw", "grid", "cols", "engine"))
def test_cache_dtype_change(device, aten_group_norm_op, case):
    counter = gn.CacheCounter(device)
    counter.reset()
    for i, (dtype, expected) in enumerate([("bf16", 1), ("f32", 1), ("bf16", 0), ("f32", 0)]):
        c = case.replace(dtype=dtype)
        inp = gn.build(c, device, 160 + i)
        result, added = _counted(counter, aten_group_norm_op, inp)
        assert added == expected, f"step {i} ({dtype}): {added} entries added, expected {expected}"
        gn.verify(c, inp, result)


@pytest.mark.parametrize("case", _families("nchw", "rows", "engine"))
def test_cache_output_memory_config(device, aten_group_norm_op, case, record_property):
    # None and an explicit DRAM_MEMORY_CONFIG are one program; L1 outputs may be another, and return hits.
    counter = gn.CacheCounter(device)
    counter.reset()
    steps = [(None, 1), ("dram", 0), ("l1", None), (None, 0), ("l1", 0)]
    for i, (where, expected) in enumerate(steps):
        c = case.replace(out_memory=where)
        inp = gn.build(c, device, 170 + i)
        result, added = _counted(counter, aten_group_norm_op, inp)
        if expected is None:
            assert added <= 1
            record_property("l1_output_added", added)
        else:
            assert added == expected, f"step {i} (memory_config {where}): {added} entries added, expected {expected}"
        gn.verify(c, inp, result)


@pytest.mark.parametrize("case", _families("nchw_padded", "cols", "engine"))
def test_cache_input_memory_config(device, aten_group_norm_op, case, record_property):
    counter = gn.CacheCounter(device)
    counter.reset()
    steps = [("dram", 1), ("l1", None), ("dram", 0), ("l1", 0)]
    for i, (where, expected) in enumerate(steps):
        c = case.replace(x_memory=where)
        inp = gn.build(c, device, 180 + i)
        result, added = _counted(counter, aten_group_norm_op, inp)
        if expected is None:
            assert added <= 1
            record_property("l1_input_added", added)
        else:
            assert added == expected, f"step {i} (x in {where}): {added} entries added, expected {expected}"
        gn.verify(c, inp, result)


@pytest.mark.parametrize("case", _families("nchw", "rows", "engine"))
def test_cache_refusal_between_valid_calls(device, aten_group_norm_op, case, expect_error):
    # A warmed program does not let an invalid call through, and the next valid call still hits.
    counter = gn.CacheCounter(device)
    counter.reset()
    first = gn.build(case, device, 190)
    r1, added = _counted(counter, aten_group_norm_op, first)
    assert added == 1
    bad = gn.build(case, device, 191)
    wrong_weight = gn.to_device(torch.ones(case.C + 32, dtype=case.torch_dtype), case.ttnn_dtype, device)
    before = device.num_program_cache_entries()
    with expect_error(ValueError, "Expected weight to be a vector"):
        aten_group_norm_op(bad.x_t, wrong_weight, bad.b_t, *bad.args[3:], **bad.kwargs)
    with expect_error(ValueError, "x must be an allocated"):
        aten_group_norm_op(_deallocated(bad.x_t), bad.w_t, bad.b_t, *bad.args[3:], **bad.kwargs)
    assert device.num_program_cache_entries() == before
    again = gn.build(case, device, 192)
    r2, added = _counted(counter, aten_group_norm_op, again)
    assert added == 0
    gn.verify(case, first, r1)
    gn.verify(case, again, r2)


# --------------------------------------------------------------------------- trace and consumers


@pytest.mark.parametrize("case", _families())
def test_trace_replay_reads_current_inputs(device, aten_group_norm_op, case):
    # A captured call replays with no host step: new data written into the same x / weight / bias buffers between
    # replays must reach the outputs (nothing of the inputs' values may be baked in at capture).
    inp = gn.build(case, device, 200)
    gn.verify(case, inp, aten_group_norm_op(*inp.args, **inp.kwargs))  # eager first: the program exists
    tid = ttnn.begin_trace_capture(device, cq_id=0)
    traced = aten_group_norm_op(*inp.args, **inp.kwargs)
    ttnn.end_trace_capture(device, tid, cq_id=0)
    try:
        for seed in (201, 202):
            current = gn.refill(inp, seed)
            ttnn.execute_trace(device, tid, cq_id=0, blocking=True)
            gn.verify(case, current, traced)
    finally:
        ttnn.release_trace(device, tid)


@pytest.mark.parametrize("case", _families("nchw", "nchw_padded", "cols"))
def test_output_feeds_the_next_call_and_a_ttnn_op(device, aten_group_norm_op, case):
    inp = gn.build(case, device, 210)
    out, _, _ = aten_group_norm_op(*inp.args, **inp.kwargs)
    out_host = gn.read(out)
    # out is x for a second call (another grouping, no affine): a TILE tensor of x's spec with zero padding.
    second = case.replace(group=case.group * 2 if case.C % (case.group * 2) == 0 else case.group, affine="none")
    inp2 = gn.Inputs(second, gn.op_layout_to_nchw(second, out_host), out_host, None, None, out, None, None)
    result2 = aten_group_norm_op(*inp2.args, **inp2.kwargs)
    gn.check_one_dispatch(aten_group_norm_op)
    gn.verify(second, inp2, result2)
    # and a stock ttnn op reads it (a power-of-two scale is exact).
    doubled = ttnn.multiply(out, 2.0)
    assert torch.equal(gn.read(doubled).float(), out_host.float() * 2)
