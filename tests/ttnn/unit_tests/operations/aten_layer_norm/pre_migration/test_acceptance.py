# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Pre-migration acceptance suite for ``ttnn.operations.aten_layer_norm:aten_layer_norm``.

Every test calls the operation through the ``aten_layer_norm_op`` fixture. The same file runs before the port
(``source``: the Python ``ttnn.generic_op`` route) and after it (``native``: the registered C++ op that the
public path then aliases).

Route selection (test-only, read at test setup):
    TT_PRE_MIGRATION_MODE   ``source`` (default) | ``native``
    TT_PRE_MIGRATION_ENTRY  ``module.path:callable``. Source mode accepts only the declared source entry.
                            Native mode requires it, requires a different entry *string* (the op's
                            registered name) and a registered C++ op (``is_cpp_operation``).

Contract under test (the public callable and its docstring; no planner or descriptor module is read):
    aten_layer_norm(x, normalized_shape, weight=None, bias=None, eps=1e-5, *, stats=True, memory_config=None)
        -> (out, mean, rstd)        torch.native_layer_norm with ATen's GPU semantics; stats=False -> (out, None, None)
    - x: a device ttnn.Tensor, TILE, bfloat16 or float32, interleaved in DRAM or L1, any rank >= len(normalized_shape).
    - normalized_shape: a non-empty sequence of ints equal to x's last k dims, none zero (k = 1, 2, >= 3).
    - weight / bias: None or device tensors of shape normalized_shape with x's dtype and layout.
    - out: x's shape and dtype, TILE, a new buffer, zeros in its tile padding; mean / rstd: x.shape[:-k] + (1,) * k,
      float32, TILE, new buffers, zeros in their tile padding. All outputs interleaved in memory_config's buffer type
      (DRAM when None), whatever x's placement. Inputs are never written. x's tile padding never enters a statistic.
    - Refusals: ValueError for a malformed call (not a device tensor, empty / mismatched / non-sequence
      normalized_shape, a zero dim, sharded x, a weight / bias off the device or of another shape, dtype or layout, eps
      not a real number, stats not a bool, a non-interleaved memory_config) before NotImplementedError
      (UnsupportedAxisValue) for a cell outside SUPPORTED (dtype bfloat8_b / int, ROW_MAJOR x) or a call no
      exact-statistics plan takes (a k >= 2 group too large for one core's L1 with its weight / bias, a row too wide
      for any group of the grid). EXCLUSIONS is empty, so ExcludedCell is unreachable.
    - One program per call (source: one ttnn.generic_op dispatch); a program is reused for new buffers and data.

Cases (planner branches reached through the inputs, per the op's docstring): one tile; rank 1; few tile-rows (the
77-token width split over a core group); many tile-rows split unevenly over the grid; a row too wide for one core
(wide group split, bfloat16 and float32); non-aligned W / H; k = 2, k = 3 and k = rank groups, a group near the L1
limit, the affine-dependent limit both ways; L1 / DRAM placements. Cache sequences: fresh buffers on hits;
A -> B -> A for stats, dtype, affine, placement, alignment and k; eps a -> b -> a; optional weight / bias absent ->
present -> absent; valid -> invalid -> valid. Every output is checked against torch on the CPU (ln_reference.py).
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

SOURCE_ENTRY = "ttnn.operations.aten_layer_norm:aten_layer_norm"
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
        if name.startswith("ttnn.operations.aten_layer_norm") or name.startswith("ttnn._ttnn.operations.generic"):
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
                raise AssertionError("native aten_layer_norm must not fall back to ttnn.generic_op")

            return raise_

        self.last_dispatches = 0
        with _patched_generic_op(forbid):
            return self.fn(*args, **kwargs)


_SESSION = {"calls": 0}


@pytest.fixture
def aten_layer_norm_op():
    mode, spec = _selection()
    module, fn = _resolve(spec)
    if mode == "native" and not getattr(fn, "is_cpp_operation", False):
        raise pytest.UsageError(f"native entry {spec} is not a registered C++ operation (is_cpp_operation unset)")
    entry = _Entry(mode, spec, module, fn)
    yield entry
    _SESSION["calls"] += entry.calls
    logger.info(
        f"aten_layer_norm acceptance: mode={mode} entry={spec} module={getattr(module, '__file__', module.__name__)} "
        f"calls={entry.calls} generic_dispatches={entry.generic_dispatches} session_calls={_SESSION['calls']}"
    )


# --------------------------------------------------------------------------- cases (written by the test writer)

import torch  # noqa: E402

from tests.ttnn.unit_tests.operations.aten_layer_norm.pre_migration.ln_reference import (  # noqa: E402
    check_layer_norm,
    device_inputs,
    make_inputs,
    reference,
    run_and_check,
    snapshot,
    to_device,
)

BF16, FP32 = ttnn.bfloat16, ttnn.float32
L1 = ttnn.L1_MEMORY_CONFIG
DRAM = ttnn.DRAM_MEMORY_CONFIG


def _entries(device):
    return device.num_program_cache_entries()


def _norm(shape, k):
    return list(shape[len(shape) - k :])


def _expected_dispatches(op):
    # The source plans in Python and launches one ttnn.generic_op per call (the op's docstring: "one program per
    # call"); the native route launches none.
    return 1 if op.mode == "source" else 0


# --------------------------------------------------------------------------- planner branches

# (x shape, k = len(normalized_shape), dtype, affine, stats). One case per branch the op's docstring names; the
# comment says which. Tile-rows = x's padded rows / 32; the Blackhole grid has 110 worker cores.
BRANCH_CASES = [
    # minimum work: one tile, one tile-row, no affine
    pytest.param((1, 32, 32), 1, BF16, "none", True, id="one_tile"),
    # rank 1 counts as (1, W): H padding (31 rows) and W padding (100 -> 128) in one tile-row
    pytest.param((100,), 1, BF16, "weight_bias", True, id="rank1_w_pad"),
    # the 77-token CLIP call: 6 tile-rows, too few for the row split, so a tile-row's width is cut over a core group
    # (partial statistics exchanged and merged); H padding inside every batch
    pytest.param((2, 77, 768), 1, BF16, "weight_bias", True, id="clip77_width_split"),
    # 256 tile-rows of 10 tiles over the grid: several rows per core, an uneven split with a partial last share
    pytest.param((2, 4096, 320), 1, BF16, "weight_bias", True, id="rows_uneven_over_grid"),
    # a row (384 tiles) too wide for one core's L1 with weight + bias: the wide exact width split
    pytest.param((1, 128, 12288), 1, BF16, "weight_bias", True, id="wide_row_bf16"),
    # float32 rows wider than one core holds with weight + bias (W > 2272): the wide split in float32
    pytest.param((1, 64, 4096), 1, FP32, "weight_bias", True, id="wide_row_fp32"),
    # W not a multiple of 32 with aligned H; float32, weight only, stats off
    pytest.param((3, 64, 100), 1, FP32, "weight", False, id="w_pad_fp32_weight"),
    # k = 2 on a rank-4 x: a group is one (64, 96) matrix (6 tiles), one mean / rstd tile per group
    pytest.param((2, 2, 64, 96), 2, BF16, "weight_bias", True, id="k2_rank4"),
    # k = 2 with H padding inside every group (50 -> 64 rows); bias only
    pytest.param((3, 50, 64), 2, BF16, "bias", True, id="k2_h_pad_bias"),
    # k = 3: a group is three whole matrices, W and H padding inside each; float32
    pytest.param((2, 3, 40, 72), 3, FP32, "weight_bias", True, id="k3_hw_pad_fp32"),
    # k = rank: the whole tensor is one group; mean / rstd of shape (1, 1, 1, 1)
    pytest.param((2, 2, 32, 64), 4, BF16, "weight", True, id="k_equals_rank"),
    # a k = 2 group of 100 tiles with weight + bias, inside one core's L1 limit (bfloat16: 166 tiles)
    pytest.param((2, 320, 320), 2, BF16, "weight_bias", True, id="k2_group_100_tiles"),
    # 256 tiles: over the weight + bias limit (refused below) but inside the no-affine one (499 tiles)
    pytest.param((1, 512, 512), 2, BF16, "none", True, id="k2_group_256_tiles_no_affine"),
    # one row of 7680 tiles: the widest group split (a slice on nearly every core of the grid; refused past 269568)
    pytest.param((1, 245760), 1, BF16, "weight_bias", True, id="widest_row_whole_grid"),
]


@pytest.mark.parametrize(("shape", "k", "dtype", "affine", "stats"), BRANCH_CASES)
def test_planner_branch(aten_layer_norm_op, device, shape, k, dtype, affine, stats):
    run_and_check(aten_layer_norm_op, device, shape, k, dtype, affine, stats=stats)
    assert aten_layer_norm_op.last_dispatches == _expected_dispatches(aten_layer_norm_op)


# --------------------------------------------------------------------------- placements


@pytest.mark.parametrize(
    ("x_memory_config", "memory_config"),
    [
        pytest.param(L1, None, id="x_l1_outputs_default_dram"),
        pytest.param(DRAM, L1, id="x_dram_outputs_l1"),
        pytest.param(L1, L1, id="x_l1_outputs_l1"),
        pytest.param(DRAM, DRAM, id="explicit_dram"),
    ],
)
def test_placement(aten_layer_norm_op, device, x_memory_config, memory_config):
    # Outputs go to memory_config's buffer type, DRAM when None, whatever x's placement (x may be in L1).
    run_and_check(
        aten_layer_norm_op,
        device,
        (2, 128, 256),
        1,
        BF16,
        "weight_bias",
        stats=True,
        x_memory_config=x_memory_config,
        memory_config=memory_config,
    )


# --------------------------------------------------------------------------- API


def test_defaults(aten_layer_norm_op, device):
    # aten_layer_norm(x, normalized_shape): no affine, eps = 1e-5, stats = True. Rows of variance ~1e-5 make eps
    # visible: another default (1e-6, 1e-12) moves rstd by up to 2x.
    shape = (2, 64, 128)
    g = torch.Generator().manual_seed(7)
    x = (torch.randn(shape, generator=g, dtype=torch.float64) * 3e-3 + 0.25).to(torch.bfloat16)
    tx = to_device(x, BF16, device)
    result = aten_layer_norm_op(tx, [128])
    check_layer_norm(
        result,
        reference(x, [128], eps=1e-5),
        x_shape=shape,
        normalized_shape=[128],
        dtype=BF16,
        stats=True,
        inputs=(tx,),
    )


@pytest.mark.parametrize(
    "spelling",
    ["list", "tuple", "torch_size"],
)
def test_keywords_and_sequence_types(aten_layer_norm_op, device, spelling):
    # Every argument by keyword; normalized_shape as any sequence of ints; an int eps is a real number.
    shape = (3, 40, 96)
    x, w, b = make_inputs(shape, 2, BF16, "weight_bias", seed=3)
    tx, tw, tb = device_inputs(x, w, b, BF16, device)
    norm = {"list": [40, 96], "tuple": (40, 96), "torch_size": torch.Size([40, 96])}[spelling]
    result = aten_layer_norm_op(
        x=tx, normalized_shape=norm, weight=tw, bias=tb, eps=1, stats=True, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    check_layer_norm(
        result,
        reference(x, [40, 96], w, b, eps=1.0),
        x_shape=shape,
        normalized_shape=[40, 96],
        dtype=BF16,
        stats=True,
        inputs=(tx, tw, tb),
    )


def test_stats_false_returns_out_alone(aten_layer_norm_op, device):
    shape = (4, 96, 160)
    x, w, b = make_inputs(shape, 1, FP32, "bias", seed=4)
    tx, tw, tb = device_inputs(x, w, b, FP32, device)
    result = aten_layer_norm_op(tx, [160], None, tb, 1e-5, stats=False)
    assert isinstance(result, (tuple, list)) and len(result) == 3 and result[1] is None and result[2] is None
    check_layer_norm(
        result,
        reference(x, [160], None, b),
        x_shape=shape,
        normalized_shape=[160],
        dtype=FP32,
        stats=False,
        inputs=(tx, tb),
    )


def test_outputs_feed_other_ops(aten_layer_norm_op, device):
    # out is an ordinary TILE tensor (zero padding): a residual add and a second layer norm consume it; mean / rstd
    # broadcast over the normalized dim reproduce out from x.
    shape = (2, 64, 96)
    x, _, _ = make_inputs(shape, 1, FP32, "none", seed=5)
    tx = to_device(x, FP32, device)
    out, mean, rstd = aten_layer_norm_op(tx, [96])
    exp_out, _, _ = reference(x, [96])

    residual = ttnn.to_torch(ttnn.add(tx, out)).to(torch.float64)
    torch.testing.assert_close(residual, x.to(torch.float64) + exp_out, rtol=1e-3, atol=1e-3)

    rebuilt = ttnn.to_torch(ttnn.multiply(ttnn.subtract(tx, mean), rstd)).to(torch.float64)
    torch.testing.assert_close(rebuilt, exp_out, rtol=1e-3, atol=1e-3)

    again = aten_layer_norm_op(out, [96], stats=False)
    expected_again, _, _ = reference(exp_out.to(torch.float32), [96])
    check_layer_norm(
        again,
        (expected_again, None, None),
        x_shape=shape,
        normalized_shape=[96],
        dtype=FP32,
        stats=False,
        inputs=(out,),
    )


# --------------------------------------------------------------------------- refusals


def _x(device, shape=(2, 64, 64), dtype=BF16, layout=ttnn.TILE_LAYOUT, memory_config=None):
    t = torch.randn(shape, dtype=torch.float32)
    if dtype == ttnn.int32:
        t = torch.randint(-100, 100, shape, dtype=torch.int32)
    return ttnn.from_torch(t, dtype=dtype, layout=layout, device=device, memory_config=memory_config or DRAM)


def _vec(device, n, dtype=BF16, layout=ttnn.TILE_LAYOUT, on_device=True):
    t = torch.randn((n,), dtype=torch.float32)
    return ttnn.from_torch(t, dtype=dtype, layout=layout, device=device if on_device else None)


def _sharded_x(device):
    mc = ttnn.create_sharded_memory_config(
        (64, 64),
        core_grid=ttnn.CoreGrid(y=1, x=2),
        strategy=ttnn.ShardStrategy.HEIGHT,
        use_height_and_width_as_shard_shape=False,
    )
    return _x(device, shape=(64, 64), memory_config=mc)


def _deallocated_x(device):
    x = _x(device)
    ttnn.deallocate(x)
    return x


# A wrong Python *type* (a torch tensor for x or weight, an int normalized_shape, a str / None eps, an int stats, a str
# memory_config) is a ValueError on the source; a registered C++ op's binding refuses it while converting the
# arguments, before the op runs (nanobind: TypeError "incompatible function arguments"). Either is a refusal of the
# call. (eps=True is left out: the source refuses a bool eps, but a binding converts True to the float 1.0.)
_BINDING = "incompatible function arguments"


def _bad_type(message):
    return (ValueError, TypeError), f"{message}|{_BINDING}"


# name -> (call builder: device -> (args, kwargs), exception type(s), message regex). ValueError: malformed calls;
# NotImplementedError (UnsupportedAxisValue): cells outside SUPPORTED and calls no exact-statistics plan takes.
REFUSALS = {
    "x_torch_tensor": (lambda d: ((torch.randn(2, 64, 64), [64]), {}), *_bad_type("x must be a ttnn.Tensor")),
    "x_on_host": (
        lambda d: ((ttnn.from_torch(torch.randn(2, 64, 64), dtype=BF16, layout=ttnn.TILE_LAYOUT), [64]), {}),
        ValueError,
        "x must be a ttnn.Tensor",
    ),
    "x_deallocated": (lambda d: ((_deallocated_x(d), [64]), {}), ValueError, "x must be a ttnn.Tensor"),
    "x_sharded": (lambda d: ((_sharded_x(d), [64]), {}), ValueError, "interleaved"),
    "normalized_shape_int": (lambda d: ((_x(d), 64), {}), *_bad_type("normalized_shape must be a sequence")),
    "normalized_shape_empty": (lambda d: ((_x(d), []), {}), ValueError, "at least 1-dimensional"),
    "normalized_shape_mismatch": (lambda d: ((_x(d), [65]), {}), ValueError, "expected input with shape"),
    # a zero dim in normalized_shape (x's last dim is 0): groups of zero elements
    "normalized_shape_zero_dim": (lambda d: ((_x(d, shape=(4, 0)), [0]), {}), ValueError, "groups of zero elements"),
    "normalized_shape_longer_than_x": (
        lambda d: ((_x(d, shape=(64, 64)), [2, 64, 64]), {}),
        ValueError,
        "expected input with shape",
    ),
    "weight_torch_tensor": (
        lambda d: ((_x(d), [64], torch.ones(64)), {}),
        *_bad_type("weight must be a ttnn.Tensor on x's device"),
    ),
    "bias_on_host": (
        lambda d: ((_x(d), [64], None, _vec(d, 64, on_device=False)), {}),
        ValueError,
        "bias must be a ttnn.Tensor on x's device",
    ),
    "weight_wrong_shape": (
        lambda d: ((_x(d), [64], _vec(d, 32)), {}),
        ValueError,
        "Expected weight to be of same shape as normalized_shape",
    ),
    "bias_wrong_dtype": (
        lambda d: ((_x(d), [64], None, _vec(d, 64, dtype=FP32)), {}),
        ValueError,
        "bias must have x's dtype and layout",
    ),
    "weight_row_major": (
        lambda d: ((_x(d), [64], _vec(d, 64, layout=ttnn.ROW_MAJOR_LAYOUT)), {}),
        ValueError,
        "weight must have x's dtype and layout",
    ),
    "eps_string": (lambda d: ((_x(d), [64], None, None, "1e-5"), {}), *_bad_type("eps must be a real number")),
    "eps_none": (lambda d: ((_x(d), [64]), {"eps": None}), *_bad_type("eps must be a real number")),
    "stats_int": (lambda d: ((_x(d), [64]), {"stats": 1}), *_bad_type("stats must be a bool")),
    "memory_config_sharded": (
        lambda d: ((_x(d), [64]), {"memory_config": ttnn.L1_HEIGHT_SHARDED_MEMORY_CONFIG}),
        ValueError,
        "memory_config must be an interleaved",
    ),
    "memory_config_string": (
        lambda d: ((_x(d), [64]), {"memory_config": "L1"}),
        *_bad_type("memory_config must be an interleaved"),
    ),
    "dtype_bfloat8_b": (lambda d: ((_x(d, dtype=ttnn.bfloat8_b), [64]), {}), NotImplementedError, "dtype"),
    "dtype_int32": (lambda d: ((_x(d, dtype=ttnn.int32), [64]), {}), NotImplementedError, "dtype"),
    "x_row_major": (lambda d: ((_x(d, layout=ttnn.ROW_MAJOR_LAYOUT), [64]), {}), NotImplementedError, "layout"),
    # validate() promises malformed (ValueError) before unsupported (NotImplementedError)
    "malformed_before_unsupported": (
        lambda d: ((_x(d, dtype=ttnn.bfloat8_b), [65]), {}),
        ValueError,
        "expected input with shape",
    ),
    # a (512, 512) group is 256 tiles: over one core's L1 with bfloat16 weight + bias (166 tiles)
    "k2_group_too_large_weight_bias": (
        lambda d: ((_x(d, shape=(1, 512, 512)), [512, 512], _x(d, shape=(512, 512)), _x(d, shape=(512, 512))), {}),
        NotImplementedError,
        "exact-statistics plan",
    ),
    # a (320, 320) group is 100 tiles: inside the bfloat16 limit (a branch case above), over float32's (83 tiles)
    "k2_group_too_large_fp32": (
        lambda d: (
            (
                _x(d, shape=(1, 320, 320), dtype=FP32),
                [320, 320],
                _x(d, shape=(320, 320), dtype=FP32),
                _x(d, shape=(320, 320), dtype=FP32),
            ),
            {},
        ),
        NotImplementedError,
        "exact-statistics plan",
    ),
    # a row of 524288 elements: no group of the grid holds a slice with weight + bias (bfloat16 limit 269568)
    "row_too_wide_for_grid": (
        lambda d: ((_x(d, shape=(1, 524288)), [524288], _vec(d, 524288), _vec(d, 524288)), {}),
        NotImplementedError,
        "exact-statistics plan",
    ),
}


@pytest.mark.parametrize("name", list(REFUSALS))
def test_refusal(aten_layer_norm_op, device, expect_error, name):
    build, error, message = REFUSALS[name]
    args, kwargs = build(device)
    before = _entries(device)
    with expect_error(error, message):
        aten_layer_norm_op(*args, **kwargs)
    assert _entries(device) == before, "a refused call must not build a program"


# --------------------------------------------------------------------------- program cache


def _call(op, device, shape, k, dtype, affine, *, stats=True, eps=1e-5, seed=0, memory_config=None):
    """One checked call; returns (number of program-cache entries the call added, the device tensors kept alive)."""
    x, w, b = make_inputs(shape, k, dtype, affine, seed=seed)
    tx, tw, tb = device_inputs(x, w, b, dtype, device)
    before_state = snapshot(tx, tw, tb)
    norm = _norm(shape, k)
    kwargs = {"stats": stats} if memory_config is None else {"stats": stats, "memory_config": memory_config}
    before = _entries(device)
    result = op(tx, norm, tw, tb, eps, **kwargs)
    added = _entries(device) - before
    assert op.last_dispatches == _expected_dispatches(op)
    check_layer_norm(
        result,
        reference(x, norm, w, b, eps),
        x_shape=shape,
        normalized_shape=norm,
        dtype=dtype,
        stats=stats,
        placement=memory_config,
        inputs=(tx, tw, tb),
        untouched=before_state,
    )
    return added, (tx, tw, tb, *[r for r in result if r is not None])


@pytest.mark.parametrize(
    ("shape", "k", "dtype", "affine"),
    [
        pytest.param((2, 77, 768), 1, BF16, "weight_bias", id="clip77_width_split"),
        pytest.param((4, 1024, 256), 1, BF16, "weight_bias", id="row_split"),
        pytest.param((3, 50, 96), 2, FP32, "weight_bias", id="k2_fp32"),
    ],
)
def test_cache_hits_on_fresh_buffers(aten_layer_norm_op, device, shape, k, dtype, affine):
    # A -> A -> new A -> new A: buffer addresses and data are per-call runtime state. The first call compiles (a
    # miss: the cache is on), every later call reuses that program, and each output follows its own inputs (new data
    # per seed, earlier tensors kept alive so the new ones get new addresses).
    op = aten_layer_norm_op
    x, w, b = make_inputs(shape, k, dtype, affine, seed=10)
    tx, tw, tb = device_inputs(x, w, b, dtype, device)
    norm = _norm(shape, k)
    expected = reference(x, norm, w, b)
    alive = []
    before = _entries(device)
    first = op(tx, norm, tw, tb)
    assert _entries(device) > before, "the first call must add a program (is the program cache enabled?)"
    before = _entries(device)
    second = op(tx, norm, tw, tb)
    assert _entries(device) == before, "the same call again must hit"
    for r in (first, second):
        check_layer_norm(
            r, expected, x_shape=shape, normalized_shape=norm, dtype=dtype, stats=True, inputs=(tx, tw, tb)
        )
    assert first[0].buffer_address() != second[0].buffer_address()
    alive += [tx, tw, tb, *first, *second]
    seen = {t.buffer_address() for t in (tx, tw, tb)}
    for seed in (11, 12):
        added, kept = _call(op, device, shape, k, dtype, affine, seed=seed)
        assert added == 0, f"fresh buffers (seed {seed}) must hit the program cache"
        for t in kept[:3]:
            assert t.buffer_address() not in seen, "a fresh input reused a live address: the test proves nothing"
            seen.add(t.buffer_address())
        alive += list(kept)


# A -> B -> A: B changes one field. Fields the op documents as compile-time (stats switches CBs and stores on and off;
# the dtype changes every format) must add a program; the others may or may not. Returning to A always hits.
_A = {"shape": (2, 64, 96), "k": 1, "dtype": BF16, "affine": "weight_bias", "stats": True, "memory_config": None}
FIELD_CHANGES = [
    pytest.param({"stats": False}, True, id="stats"),
    pytest.param({"dtype": FP32}, True, id="dtype"),
    pytest.param({"affine": "none"}, False, id="affine"),
    pytest.param({"memory_config": L1}, False, id="placement"),
    # the same tiles (3 per row), W padding now inside the last one
    pytest.param({"shape": (2, 64, 90)}, False, id="alignment"),
    pytest.param({"k": 2}, False, id="norm_dims"),
]


@pytest.mark.parametrize(("change", "must_miss"), FIELD_CHANGES)
def test_cache_program_field_round_trip(aten_layer_norm_op, device, change, must_miss):
    op = aten_layer_norm_op
    a = dict(_A)
    b = {**_A, **change}
    alive = []
    added_a, kept = _call(op, device, seed=20, **a)
    alive += kept
    assert added_a >= 1
    added_b, kept = _call(op, device, seed=21, **b)
    alive += kept
    if must_miss:
        assert added_b >= 1, f"{change} defines the program: it must not reuse A's"
    added_a2, kept = _call(op, device, seed=22, **a)
    alive += kept
    assert added_a2 == 0, "returning to A must reuse A's program"
    added_b2, kept = _call(op, device, seed=23, **b)
    alive += kept
    assert added_b2 == 0, "returning to B must reuse B's program"


def test_cache_eps_round_trip(aten_layer_norm_op, device):
    # eps a -> b -> a -> b on the same inputs: each output follows its eps (rows of variance ~0.25..4, so eps = 0.5
    # moves every value). b may or may not add a program; returning to a value already seen never does.
    op = aten_layer_norm_op
    shape, norm = (2, 77, 768), [768]
    x, w, b = make_inputs(shape, 1, BF16, "weight_bias", seed=30)
    tx, tw, tb = device_inputs(x, w, b, BF16, device)
    results = []
    for i, eps in enumerate((1e-5, 0.5, 1e-5, 0.5)):
        before = _entries(device)
        r = op(tx, norm, tw, tb, eps)
        added = _entries(device) - before
        if i == 0:
            assert added >= 1
        elif i == 1:
            assert added <= 1, "a new eps needs at most one new program"
        else:
            assert added == 0, f"eps={eps} was seen before: its program must be reused"
        check_layer_norm(
            r,
            reference(x, norm, w, b, eps),
            x_shape=shape,
            normalized_shape=norm,
            dtype=BF16,
            stats=True,
            inputs=(tx, tw, tb),
        )
        results.append(r)
    assert not torch.equal(ttnn.to_torch(results[0][2]), ttnn.to_torch(results[1][2])), "eps must reach the kernels"


def test_cache_optional_affine_transitions(aten_layer_norm_op, device):
    # absent -> present -> present (new buffers and values) -> absent -> present, then weight-only / bias-only. A
    # configuration seen before must hit; every output follows the current weight / bias.
    op = aten_layer_norm_op
    shape = (2, 96, 160)
    seen = set()
    alive = []
    for seed, affine in enumerate(
        ("none", "weight_bias", "weight_bias", "none", "weight_bias", "weight", "bias", "weight", "none")
    ):
        added, kept = _call(op, device, shape, 1, BF16, affine, seed=40 + seed)
        alive += kept
        if affine in seen:
            assert added == 0, f"affine={affine} was seen before: its program must be reused"
        else:
            assert added >= 1
            seen.add(affine)


def test_cache_valid_invalid_valid(aten_layer_norm_op, device, expect_error):
    # A warmed program does not let an invalid call through, a refusal builds nothing, and the next valid call hits.
    op = aten_layer_norm_op
    shape = (2, 64, 128)
    alive = []
    added, kept = _call(op, device, shape, 1, BF16, "weight_bias", seed=50)
    alive += kept
    assert added >= 1
    tx = kept[0]
    before = _entries(device)
    with expect_error(ValueError, "Expected bias to be of same shape as normalized_shape"):
        op(tx, [128], kept[1], _vec(device, 64))
    with expect_error(*_bad_type("eps must be a real number")):
        op(tx, [128], kept[1], kept[2], "0.1")
    with expect_error(NotImplementedError, "dtype"):
        op(_x(device, shape=shape, dtype=ttnn.bfloat8_b), [128])
    with expect_error(NotImplementedError, "exact-statistics plan"):
        op(_x(device, shape=(1, 512, 512)), [512, 512], _x(device, shape=(512, 512)), _x(device, shape=(512, 512)))
    assert _entries(device) == before, "refused calls must not build programs"
    added, kept = _call(op, device, shape, 1, BF16, "weight_bias", seed=51)
    alive += kept
    assert added == 0, "the valid call after the refusals must reuse the warmed program"
