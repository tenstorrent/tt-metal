# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Pre-migration acceptance suite for ``ttnn.operations.aten_batch_norm:aten_batch_norm``.

Every test calls the operation through the ``aten_batch_norm_op`` fixture. The same file runs before the port
(``source``: the Python ``ttnn.generic_op`` route) and after it (``native``: the registered C++ op that the
public path then aliases).

Route selection (test-only, read at test setup):
    TT_PRE_MIGRATION_MODE   ``source`` (default) | ``native``
    TT_PRE_MIGRATION_ENTRY  ``module.path:callable``. Source mode accepts only the declared source entry.
                            Native mode requires it, requires a different entry *string* (the op's
                            registered name) and a registered C++ op (``is_cpp_operation``).

Contract under test (the op's docstring, its ``SUPPORTED`` and every ``raise`` in its package):
    aten_batch_norm(x, weight, bias, running_mean, running_var, training, momentum, eps, *, memory_config=None)
        -> (out, save_mean, save_invstd)
    - ATen ``native_batch_norm`` with the saves of torch's CUDA kernel: eval normalizes by the running stats and saves
      (running_mean, 1 / sqrt(running_var + eps)); training normalizes by the batch statistics over the n = numel / C
      logical elements of a channel (tile padding excluded), saves (mean, 1 / sqrt(biased var + eps)) and, with
      running stats, updates them IN PLACE: (1 - momentum) * old + momentum * new (unbiased variance, n / (n - 1)).
    - out: x's shape and dtype; save_mean / save_invstd: float32 (C,); all TILE, three NEW buffers (never an input's),
      zeros in their tile padding; placed by ``memory_config``, else DRAM interleaved (never x's placement).
    - x: a device tensor, bfloat16 or float32, TILE, rank >= 2, no zero-size dim, interleaved (DRAM or L1); C =
      x.shape[1]: channel_dim "last" (rank 2), "second_last" (rank 3), "outer" (rank >= 4). Parameters: each
      optional (C,) TILE device tensors of one dtype, float32 or bfloat16; bfloat16 parameters never with a float32 x;
      running_mean / running_var both given or both None; eval requires them; training requires n > 1.
      Refusals: ValueError for malformed calls; ``UnsupportedAxisValue`` (a NotImplementedError) for an axis value
      outside SUPPORTED (a ROW_MAJOR x). ``EXCLUSIONS`` is empty, so ``ExcludedCell`` is unreachable today.
    - One device program per call (one ``ttnn.generic_op`` dispatch on the source; one program-cache entry on a miss).
      Program-defining: mode, x dtype, parameter dtype, which parameters are given, channel_dim. Per-call values
      that change on a hit: every buffer address, eps and momentum (runtime values: a change hits the cache).

Case matrix (test_call): one case per planner regime reached through the public inputs, each run as a miss and then
as a hit on fresh buffers and data:
    eval, channels outer: one core; parameter-multicast grid (few channels, small runs); per-core channel windows
    (C = 300); many blocks per core ((8, 112, 80, 80)); C past one channel window (C = 2100); tile-aligned; rank 5 and 6.
    eval, BatchNorm1d: (N, C) on one core / multicast blocks / > 8 blocks; (N, C, L) float32 and > 8 blocks.
    train, channels outer: split-and-combine (C below the grid), whole channels resident (C = 144), whole channels
    streamed (C = 144, 144 tiles per channel), InstanceNorm (no parameters), each affine value, mixed dtypes.
    train, BatchNorm1d: small n (Bessel 6 / 5), a tall (N, C) and a long (N, C, L) (stats streamed), no stats.
    plus numerics (dead channels, large means next to small spreads, variances near eps), L1 / DRAM placements, and
    the valid calls just inside the limits (n = 2 in training, one sample in eval).
Other tests: keyword calls, refusals (each rule once, none dispatches or adds a cache entry), cache sequences
(A -> B -> A per program-defining field, scalars a -> b -> a, absent -> present -> absent, separate -> shared ->
separate weight / bias, valid -> invalid -> valid), running stats accumulating over two calls, an output consumer.
The golden coverage cut is test_golden_cut.py. The oracle and the checks are aten_batch_norm_pm_support's (the golden
suite's torch reference and tolerances).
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

SOURCE_ENTRY = "ttnn.operations.aten_batch_norm:aten_batch_norm"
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
        if name.startswith("ttnn.operations.aten_batch_norm") or name.startswith("ttnn._ttnn.operations.generic"):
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
                raise AssertionError("native aten_batch_norm must not fall back to ttnn.generic_op")

            return raise_

        self.last_dispatches = 0
        with _patched_generic_op(forbid):
            return self.fn(*args, **kwargs)


_SESSION = {"calls": 0}


@pytest.fixture
def aten_batch_norm_op():
    mode, spec = _selection()
    module, fn = _resolve(spec)
    if mode == "native" and not getattr(fn, "is_cpp_operation", False):
        raise pytest.UsageError(f"native entry {spec} is not a registered C++ operation (is_cpp_operation unset)")
    entry = _Entry(mode, spec, module, fn)
    yield entry
    _SESSION["calls"] += entry.calls
    logger.info(
        f"aten_batch_norm acceptance: mode={mode} entry={spec} module={getattr(module, '__file__', module.__name__)} "
        f"calls={entry.calls} generic_dispatches={entry.generic_dispatches} session_calls={_SESSION['calls']}"
    )


# --------------------------------------------------------------------------- cases (written by the test writer)

import torch  # noqa: E402
from aten_batch_norm_pm_support import BF16, F32, Case, addresses, call, check, padded, prepare  # noqa: E402

from eval.golden_tests.aten_batch_norm.helpers import pytorch_aten_batch_norm, tolerance_for  # noqa: E402
from eval.metrics import compute_metrics_torch  # noqa: E402
from ttnn.operations._op_contract import UnsupportedAxisValue  # noqa: E402

L1 = ttnn.L1_MEMORY_CONFIG
DRAM = ttnn.DRAM_MEMORY_CONFIG


def _dispatched_once(op):
    # The op promises ONE device program per call: on the source that is exactly one ttnn.generic_op dispatch (the
    # native route makes none; its guard fails any).
    assert op.last_dispatches == (1 if op.mode == "source" else 0), f"{op.last_dispatches} generic_op dispatches"


def _fresh_cache(device):
    """A known, empty program cache with caching on."""
    device.clear_program_cache()
    device.enable_program_cache()
    assert device.num_program_cache_entries() == 0


# One case per planner regime and per supported value, reached through the public inputs. Shapes are chosen by the
# documented regime thresholds (op_design.md / op_requirements.md), with margins so the regime does not depend on the
# device's grid (<= 140 cores): eval multicasts the parameter rows when C <= 256 (bf16) and a core gets <= 48 tiles,
# else every core builds its own channel windows (2048 bf16 channels each); training splits a channel's tiles over
# cores when C is below the cores the work fills, else a core owns whole channels, kept resident in L1 when
# N * plane_tiles <= 128, else streamed twice. BatchNorm1d's (N, C) / (N, C, L) work in 32-channel blocks.
CASES = {
    # --- eval, channels outer (rank >= 4)
    "eval_outer_1core_both_pads": Case((2, 3, 5, 7), "eval", BF16, BF16),  # 6 tiles: one core
    "eval_outer_param_mcast": Case((2, 16, 40, 40), "eval", BF16, BF16),  # 128 tiles, few per core
    "eval_outer_windows_c300": Case((2, 300, 7, 7), "eval", BF16, BF16),  # C > 256: per-core windows, runs wrap n
    "eval_outer_many_blocks": Case((8, 112, 80, 80), "eval", BF16, BF16),  # 8064 tiles: > 48 per core, many blocks
    "eval_outer_c2100_windows": Case((1, 2100, 3, 3), "eval", BF16, BF16),  # C past one 2048-channel window
    "eval_outer_aligned": Case((1, 8, 64, 64), "eval", BF16, BF16),  # no tile padding
    "eval_outer_rank5": Case((2, 8, 3, 20, 24), "eval", BF16, BF16),  # (N, C, D, H, W)
    "eval_outer_rank6_f32": Case((1, 4, 2, 3, 10, 12), "eval", F32, F32),  # D = 6 over two dims
    "eval_outer_f32": Case((2, 24, 30, 40), "eval", F32, F32),
    "eval_outer_mixed": Case((2, 40, 17, 33), "eval", BF16, F32),  # bf16 x, float32 parameters
    "eval_outer_affine_none": Case((3, 20, 9, 11), "eval", BF16, BF16, "none"),
    "eval_outer_weight_only_f32": Case((2, 12, 33, 31), "eval", F32, F32, "weight"),
    "eval_outer_bias_only_mixed": Case((2, 12, 16, 50), "eval", BF16, F32, "bias"),
    "eval_outer_dead_channels": Case((8, 16, 20, 20), "eval", BF16, BF16, values="constant"),  # var 0 channels
    "eval_outer_small_var_eps": Case((4, 24, 14, 14), "eval", F32, F32, eps=1e-3, values="small_var"),
    "eval_outer_l1_in_l1_out": Case(
        (2, 16, 24, 24), "eval", BF16, BF16, memory_config=L1, x_memory_config=L1, param_memory_config=L1
    ),
    "eval_outer_l1_in_default_out": Case((2, 16, 24, 24), "eval", BF16, BF16, x_memory_config=L1),  # out: DRAM
    "eval_outer_explicit_dram_out": Case((2, 16, 24, 24), "eval", F32, F32, memory_config=DRAM),
    # --- eval, BatchNorm1d: (N, C) = channel_dim last, (N, C, L) = second_last
    "eval_last_1core": Case((5, 20), "eval", BF16, BF16),  # one tile
    "eval_last_mcast_blocks": Case((100, 200), "eval", BF16, BF16),  # 7 channel blocks, 4 tile rows
    "eval_last_many_blocks_mixed": Case((40, 300), "eval", BF16, F32),  # 10 blocks (> 8 per window)
    "eval_second_last_f32": Case((3, 40, 50), "eval", F32, F32),
    "eval_second_last_many_blocks": Case((2, 300, 70), "eval", BF16, BF16, "weight"),
    "eval_second_last_l1_out": Case((4, 64, 33), "eval", BF16, BF16, "bias", memory_config=L1),
    # --- train / train_no_stats, channels outer
    "train_outer_split_combine": Case((4, 16, 40, 40), "train", BF16, BF16),  # C = 16: a channel over cores
    "train_outer_split_f32": Case((3, 8, 28, 28), "train", F32, F32),
    "train_outer_resident_c144": Case((2, 144, 20, 20), "train", BF16, BF16),  # whole channels, 2 tiles each
    "train_outer_stream_c144": Case((2, 144, 270, 250), "train", BF16, BF16),  # whole channels, 144 tiles each
    "train_outer_mixed": Case((2, 40, 12, 12), "train", BF16, F32),
    "train_outer_weight_only_f32": Case((2, 6, 18, 18), "train", F32, F32, "weight", momentum=0.5),
    "train_outer_bias_only_c150": Case((2, 150, 6, 6), "train", BF16, BF16, "bias"),
    "train_outer_affine_none": Case((2, 10, 33, 8), "train", BF16, BF16, "none"),
    "train_outer_aligned": Case((2, 4, 32, 64), "train", BF16, BF16),
    "train_outer_dead_channels": Case((8, 16, 20, 20), "train", BF16, BF16, values="constant"),
    "train_outer_shifted_f32": Case((8, 16, 20, 20), "train", F32, F32, values="shifted"),  # cancellation
    "train_outer_l1_out": Case((2, 16, 24, 24), "train", BF16, BF16, memory_config=L1, param_memory_config=L1),
    "train_no_stats_instance_norm": Case((1, 160, 32, 48), "train_no_stats", BF16, "none", "none"),
    "train_no_stats_affine_f32": Case((2, 12, 9, 9), "train_no_stats", F32, F32),
    # --- train / train_no_stats, BatchNorm1d
    "train_last_small_n_f32": Case((6, 70), "train", F32, F32),  # n = 6: Bessel 6 / 5
    "train_last_tall_stream": Case((4500, 40), "train", BF16, BF16),  # 141 tile rows per block
    "train_last_no_stats_shifted_f32": Case((256, 32), "train_no_stats", F32, F32, values="shifted"),
    "train_second_last": Case((4, 33, 45), "train", BF16, BF16),
    "train_second_last_long_mixed": Case((3, 20, 1500), "train", BF16, F32),  # 141 tiles per block
    "train_second_last_no_params": Case((2, 40, 64), "train_no_stats", BF16, "none", "none"),
    # --- valid calls just inside the limits
    "limit_train_n2_rank2": Case((2, 24), "train", BF16, BF16),  # n = 2: Bessel 2
    "limit_train_n2_rank4_f32": Case((1, 24, 1, 2), "train", F32, F32),
    "limit_train_no_stats_n2": Case((2, 5, 1, 1), "train_no_stats", BF16, "none", "none"),
    "limit_eval_one_sample_rank2": Case((1, 24), "eval", BF16, BF16),  # eval needs no second value
    "limit_eval_one_value_rank4": Case((1, 24, 1, 1), "eval", BF16, BF16),
}


@pytest.mark.parametrize("case", list(CASES.values()), ids=list(CASES))
def test_call(case, aten_batch_norm_op, device):
    # A -> new A: a miss (one program) and then, with A's tensors still alive, a hit on new buffers and new data.
    # Each call is checked against its own reference, so a hit reading a stale address or value fails the comparison.
    op = aten_batch_norm_op
    _fresh_cache(device)
    first = prepare(case, device, seed=0)
    outs, added = call(op, device, first)
    _dispatched_once(op)
    assert added == 1, f"a first call must add exactly one program, added {added}"
    check(first, outs)

    second = prepare(case, device, seed=1)
    assert second.tensors["x"].buffer_address() != first.tensors["x"].buffer_address()
    outs2, added = call(op, device, second)
    _dispatched_once(op)
    assert added == 0, f"the same call on new buffers must hit the program cache, added {added}"
    check(second, outs2)
    assert not set(addresses(outs2)) & set(addresses(outs)), "a second call reused the live outputs of the first"
    check(first, outs)  # the first call's outputs are untouched by the second


def test_keyword_call(aten_batch_norm_op, device):
    # Every argument by its name (memory_config is keyword-only) gives the positional call's bits.
    op = aten_batch_norm_op
    prep = prepare(Case((2, 24, 18, 20), "eval", BF16, BF16, memory_config=L1), device)
    x, weight, bias, rm, rv, training, momentum, eps = prep.args()
    named = op(
        x=x,
        weight=weight,
        bias=bias,
        running_mean=rm,
        running_var=rv,
        training=training,
        momentum=momentum,
        eps=eps,
        memory_config=L1,
    )
    _dispatched_once(op)
    check(prep, named)
    positional = op(*prep.args(), memory_config=L1)
    for a, b in zip(named, positional):
        assert torch.equal(ttnn.to_torch(a), ttnn.to_torch(b))


def test_memory_config_is_keyword_only(aten_batch_norm_op, device, expect_error):
    op = aten_batch_norm_op
    prep = prepare(Case((2, 8, 4, 4), "eval", BF16, BF16), device)
    with expect_error(TypeError, "argument"):
        op(*prep.args(), L1)


# --------------------------------------------------------------------------- refusals

_C = 8
_X_SHAPE = (2, _C, 4, 4)


def _torch(shape, torch_dtype=torch.float32, seed=7):
    g = torch.Generator().manual_seed(seed)
    t = torch.rand(shape, generator=g) + 0.5  # positive: a valid variance wherever it lands
    return (t * 10).to(torch_dtype) if not torch_dtype.is_floating_point else t.to(torch_dtype)


def _dev(device, shape, dtype=BF16, layout=ttnn.TILE_LAYOUT, memory_config=None, torch_dtype=torch.float32):
    return ttnn.from_torch(
        _torch(shape, torch_dtype),
        dtype=dtype,
        layout=layout,
        device=device,
        memory_config=memory_config or DRAM,
    )


def _host(shape, dtype=BF16):
    return ttnn.from_torch(_torch(shape), dtype=dtype, layout=ttnn.TILE_LAYOUT)


def _params(device, dtype=BF16):
    return [_dev(device, (_C,), dtype) for _ in range(4)]


def _sharded_config():
    # x's tiles (2, 8, 32, 32) as 512 rows of 32: height-sharded over two L1 cores, 256 rows each.
    return ttnn.create_sharded_memory_config(
        (256, 32), ttnn.CoreGrid(y=1, x=2), ttnn.ShardStrategy.HEIGHT, use_height_and_width_as_shard_shape=True
    )


def _sharded_x(device):
    return _dev(device, _X_SHAPE, memory_config=_sharded_config())


def _call(x, w, b, rm, rv, training=False, **kwargs):
    return (x, w, b, rm, rv, training, 0.1, 1e-5), kwargs


# name -> (builder(device) -> (args, kwargs), exception type, fragment of the diagnostic). Each call breaks one rule.
REFUSALS = {
    "x_torch_tensor": (lambda d: _call(_torch(_X_SHAPE), *_params(d)), ValueError, "device"),
    "x_on_host": (lambda d: _call(_host(_X_SHAPE), *_params(d)), ValueError, "device"),
    "x_int32": (
        lambda d: _call(_dev(d, _X_SHAPE, ttnn.int32, torch_dtype=torch.int32), *_params(d)),
        ValueError,
        "dtype",
    ),
    "x_bfloat8_b": (lambda d: _call(_dev(d, _X_SHAPE, ttnn.bfloat8_b), *_params(d)), ValueError, "dtype"),
    "x_rank1": (lambda d: _call(_dev(d, (_C,)), *_params(d)), ValueError, "rank"),
    "x_zero_size_dim": (lambda d: _call(_dev(d, (2, _C, 0, 4)), *_params(d)), ValueError, "zero"),
    "x_sharded": (lambda d: _call(_sharded_x(d), *_params(d)), ValueError, "shard"),
    "memory_config_sharded": (
        lambda d: _call(_dev(d, _X_SHAPE), *_params(d), memory_config=_sharded_config()),
        ValueError,
        "shard",
    ),
    "weight_torch_tensor": (
        lambda d: _call(_dev(d, _X_SHAPE), _torch((_C,)), *_params(d)[1:]),
        ValueError,
        "weight",
    ),
    "bias_on_host": (
        lambda d: (lambda p: _call(_dev(d, _X_SHAPE), p[0], _host((_C,)), p[2], p[3]))(_params(d)),
        ValueError,
        "bias",
    ),
    "running_mean_row_major": (
        lambda d: (lambda p: _call(_dev(d, _X_SHAPE), p[0], p[1], _dev(d, (_C,), layout=ttnn.ROW_MAJOR_LAYOUT), p[3]))(
            _params(d)
        ),
        ValueError,
        "running_mean",
    ),
    "weight_c_minus_1": (
        lambda d: _call(_dev(d, _X_SHAPE), _dev(d, (_C - 1,)), *_params(d)[1:]),
        ValueError,
        "weight",
    ),
    "running_mean_c_plus_1": (
        lambda d: (lambda p: _call(_dev(d, _X_SHAPE), p[0], p[1], _dev(d, (_C + 1,)), p[3]))(_params(d)),
        ValueError,
        "running_mean",
    ),
    "running_var_shape_1c11": (
        lambda d: (lambda p: _call(_dev(d, _X_SHAPE), p[0], p[1], p[2], _dev(d, (1, _C, 1, 1))))(_params(d)),
        ValueError,
        "running_var",
    ),
    "bias_shape_1c": (
        lambda d: (lambda p: _call(_dev(d, _X_SHAPE), p[0], _dev(d, (1, _C)), p[2], p[3]))(_params(d)),
        ValueError,
        "bias",
    ),
    "running_var_int32": (
        lambda d: (
            lambda p: _call(_dev(d, _X_SHAPE), None, None, p[2], _dev(d, (_C,), ttnn.int32, torch_dtype=torch.int32))
        )(_params(d)),
        ValueError,
        "running_var",
    ),
    "params_of_two_dtypes": (
        lambda d: (lambda p, q: _call(_dev(d, _X_SHAPE), p[0], p[1], q[2], q[3]))(_params(d), _params(d, F32)),
        ValueError,
        "dtype",
    ),
    "f32_x_bf16_params": (lambda d: _call(_dev(d, _X_SHAPE, F32), *_params(d)), ValueError, "bfloat16"),
    "f32_x_bf16_weight_f32_stats": (
        lambda d: (lambda p, q: _call(_dev(d, _X_SHAPE, F32), p[0], None, q[2], q[3]))(_params(d), _params(d, F32)),
        ValueError,
        "dtype",
    ),
    "eval_without_running_stats": (
        lambda d: (lambda p: _call(_dev(d, _X_SHAPE), p[0], p[1], None, None))(_params(d)),
        ValueError,
        "running_mean",
    ),
    "eval_running_var_only": (
        lambda d: (lambda p: _call(_dev(d, _X_SHAPE), p[0], p[1], None, p[3]))(_params(d)),
        ValueError,
        "running_var",
    ),
    "train_running_mean_only": (
        lambda d: (lambda p: _call(_dev(d, _X_SHAPE), p[0], p[1], p[2], None, True))(_params(d)),
        ValueError,
        "running_var",
    ),
    "train_one_value_per_channel_rank2": (
        lambda d: _call(_dev(d, (1, _C)), *_params(d), training=True),
        ValueError,
        "per channel",
    ),
    "train_one_value_per_channel_rank4": (
        lambda d: _call(_dev(d, (1, _C, 1, 1)), None, None, None, None, training=True),
        ValueError,
        "per channel",
    ),
    # an axis value outside SUPPORTED (layout: TILE only) is a support refusal, not a malformed call
    "x_row_major": (
        lambda d: _call(_dev(d, _X_SHAPE, layout=ttnn.ROW_MAJOR_LAYOUT), *_params(d)),
        UnsupportedAxisValue,
        "layout",
    ),
}


@pytest.mark.parametrize("name", list(REFUSALS))
def test_refusal(name, aten_batch_norm_op, device, expect_error):
    build, error, fragment = REFUSALS[name]
    op = aten_batch_norm_op
    args, kwargs = build(device)
    before = device.num_program_cache_entries()
    with expect_error(error, fragment):
        op(*args, **kwargs)
    assert op.last_dispatches == 0, "a refused call must dispatch nothing"
    assert device.num_program_cache_entries() == before, "a refused call must add no program"


# --------------------------------------------------------------------------- cache sequences

_EVAL = Case((2, 16, 24, 24), "eval", BF16, BF16)
_TRAIN = Case((4, 16, 40, 40), "train", BF16, BF16)

# A -> B -> A: B changes one field. `None`: the field's effect on the cache is not part of the contract (the
# shape, the output placement), only that B is right and that returning to A reuses A's program.
SWITCHES = {
    "dtype": (_EVAL, _EVAL.but(dtype=F32, param_dtype=F32), 1),
    "param_dtype": (_EVAL, _EVAL.but(param_dtype=F32), 1),
    "mode_eval_train": (_EVAL, _EVAL.but(mode="train"), 1),
    "affine_weight_bias_none": (_EVAL, _EVAL.but(affine="none"), 1),  # absent -> present -> absent, reversed
    "affine_none_weight": (_EVAL.but(affine="none"), _EVAL.but(affine="weight"), 1),  # absent -> present -> absent
    "running_stats_absent_present": (_TRAIN.but(mode="train_no_stats"), _TRAIN, 1),
    "params_absent_present": (_TRAIN.but(mode="train_no_stats", param_dtype="none", affine="none"), _TRAIN, 1),
    "channel_dim_last_outer": (Case((64, 96), "eval", BF16, BF16), Case((2, 96, 8, 8), "eval", BF16, BF16), 1),
    "shape": (_EVAL, _EVAL.but(x_shape=(3, 16, 40, 24)), None),
    "out_dram_l1": (_EVAL, _EVAL.but(memory_config=L1), None),
    "train_out_dram_l1": (_TRAIN, _TRAIN.but(memory_config=L1), None),
}


@pytest.mark.parametrize("name", list(SWITCHES))
def test_cache_switch(name, aten_batch_norm_op, device):
    a, b, b_added = SWITCHES[name]
    op = aten_batch_norm_op
    _fresh_cache(device)
    first = prepare(a, device, seed=0)
    outs_a, added = call(op, device, first)
    assert added == 1
    check(first, outs_a)

    other = prepare(b, device, seed=1)
    outs_b, added = call(op, device, other)
    if b_added is not None:
        assert added == b_added, f"{name}: B is its own program variant, added {added}"
    check(other, outs_b)

    again = prepare(a, device, seed=2)
    outs_again, added = call(op, device, again)
    assert added == 0, f"{name}: returning to A must reuse A's program, added {added}"
    check(again, outs_again)
    _dispatched_once(op)


def test_cache_eps_follows_each_call(aten_batch_norm_op, device):
    # eps is a per-call value (a runtime argument): a -> b -> a hits, and every output follows its own eps.
    op = aten_batch_norm_op
    _fresh_cache(device)
    results = []
    for i, eps in enumerate((1e-5, 0.5, 1e-5, 1e-3)):
        prep = prepare(_EVAL.but(eps=eps), device, seed=0)  # same data: only eps changes the result
        outs, added = call(op, device, prep)
        assert added == (1 if i == 0 else 0), f"eps={eps}: added {added}"
        check(prep, outs)
        results.append(ttnn.to_torch(outs[0]))
    assert not torch.equal(results[0], results[1]), "eps 0.5 must change out"


def test_cache_momentum_follows_each_call(aten_batch_norm_op, device):
    # momentum only enters the running-stat update: 0.1 -> 1 (the new stats) -> 0 (the old) -> 0.1, all hits, with
    # fresh running stats each call.
    op = aten_batch_norm_op
    _fresh_cache(device)
    for i, momentum in enumerate((0.1, 1.0, 0.0, 0.1)):
        prep = prepare(_TRAIN.but(momentum=momentum), device, seed=i)
        outs, added = call(op, device, prep)
        assert added == (1 if i == 0 else 0), f"momentum={momentum}: added {added}"
        check(prep, outs)  # momentum 0: the stats keep their old values; 1: they become the batch's


def test_cache_shared_weight_bias(aten_batch_norm_op, device):
    # weight and bias may be one tensor (both read only): separate -> shared -> separate, then starting shared.
    op = aten_batch_norm_op

    def shared(case, seed):
        prep = prepare(case, device, seed=seed)
        x, w, _, rm, rv = prep.data
        prep.data = (x, w, w.clone(), rm, rv)
        prep.tensors["bias"] = prep.tensors["weight"]
        prep.inputs_before.pop("bias")
        return prep

    for case in (_EVAL, _TRAIN):
        _fresh_cache(device)
        steps = [prepare(case, device, seed=0), shared(case, 1), prepare(case, device, seed=2)]
        for i, prep in enumerate(steps):
            outs, added = call(op, device, prep)
            assert added == (1 if i == 0 else 0), f"{case.mode} step {i}: added {added}"
            check(prep, outs)
        _fresh_cache(device)
        for i, prep in enumerate([shared(case, 3), prepare(case, device, seed=4)]):
            outs, added = call(op, device, prep)
            assert added == (1 if i == 0 else 0), f"{case.mode} shared-first step {i}: added {added}"
            check(prep, outs)


def test_cache_invalid_between_valid(aten_batch_norm_op, device, expect_error):
    # A warmed program still rejects a malformed call of the same shape, and the next valid call hits.
    op = aten_batch_norm_op
    for case in (_EVAL, _TRAIN):
        _fresh_cache(device)
        prep = prepare(case, device, seed=0)
        outs, added = call(op, device, prep)
        assert added == 1
        check(prep, outs)

        bad = prepare(case, device, seed=1)
        args = list(bad.args())
        if case.mode == "eval":
            args[1] = _dev(device, (15,))  # a weight of C - 1 values
            what = "weight"
        else:
            args[4] = None  # running_mean without running_var
            what = "running_var"
        with expect_error(ValueError, what):
            op(*args)
        assert op.last_dispatches == 0
        assert device.num_program_cache_entries() == 1

        good = prepare(case, device, seed=2)
        outs, added = call(op, device, good)
        assert added == 0
        check(good, outs)


@pytest.mark.parametrize(
    "case",
    [_TRAIN, Case((6, 70), "train", F32, F32, momentum=0.3), Case((3, 20, 50), "train", BF16, F32)],
    ids=["outer_split", "last_f32", "second_last_mixed"],
)
def test_running_stats_accumulate(case, aten_batch_norm_op, device):
    # Two calls on the same tensors: the second (a hit) starts from the stats the first wrote in place.
    op = aten_batch_norm_op
    _fresh_cache(device)
    prep = prepare(case, device)
    stat_addresses = [prep.tensors[k].buffer_address() for k in ("running_mean", "running_var")]
    first_expected = prep.expected()
    outs1, added = call(op, device, prep)
    assert added == 1
    check(prep, outs1, expected=first_expected)

    x, w, b, _, _ = prep.data
    rm1, rv1 = first_expected[3], first_expected[4]
    second_expected = pytorch_aten_batch_norm(x, w, b, rm1, rv1, True, case.momentum, case.eps)
    outs2, added = call(op, device, prep)
    assert added == 0
    check(prep, outs2, expected=second_expected)
    assert [prep.tensors[k].buffer_address() for k in ("running_mean", "running_var")] == stat_addresses
    assert not set(addresses(outs1)) & set(addresses(outs2))


def test_output_consumer(aten_batch_norm_op, device):
    # out feeds the next op as it would in a model (BatchNorm -> ReLU), padding included.
    op = aten_batch_norm_op
    prep = prepare(Case((2, 24, 30, 30), "eval", BF16, BF16), device)
    outs = op(*prep.args())
    check(prep, outs)
    relu = ttnn.relu(outs[0])
    want = torch.relu(prep.expected()[0].to(torch.float64))
    tol = tolerance_for(BF16)
    metrics = compute_metrics_torch(ttnn.to_torch(relu).to(torch.float64), want, readback_dtype=torch.bfloat16)
    assert metrics.pcc >= tol.pcc and metrics.rms <= tol.rms, metrics
    assert not torch.isnan(padded(relu)).any(), "out's padding must be finite for its consumers"
