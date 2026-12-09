# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Pre-migration acceptance suite for ``ttnn.operations.aten_conv2d:aten_conv2d``.

Every test calls the operation through the ``aten_conv2d_op`` fixture. The same file runs before the port
(``source``: the Python ``ttnn.generic_op`` route) and after it (``native``: the registered C++ op that the
public path then aliases).

Contract under test (ttnn/ttnn/operations/aten_conv2d/aten_conv2d.py, op_requirements.md):
    aten_conv2d(x, weight, bias=None, *, stride=1, padding=0, dilation=1, groups=1, memory_config=None) -> ttnn.Tensor
    is torch.nn.functional.conv2d on NCHW tensors. x (N, C, H, W) TILE, DRAM interleaved, bfloat16 | float32, its tile
    padding garbage (never data); weight the Conv2dWeight of the public aten_conv2d_prepare_weight(weight, *, groups=1,
    kernel_size=None) (torch's [O, I/G, kh, kw] or its 2-D storage [O, I/G*kh*kw] with kernel_size, TILE DRAM); bias
    [O] TILE DRAM of x's dtype (row 0 of its tiles; the rest garbage) or None; stride / padding / dilation an int or an
    (h, w) pair. Returns a new (N, O, H_out, W_out) TILE tensor of x's dtype, DRAM interleaved, zeros in its tile
    padding, inputs untouched. One device program per call; a repeated signature reuses it (cache hit) with the
    current buffers and values. Errors: ValueError for a malformed call (what torch rejects; a wrong Python type may
    also surface as TypeError from a binding), NotImplementedError (UnsupportedAxisValue) for a well-formed call outside
    SUPPORTED or a placement other than TILE / DRAM interleaved. Accuracy: eval/metrics.py DEFAULT_TOLERANCES (bfloat16
    PCC >= 0.995 / relative RMS <= 0.04, float32 0.999 / 0.01) against torch on the CPU. The golden coverage cut is in
    test_golden_cut.py; the shared helpers in conv2d_support.py.

Route selection (test-only, read at test setup):
    TT_PRE_MIGRATION_MODE   ``source`` (default) | ``native``
    TT_PRE_MIGRATION_ENTRY  ``module.path:callable``. Source mode accepts only the declared source entry.
                            Native mode requires it, requires a different entry *string* (the op's
                            registered name) and a registered C++ op (``is_cpp_operation``).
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

SOURCE_ENTRY = "ttnn.operations.aten_conv2d:aten_conv2d"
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
        if name.startswith("ttnn.operations.aten_conv2d") or name.startswith("ttnn._ttnn.operations.generic"):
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
                raise AssertionError("native aten_conv2d must not fall back to ttnn.generic_op")

            return raise_

        self.last_dispatches = 0
        with _patched_generic_op(forbid):
            return self.fn(*args, **kwargs)


_SESSION = {"calls": 0}


@pytest.fixture
def aten_conv2d_op():
    mode, spec = _selection()
    module, fn = _resolve(spec)
    if mode == "native" and not getattr(fn, "is_cpp_operation", False):
        raise pytest.UsageError(f"native entry {spec} is not a registered C++ operation (is_cpp_operation unset)")
    entry = _Entry(mode, spec, module, fn)
    yield entry
    _SESSION["calls"] += entry.calls
    logger.info(
        f"aten_conv2d acceptance: mode={mode} entry={spec} module={getattr(module, '__file__', module.__name__)} "
        f"calls={entry.calls} generic_dispatches={entry.generic_dispatches} session_calls={_SESSION['calls']}"
    )


# --------------------------------------------------------------------------- cases (written by the test writer)

import functools  # noqa: E402

import torch  # noqa: E402

from tests.ttnn.unit_tests.operations.aten_conv2d.pre_migration import conv2d_support as cs  # noqa: E402

BF16, F32 = ttnn.bfloat16, ttnn.float32
TYPE_ERRORS = (ValueError, TypeError)  # a wrong Python type: the source's ValueError, or a binding's TypeError


def _t(device, shape, dtype=BF16, seed=0, **kwargs):
    return cs.to_device(cs.make(shape, seed, dtype), device, **kwargs)


def _host(shape, dtype=BF16, seed=0):
    """A TILE tensor on the host (not on the device)."""
    return ttnn.from_torch(cs.make(shape, seed, dtype), dtype=dtype, layout=ttnn.TILE_LAYOUT)


def _refused_without_dispatch(op):
    if op.mode == "source":
        assert op.last_dispatches == 0, "a refused call dispatched a program"


# ----------------------------------------------------------------- planner branches, one representative each
#
# Reached through the public inputs only (op_design.md names the branches): the NCHW entry converts x to NHWC tiles,
# runs the windowed core and converts back, in one program. Shapes sit on the branch thresholds: 1x1 (no window
# overlap), 3x3 windows, stride 2, dense vs sparse (Refinement 7) dilated windows, the channel-chunked window of a
# 2048-channel ASPP conv, grouped / depthwise bands, channel counts below one tile (narrow K or N), planes that are
# not tile multiples, small planes with wide channels (the partial-grid multicast plans of Refinement 6), the one-row
# window / lean-L1 fallback of a 1280-channel stride-2 conv, and float32 (the matrix unit, K = 2880).

BRANCHES = [
    # x_shape, w_shape, bias, stride, padding, dilation, groups, dtype
    pytest.param((1, 64, 32, 32), (64, 64, 1, 1), False, 1, 0, 1, 1, BF16, id="pointwise_aligned_nobias"),
    pytest.param((1, 96, 45, 77), (40, 96, 1, 1), True, 2, 0, 1, 1, BF16, id="pointwise_s2_nonaligned"),
    pytest.param((1, 64, 64, 64), (64, 64, 3, 3), True, 1, 1, 1, 1, BF16, id="win3x3_p1"),
    pytest.param((2, 64, 64, 64), (128, 64, 3, 3), True, 2, 1, 1, 1, BF16, id="win3x3_s2_batch2"),
    pytest.param((1, 64, 40, 40), (64, 64, 3, 3), True, 1, 2, 2, 1, BF16, id="dilated2_dense_window"),
    pytest.param((1, 512, 32, 64), (512, 512, 3, 3), False, 1, 8, 8, 1, BF16, id="dilated8_sparse_window_rows"),
    pytest.param((1, 2048, 32, 64), (256, 2048, 3, 3), True, 1, 12, 12, 1, BF16, id="dilated12_chunked_window"),
    pytest.param((2, 64, 33, 47), (64, 32, 3, 5), True, (1, 2), (1, 2), (2, 1), 2, BF16, id="grouped2_asymmetric"),
    pytest.param((1, 64, 32, 32), (64, 1, 3, 3), True, 1, 1, 1, 64, BF16, id="depthwise"),
    pytest.param((1, 4, 64, 64), (64, 4, 3, 3), True, 1, 1, 1, 1, BF16, id="narrow_cin"),
    pytest.param((1, 128, 64, 64), (3, 128, 3, 3), True, 1, 1, 1, 1, BF16, id="narrow_cout"),
    pytest.param((1, 8, 20, 30), (16, 8, 3, 7), False, 1, 0, 1, 1, BF16, id="wide_kernel_no_padding"),
    pytest.param((1, 512, 14, 14), (512, 512, 3, 3), True, 1, 1, 1, 1, BF16, id="small_plane_wide_channels"),
    pytest.param((1, 512, 14, 14), (256, 512, 1, 1), False, 1, 0, 1, 1, BF16, id="small_plane_pointwise"),
    pytest.param((1, 1280, 16, 16), (1280, 1280, 3, 3), True, 2, 1, 1, 1, BF16, id="large_k_s2_window_fallback"),
    pytest.param((1, 32, 24, 40), (48, 32, 3, 3), True, 1, 1, 1, 1, F32, id="f32_window"),
    pytest.param((1, 320, 16, 16), (64, 320, 3, 3), True, 1, 1, 1, 1, F32, id="f32_k2880"),
    pytest.param((1, 16, 33, 33), (32, 8, 3, 3), False, 2, 1, 1, 2, F32, id="f32_grouped_s2_nonaligned"),
    pytest.param((1, 64, 32, 32), (64, 64, 1, 1), True, 1, 0, 1, 1, F32, id="f32_pointwise"),
]


@pytest.mark.parametrize(("x_shape", "w_shape", "bias", "stride", "padding", "dilation", "groups", "dtype"), BRANCHES)
def test_planner_branch(aten_conv2d_op, device, x_shape, w_shape, bias, stride, padding, dilation, groups, dtype):
    c = cs.Call(
        device,
        x_shape,
        w_shape,
        dtype=dtype,
        bias=bias,
        stride=stride,
        padding=padding,
        dilation=dilation,
        groups=groups,
    )
    out = c.run(aten_conv2d_op)
    cs.assert_one_program(aten_conv2d_op)
    cs.check_output(out, c.expected, dtype, device=device)


# ----------------------------------------------------------------- API: defaults, keywords, argument forms


def test_defaults_and_keywords(aten_conv2d_op, device):
    # Omitted arguments are torch's defaults (stride 1, padding 0, dilation 1, groups 1, no bias) and a DRAM interleaved
    # output; the bias is positional or keyword.
    op = aten_conv2d_op
    c = cs.Call(device, (1, 32, 20, 24), (32, 32, 3, 3), bias=False)
    plain = cs.check_output(op(c.tx, c.weight), c.expected, BF16, device=device, what="defaults")
    cs.assert_one_program(op)
    explicit = op(c.tx, c.weight, None, stride=1, padding=0, dilation=1, groups=1, memory_config=None)
    explicit = cs.check_output(explicit, c.expected, BF16, device=device, what="explicit defaults")
    keyword = cs.check_output(op(c.tx, c.weight, bias=None), c.expected, BF16, device=device, what="bias=None")
    assert cs.same_bits(plain, explicit) and cs.same_bits(plain, keyword)

    b = cs.Call(device, (1, 32, 20, 24), (32, 32, 3, 3), weight=(c.w, c.weight), seed=5)
    positional = cs.check_output(op(b.tx, b.weight, b.tb), b.expected, BF16, device=device, what="positional bias")
    keyword = cs.check_output(op(b.tx, b.weight, bias=b.tb), b.expected, BF16, device=device, what="keyword bias")
    assert cs.same_bits(positional, keyword)


def test_int_and_pair_arguments_agree(aten_conv2d_op, device):
    # stride / padding / dilation: an int is (v, v); a tuple and a list of two are the same pair.
    c = cs.Call(device, (1, 32, 37, 29), (32, 32, 3, 3), stride=2, padding=1, dilation=2)
    forms = [
        dict(stride=2, padding=1, dilation=2),
        dict(stride=(2, 2), padding=(1, 1), dilation=(2, 2)),
        dict(stride=[2, 2], padding=[1, 1], dilation=[2, 2]),
    ]
    outs = [
        cs.check_output(aten_conv2d_op(c.tx, c.weight, c.tb, **f), c.expected, BF16, device=device, what=str(f))
        for f in forms
    ]
    assert all(cs.same_bits(outs[0], o) for o in outs[1:])


# ----------------------------------------------------------------- output and memory effects


def test_output_is_new_and_inputs_untouched(aten_conv2d_op, device):
    c = cs.Call(device, (2, 40, 45, 77), (24, 40, 3, 3), padding=1)
    x_before, b_before = cs.host_padded(c.tx), cs.host_padded(c.tb)
    first = c.run(aten_conv2d_op)
    second = c.run(aten_conv2d_op)
    addresses = {c.tx.buffer_address(), c.tb.buffer_address(), first.buffer_address(), second.buffer_address()}
    assert len(addresses) == 4, "the output must be a new buffer of its own on every call"
    assert cs.same_bits(cs.host_padded(c.tx), x_before), "x (its tile padding included) changed"
    assert cs.same_bits(cs.host_padded(c.tb), b_before), "the bias changed"
    a = cs.check_output(first, c.expected, BF16, device=device, what="first")
    b = cs.check_output(second, c.expected, BF16, device=device, what="second")
    assert cs.same_bits(a, b), "two identical calls differ"


def test_nan_padding_is_never_data(aten_conv2d_op, device):
    # The tile padding of x, of the caller's weight and of the [O] bias (rows 1..31, columns past O) is garbage: NaN
    # there must give the bits zeros there give.
    shape = ((1, 40, 45, 77), (24, 40, 3, 3))
    poisoned = cs.Call(device, *shape, padding=1, seed=3)
    clean = cs.Call(device, *shape, padding=1, seed=3, pad=0.0)
    p = cs.check_output(poisoned.run(aten_conv2d_op), poisoned.expected, BF16, device=device, what="NaN padding")
    z = cs.check_output(clean.run(aten_conv2d_op), clean.expected, BF16, device=device, what="zero padding")
    assert cs.same_bits(p, z)


def test_output_over_junk_dram_is_deterministic(aten_conv2d_op, device):
    # The output's tile padding is written as zeros, not left as whatever the DRAM held, and identical calls give
    # identical bits (Refinements 6 / 7: a race or a stale read showed up as call-to-call differences). The junk is
    # freed right before each call, so the call's output and scratch likely land on it.
    c = cs.Call(device, (1, 256, 14, 14), (256, 256, 3, 3), padding=1)
    outs = []
    for i, junk_value in enumerate((float("nan"), -3.0e38, float("nan"))):
        junk = [cs.to_device(torch.full((1, 256, 32, 32), junk_value, dtype=torch.bfloat16), device) for _ in range(6)]
        for j in junk:
            ttnn.deallocate(j)
        outs.append(cs.check_output(c.run(aten_conv2d_op), c.expected, BF16, device=device, what=f"call {i}"))
    assert all(cs.same_bits(outs[0], o) for o in outs[1:]), "identical calls differ"


def test_output_feeds_the_next_conv(aten_conv2d_op, device):
    # The output is a valid input: NCHW TILE, DRAM interleaved, zeros in its tile padding.
    first = cs.Call(device, (1, 16, 30, 30), (32, 16, 3, 3), padding=1)
    y = first.run(aten_conv2d_op)
    y_host = cs.check_output(y, first.expected, BF16, device=device, what="first conv")
    w2 = cs.make_weight((8, 32, 3, 3), 11, BF16)
    b2 = cs.make((8,), 12, BF16)
    z = aten_conv2d_op(y, cs.prepared(device, w2), cs.to_device(b2, device), stride=2, padding=1)
    cs.check_output(z, cs.reference(y_host, w2, b2, stride=2, padding=1), BF16, device=device, what="second conv")


# ----------------------------------------------------------------- the prepared weight


def test_prepare_weight_forms_agree(aten_conv2d_op, device):
    # One weight, three preparations: torch's 4-D form, the 4-D form with a matching kernel_size, and its 2-D row-major
    # storage [O, I/G*kh*kw] with kernel_size; grouped and non-square. Then a square kernel with an int kernel_size.
    w = cs.make_weight((48, 16, 3, 5), 1, BF16)
    src = cs.to_device(w, device)
    weights = {
        "4d": cs.prepared(device, w, groups=2),
        "4d_kernel_size": cs.prepare_weight(src, groups=2, kernel_size=(3, 5)),
        "2d": cs.prepared(device, w, groups=2, form="2d"),
    }
    c = cs.Call(device, (1, 32, 24, 40), (48, 16, 3, 5), padding=(1, 2), groups=2, weight=(w, weights["4d"]))
    outs = []
    for name, weight in weights.items():
        assert tuple(weight.shape) == (48, 16, 3, 5), name
        assert (weight.out_channels, weight.in_channels_per_group, tuple(weight.kernel_size)) == (48, 16, (3, 5)), name
        assert weight.groups == 2 and weight.dtype == BF16, name
        out = aten_conv2d_op(c.tx, weight, c.tb, **c.kwargs)
        outs.append(cs.check_output(out, c.expected, BF16, device=device, what=name))
    assert all(cs.same_bits(outs[0], o) for o in outs[1:])

    w3 = cs.make_weight((32, 24, 3, 3), 2, BF16)
    flat = cs.to_device(w3.reshape(32, -1).contiguous(), device)
    sq = cs.Call(device, (1, 24, 16, 16), (32, 24, 3, 3), padding=1, weight=(w3, cs.prepared(device, w3)))
    a = cs.check_output(sq.run(aten_conv2d_op), sq.expected, BF16, device=device, what="square 4-D")
    b = aten_conv2d_op(sq.tx, cs.prepare_weight(flat, kernel_size=3), sq.tb, **sq.kwargs)
    assert cs.same_bits(a, cs.check_output(b, sq.expected, BF16, device=device, what="square 2-D, int kernel_size"))


def test_prepared_weight_outlives_its_source(aten_conv2d_op, device):
    # Preparation leaves the caller's weight untouched, and the prepared weight stands alone once the caller frees it.
    w = cs.make_weight((32, 24, 3, 3), 1, BF16)
    src = cs.to_device(w, device)
    before = cs.host_padded(src)
    weight = cs.prepare_weight(src)
    assert cs.same_bits(cs.host_padded(src), before), "preparation changed the caller's weight"
    ttnn.deallocate(src)
    c = cs.Call(device, (1, 24, 30, 30), (32, 24, 3, 3), padding=1, weight=(w, weight))
    cs.check_output(c.run(aten_conv2d_op), c.expected, BF16, device=device)


def test_one_weight_serves_many_call_sites(aten_conv2d_op, device):
    # One prepared weight, whatever x's N / H / W and the stride / padding / dilation (the golden suite's
    # test_prepared_weight_reused_across_call_sites).
    w = cs.make_weight((32, 16, 3, 3), 1, BF16)
    weight = cs.prepared(device, w)
    sites = [
        ((1, 16, 32, 32), dict(stride=1, padding=1)),
        ((2, 16, 45, 30), dict(stride=2, padding=0)),
        ((1, 16, 17, 64), dict(stride=(1, 2), padding=(2, 1), dilation=2)),
    ]
    for i, (x_shape, kwargs) in enumerate(sites):
        c = cs.Call(device, x_shape, (32, 16, 3, 3), weight=(w, weight), seed=10 * i, **kwargs)
        cs.check_output(c.run(aten_conv2d_op), c.expected, BF16, device=device, what=f"site {i}")


def test_float32_exact_mode_knob(aten_conv2d_op, device, monkeypatch):
    # TT_CONV2D_FP32_SFPU=1 is the documented opt-in exact-float32 mode (module docstring, Refinement 4): it may change
    # the program, never the contract (same output, same float32 tolerance). Then back to the default mode.
    c = cs.Call(device, (1, 32, 16, 16), (32, 32, 3, 3), dtype=F32, padding=1)
    monkeypatch.setenv("TT_CONV2D_FP32_SFPU", "1")
    cs.check_output(c.run(aten_conv2d_op), c.expected, F32, device=device, what="TT_CONV2D_FP32_SFPU=1")
    monkeypatch.delenv("TT_CONV2D_FP32_SFPU")
    cs.check_output(c.run(aten_conv2d_op), c.expected, F32, device=device, what="default float32 mode")


# ----------------------------------------------------------------- program cache sequences
#
# Per-call runtime state: buffer addresses (x, the prepared weight, the bias, the output and any scratch) and tensor
# values. Program-defining: everything the plan is solved from, i.e. x's shape and dtype, the weight's shape / groups,
# the bias's presence, stride / padding / dilation (the source keys its plan on exactly these and builds one program
# per plan). A refused call builds no program. Counts are taken around the operation call only.


def test_cache_hit_with_fresh_buffers_and_values(aten_conv2d_op, device):
    # A -> new A -> new A, every input alive at once (distinct buffers, distinct values, distinct prepared weights),
    # then the first inputs again: one miss, then hits that read the current inputs and write the current output.
    calls = [cs.Call(device, (1, 64, 45, 77), (64, 64, 3, 3), padding=1, seed=100 * i) for i in range(3)]
    outs, deltas = [], []
    for c in calls:
        out, delta = cs.cache_delta(device, lambda: c.run(aten_conv2d_op))
        outs.append(out)
        deltas.append(delta)
    assert deltas == [1, 0, 0], f"program-cache entries added per call: {deltas}"
    for name, buffers in (("x", [c.tx for c in calls]), ("bias", [c.tb for c in calls]), ("output", outs)):
        assert len({t.buffer_address() for t in buffers}) == 3, f"{name} buffers are not distinct"
    got = [
        cs.check_output(o, c.expected, BF16, device=device, what=f"call {i}")
        for i, (o, c) in enumerate(zip(outs, calls))
    ]
    again, delta = cs.cache_delta(device, lambda: calls[0].run(aten_conv2d_op))
    assert delta == 0
    assert cs.same_bits(cs.check_output(again, calls[0].expected, BF16, device=device, what="repeat"), got[0])


FIELD_CHANGES = [
    # (A, B): (x_shape, w_shape, dtype, kwargs); A -> B -> A -> B
    pytest.param(
        ((1, 32, 32, 32), (32, 32, 3, 3), BF16, dict(padding=1)),
        ((1, 32, 32, 32), (32, 32, 3, 3), BF16, dict(padding=1, stride=2)),
        id="stride",
    ),
    pytest.param(
        ((1, 32, 32, 32), (32, 32, 3, 3), BF16, dict(padding=1)),
        ((1, 32, 32, 32), (32, 32, 3, 3), BF16, dict(padding=0)),
        id="padding",
    ),
    pytest.param(
        ((1, 32, 32, 32), (32, 32, 3, 3), BF16, dict(padding=2)),
        ((1, 32, 32, 32), (32, 32, 3, 3), BF16, dict(padding=2, dilation=2)),
        id="dilation",
    ),
    pytest.param(
        ((1, 32, 32, 32), (32, 32, 3, 3), BF16, dict(padding=1)),
        ((1, 32, 24, 40), (32, 32, 3, 3), BF16, dict(padding=1)),
        id="spatial",
    ),
    pytest.param(
        ((1, 32, 32, 32), (32, 32, 3, 3), BF16, dict(padding=1)),
        ((2, 32, 32, 32), (32, 32, 3, 3), BF16, dict(padding=1)),
        id="batch",
    ),
    pytest.param(
        ((1, 32, 32, 32), (32, 32, 3, 3), BF16, dict(padding=1)),
        ((1, 32, 32, 32), (48, 32, 3, 3), BF16, dict(padding=1)),
        id="out_channels",
    ),
    pytest.param(
        ((1, 32, 32, 32), (32, 32, 3, 3), BF16, dict(padding=1)),
        ((1, 32, 32, 32), (32, 32, 1, 1), BF16, dict(padding=1)),
        id="kernel",
    ),
    pytest.param(
        ((1, 32, 32, 32), (32, 32, 3, 3), BF16, dict(padding=1)),
        ((1, 32, 32, 32), (32, 32, 3, 3), F32, dict(padding=1)),
        id="dtype",
    ),
]


@pytest.mark.parametrize(("a", "b"), FIELD_CHANGES)
def test_cache_program_defining_field(aten_conv2d_op, device, a, b):
    # A -> B -> A -> B: one miss per new value of the field, then hits; every call follows its own (fresh) x and bias.
    # A weight is prepared once per (shape, dtype) and shared, as torch-tt shares it.
    weights = {}
    deltas = []
    for i, (x_shape, w_shape, dtype, kwargs) in enumerate((a, b, a, b)):
        if (w_shape, dtype) not in weights:
            w = cs.make_weight(w_shape, 7, dtype)
            weights[(w_shape, dtype)] = (w, cs.prepared(device, w))
        c = cs.Call(device, x_shape, w_shape, dtype=dtype, weight=weights[(w_shape, dtype)], seed=10 * i, **kwargs)
        out, delta = cs.cache_delta(device, lambda: c.run(aten_conv2d_op))
        deltas.append(delta)
        cs.check_output(out, c.expected, dtype, device=device, what=f"call {i}")
    assert deltas == [1, 1, 0, 0], f"program-cache entries added per call: {deltas}"


def test_cache_bias_absent_present(aten_conv2d_op, device):
    # absent -> present -> absent -> present (new values, new buffer): the bias's presence picks the program; its
    # buffer and values are per call. O = 40: the bias's tiles hold garbage past column 40.
    w = cs.make_weight((40, 32, 3, 3), 1, BF16)
    weight = cs.prepared(device, w)
    deltas = []
    for i, has_bias in enumerate((False, True, False, True)):
        c = cs.Call(device, (1, 32, 40, 40), (40, 32, 3, 3), bias=has_bias, padding=1, weight=(w, weight), seed=10 * i)
        out, delta = cs.cache_delta(device, lambda: c.run(aten_conv2d_op))
        deltas.append(delta)
        cs.check_output(out, c.expected, BF16, device=device, what=f"call {i} (bias={has_bias})")
    assert deltas == [1, 1, 0, 0], f"program-cache entries added per call: {deltas}"


def test_cache_memory_config_spellings(aten_conv2d_op, device):
    # memory_config=None and an explicit DRAM interleaved config are the same output placement; going back to None is
    # a hit. (Whether the explicit spelling shares None's program is the implementation's choice.)
    c = cs.Call(device, (1, 32, 24, 40), (32, 32, 3, 3), padding=1)
    outs, deltas = [], []
    for mc in (None, ttnn.DRAM_MEMORY_CONFIG, None):
        out, delta = cs.cache_delta(device, lambda: c.run(aten_conv2d_op, memory_config=mc))
        deltas.append(delta)
        outs.append(cs.check_output(out, c.expected, BF16, device=device, what=f"memory_config={mc}"))
    assert deltas[0] == 1 and deltas[1] <= 1 and deltas[2] == 0, f"program-cache entries added per call: {deltas}"
    assert all(cs.same_bits(outs[0], o) for o in outs[1:])


def test_cache_hit_after_the_weight_is_replaced(aten_conv2d_op, device):
    # A prepared weight freed and a new one prepared (it may take the freed buffer): the hit reads the new weight.
    first = cs.Call(device, (1, 32, 32, 32), (32, 32, 3, 3), padding=1, seed=1)
    out, delta = cs.cache_delta(device, lambda: first.run(aten_conv2d_op))
    assert delta == 1
    cs.check_output(out, first.expected, BF16, device=device, what="first weight")
    first.weight.deallocate()
    w2 = cs.make_weight((32, 32, 3, 3), 50, BF16)
    second = cs.Call(device, (1, 32, 32, 32), (32, 32, 3, 3), padding=1, seed=60, weight=(w2, cs.prepared(device, w2)))
    out, delta = cs.cache_delta(device, lambda: second.run(aten_conv2d_op))
    assert delta == 0
    cs.check_output(out, second.expected, BF16, device=device, what="second weight")


def test_cache_refusals_between_valid_calls(aten_conv2d_op, device, expect_error):
    # valid -> invalid -> valid: a warmed signature still refuses what is malformed or unsupported, including a call of
    # the very same signature whose prepared weight was freed (the cached path), builds no program for a refusal, and
    # the next valid call is a hit with correct values.
    op = aten_conv2d_op
    a = cs.Call(device, (1, 32, 32, 32), (32, 32, 3, 3), padding=1, seed=1)
    out, delta = cs.cache_delta(device, lambda: a.run(op))
    assert delta == 1
    cs.check_output(out, a.expected, BF16, device=device, what="warm-up")
    bad_x = _t(device, (1, 24, 32, 32), seed=2)  # 24 channels for a 32-channel weight
    dead = cs.Call(device, (1, 32, 32, 32), (32, 32, 3, 3), padding=1, seed=3)  # a's signature
    dead.weight.deallocate()
    nxt = cs.Call(device, (1, 32, 32, 32), (32, 32, 3, 3), padding=1, seed=4, weight=(a.w, a.weight))
    before = device.num_program_cache_entries()
    with expect_error(ValueError, r"(?i)channels"):
        op(bad_x, a.weight, a.tb, **a.kwargs)
    _refused_without_dispatch(op)
    with expect_error(NotImplementedError, r"(?i)memory_config|DRAM"):
        a.run(op, memory_config=ttnn.L1_MEMORY_CONFIG)
    _refused_without_dispatch(op)
    with expect_error(ValueError, r"(?i)dealloc"):
        dead.run(op)
    _refused_without_dispatch(op)
    assert device.num_program_cache_entries() == before, "a refused call built a program"
    out, delta = cs.cache_delta(device, lambda: nxt.run(op))
    assert delta == 0
    cs.check_output(out, nxt.expected, BF16, device=device, what="after the refusals")


# ----------------------------------------------------------------- refusals of aten_conv2d


class _Base:
    """A valid call (x (1, 8, 16, 16), a prepared (16, 8, 3, 3) weight, a [16] bias) whose fields the refusal cases
    break one at a time; each part is built on first use."""

    def __init__(self, device):
        self.device = device

    @functools.cached_property
    def x(self):
        return _t(self.device, (1, 8, 16, 16))

    @functools.cached_property
    def weight(self):
        return cs.prepared(self.device, cs.make_weight((16, 8, 3, 3), 1, BF16))

    @functools.cached_property
    def bias(self):
        return _t(self.device, (16,), seed=2)

    @functools.cached_property
    def raw_weight(self):
        return _t(self.device, (16, 8, 3, 3), seed=1)

    @functools.cached_property
    def dead_weight(self):
        weight = cs.prepared(self.device, cs.make_weight((16, 8, 3, 3), 1, BF16))
        weight.deallocate()
        return weight


def _call(x=None, weight=None, bias=None, **kwargs):
    """A builder (device, base) -> (args, kwargs) that swaps the given parts of the base call."""

    def build(device, base):
        return (
            (
                base.x if x is None else x(device),
                base.weight if weight is None else weight(base),
                base.bias if bias is None else bias(device),
            ),
            kwargs,
        )

    return build


MALFORMED = [
    # error, message regex, builder
    pytest.param(
        TYPE_ERRORS, r"(?i)tensor|incompatible", _call(x=lambda d: cs.make((1, 8, 16, 16), 0, BF16)), id="x_torch"
    ),
    pytest.param(ValueError, r"(?i)device", _call(x=lambda d: _host((1, 8, 16, 16))), id="x_on_host"),
    pytest.param(ValueError, r"(?i)4-?D|rank|dim", _call(x=lambda d: _t(d, (8, 16, 16))), id="x_3d"),
    pytest.param(ValueError, r"(?i)zero|empty", _call(x=lambda d: _t(d, (0, 8, 16, 16))), id="x_zero_batch"),
    pytest.param(
        TYPE_ERRORS, r"(?i)prepare|Conv2dWeight|incompatible", _call(weight=lambda b: b.raw_weight), id="weight_raw"
    ),
    pytest.param(ValueError, r"(?i)dealloc", _call(weight=lambda b: b.dead_weight), id="weight_deallocated"),
    pytest.param(ValueError, r"(?i)groups", _call(groups=2), id="groups_mismatch"),
    pytest.param(TYPE_ERRORS, r"(?i)groups|incompatible", _call(groups=1.0), id="groups_float"),
    pytest.param(ValueError, r"(?i)stride", _call(stride=0), id="stride_zero"),
    pytest.param(ValueError, r"(?i)stride", _call(stride=(1, 0)), id="stride_pair_zero"),
    pytest.param(TYPE_ERRORS, r"(?i)stride|incompatible", _call(stride=(1, 1, 1)), id="stride_triple"),
    pytest.param(TYPE_ERRORS, r"(?i)stride|incompatible", _call(stride=1.5), id="stride_float"),
    pytest.param(ValueError, r"(?i)dilation", _call(dilation=0), id="dilation_zero"),
    pytest.param(ValueError, r"(?i)padding", _call(padding=-1), id="padding_negative"),
    pytest.param(ValueError, r"(?i)padding", _call(padding=(0, -1)), id="padding_pair_negative"),
    pytest.param(ValueError, r"(?i)channels", _call(x=lambda d: _t(d, (1, 12, 16, 16))), id="channel_mismatch"),
    pytest.param(
        ValueError, r"(?i)output size|too small", _call(x=lambda d: _t(d, (1, 8, 2, 2))), id="output_too_small"
    ),
    pytest.param(
        ValueError,
        r"(?i)output size|too small",
        _call(x=lambda d: _t(d, (1, 8, 4, 4)), dilation=2),
        id="dilated_too_small",
    ),
    pytest.param(ValueError, r"(?i)type", _call(x=lambda d: _t(d, (1, 8, 16, 16), F32)), id="x_weight_dtype_mismatch"),
    pytest.param(ValueError, r"(?i)bias", _call(bias=lambda d: _t(d, (17,))), id="bias_wrong_length"),
    pytest.param(ValueError, r"(?i)bias", _call(bias=lambda d: _t(d, (1, 16))), id="bias_2d"),
    pytest.param(ValueError, r"(?i)type", _call(bias=lambda d: _t(d, (16,), F32)), id="bias_dtype_mismatch"),
    pytest.param(
        TYPE_ERRORS, r"(?i)bias|tensor|incompatible", _call(bias=lambda d: cs.make((16,), 2, BF16)), id="bias_torch"
    ),
    pytest.param(ValueError, r"(?i)device", _call(bias=lambda d: _host((16,))), id="bias_on_host"),
]


@pytest.mark.parametrize(("error", "message", "build"), MALFORMED)
def test_refuses_malformed_call(aten_conv2d_op, device, expect_error, error, message, build):
    args, kwargs = build(device, _Base(device))
    with expect_error(error, message):
        aten_conv2d_op(*args, **kwargs)
    _refused_without_dispatch(aten_conv2d_op)


UNSUPPORTED = [
    # message regex, builder: well-formed calls outside SUPPORTED / the TILE, DRAM interleaved placement
    pytest.param(
        r"(?i)layout|TILE", _call(x=lambda d: _t(d, (1, 8, 16, 16), layout=ttnn.ROW_MAJOR_LAYOUT)), id="x_row_major"
    ),
    pytest.param(
        r"(?i)DRAM|interleaved",
        _call(x=lambda d: _t(d, (1, 8, 16, 16), memory_config=ttnn.L1_MEMORY_CONFIG)),
        id="x_in_l1",
    ),
    pytest.param(r"(?i)bias", _call(bias=lambda d: _t(d, (16,), layout=ttnn.ROW_MAJOR_LAYOUT)), id="bias_row_major"),
    pytest.param(r"(?i)bias", _call(bias=lambda d: _t(d, (16,), memory_config=ttnn.L1_MEMORY_CONFIG)), id="bias_in_l1"),
    pytest.param(r"(?i)memory_config|DRAM", _call(memory_config=ttnn.L1_MEMORY_CONFIG), id="output_in_l1"),
]


@pytest.mark.parametrize(("message", "build"), UNSUPPORTED)
def test_refuses_unsupported_call(aten_conv2d_op, device, expect_error, message, build):
    args, kwargs = build(device, _Base(device))
    with expect_error(NotImplementedError, message):
        aten_conv2d_op(*args, **kwargs)
    _refused_without_dispatch(aten_conv2d_op)


# ----------------------------------------------------------------- refusals of aten_conv2d_prepare_weight

PREPARE_REFUSALS = [
    # error, message regex, builder device -> (args, kwargs)
    pytest.param(
        TYPE_ERRORS, r"(?i)tensor|incompatible", lambda d: ((cs.make((16, 8, 3, 3), 1, BF16),), {}), id="torch"
    ),
    pytest.param(ValueError, r"(?i)device", lambda d: ((_host((16, 8, 3, 3)),), {}), id="on_host"),
    pytest.param(ValueError, r"(?i)groups", lambda d: ((_t(d, (16, 8, 3, 3)),), {"groups": 0}), id="groups_zero"),
    pytest.param(
        TYPE_ERRORS, r"(?i)groups|incompatible", lambda d: ((_t(d, (16, 8, 3, 3)),), {"groups": 2.0}), id="groups_float"
    ),
    pytest.param(
        ValueError, r"(?i)groups|divisible", lambda d: ((_t(d, (6, 4, 3, 3)),), {"groups": 4}), id="o_not_divisible"
    ),
    pytest.param(ValueError, r"(?i)weight|shape", lambda d: ((_t(d, (16, 8, 9)),), {}), id="weight_3d"),
    pytest.param(ValueError, r"(?i)zero|empty", lambda d: ((_t(d, (0, 8, 3, 3)),), {}), id="zero_size"),
    pytest.param(ValueError, r"(?i)kernel_size", lambda d: ((_t(d, (16, 72)),), {}), id="2d_without_kernel_size"),
    pytest.param(
        ValueError,
        r"(?i)kernel|weight|shape",
        lambda d: ((_t(d, (16, 72)),), {"kernel_size": (5, 5)}),
        id="2d_bad_kernel",
    ),
    pytest.param(
        ValueError, r"(?i)kernel_size", lambda d: ((_t(d, (16, 8, 3, 3)),), {"kernel_size": (3, 5)}), id="4d_bad_kernel"
    ),
]


@pytest.mark.parametrize(("error", "message", "build"), PREPARE_REFUSALS)
def test_prepare_weight_refuses_malformed(device, expect_error, error, message, build):
    args, kwargs = build(device)
    with expect_error(error, message):
        cs.prepare_weight(*args, **kwargs)


PREPARE_UNSUPPORTED = [
    pytest.param(
        r"(?i)dtype|bfloat",
        lambda d: cs.to_device(cs.make((16, 8, 3, 3), 1, F32), d, dtype=ttnn.bfloat8_b, pad=None),
        id="bfloat8_b",
    ),
    pytest.param(r"(?i)TILE|layout", lambda d: _t(d, (16, 8, 3, 3), layout=ttnn.ROW_MAJOR_LAYOUT), id="row_major"),
    pytest.param(
        r"(?i)DRAM|interleaved", lambda d: _t(d, (16, 8, 3, 3), memory_config=ttnn.L1_MEMORY_CONFIG), id="in_l1"
    ),
]


@pytest.mark.parametrize(("message", "build"), PREPARE_UNSUPPORTED)
def test_prepare_weight_refuses_unsupported(device, expect_error, message, build):
    weight = build(device)
    with expect_error(NotImplementedError, message):
        cs.prepare_weight(weight)
