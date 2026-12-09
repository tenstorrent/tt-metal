# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Pre-migration acceptance suite for ``ttnn.operations.aten_conv2d:aten_conv2d``.

Every test calls the operation through the ``aten_conv2d_op`` fixture. The same file runs before the port
(``source``: the Python ``ttnn.generic_op`` route) and after it (``native``: the registered C++ op that the
public path then aliases).

Route selection (test-only, read at test setup):
    TT_PRE_MIGRATION_MODE   ``source`` (default) | ``native``
    TT_PRE_MIGRATION_ENTRY  ``module.path:callable``. Source mode accepts only the declared source entry.
                            Native mode requires it, requires a different entry *string* (the op's
                            registered name) and a registered C++ op (``is_cpp_operation``).

Contract under test (the public entry points, ``ttnn/ttnn/operations/aten_conv2d/aten_conv2d.py`` and
``op_requirements.md``; torch-tt on ttnn calls exactly these):

- ``aten_conv2d(x, weight, bias=None, *, stride=1, padding=0, dilation=1, groups=1, memory_config=None)``:
  ``torch.nn.functional.conv2d`` on the device, NCHW in and out. x (N, C, H, W) TILE, DRAM interleaved, bfloat16 or
  float32, its tile padding garbage (never data); ``weight`` the ``Conv2dWeight`` of ``aten_conv2d_prepare_weight``;
  bias [O] TILE DRAM interleaved in x's dtype, or None; stride / padding / dilation an int or an (h, w) pair (a
  1-element list expands, as in ATen). Returns a new (N, O, H_out, W_out) tensor, TILE, x's dtype, DRAM interleaved
  (``memory_config`` may only say so), zeros in its tile padding. One device program per call: a new call signature
  compiles one program, a repeated one (fresh buffers, other values) reuses it.
- ``aten_conv2d_prepare_weight(weight, *, groups=1, kernel_size=None) -> Conv2dWeight``: torch's weight [O, I/G, kh,
  kw] (4-D) or its row-major storage [O, I/G*kh*kw] (2-D, with ``kernel_size``), TILE, DRAM interleaved, bfloat16 or
  float32; once per weight, valid for every call with that weight and groups whatever x's N / H / W and the stride /
  padding / dilation. ``shape`` / ``out_channels`` / ``in_channels_per_group`` / ``kernel_size`` / ``groups`` /
  ``dtype`` describe it; ``deallocate()`` frees it (never the caller's tensor).
- Errors: ``ValueError`` for a malformed call (what torch rejects: types, ranks, channel counts, groups, mismatched
  dtypes, an output under 1x1, non-positive stride / dilation / groups, negative padding, a weight not prepared or
  already deallocated); ``NotImplementedError`` (``UnsupportedAxisValue``) for a well-formed call outside SUPPORTED
  or the TILE / DRAM-interleaved placements. Refused calls dispatch nothing.
- Accuracy: the pipeline defaults (bfloat16 PCC >= 0.995 / relative RMS <= 0.04, float32 PCC >= 0.999 / relative
  RMS <= 0.01) against torch on the CPU, from inputs whose tile padding holds NaN.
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

import torch  # noqa: E402

from tests.ttnn.unit_tests.operations.aten_conv2d.pre_migration.conv2d_cases import (  # noqa: E402
    check_conv,
    conv,
    device_inputs,
    device_weight,
    host,
    make_data,
    prepare_weight,
    reference,
    to_device,
    torch_conv,
)

pytestmark = pytest.mark.use_module_device

BF16, F32 = ttnn.bfloat16, ttnn.float32
DRAM, L1 = ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG

# Program-cache deltas of one call. A new signature compiles exactly one program: the contract's "one device program
# per call" (the NCHW conversions and the bias tile live inside it). A repeated signature compiles nothing: buffer
# addresses are the program's only per-call values (op_requirements.md, Refinement 3).
MISS, HIT = 1, 0


def _one_program(op):
    if op.mode == "source":
        assert op.last_dispatches == 1, f"one program per call, got {op.last_dispatches} ttnn.generic_op dispatches"


def _refused(op, device, entries_before):
    """A refused call dispatches nothing and compiles nothing."""
    if op.mode == "source":
        assert op.last_dispatches == 0, f"a refused call dispatched {op.last_dispatches} programs"
    assert device.num_program_cache_entries() == entries_before, "a refused call must compile nothing"


def _counted(op, device, *args, **kwargs):
    """The call and the program-cache entries it added, measured around the call alone (no setup, no readback)."""
    before = device.num_program_cache_entries()
    out = op(*args, **kwargs)
    delta = device.num_program_cache_entries() - before
    _one_program(op)
    return out, delta


def _empty_program_cache(device):
    """A known start: the module's device is shared, so a cache sequence first empties its program cache."""
    ttnn.synchronize_device(device)
    device.clear_program_cache()
    device.enable_program_cache()
    assert device.num_program_cache_entries() == 0


def _run(op, device, case, seed=0):
    data = make_data(case, seed)
    x, weight, bias = device_inputs(case, data, device)
    out = op(x, weight, bias, **case.kwargs())
    _one_program(op)
    check_conv(out, reference(case, data), case.dtype)
    return out


# --------------------------------------------------------------------------- API: defaults, argument forms, inputs


def test_defaults_are_torchs(device, aten_conv2d_op):
    # x and the weight alone: stride 1, padding 0, dilation 1, groups 1, no bias, a DRAM interleaved output.
    case = conv((2, 8, 12, 12), 16, 3, bias=False)
    data = make_data(case, 1)
    x, weight, _ = device_inputs(case, data, device)
    out = aten_conv2d_op(x, weight)
    _one_program(aten_conv2d_op)
    check_conv(out, torch_conv(data.x, data.w, None), BF16)


ARGUMENT_FORMS = [
    pytest.param({"stride": 2, "padding": 1, "dilation": 1}, "keyword", id="ints"),
    pytest.param({"stride": (2, 1), "padding": (1, 0), "dilation": (1, 2)}, "keyword", id="tuples"),
    pytest.param({"stride": [2, 1], "padding": [1, 0], "dilation": [1, 2]}, "keyword", id="lists"),
    pytest.param({"stride": [2], "padding": [1], "dilation": [2]}, "keyword", id="one_element_lists"),
    pytest.param(
        {"stride": 1, "padding": 0, "dilation": 1, "groups": 1, "memory_config": None},
        "positional",
        id="explicit_defaults_positional_bias",
    ),
    pytest.param({"padding": 1, "memory_config": DRAM}, "keyword", id="dram_memory_config"),
]


@pytest.mark.parametrize(("kwargs", "bias_as"), ARGUMENT_FORMS)
def test_argument_forms(device, aten_conv2d_op, kwargs, bias_as):
    # stride / padding / dilation: an int, an (h, w) tuple or list, or a 1-element list (ATen expands it).
    case = conv((2, 8, 13, 11), 16, 3)
    data = make_data(case, 2)
    x, weight, bias = device_inputs(case, data, device)
    if bias_as == "positional":
        out = aten_conv2d_op(x, weight, bias, **kwargs)
    else:
        out = aten_conv2d_op(x, weight, bias=bias, **kwargs)
    _one_program(aten_conv2d_op)
    conv_kwargs = {k: v for k, v in kwargs.items() if k != "memory_config"}
    check_conv(out, torch_conv(data.x, data.w, data.b, **conv_kwargs), BF16)


def test_inputs_are_untouched(device, aten_conv2d_op):
    # The output is a new tensor; x, the bias, the caller's weight and the prepared weight keep their values (a second
    # call on the same inputs gives the same bits).
    case = conv((1, 16, 20, 20), 32, 3, p=1)
    data = make_data(case, 3)
    x = to_device(data.x, BF16, device)
    weight, w_src = device_weight(case, data, device, keep_source=True)
    bias = to_device(data.b, BF16, device)
    first = aten_conv2d_op(x, weight, bias, **case.kwargs())
    _one_program(aten_conv2d_op)
    assert first.buffer_address() not in (x.buffer_address(), bias.buffer_address(), w_src.buffer_address())
    check_conv(first, reference(case, data), BF16)
    assert torch.equal(host(x), data.x), "x changed"
    assert torch.equal(host(bias), data.b), "the bias changed"
    assert torch.equal(host(w_src), data.w), "the caller's weight changed"
    second = aten_conv2d_op(x, weight, bias, **case.kwargs())
    assert torch.equal(host(second), host(first)), "a call changed its inputs or the prepared weight"


def test_nan_tile_padding_is_never_data(device, aten_conv2d_op):
    # Every input of the suite carries NaN in its tile padding (garbage by contract). Check that the poison is really
    # there for x, the caller's weight and the bias, and that none of it reaches the output.
    case = conv((1, 20, 17, 23), 24, 3, p=1)
    data = make_data(case, 16)
    x = to_device(data.x, BF16, device)
    weight, w_src = device_weight(case, data, device, keep_source=True)
    bias = to_device(data.b, BF16, device)
    for name, t, logical in (("x", x, data.x), ("weight", w_src, data.w), ("bias", bias, data.b)):
        full = ttnn.from_device(t).to_torch_with_padded_shape()
        nans = int(torch.isnan(full).sum())
        assert nans > 0 and nans == full.numel() - logical.numel(), f"{name}: {nans} NaN in its tile padding"
    out = aten_conv2d_op(x, weight, bias, **case.kwargs())
    _one_program(aten_conv2d_op)
    check_conv(out, reference(case, data), BF16)


# --------------------------------------------------------------------------- the prepared weight


@pytest.mark.parametrize("form", ["4d", "2d"])
def test_prepared_weight_describes_the_weight(device, form):
    case = conv((1, 12, 9, 9), 6, (3, 2), g=3, dtype=F32)
    weight = device_weight(case, make_data(case, 4), device, form=form)
    assert tuple(weight.shape) == (6, 4, 3, 2)
    assert weight.out_channels == 6 and weight.in_channels_per_group == 4
    assert tuple(weight.kernel_size) == (3, 2)
    assert weight.groups == 3 and weight.dtype == F32


WEIGHT_FORM_CASES = [
    pytest.param(conv((2, 12, 17, 23), 6, 3, p=1, g=3), id="bf16_grouped_nonaligned"),
    pytest.param(conv((1, 40, 16, 16), 48, (3, 1), s=(2, 1), p=(1, 0), dtype=F32), id="f32_tall_kernel"),
    pytest.param(conv((1, 64, 8, 8), 96, 1, bias=False), id="bf16_pointwise_aligned"),
]


@pytest.mark.parametrize("case", WEIGHT_FORM_CASES)
def test_weight_forms_agree(device, aten_conv2d_op, case):
    # The 4-D [O, I/G, kh, kw] and the 2-D [O, I/G*kh*kw] form of one weight prepare the same weight.
    data = make_data(case, 5)
    x = to_device(data.x, case.dtype, device)
    bias = to_device(data.b, case.dtype, device) if data.b is not None else None
    outs = []
    for form in ("4d", "2d"):
        weight = device_weight(case, data, device, form=form)
        out = aten_conv2d_op(x, weight, bias, **case.kwargs())
        _one_program(aten_conv2d_op)
        check_conv(out, reference(case, data), case.dtype)
        outs.append(host(out))
    assert torch.equal(outs[0], outs[1]), "the 4-D and the 2-D form of one weight gave different results"


def test_one_prepared_weight_serves_every_call_site(device, aten_conv2d_op):
    # Prepared once, valid for every call with that weight and groups whatever x's N / H / W and the stride / padding /
    # dilation.
    base = conv((1, 8, 16, 16), 16, 3)
    data = make_data(base, 6)
    weight = device_weight(base, data, device)
    bias = to_device(data.b, BF16, device)
    sites = [
        ((1, 8, 16, 16), {"stride": 1, "padding": 1}),
        ((2, 8, 33, 20), {"stride": 2}),
        ((1, 8, 9, 40), {"dilation": 2, "padding": 2}),
        ((3, 8, 5, 7), {"stride": (1, 2), "padding": (2, 0)}),
    ]
    for i, (x_shape, kwargs) in enumerate(sites):
        xt = torch.randn(x_shape, generator=torch.Generator().manual_seed(60 + i)).to(torch.bfloat16)
        x = to_device(xt, BF16, device)
        out = aten_conv2d_op(x, weight, bias, **kwargs)
        _one_program(aten_conv2d_op)
        check_conv(out, torch_conv(xt, data.w, data.b, **kwargs), BF16)


def test_deallocated_weight_is_refused(device, aten_conv2d_op, expect_error):
    # deallocate() frees the prepared weight only. A call with it is refused both on a warmed signature (the repeated-
    # call path) and on a new one, and compiles nothing; a weight prepared again from the caller's tensor works.
    case = conv((1, 8, 12, 12), 8, 3, p=1)
    data = make_data(case, 7)
    weight, w_src = device_weight(case, data, device, keep_source=True)
    x, bias = to_device(data.x, BF16, device), to_device(data.b, BF16, device)
    check_conv(aten_conv2d_op(x, weight, bias, **case.kwargs()), reference(case, data), BF16)
    weight.deallocate()
    assert torch.equal(host(w_src), data.w), "deallocate() must leave the caller's weight alone"
    before = device.num_program_cache_entries()
    with expect_error(ValueError, "deallocated"):
        aten_conv2d_op(x, weight, bias, **case.kwargs())
    _refused(aten_conv2d_op, device, before)
    with expect_error(ValueError, "deallocated"):
        aten_conv2d_op(x, weight, bias, stride=2, padding=0, dilation=1, groups=1)
    _refused(aten_conv2d_op, device, before)
    again = prepare_weight(w_src, groups=1)
    out = aten_conv2d_op(x, again, bias, **case.kwargs())
    _one_program(aten_conv2d_op)
    check_conv(out, reference(case, data), BF16)


# --------------------------------------------------------------------------- planner branches

PLANNER_BRANCHES = [
    # The smallest call: one tile of x, of the weight and of the output (OpInfo's stride-2 / padding-2 sample).
    pytest.param(conv((1, 3, 4, 4), 3, 3, s=2, p=2, dist="opinfo"), id="one_tile_s2_p2"),
    # 1x1 kernels (the window is the pixel): aligned, odd channel counts, strided.
    pytest.param(conv((1, 64, 32, 32), 128, 1), id="pointwise_aligned"),
    pytest.param(conv((1, 65, 9, 9), 100, 1, bias=False, dist="opinfo"), id="pointwise_odd_channels"),
    pytest.param(conv((1, 64, 20, 20), 128, 1, s=2), id="pointwise_strided"),
    # 3x3 windows: whole tiles, batch 2 strided, a plane off the tile grid.
    pytest.param(conv((1, 64, 64, 64), 64, 3, p=1), id="window_3x3_aligned"),
    pytest.param(conv((2, 64, 32, 32), 64, 3, s=2, p=1, bias=False), id="window_3x3_s2_batch2"),
    pytest.param(conv((1, 64, 45, 77), 64, 3, p=1, bias=False), id="window_plane_45x77"),
    # Channel counts off the tile width: SDXL's conv_in (4 -> 320) and conv_out (320 -> 4) regimes.
    pytest.param(conv((1, 4, 64, 64), 320, 3, p=1), id="few_input_channels"),
    pytest.param(conv((1, 320, 32, 32), 4, 3, p=1), id="few_output_channels"),
    # Large K on a small plane: 1280 channels, stride 2 from 16x16 (a one-row window).
    pytest.param(conv((1, 1280, 16, 16), 1280, 3, s=2, p=1), id="large_k_s2_16x16"),
    # Small planes with wide channels: a few pixel rows per image over many output channels (partial-grid plans).
    pytest.param(conv((1, 512, 14, 14), 512, 3, p=1), id="small_plane_512_14x14"),
    pytest.param(conv((2, 512, 7, 7), 512, 3, p=1, bias=False, dist="opinfo"), id="small_plane_7x7_batch2"),
    # Dilation: a contiguous window (d2); windows that do not fit L1 whole (sparse rows at d8, channel chunks at d6
    # over 2048 channels: Panoptic-DeepLab's res5 and ASPP).
    pytest.param(conv((2, 64, 32, 32), 64, 3, p=2, d=2), id="dilated_d2"),
    pytest.param(conv((1, 512, 32, 64), 512, 3, p=8, d=8, bias=False), id="dilated_d8_512"),
    pytest.param(conv((1, 2048, 32, 64), 256, 3, p=6, d=6), id="dilated_d6_2048"),
    # Groups: grouped, depthwise, depthwise with a channel multiplier, grouped with aligned channels.
    pytest.param(conv((4, 12, 20, 20), 12, 3, p=1, g=4), id="grouped_g4"),
    pytest.param(conv((1, 32, 56, 56), 32, 3, p=1, g=32), id="depthwise"),
    pytest.param(conv((2, 32, 16, 16), 64, 3, s=2, p=1, g=32, bias=False), id="depthwise_multiplier_s2"),
    pytest.param(conv((1, 128, 28, 28), 128, 3, p=1, g=32), id="grouped_aligned_g32"),
    # Large kernels on 3-channel images: ResNet's 7x7 / 2 stem, AlexNet's 11x11 / 4.
    pytest.param(conv((1, 3, 224, 224), 64, 7, s=2, p=3), id="stem_7x7_s2"),
    pytest.param(conv((1, 3, 227, 227), 96, 11, s=4, bias=False), id="kernel_11x11_s4"),
    # Asymmetric and degenerate geometry.
    pytest.param(conv((1, 2, 33, 17), 3, (3, 1), s=(2, 1), p=(1, 0)), id="asymmetric_kernel_stride_padding"),
    pytest.param(conv((1, 16, 1, 50), 16, (1, 5), p=(0, 2)), id="one_pixel_high"),
    pytest.param(conv((1, 16, 50, 1), 16, (5, 1), p=(2, 0), bias=False), id="one_pixel_wide"),
    pytest.param(conv((2, 8, 30, 30), 16, 3, s=2, p=3), id="padding_past_half_kernel"),
    pytest.param(conv((1, 24, 13, 11), 24, 3, p=3, d=3, dist="opinfo"), id="dilation_3_odd_plane"),
    pytest.param(conv((2, 10, 7, 9), 5, 3, p=(1, 2), d=(1, 2)), id="asymmetric_dilation"),
    pytest.param(conv((1, 8, 40, 40), 8, 3, s=3, bias=False), id="stride_3"),
    # float32 (the matrix unit with float32 accumulation; 4-byte elements in every buffer).
    pytest.param(conv((2, 24, 20, 28), 48, 3, p=1, dtype=F32), id="f32_window"),
    pytest.param(conv((1, 64, 32, 32), 64, 1, bias=False, dtype=F32), id="f32_pointwise"),
    pytest.param(
        conv((2, 4, 8, 8), 2, 3, s=(3, 2), p=(2, 1), d=(4, 4), g=2, dtype=F32, dist="opinfo"),
        id="f32_grouped_dilated",
    ),
    pytest.param(conv((1, 256, 28, 28), 256, 3, p=1, dtype=F32), id="f32_wide_channels"),
]


@pytest.mark.parametrize("case", PLANNER_BRANCHES)
def test_planner_branch(device, aten_conv2d_op, case):
    _run(aten_conv2d_op, device, case, seed=11)


LIMITS = [
    pytest.param(conv((8, 4, 6, 6), 4, 6), id="kernel_equals_input"),
    pytest.param(conv((1, 4, 7, 7), 4, 3, d=3), id="dilated_span_equals_input"),
    pytest.param(conv((1, 4, 5, 5), 4, 1, s=10, bias=False), id="stride_past_input"),
    pytest.param(conv((1, 4, 1, 1), 4, 3, p=1), id="padding_around_one_pixel"),
    pytest.param(conv((3, 4, 1, 1), 8, 1), id="one_pixel_pointwise"),
    pytest.param(conv((1, 2, 4, 4), 2, 3, p=(0, 3)), id="padding_wider_than_kernel"),
]


@pytest.mark.parametrize("case", LIMITS)
def test_valid_at_the_limits(device, aten_conv2d_op, case):
    # Just inside the refusals: a 1x1 output, a 1x1 input, padding past the kernel.
    _run(aten_conv2d_op, device, case, seed=12)


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(conv((1, 512, 14, 14), 512, 3, p=1), id="small_plane_512_14x14"),
        pytest.param(conv((1, 512, 32, 64), 512, 3, p=8, d=8, bias=False), id="dilated_d8_512"),
        pytest.param(conv((1, 4, 64, 64), 320, 3, p=1), id="few_input_channels"),
    ],
)
def test_repeated_calls_are_bit_identical(device, aten_conv2d_op, case):
    # Identical calls give identical bits, each output landing on DRAM that held other junk before it.
    data = make_data(case, 13)
    x, weight, bias = device_inputs(case, data, device)
    first = aten_conv2d_op(x, weight, bias, **case.kwargs())
    check_conv(first, reference(case, data), case.dtype)
    expected = host(first)
    for i in range(3):
        junk = to_device(torch.full(case.out, 1000.0 * (i + 1)), case.dtype, device, poison=False)
        ttnn.deallocate(junk)
        again = aten_conv2d_op(x, weight, bias, **case.kwargs())
        _one_program(aten_conv2d_op)
        assert torch.equal(host(again), expected), f"call {i + 2} differs from the first on identical inputs"


def test_output_feeds_the_next_conv(device, aten_conv2d_op):
    # The output (TILE, DRAM, zeros in its tile padding) is a valid x for the next call.
    first = conv((1, 8, 23, 29), 16, 3, p=1)
    d1 = make_data(first, 14)
    x, w1, b1 = device_inputs(first, d1, device)
    y = aten_conv2d_op(x, w1, b1, **first.kwargs())
    check_conv(y, reference(first, d1), BF16)
    second = conv(first.out, 24, 1, s=2, bias=False)
    d2 = make_data(second, 15)
    w2 = device_weight(second, d2, device)
    z = aten_conv2d_op(y, w2, None, **second.kwargs())
    _one_program(aten_conv2d_op)
    check_conv(z, torch_conv(host(y), d2.w, None, stride=2), BF16)


# --------------------------------------------------------------------------- program cache sequences


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(conv((1, 32, 40, 40), 64, 3, p=1), id="bf16_window_bias"),
        pytest.param(conv((2, 48, 20, 20), 96, 1, bias=False, dtype=F32), id="f32_pointwise"),
        pytest.param(conv((1, 512, 14, 14), 512, 3, p=1), id="bf16_small_plane_wide_channels"),
        pytest.param(conv((1, 512, 32, 64), 512, 3, p=8, d=8, bias=False), id="bf16_dilated_d8"),
    ],
)
def test_cache_fresh_buffers_hit(device, aten_conv2d_op, case):
    # A -> new A -> new A: fresh live x / weight / bias / output buffers with other values hit the program the first
    # call compiled, and every output follows its own inputs (a stale address would read the earlier call's data).
    _empty_program_cache(device)
    kept = []
    for i in range(3):
        data = make_data(case, 100 + i)
        x, weight, bias = device_inputs(case, data, device)
        out, delta = _counted(aten_conv2d_op, device, x, weight, bias, **case.kwargs())
        check_conv(out, reference(case, data), case.dtype)
        assert delta == (MISS if i == 0 else HIT), f"call {i}: {delta} new programs"
        kept.append((x, out))
    for which in (0, 1):  # all alive, so all distinct
        addresses = [k[which].buffer_address() for k in kept]
        assert len(set(addresses)) == len(addresses), f"fresh buffers expected, got {addresses}"


_A = conv((1, 32, 24, 24), 32, 3, p=1, bias=False)
# (change, B's first-call delta). Shapes, dtype, kernel, stride / padding / dilation and the bias's presence are solved
# into the program: B compiles its own. groups is not always: the prepared weight carries the group structure, and on
# the source groups 4 over 32 channels runs groups 1's program (one 32-wide band either way), so B's first call is not
# held to a miss there; it must still be right, and both programs must be reused when they come back.
PROGRAM_FIELDS = [
    pytest.param({"stride": (2, 2)}, MISS, id="stride"),
    pytest.param({"padding": (0, 0)}, MISS, id="padding"),
    pytest.param({"dilation": (2, 2)}, MISS, id="dilation"),
    pytest.param({"k": (5, 5)}, MISS, id="kernel"),
    pytest.param({"x": (1, 32, 20, 40)}, MISS, id="plane"),
    pytest.param({"x": (2, 32, 24, 24)}, MISS, id="batch"),
    pytest.param({"bias": True}, MISS, id="bias_absent_present_absent"),
    pytest.param({"o": 64}, MISS, id="out_channels"),
    pytest.param({"groups": 4}, None, id="groups"),
    pytest.param({"dtype": F32}, MISS, id="dtype"),
]


@pytest.mark.parametrize(("change", "b_first"), PROGRAM_FIELDS)
def test_cache_program_field_a_b_a(device, aten_conv2d_op, change, b_first):
    # A -> B -> A -> B, B differing from A in one field: each value compiles at most once and is reused when it comes
    # back, with fresh inputs every call and every output right (a stale plan would give A's result for B).
    a, b = _A, _A.but(**change)
    _empty_program_cache(device)
    kept = []
    for step, (case, expected_delta) in enumerate([(a, MISS), (b, b_first), (a, HIT), (b, HIT)]):
        data = make_data(case, 200 + step)
        x, weight, bias = device_inputs(case, data, device)
        out, delta = _counted(aten_conv2d_op, device, x, weight, bias, **case.kwargs())
        check_conv(out, reference(case, data), case.dtype)
        if expected_delta is not None:
            assert delta == expected_delta, f"step {step}: {delta} new programs, expected {expected_delta}"
        kept.append(out)


def test_cache_runtime_values_follow_each_call(device, aten_conv2d_op):
    # Activations, weights and bias are buffers, not program constants: other values (a -> b -> a, and mixed) hit,
    # and the output follows the values of each call.
    case = conv((1, 32, 20, 20), 64, 3, p=1)
    _empty_program_cache(device)
    sets = [make_data(case, 300 + i) for i in range(2)]
    dev = [device_inputs(case, d, device) for d in sets]
    assert dev[0][0].buffer_address() != dev[1][0].buffer_address()
    combos = [(0, 0, 0), (1, 1, 1), (0, 0, 0), (1, 0, 1), (0, 1, 0)]  # which set x, the weight and the bias come from
    kept = []
    for step, (xi, wi, bi) in enumerate(combos):
        out, delta = _counted(aten_conv2d_op, device, dev[xi][0], dev[wi][1], dev[bi][2], **case.kwargs())
        check_conv(out, torch_conv(sets[xi].x, sets[wi].w, sets[bi].b, **case.kwargs()), BF16)
        assert delta == (MISS if step == 0 else HIT), f"step {step}: {delta} new programs"
        kept.append(out)


def test_cache_dram_memory_config_is_the_default_program(device, aten_conv2d_op):
    # memory_config=None is a DRAM interleaved output: asking for DRAM interleaved is the same output and program.
    case = conv((1, 16, 30, 30), 32, 3, p=1)
    _empty_program_cache(device)
    for step, (memory_config, expected_delta) in enumerate([(None, MISS), (DRAM, HIT), (None, HIT)]):
        data = make_data(case, 400 + step)
        x, weight, bias = device_inputs(case, data, device)
        out, delta = _counted(aten_conv2d_op, device, x, weight, bias, **case.kwargs(), memory_config=memory_config)
        check_conv(out, reference(case, data), BF16)
        assert delta == expected_delta, f"step {step}: {delta} new programs, expected {expected_delta}"


def test_cache_valid_invalid_valid(device, aten_conv2d_op, expect_error):
    # A warmed signature still refuses what is wrong with the next call (another placement, channel count, output
    # placement, or the warmed signature itself with a freed weight); the refusals compile and dispatch nothing, and
    # the next valid call hits and is right.
    case = conv((1, 16, 24, 24), 32, 3, p=1)
    _empty_program_cache(device)
    data = make_data(case, 500)
    x, weight, bias = device_inputs(case, data, device)
    out, delta = _counted(aten_conv2d_op, device, x, weight, bias, **case.kwargs())
    assert delta == MISS
    check_conv(out, reference(case, data), BF16)
    x_l1 = to_device(data.x, BF16, device, memory_config=L1)
    x_c = to_device(torch.randn(1, 8, 24, 24), BF16, device)
    dead = device_weight(case, make_data(case, 501), device)
    dead.deallocate()
    before = device.num_program_cache_entries()
    with expect_error(NotImplementedError, "DRAM interleaved"):
        aten_conv2d_op(x_l1, weight, bias, **case.kwargs())
    _refused(aten_conv2d_op, device, before)
    with expect_error(ValueError, "channels"):
        aten_conv2d_op(x_c, weight, bias, **case.kwargs())
    _refused(aten_conv2d_op, device, before)
    with expect_error(NotImplementedError, "memory_config"):
        aten_conv2d_op(x, weight, bias, **case.kwargs(), memory_config=L1)
    _refused(aten_conv2d_op, device, before)
    with expect_error(ValueError, "deallocated"):
        aten_conv2d_op(x, dead, bias, **case.kwargs())
    _refused(aten_conv2d_op, device, before)
    data2 = make_data(case, 502)
    x2, weight2, bias2 = device_inputs(case, data2, device)
    out2, delta = _counted(aten_conv2d_op, device, x2, weight2, bias2, **case.kwargs())
    assert delta == HIT
    check_conv(out2, reference(case, data2), BF16)


def test_cache_two_signatures_share_one_weight(device, aten_conv2d_op):
    # One prepared weight, two call signatures alternating: each keeps its own program and never runs the other's.
    base = conv((1, 16, 32, 32), 32, 3, p=1)
    other = base.but(stride=(2, 2), padding=(0, 0))
    data = make_data(base, 600)
    weight = device_weight(base, data, device)
    bias = to_device(data.b, BF16, device)
    _empty_program_cache(device)
    sequence = [(base, MISS), (other, MISS), (base, HIT), (other, HIT), (base, HIT)]
    for step, (case, expected_delta) in enumerate(sequence):
        xt = make_data(case, 610 + step).x
        x = to_device(xt, BF16, device)
        out, delta = _counted(aten_conv2d_op, device, x, weight, bias, **case.kwargs())
        check_conv(out, torch_conv(xt, data.w, data.b, **case.kwargs()), BF16)
        assert delta == expected_delta, f"step {step}: {delta} new programs, expected {expected_delta}"


# --------------------------------------------------------------------------- refusals


class _Call:
    """A small valid call (x (1, 4, 8, 8), an 8 x 4 x 3 x 3 weight, a bias, padding 1) and the pieces the refusal
    cases bend."""

    def __init__(self, device):
        self.device = device
        self.case = conv((1, 4, 8, 8), 8, 3, p=1)
        self.data = make_data(self.case, 700)
        self.x, self.weight, self.bias = device_inputs(self.case, self.data, device, poison=False)

    def dev(self, t, dtype=BF16, **kwargs):
        return to_device(t, dtype, self.device, poison=False, **kwargs)

    def host_tensor(self, t):
        return ttnn.from_torch(t, dtype=BF16, layout=ttnn.TILE_LAYOUT)

    def call(self, x=None, weight=None, bias=..., **kwargs):
        x = self.x if x is None else x
        weight = self.weight if weight is None else weight
        bias = self.bias if bias is ... else bias
        return (x, weight, bias), {"padding": 1, **kwargs}

    def weight_call(self, w=None, **kwargs):
        return (self.dev(self.data.w) if w is None else w,), kwargs


MALFORMED = [
    ("x_torch_tensor", lambda c: c.call(x=c.data.x), "x must be a ttnn.Tensor"),
    ("x_on_host", lambda c: c.call(x=c.host_tensor(c.data.x)), "x must be on the device"),
    ("x_rank_3", lambda c: c.call(x=c.dev(c.data.x[0])), "4-D"),
    ("weight_not_prepared", lambda c: c.call(weight=c.dev(c.data.w)), "aten_conv2d_prepare_weight"),
    ("groups_not_the_weights", lambda c: c.call(groups=2), "groups"),
    ("groups_float", lambda c: c.call(groups=1.0), "groups"),
    ("groups_zero", lambda c: c.call(groups=0), "groups"),
    ("stride_zero", lambda c: c.call(stride=0), "stride"),
    ("stride_negative", lambda c: c.call(stride=(1, -1)), "stride"),
    ("stride_float", lambda c: c.call(stride=1.5), "stride"),
    ("stride_three_values", lambda c: c.call(stride=(1, 1, 1)), "stride"),
    ("stride_bool", lambda c: c.call(stride=True), "stride"),
    ("padding_negative", lambda c: c.call(padding=-1), "padding"),
    ("padding_string", lambda c: c.call(padding="same"), "padding"),
    ("dilation_zero", lambda c: c.call(dilation=(0, 1)), "dilation"),
    ("channels_mismatch", lambda c: c.call(x=c.dev(torch.randn(1, 6, 8, 8))), "channels"),
    ("output_too_small", lambda c: c.call(x=c.dev(torch.randn(1, 4, 2, 2)), padding=0), "output size"),
    (
        "output_too_small_dilated",
        lambda c: c.call(x=c.dev(torch.randn(1, 4, 5, 5)), padding=0, dilation=3),
        "output size",
    ),
    ("x_float32_weight_bfloat16", lambda c: c.call(x=c.dev(c.data.x, F32)), "weight type"),
    ("x_bfloat8_b", lambda c: c.call(x=c.dev(c.data.x, ttnn.bfloat8_b)), "weight type"),
    ("bias_rank_2", lambda c: c.call(bias=c.dev(c.data.b.reshape(1, 8))), "1-dimensional"),
    ("bias_wrong_length", lambda c: c.call(bias=c.dev(torch.randn(9))), "1-dimensional"),
    ("bias_float32", lambda c: c.call(bias=c.dev(c.data.b, F32)), "bias type"),
    ("bias_on_host", lambda c: c.call(bias=c.host_tensor(c.data.b)), "bias must be on the device"),
    ("bias_torch_tensor", lambda c: c.call(bias=c.data.b), "bias must be a ttnn.Tensor"),
    ("zero_batch", lambda c: c.call(x=c.dev(torch.zeros(0, 4, 8, 8))), "zero-size"),
]


@pytest.mark.parametrize(("build", "message"), [pytest.param(b, m, id=i) for i, b, m in MALFORMED])
def test_malformed_call_raises_value_error(device, aten_conv2d_op, expect_error, build, message):
    args, kwargs = build(_Call(device))
    before = device.num_program_cache_entries()
    with expect_error(ValueError, message):
        aten_conv2d_op(*args, **kwargs)
    _refused(aten_conv2d_op, device, before)


UNSUPPORTED = [
    ("x_row_major", lambda c: c.call(x=c.dev(c.data.x, layout=ttnn.ROW_MAJOR_LAYOUT)), "layout"),
    ("x_in_l1", lambda c: c.call(x=c.dev(c.data.x, memory_config=L1)), "DRAM interleaved"),
    ("bias_row_major", lambda c: c.call(bias=c.dev(c.data.b, layout=ttnn.ROW_MAJOR_LAYOUT)), "bias must be TILE"),
    ("bias_in_l1", lambda c: c.call(bias=c.dev(c.data.b, memory_config=L1)), "bias must be TILE"),
    ("output_in_l1", lambda c: c.call(memory_config=L1), "memory_config"),
]


@pytest.mark.parametrize(("build", "message"), [pytest.param(b, m, id=i) for i, b, m in UNSUPPORTED])
def test_unsupported_call_raises_not_implemented(device, aten_conv2d_op, expect_error, build, message):
    # NotImplementedError (UnsupportedAxisValue): torch-tt keeps its composite for the call.
    args, kwargs = build(_Call(device))
    before = device.num_program_cache_entries()
    with expect_error(NotImplementedError, message):
        aten_conv2d_op(*args, **kwargs)
    _refused(aten_conv2d_op, device, before)


PREPARE_REFUSALS = [
    ("torch_tensor", lambda c: c.weight_call(c.data.w), ValueError, "weight must be a ttnn.Tensor"),
    ("on_host", lambda c: c.weight_call(c.host_tensor(c.data.w)), ValueError, "weight must be on the device"),
    ("groups_zero", lambda c: c.weight_call(groups=0), ValueError, "groups"),
    ("groups_negative", lambda c: c.weight_call(groups=-2), ValueError, "groups"),
    ("groups_float", lambda c: c.weight_call(groups=2.0), ValueError, "groups"),
    ("rank_3", lambda c: c.weight_call(c.dev(c.data.w[0])), ValueError, "the weight must be"),
    ("kernel_size_mismatch", lambda c: c.weight_call(kernel_size=(1, 1)), ValueError, "does not match"),
    ("kernel_size_three_values", lambda c: c.weight_call(kernel_size=(3, 3, 3)), ValueError, "kernel_size"),
    ("flat_without_kernel_size", lambda c: c.weight_call(c.dev(c.data.w.reshape(8, -1))), ValueError, "kernel_size"),
    (
        "flat_not_divisible",
        lambda c: c.weight_call(c.dev(c.data.w.reshape(8, -1)), kernel_size=(5, 5)),
        ValueError,
        "is not",
    ),
    (
        "flat_zero_kernel",
        lambda c: c.weight_call(c.dev(c.data.w.reshape(8, -1)), kernel_size=(0, 3)),
        ValueError,
        "is not",
    ),
    (
        "out_channels_not_divisible",
        lambda c: c.weight_call(c.dev(torch.randn(6, 2, 3, 3)), groups=4),
        ValueError,
        "divisible",
    ),
    ("zero_size", lambda c: c.weight_call(c.dev(torch.zeros(0, 4, 3, 3))), ValueError, "zero-size"),
    (
        "bfloat8_b",
        lambda c: c.weight_call(c.dev(c.data.w, ttnn.bfloat8_b)),
        NotImplementedError,
        "bfloat16 and float32 only",
    ),
    (
        "row_major",
        lambda c: c.weight_call(c.dev(c.data.w, layout=ttnn.ROW_MAJOR_LAYOUT)),
        NotImplementedError,
        "TILE, DRAM interleaved",
    ),
    (
        "in_l1",
        lambda c: c.weight_call(c.dev(c.data.w, memory_config=L1)),
        NotImplementedError,
        "TILE, DRAM interleaved",
    ),
]


@pytest.mark.parametrize(
    ("build", "error", "message"), [pytest.param(b, e, m, id=i) for i, b, e, m in PREPARE_REFUSALS]
)
def test_prepare_weight_refuses(device, expect_error, build, error, message):
    args, kwargs = build(_Call(device))
    before = device.num_program_cache_entries()
    with expect_error(error, message):
        prepare_weight(*args, **kwargs)
    assert device.num_program_cache_entries() == before, "a refused preparation must compile nothing"
