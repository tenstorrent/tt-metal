# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""aten_conv2d — torch's 2-D convolution (aten::convolution, transposed=False, two spatial dims) as ONE ttnn op with
ATen semantics: NCHW in, NCHW out, torch-layout weights, bias, stride / padding / dilation / groups.

The operation is the native C++ ttnn.aten_conv2d (ttnn/cpp/ttnn/operations/aten_conv2d), with its weight preparation
ttnn.aten_conv2d_prepare_weight and the prepared-weight class Conv2dWeight. The C++ op checks this support contract
and refuses inputs outside it with the same exceptions. This file keeps the contract tables (INPUT_TAGGERS /
SUPPORTED / EXCLUSIONS / PROPERTIES), canonical_inputs / output_shape, validate() for checking a call without
dispatching it, and the public entry points.

- aten_conv2d_prepare_weight(weight, *, groups=1, kernel_size=None) -> Conv2dWeight
- aten_conv2d(x, weight, bias=None, *, stride=1, padding=0, dilation=1, groups=1, memory_config=None,
  output_tensor=None) -> ttnn.Tensor

Errors: ValueError for a malformed call, UnsupportedAxisValue for a well-formed call outside SUPPORTED, and a
SupportRefusal from the plan solve when no window fits L1 (all from ttnn.operations._op_contract).
"""

from __future__ import annotations

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

OP = "aten_conv2d"
TILE = 32


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def as_pair(v, name):
    """torch's int-or-pair argument as an (h, w) tuple of ints (a 1-element list expands, as ATen does)."""
    if _is_int(v):
        return (int(v), int(v))
    try:
        t = tuple(v)
    except TypeError:
        raise ValueError(f"{OP}: {name} must be an int or a pair of ints, got {v!r}") from None
    if len(t) == 1:
        t = (t[0], t[0])
    if len(t) != 2 or not all(_is_int(e) for e in t):
        raise ValueError(f"{OP}: {name} must be an int or a pair of ints, got {v!r}")
    return (int(t[0]), int(t[1]))


def conv_output_size(size, k, s, p, d):
    """torch's output extent of one spatial dim."""
    return (size + 2 * p - d * (k - 1) - 1) // s + 1


def canonical_inputs(x_shape, w_shape, stride=1, padding=0, dilation=1, groups=1):
    """The registry's `inputs` tuple of a call: (x_shape, w_shape, stride, padding, dilation, groups). ValueError for
    anything torch rejects (aten::convolution's checks)."""
    x_shape = tuple(int(d) for d in x_shape)
    w_shape = tuple(int(d) for d in w_shape)
    if len(x_shape) != 4:
        raise ValueError(f"{OP}: x must be 4-D (N, C, H, W), got shape {x_shape}")
    if len(w_shape) != 4:
        raise ValueError(f"{OP}: the weight must be 4-D (O, I/groups, kh, kw), got shape {w_shape}")
    s, p, d = as_pair(stride, "stride"), as_pair(padding, "padding"), as_pair(dilation, "dilation")
    if not _is_int(groups):
        raise ValueError(f"{OP}: groups must be an int, got {groups!r}")
    groups = int(groups)
    if min(s) < 1:
        raise ValueError(f"{OP}: non-positive stride is not supported (stride={s})")
    if min(d) < 1:
        raise ValueError(f"{OP}: dilation must be positive (dilation={d})")
    if min(p) < 0:
        raise ValueError(f"{OP}: negative padding is not supported (padding={p})")
    if groups < 1:
        raise ValueError(f"{OP}: non-positive groups is not supported (groups={groups})")
    N, C, H, W = x_shape
    O, Ig, kh, kw = w_shape
    if min(N, C, H, W, O, Ig, kh, kw) < 1:
        raise ValueError(
            f"{OP}: zero-size tensors (x {x_shape}, weight {w_shape}) are the caller's: an empty result "
            f"needs no program"
        )
    if O % groups:
        raise ValueError(
            f"{OP}: given groups={groups}, expected the weight to be divisible by {groups} at dimension 0 "
            f"(weight {w_shape})"
        )
    if Ig * groups != C:
        raise ValueError(
            f"{OP}: given groups={groups}, weight of size {list(w_shape)}, expected x {list(x_shape)} to "
            f"have {Ig * groups} channels, but got {C} channels instead"
        )
    ho = conv_output_size(H, kh, s[0], p[0], d[0])
    wo = conv_output_size(W, kw, s[1], p[1], d[1])
    if ho < 1 or wo < 1:
        raise ValueError(
            f"{OP}: calculated output size ({ho} x {wo}) is too small (x {x_shape}, kernel {(kh, kw)}, "
            f"stride {s}, padding {p}, dilation {d})"
        )
    return (x_shape, w_shape, s, p, d, groups)


def output_shape(inputs):
    """(N, O, H_out, W_out) of a canonical inputs tuple."""
    (N, _, H, W), (O, _, kh, kw), s, p, d, _ = inputs
    return (N, O, conv_output_size(H, kh, s[0], p[0], d[0]), conv_output_size(W, kw, s[1], p[1], d[1]))


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS
# ---------------------------------------------------------------------------


def tag_kernel_mode(inputs, axes):
    _, (_, _, kh, kw), *_ = inputs
    return "pointwise" if (kh, kw) == (1, 1) else "windowed"


def tag_stride_mode(inputs, axes):
    return "unit" if tuple(inputs[2]) == (1, 1) else "strided"


def tag_conv_padding(inputs, axes):
    return "none" if tuple(inputs[3]) == (0, 0) else "padded"


def tag_dilation_mode(inputs, axes):
    return "unit" if tuple(inputs[4]) == (1, 1) else "dilated"


def tag_groups_mode(inputs, axes):
    return "dense" if inputs[5] == 1 else "grouped"


def tag_channel_alignment(inputs, axes):
    (_, C, _, _), (O, _, _, _), *_ = inputs
    return "aligned" if C % TILE == 0 and O % TILE == 0 else "unaligned"


def tag_spatial_alignment(inputs, axes):
    _, _, H, W = inputs[0]
    _, _, ho, wo = output_shape(inputs)
    return "tile_aligned" if all(v % TILE == 0 for v in (H, W, ho, wo)) else "non_aligned"


INPUT_TAGGERS = {
    "kernel_mode": tag_kernel_mode,
    "stride_mode": tag_stride_mode,
    "conv_padding": tag_conv_padding,
    "dilation_mode": tag_dilation_mode,
    "groups_mode": tag_groups_mode,
    "channel_alignment": tag_channel_alignment,
    "spatial_alignment": tag_spatial_alignment,
}


# ---------------------------------------------------------------------------
# 2. SUPPORTED
# ---------------------------------------------------------------------------

SUPPORTED = {
    "io_format": ["nchw"],
    "dtype": [ttnn.bfloat16, ttnn.float32],
    "layout": [ttnn.TILE_LAYOUT],
    "bias_mode": ["with_bias", "no_bias"],
    "kernel_mode": ["pointwise", "windowed"],
    "stride_mode": ["unit", "strided"],
    "conv_padding": ["none", "padded"],
    "dilation_mode": ["unit", "dilated"],
    "groups_mode": ["dense", "grouped"],
    "channel_alignment": ["aligned", "unaligned"],
    "spatial_alignment": ["tile_aligned", "non_aligned"],
}


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS — none.
# ---------------------------------------------------------------------------

EXCLUSIONS = []


PROPERTIES = {
    "multi_core": {"value": True, "source": "declared"},
    "bounded_cb": {"value": True, "source": "declared"},
}


# ---------------------------------------------------------------------------
# The prepared weight: the C++ class
# ---------------------------------------------------------------------------

Conv2dWeight = ttnn._ttnn.operations.aten_conv2d.Conv2dWeight


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------


def _is_dram_interleaved(memory_config):
    return (
        memory_config.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
        and memory_config.buffer_type == ttnn.BufferType.DRAM
    )


def _check_device_tensor(t, what):
    if not isinstance(t, ttnn.Tensor):
        raise ValueError(f"{OP}: {what} must be a ttnn.Tensor, got {type(t).__name__}")
    if t.storage_type() != ttnn.StorageType.DEVICE:
        raise ValueError(f"{OP}: {what} must be on the device")


def _refuse_outside(axes):
    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"{OP}: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")
    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"{OP}: unsupported combination (refinement candidate): {exc}")


def call_axes(x, weight_shape, bias, stride, padding, dilation, groups):
    """The registry cell of a well-formed call, and its canonical inputs tuple."""
    inputs = canonical_inputs(tuple(x.shape), weight_shape, stride, padding, dilation, groups)
    axes = {
        "io_format": "nchw",
        "dtype": x.dtype,
        "layout": x.layout,
        "bias_mode": "no_bias" if bias is None else "with_bias",
    }
    for name, tagger in INPUT_TAGGERS.items():
        axes[name] = tagger(inputs, axes)
    return axes, inputs


def validate(x, weight, bias=None, *, stride=1, padding=0, dilation=1, groups=1, memory_config=None):
    """Checks a call against the support contract without dispatching it (the C++ op checks the same). Returns
    (axes, inputs)."""
    _check_device_tensor(x, "x")
    if not isinstance(weight, Conv2dWeight):
        raise ValueError(
            f"{OP}: weight must be prepared by aten_conv2d_prepare_weight (a Conv2dWeight), got "
            f"{type(weight).__name__}"
        )
    if not _is_int(groups) or int(groups) != weight.groups:
        raise ValueError(f"{OP}: groups={groups!r} but the weight was prepared for groups={weight.groups}")
    axes, inputs = call_axes(x, weight.shape, bias, stride, padding, dilation, groups)
    if weight.dtype != x.dtype:
        raise ValueError(f"{OP}: input type ({x.dtype}) and weight type ({weight.dtype}) should be the same")
    if bias is not None:
        _check_device_tensor(bias, "bias")
        if tuple(int(v) for v in bias.shape) != (weight.out_channels,):
            raise ValueError(
                f"{OP}: given weight of size {list(weight.shape)}, expected bias to be 1-dimensional with "
                f"{weight.out_channels} elements, but got bias of size {list(bias.shape)}"
            )
        if bias.dtype != x.dtype:
            raise ValueError(f"{OP}: input type ({x.dtype}) and bias type ({bias.dtype}) should be the same")
    _refuse_outside(axes)
    if not _is_dram_interleaved(x.memory_config()):
        raise UnsupportedAxisValue(f"{OP}: x must be DRAM interleaved (got {x.memory_config()})")
    if bias is not None and (bias.layout != ttnn.TILE_LAYOUT or not _is_dram_interleaved(bias.memory_config())):
        raise UnsupportedAxisValue(f"{OP}: the bias must be TILE, DRAM interleaved")
    if memory_config is not None and not _is_dram_interleaved(memory_config):
        raise UnsupportedAxisValue(f"{OP}: output memory_config must be DRAM interleaved (got {memory_config})")
    return axes, inputs


# ---------------------------------------------------------------------------
# Public entry points: the registered C++ operations
# ---------------------------------------------------------------------------

aten_conv2d_prepare_weight = ttnn.aten_conv2d_prepare_weight
aten_conv2d = ttnn.aten_conv2d
