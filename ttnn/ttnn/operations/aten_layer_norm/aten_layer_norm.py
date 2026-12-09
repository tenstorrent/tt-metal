# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""aten_layer_norm -- torch's native_layer_norm on device tensors as one ttnn op, with ATen's (GPU) semantics.

    k = len(normalized_shape), N = prod(normalized_shape); per group of the last k dims of x:
    mean = sum(x) / N,  var = sum((x - mean)^2) / N (biased),  rstd = 1 / sqrt(var + eps)
    out  = (x - mean) * rstd * weight + bias

    aten_layer_norm(x, normalized_shape, weight=None, bias=None, eps=1e-5, *, stats=True, memory_config=None)
        -> (out, mean, rstd)

- out: x's shape and dtype, TILE, zeros in its tile padding.
- mean, rstd: shape x.shape[:-k] + (1,) * k, float32 for a float32 and a bfloat16 x (torch's GPU semantics), TILE,
  zeros in their tile padding.
- stats=False: (out, None, None) -- torch's layer_norm. stats=True is native_layer_norm.
- weight, bias: None or ttnn tensors of shape normalized_shape, x's dtype and layout.

The operation is the native C++ ttnn.aten_layer_norm (ttnn/cpp/ttnn/operations/aten_layer_norm), which checks this
support contract and refuses inputs outside it with the same exceptions (ValueError for a malformed call,
UnsupportedAxisValue for a cell outside SUPPORTED or a call no exact-statistics plan takes). Every operation on a
float32 value runs on the vector unit at fp32 in DEST (the exact-statistics path, kernels in the C++ op's
device/kernels); rows too wide for one core's L1 take the exact width split. This file keeps the contract tables
(INPUT_TAGGERS / SUPPORTED / EXCLUSIONS), validate() for checking the contract without dispatching, and the public
entry point.
"""

from __future__ import annotations

import numbers

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

TILE = 32


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS -- over inputs = (x_shape, normalized_shape), from the shapes alone
# ---------------------------------------------------------------------------


def tag_norm_dims(inputs, axes):
    """last | last_two | beyond_two: k = len(normalized_shape)."""
    _, normalized_shape = inputs
    k = len(normalized_shape)
    if k <= 1:
        return "last"
    return "last_two" if k == 2 else "beyond_two"


def tag_alignment(inputs, axes):
    """tile_aligned | w_non_aligned | h_non_aligned: x's last dim (W), else its second-to-last (H), not a multiple
    of 32. A rank-1 shape (W,) counts as (1, W)."""
    shape, _ = inputs
    w = shape[-1] if len(shape) >= 1 else 1
    h = shape[-2] if len(shape) >= 2 else 1
    if w % TILE:
        return "w_non_aligned"
    if h % TILE:
        return "h_non_aligned"
    return "tile_aligned"


INPUT_TAGGERS = {"norm_dims": tag_norm_dims, "alignment": tag_alignment}


# ---------------------------------------------------------------------------
# 2. SUPPORTED
# ---------------------------------------------------------------------------

SUPPORTED = {
    "dtype": [ttnn.bfloat16, ttnn.float32],
    "layout": [ttnn.TILE_LAYOUT],
    "affine": ["weight_bias", "weight", "bias", "none"],
    "stats": [False, True],
    "norm_dims": ["last", "last_two", "beyond_two"],
    "alignment": ["tile_aligned", "w_non_aligned", "h_non_aligned"],
}


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS
# ---------------------------------------------------------------------------

EXCLUSIONS = []


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------


def _shape_list(shape):
    return [int(d) for d in shape]


def _affine_tag(weight, bias):
    if weight is not None and bias is not None:
        return "weight_bias"
    if weight is not None:
        return "weight"
    if bias is not None:
        return "bias"
    return "none"


def _on_device(tensor):
    try:
        return tensor.storage_type() == ttnn.StorageType.DEVICE and tensor.is_allocated()
    except Exception:  # noqa: BLE001 -- anything else is "not a device tensor"
        return False


def _check_call(x, normalized_shape, weight, bias, eps, stats, memory_config):
    """Malformed calls (ValueError), before any support decision. Returns (x_shape, normalized_shape)."""
    if not isinstance(x, ttnn.Tensor) or not _on_device(x):
        raise ValueError("aten_layer_norm: x must be a ttnn.Tensor allocated on a device")
    shape = _shape_list(x.shape)
    try:
        norm = [int(d) for d in normalized_shape]
    except TypeError:
        raise ValueError(f"aten_layer_norm: normalized_shape must be a sequence of ints, got {normalized_shape!r}")
    k = len(norm)
    if k == 0:
        raise ValueError(
            "aten_layer_norm: Expected normalized_shape to be at least 1-dimensional, i.e., containing at least one "
            "element, but got normalized_shape = []"
        )
    if k > len(shape) or shape[len(shape) - k :] != norm:
        raise ValueError(
            f"aten_layer_norm: Given normalized_shape={norm}, expected input with shape [*, "
            f"{', '.join(map(str, norm))}], but got input of size{shape}"
        )
    if any(d == 0 for d in norm):
        raise ValueError(f"aten_layer_norm: normalized_shape={norm} has groups of zero elements")
    if x.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        raise ValueError("aten_layer_norm: x must be interleaved (DRAM or L1); sharded x is not part of the contract")
    for name, p in (("weight", weight), ("bias", bias)):
        if p is None:
            continue
        if not isinstance(p, ttnn.Tensor) or not _on_device(p) or p.device().id() != x.device().id():
            raise ValueError(f"aten_layer_norm: {name} must be a ttnn.Tensor on x's device, or None")
        if _shape_list(p.shape) != norm:
            raise ValueError(
                f"aten_layer_norm: Expected {name} to be of same shape as normalized_shape, but got {name} of shape "
                f"{_shape_list(p.shape)} and normalized_shape = {norm}"
            )
        if p.dtype != x.dtype or p.layout != x.layout:
            raise ValueError(
                f"aten_layer_norm: {name} must have x's dtype and layout ({x.dtype}, {x.layout}), got "
                f"({p.dtype}, {p.layout})"
            )
    if isinstance(eps, bool) or not isinstance(eps, numbers.Real):
        raise ValueError(f"aten_layer_norm: eps must be a real number, got {eps!r}")
    if not isinstance(stats, bool):
        raise ValueError(f"aten_layer_norm: stats must be a bool, got {stats!r}")
    if memory_config is not None and (
        not isinstance(memory_config, ttnn.MemoryConfig)
        or memory_config.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED
    ):
        raise ValueError("aten_layer_norm: memory_config must be an interleaved ttnn.MemoryConfig, or None")
    return tuple(shape), tuple(norm)


def validate(x, normalized_shape, weight=None, bias=None, eps=1e-5, *, stats=True, memory_config=None):
    """Runtime gate: ValueError for a malformed call, then UnsupportedAxisValue / ExcludedCell (NotImplementedError)
    for a cell outside SUPPORTED or inside EXCLUSIONS. Returns the call's axes cell. (The C++ op also refuses a call
    no exact-statistics plan takes, which needs the planner.)"""
    inputs = _check_call(x, normalized_shape, weight, bias, eps, stats, memory_config)
    axes = {"dtype": x.dtype, "layout": x.layout, "affine": _affine_tag(weight, bias), "stats": stats}
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger(inputs, axes)
    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"aten_layer_norm: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")
    for exc in EXCLUSIONS:
        if all(axes.get(key) == value for key, value in exc.items()):
            cell = ", ".join(f"{key}={value!r}" for key, value in exc.items())
            raise ExcludedCell(f"aten_layer_norm: unsupported combination (refinement candidate): {cell}")
    return axes


# ---------------------------------------------------------------------------
# Public entry point: the registered C++ operation
# ---------------------------------------------------------------------------

aten_layer_norm = ttnn.aten_layer_norm
