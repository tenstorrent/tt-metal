# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""aten_mm — PyTorch's mm / bmm / matmul / F.linear on device tensors (registry model).

C = op(A) @ op(B): A logical (..., M, K) (stored (..., K, M) with transpose_a), B logical (K, N) or
(..., K, N) (stored (N, K) / (..., N, K) with transpose_b). Output (..., M, N), a.dtype, TILE, DRAM
interleaved. B may be block float (bfloat8_b / bfloat4_b) against a bfloat16 A: BLOCK_FLOAT_B.

The operation is the native C++ ttnn.aten_mm (ttnn/cpp/ttnn/operations/aten_mm), which checks this support
contract and refuses inputs outside it with the same exceptions. This file keeps the contract tables
(INPUT_TAGGERS / SUPPORTED / EXCLUSIONS), validate() for checking the contract without dispatching, and the
public entry point.

INVALID is not declared here: structurally-impossible cells live in eval/golden_tests/aten_mm/feature_spec.py.
"""

from __future__ import annotations

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

TILE = 32

# ---------------------------------------------------------------------------------------------------------------
# Logical shapes (the taggers and the contract reason about the LOGICAL operands)
# ---------------------------------------------------------------------------------------------------------------


def _swap_last_two(shape):
    shape = tuple(shape)
    return shape[:-2] + (shape[-1], shape[-2])


def logical_shapes(a_stored_shape, b_stored_shape, transpose_a=False, transpose_b=False):
    """(A_logical, B_logical) from the stored shapes and the flags."""
    a_shape = _swap_last_two(a_stored_shape) if transpose_a else tuple(a_stored_shape)
    b_shape = _swap_last_two(b_stored_shape) if transpose_b else tuple(b_stored_shape)
    return a_shape, b_shape


# ---------------------------------------------------------------------------------------------------------------
# 1. INPUT_TAGGERS — over the logical shapes inputs = (A_shape, B_shape)
# ---------------------------------------------------------------------------------------------------------------


def tag_alignment(inputs, axes):
    """ "tile_aligned" iff M, K and N are all multiples of 32."""
    a_shape, b_shape = inputs
    m, k, n = a_shape[-2], a_shape[-1], b_shape[-1]
    return "tile_aligned" if (m % TILE == 0 and k % TILE == 0 and n % TILE == 0) else "non_aligned"


def tag_weight_batch(inputs, axes):
    """ "batched" iff B has a leading dim > 1 (one B per batch); else one B shared by every batch of A."""
    _, b_shape = inputs
    return "batched" if any(d > 1 for d in b_shape[:-2]) else "single"


INPUT_TAGGERS = {
    "alignment": tag_alignment,
    "weight_batch": tag_weight_batch,
}


# ---------------------------------------------------------------------------------------------------------------
# 2. SUPPORTED
# ---------------------------------------------------------------------------------------------------------------

SUPPORTED = {
    "dtype": [ttnn.bfloat16, ttnn.float32],
    "layout": [ttnn.TILE_LAYOUT],
    "transpose_a": [False, True],
    "transpose_b": [False, True],
    "alignment": ["tile_aligned", "non_aligned"],
    "weight_batch": ["single", "batched"],
    "bias": [False, True],
}


# ---------------------------------------------------------------------------------------------------------------
# 3. EXCLUSIONS
# ---------------------------------------------------------------------------------------------------------------

EXCLUSIONS = []

# The output's activation, applied to the product (+ bias) before its single rounding (the epilogue; outside the registry
# axes: the backend reaches it only through its fusions, the torch API is unchanged): "gelu" (torch's erf form),
# "gelu_tanh" (torch's approximate='tanh'), "silu", "relu"; None / "none": no activation. bfloat16 A only. Golden tests:
# eval/golden_tests/aten_mm/test_epilogue.py.
ACTIVATIONS = (None, "none", "gelu", "gelu_tanh", "silu", "relu")

# The epilogue's residual (outside the registry axes, reached only through the backend's fusions, like ACTIVATIONS): a
# tensor of the output's shape, A's dtype and layout, DRAM interleaved, added to the product (+ bias) in float32 before
# the activation and the single rounding. bfloat16 A only. Golden tests: eval/golden_tests/aten_mm/test_epilogue.py.

# A block-float B against a bfloat16 A (outside the registry axes, which describe A): a weight held in bfloat8_b /
# bfloat4_b, as tt-metal's models hold their weights, read as it is (the matrix unit unpacks its blocks). B as matmul
# reads it (transpose_b=False) with K a multiple of 32; the output is A's dtype. Golden tests:
# eval/golden_tests/aten_mm/test_block_float.py.
BLOCK_FLOAT_B = (ttnn.bfloat8_b, ttnn.bfloat4_b)


# ---------------------------------------------------------------------------------------------------------------
# Compute kernel config
# ---------------------------------------------------------------------------------------------------------------


def default_compute_kernel_config():
    """A fresh config on every call (callers may mutate it): HiFi4, fp32 DEST accumulation, half-sync DEST."""
    return ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        dst_full_sync_en=False,
    )


def _resolve_compute_kernel_config(compute_kernel_config):
    return default_compute_kernel_config() if compute_kernel_config is None else compute_kernel_config


# ---------------------------------------------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------------------------------------------


def _leading(shape):
    """Leading (batch) dims with leading 1s stripped — broadcast-equivalent spelling."""
    lead = list(shape[:-2])
    while lead and lead[0] == 1:
        lead.pop(0)
    return tuple(lead)


def _check_bias(bias, a, n):
    """bias: None, or a device tensor of A's dtype and layout, DRAM interleaved, logical shape (N,) or (1, N)."""
    if bias is None:
        return
    if not isinstance(bias, ttnn.Tensor):
        raise ValueError("aten_mm: bias must be a ttnn.Tensor or None")
    if bias.dtype != a.dtype or bias.layout != a.layout:
        raise ValueError(f"aten_mm: bias must have A's dtype and layout, got {bias.dtype} / {bias.layout}")
    shape = tuple(bias.shape)
    if shape not in ((n,), (1, n)):
        raise ValueError(f"aten_mm: bias must have shape ({n},) or (1, {n}), got {list(shape)}")
    if not ttnn.is_tensor_storage_on_device(bias):
        raise ValueError("aten_mm: bias must be on device")
    mc = bias.memory_config()
    if mc.buffer_type != ttnn.BufferType.DRAM or mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        raise ValueError(f"aten_mm: bias must be DRAM interleaved, got {mc}")


def _check_contract(a, b, transpose_a, transpose_b, compute_kernel_config, bias=None):
    """Contract violations raise ValueError — never a support refusal (checked before SUPPORTED)."""
    if not isinstance(a, ttnn.Tensor) or not isinstance(b, ttnn.Tensor):
        raise ValueError("aten_mm: a and b must be ttnn.Tensor")
    if len(a.shape) < 2 or len(b.shape) < 2:
        raise ValueError(f"aten_mm: a and b must have rank >= 2, got {list(a.shape)} and {list(b.shape)}")
    if a.dtype != b.dtype and not (b.dtype in BLOCK_FLOAT_B and a.dtype == ttnn.bfloat16):
        raise ValueError(f"aten_mm: a and b must have the same dtype, got {a.dtype} and {b.dtype}")
    if a.layout != b.layout:
        raise ValueError(f"aten_mm: a and b must have the same layout, got {a.layout} and {b.layout}")
    a_shape, b_shape = logical_shapes(a.shape, b.shape, transpose_a, transpose_b)
    m, k_a = a_shape[-2], a_shape[-1]
    k_b, n = b_shape[-2], b_shape[-1]
    if k_a != k_b:
        raise ValueError(f"aten_mm: K of A ({k_a}) != K of B ({k_b}) (logical A {a_shape}, logical B {b_shape})")
    if m == 0 or k_a == 0 or n == 0 or any(d == 0 for d in a_shape[:-2]):
        raise ValueError(f"aten_mm: empty operands are not allowed (logical A {a_shape}, logical B {b_shape})")
    if tag_weight_batch((a_shape, b_shape), {}) == "batched" and _leading(b_shape) != _leading(a_shape):
        raise ValueError(
            f"aten_mm: a batched B must have A's leading dims, got A {list(a_shape[:-2])} and B {list(b_shape[:-2])}"
        )
    for name, t in (("a", a), ("b", b)):
        if not ttnn.is_tensor_storage_on_device(t):
            raise ValueError(f"aten_mm: {name} must be on device")
        mc = t.memory_config()
        if mc.buffer_type != ttnn.BufferType.DRAM or mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
            raise ValueError(f"aten_mm: {name} must be DRAM interleaved, got {mc}")
    if not compute_kernel_config.fp32_dest_acc_en:
        raise ValueError("aten_mm: fp32_dest_acc_en=False is not allowed (the op accumulates in float32)")
    _check_bias(bias, a, n)


def _output_shape(a, b, transpose_a, transpose_b):
    """torch.broadcast_shapes(A_lead, B_lead) + (M, N), as the C++ compute_output_specs."""
    a_shape, b_shape = logical_shapes(a.shape, b.shape, transpose_a, transpose_b)
    a_lead, b_lead = list(a_shape[:-2]), list(b_shape[:-2])
    rank = max(len(a_lead), len(b_lead))
    a_lead = [1] * (rank - len(a_lead)) + a_lead
    b_lead = [1] * (rank - len(b_lead)) + b_lead
    return tuple(max(x, y) for x, y in zip(a_lead, b_lead)) + (a_shape[-2], b_shape[-1])


def _check_residual(residual, a, b, transpose_a, transpose_b):
    """residual: None, or a device tensor of the output's shape, A's dtype and layout, DRAM interleaved."""
    if residual is None:
        return
    if not isinstance(residual, ttnn.Tensor):
        raise ValueError("aten_mm: residual must be a ttnn.Tensor or None")
    if residual.dtype != a.dtype or residual.layout != a.layout:
        raise ValueError(f"aten_mm: residual must have A's dtype and layout, got {residual.dtype} / {residual.layout}")
    if not ttnn.is_tensor_storage_on_device(residual):
        raise ValueError("aten_mm: residual must be on device")
    mc = residual.memory_config()
    if mc.buffer_type != ttnn.BufferType.DRAM or mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        raise ValueError(f"aten_mm: residual must be DRAM interleaved, got {mc}")
    expected = _output_shape(a, b, transpose_a, transpose_b)
    if tuple(residual.shape) != expected:
        raise ValueError(f"aten_mm: residual must have the output's shape {list(expected)}, got {list(residual.shape)}")


def _axes(a, b, transpose_a, transpose_b, bias=None):
    axes = {
        "dtype": a.dtype,
        "layout": a.layout,
        "transpose_a": bool(transpose_a),
        "transpose_b": bool(transpose_b),
        "bias": bias is not None,
    }
    inputs = logical_shapes(a.shape, b.shape, transpose_a, transpose_b)
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger(inputs, axes)
    return axes


def validate(
    a,
    b,
    *,
    transpose_a=False,
    transpose_b=False,
    bias=None,
    compute_kernel_config=None,
    activation=None,
    residual=None,
):
    """Runtime gate: 1. contract (ValueError), 2. SUPPORTED (UnsupportedAxisValue), 3. EXCLUSIONS (ExcludedCell)."""
    _check_contract(a, b, transpose_a, transpose_b, _resolve_compute_kernel_config(compute_kernel_config), bias)
    if activation not in ACTIVATIONS:
        raise ValueError(f"aten_mm: activation must be one of {ACTIVATIONS[1:]} or None, got {activation!r}")
    _check_residual(residual, a, b, transpose_a, transpose_b)

    axes = _axes(a, b, transpose_a, transpose_b, bias)
    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"aten_mm: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")
    if activation not in (None, "none") and a.dtype != ttnn.bfloat16:
        raise UnsupportedAxisValue(f"aten_mm: activation={activation!r} needs a bfloat16 A, got {a.dtype}")
    if residual is not None and a.dtype != ttnn.bfloat16:
        raise UnsupportedAxisValue(f"aten_mm: a residual needs a bfloat16 A, got {a.dtype}")
    if b.dtype in BLOCK_FLOAT_B:
        if transpose_b:
            raise UnsupportedAxisValue(f"aten_mm: a {b.dtype} B stored transposed (transpose_b) is not supported")
        k = logical_shapes(a.shape, b.shape, transpose_a, transpose_b)[0][-1]
        if k % TILE:
            raise UnsupportedAxisValue(f"aten_mm: a {b.dtype} B needs K a multiple of {TILE}, got K = {k}")
    for exc in EXCLUSIONS:
        if all(axes.get(key) == value for key, value in exc.items()):
            raise ExcludedCell(f"aten_mm: unsupported combination (refinement candidate): {exc}")
    return axes


# ---------------------------------------------------------------------------------------------------------------
# Public entry point: the registered C++ operation
# ---------------------------------------------------------------------------------------------------------------

aten_mm = ttnn.aten_mm
