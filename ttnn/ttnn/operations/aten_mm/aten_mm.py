# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""aten_mm — PyTorch's mm / bmm / matmul / F.linear on device tensors (registry model).

C = op(A) @ op(B): A logical (..., M, K) (stored (..., K, M) with transpose_a), B logical (K, N) or
(..., K, N) (stored (N, K) / (..., N, K) with transpose_b). Output (..., M, N), a.dtype, TILE, DRAM
interleaved. One `ttnn.generic_op` dispatch per call (reader + compute + writer).

INVALID is not declared here: structurally-impossible cells live in eval/golden_tests/aten_mm/feature_spec.py.
"""

from __future__ import annotations

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from .aten_mm_program_descriptor import TILE, MatmulGeometry, create_program_descriptor, div_up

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
# 2. SUPPORTED — one entry per feature_spec TARGET axis
#    Phase 0: regime bf16_out2d_dram.
#    Refinement 1: transpose_b=True (reader page n*Kt + k, matmul_block<transpose>), non_aligned (reader K-pad
#    zero-fill of both operands in L1), batched B (batch axis unfolded: batch_groups = tensor_batch).
#    Refinement 2: float32 via regime fp32_sfpu_rank1 (SFPU rank-1 updates, fp32 accumulators resident in DEST,
#    B staged unpack-to-dest fp32); same reader / writer / work split, so every axis value above composes.
#    Refinement 4: transpose_a=True — the reader / A-multicast injector land the STORED (k, m) A tiles (page
#    k*Mt + m per image, K padding zeroed along the stored rows); bf16 transposes each K-window in place in L1
#    (matmul_block PreKBlockFn over the cb_a_stored alias of cb_a_chunk), float32 reads A transposed in the splat.
#    Refinement 5 (perf, no SUPPORTED change): bfloat16 shapes whose output fills at most half the grid split K over
#    several cores per output block (regime bf16_splitk_combine; fp32 partials combined on the block's root core).
#    Perf (no SUPPORTED change): the float32 engine sweeps only the valid rows of each A tile, and splits K over the
#    grid with a combine tree when its cost model says an under-filled output wins (fp32_split_k).
#    Refinement 7: bias=True — a (N,) / (1, N) row bias added to the fp32 sum once per output block by the core that
#    finishes it (bf16: DEST preload or the downcast's FPU row-broadcast add; float32: SFPU row-broadcast add in DEST),
#    on every regime above.
#    Refinements 7b / 7c (perf, no SUPPORTED change): bfloat16 blockings on a 2-D block grid run on the 2D multicast map
#    (A along block-rows, B along block-columns): whole-K panels resident (7b), or, when they do not fit L1, streamed
#    rows (B resident, A in row slices through a handshake ring) or K-streamed panels (both in K windows) (7c).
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
    """bias: None, or a device tensor of A's dtype and layout, DRAM interleaved, logical shape (N,) or (1, N): added to
    every row of the product (F.linear's bias, addmm's row bias)."""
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
    if a.dtype != b.dtype:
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


def validate(a, b, *, transpose_a=False, transpose_b=False, bias=None, compute_kernel_config=None):
    """Runtime gate: 1. contract (ValueError), 2. SUPPORTED (UnsupportedAxisValue), 3. EXCLUSIONS (ExcludedCell)."""
    _check_contract(a, b, transpose_a, transpose_b, _resolve_compute_kernel_config(compute_kernel_config), bias)

    axes = _axes(a, b, transpose_a, transpose_b, bias)
    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"aten_mm: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")
    for exc in EXCLUSIONS:
        if all(axes.get(key) == value for key, value in exc.items()):
            raise ExcludedCell(f"aten_mm: unsupported combination (refinement candidate): {exc}")
    return axes


# ---------------------------------------------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------------------------------------------


def _output_shape(a_shape, b_shape):
    """torch.broadcast_shapes(A_lead, B_lead) + (M, N)."""
    a_lead, b_lead = list(a_shape[:-2]), list(b_shape[:-2])
    rank = max(len(a_lead), len(b_lead))
    a_lead = [1] * (rank - len(a_lead)) + a_lead
    b_lead = [1] * (rank - len(b_lead)) + b_lead
    lead = [max(x, y) for x, y in zip(a_lead, b_lead)]
    return lead + [a_shape[-2], b_shape[-1]]


def aten_mm(
    a: ttnn.Tensor,
    b: ttnn.Tensor,
    *,
    transpose_a: bool = False,
    transpose_b: bool = False,
    bias: ttnn.Tensor = None,
    compute_kernel_config: ttnn.ComputeConfigDescriptor = None,
) -> ttnn.Tensor:
    """C = op(A) @ op(B) (+ bias, a row vector added to every row: F.linear / addmm). See module docstring."""
    axes = validate(
        a, b, transpose_a=transpose_a, transpose_b=transpose_b, bias=bias, compute_kernel_config=compute_kernel_config
    )
    compute_config = _resolve_compute_kernel_config(compute_kernel_config)

    a_shape, b_shape = logical_shapes(a.shape, b.shape, transpose_a, transpose_b)
    m, k, n = a_shape[-2], a_shape[-1], b_shape[-1]
    batch = 1
    for d in a_shape[:-2]:
        batch *= d
    geometry = MatmulGeometry(
        batch=batch,
        m_tiles_per_image=div_up(m, TILE),
        tensor_k_tiles=div_up(k, TILE),
        k_pad_valid=k % TILE,
        tensor_n_tiles=div_up(n, TILE),
        fold_batch=(axes["weight_batch"] == "single"),
        m_rows_last=m % TILE or TILE,  # float32 engine: valid rows of each image's last M tile
    )

    device = a.device()
    # allocate_tensor_on_device takes positional args only.
    output = ttnn.allocate_tensor_on_device(
        ttnn.Shape(_output_shape(a_shape, b_shape)),
        a.dtype,
        ttnn.TILE_LAYOUT,
        device,
        ttnn.DRAM_MEMORY_CONFIG,
    )
    program_descriptor = create_program_descriptor(
        a,
        b,
        output,
        geometry,
        transpose_a=transpose_a,
        transpose_b=transpose_b,
        compute_config=compute_config,
        bias=bias,
    )
    # Output tensor last.
    io_tensors = [a, b, output] if bias is None else [a, b, bias, output]
    return ttnn.generic_op(io_tensors, program_descriptor)
