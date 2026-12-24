# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""rms_norm_rows: RMSNorm over the last dim of a [1, 1, R, W] bf16 TILE DRAM row block, one device program.

    out[r, :] = x[r, :] / sqrt(mean(x[r, :]^2) + epsilon) * gamma

The work is split over the whole grid as (tile-row groups x hidden blocks); the partial sums of squares are
combined across the cores of a row group inside the same program (see op_design.md).
"""

from __future__ import annotations

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from .rms_norm_rows_program_descriptor import create_program_descriptor


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS
# ---------------------------------------------------------------------------


def tag_alignment(inputs, axes):
    shape = inputs[0]
    if len(shape) >= 2 and shape[-1] % 32 == 0 and shape[-2] % 32 == 0:
        return "tile_aligned"
    return "non_tile_aligned"


def tag_rank(inputs, axes):
    return int(len(inputs[0]))


INPUT_TAGGERS = {
    "alignment": tag_alignment,
    "rank": tag_rank,
}


# ---------------------------------------------------------------------------
# 2. SUPPORTED
# ---------------------------------------------------------------------------

SUPPORTED = {
    "dtype": [ttnn.bfloat16],
    "fp32_dest_acc_en": [True],
    "layout": [ttnn.TILE_LAYOUT],
    "alignment": ["tile_aligned"],
    "rank": [4],
    "gamma_mode": ["gamma"],
    "gamma_dtype": [ttnn.bfloat16],
    "gamma_layout": [ttnn.TILE_LAYOUT],
    "memory_layout": [ttnn.TensorMemoryLayout.INTERLEAVED],
}


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS
# ---------------------------------------------------------------------------

EXCLUSIONS = []


PROPERTIES = {
    "multi_core": {"value": True, "source": "declared"},
    "math_fidelity": {"value": ["LoFi", "HiFi2", "HiFi3", "HiFi4"], "source": "declared"},
}


def default_compute_kernel_config():
    cfg = ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity = ttnn.MathFidelity.HiFi4
    cfg.fp32_dest_acc_en = True
    cfg.math_approx_mode = False
    return cfg


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------


def validate(input_tensor, *, gamma=None, compute_kernel_config=None):
    cfg = compute_kernel_config if compute_kernel_config is not None else default_compute_kernel_config()
    has_gamma = gamma is not None
    axes = {
        "dtype": input_tensor.dtype,
        "layout": input_tensor.layout,
        "fp32_dest_acc_en": bool(cfg.fp32_dest_acc_en),
        "gamma_mode": "gamma" if has_gamma else "no_gamma",
        "gamma_dtype": gamma.dtype if has_gamma else "none",
        "gamma_layout": gamma.layout if has_gamma else "none",
        "memory_layout": input_tensor.memory_config().memory_layout,
    }
    shape = tuple(input_tensor.shape)
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger((shape,), axes)

    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"rms_norm_rows: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")

    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"rms_norm_rows: unsupported combination (refinement candidate): {exc}")

    # Structural contract (not registry axes).
    if shape[0] != 1 or shape[1] != 1:
        raise ValueError(f"rms_norm_rows: input must be [1, 1, R, W], got {list(shape)}")
    g_shape = tuple(gamma.shape)
    if g_shape[-1] != shape[-1]:
        raise ValueError(f"rms_norm_rows: gamma last dim {g_shape[-1]} != input last dim {shape[-1]}")
    if len(g_shape) != 4 or g_shape[0] * g_shape[1] * g_shape[2] != 1:
        raise ValueError(f"rms_norm_rows: gamma must be [1, 1, 1, W], got {list(g_shape)}")
    if input_tensor.memory_config().buffer_type != ttnn.BufferType.DRAM:
        raise UnsupportedAxisValue("rms_norm_rows: input must be DRAM interleaved")
    if gamma.memory_config().buffer_type != ttnn.BufferType.DRAM or (
        gamma.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED
    ):
        raise UnsupportedAxisValue("rms_norm_rows: gamma must be DRAM interleaved")


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def rms_norm_rows(
    input_tensor: ttnn.Tensor,
    *,
    gamma: ttnn.Tensor,
    epsilon: float = 1e-5,
    compute_kernel_config: ttnn.ComputeConfigDescriptor = None,
) -> ttnn.Tensor:
    validate(input_tensor, gamma=gamma, compute_kernel_config=compute_kernel_config)
    cfg = compute_kernel_config if compute_kernel_config is not None else default_compute_kernel_config()

    output_tensor = ttnn.allocate_tensor_on_device(
        ttnn.Shape(list(input_tensor.shape)),
        input_tensor.dtype,
        input_tensor.layout,
        input_tensor.device(),
        ttnn.DRAM_MEMORY_CONFIG,
    )
    program_descriptor = create_program_descriptor(input_tensor, gamma, output_tensor, float(epsilon), cfg)
    return ttnn.generic_op([input_tensor, gamma, output_tensor], program_descriptor)
