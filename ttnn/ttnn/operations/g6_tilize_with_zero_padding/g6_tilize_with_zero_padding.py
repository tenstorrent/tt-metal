# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""g6_tilize_with_zero_padding: ROW_MAJOR (d0, d1, H, W) -> TILE (d0, d1, Hp, Wp), padding = +0.0.

One device program per call (one ttnn.generic_op dispatch). Regime R-grid of op_design.md:
(tile_row x column-block) units spread across the grid; the reader zero-fills the padding rows of
each image's last tile row in L1; compute tilizes with UInt16 CBs (bit-exact); the writer stores
whole tiles.
"""

from __future__ import annotations

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from .g6_tilize_with_zero_padding_program_descriptor import get_program_descriptor, padded_shape


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS
# ---------------------------------------------------------------------------


def tag_alignment(inputs, axes):
    shape = inputs[0]
    h, w = shape[-2], shape[-1]
    if w % 32 != 0:
        return "w_non_aligned"
    if h % 32 != 0:
        return "h_non_aligned"
    return "tile_aligned"


INPUT_TAGGERS = {
    "alignment": tag_alignment,
}


# ---------------------------------------------------------------------------
# 2. SUPPORTED (Phase 0 == TARGET)
# ---------------------------------------------------------------------------

SUPPORTED = {
    "dtype": [ttnn.bfloat16],
    "layout": [ttnn.ROW_MAJOR_LAYOUT],
    "alignment": ["h_non_aligned"],
}


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS
# ---------------------------------------------------------------------------

EXCLUSIONS = []


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------


def _validate_structure(input_tensor):
    if not isinstance(input_tensor, ttnn.Tensor):
        raise ValueError(f"g6_tilize_with_zero_padding: expected a ttnn.Tensor, got {type(input_tensor).__name__}")
    if not ttnn.is_tensor_storage_on_device(input_tensor):
        raise ValueError("g6_tilize_with_zero_padding: input_tensor must be on device")
    if len(input_tensor.shape) != 4:
        raise ValueError(f"g6_tilize_with_zero_padding: input must have rank 4, got rank {len(input_tensor.shape)}")
    mc = input_tensor.memory_config()
    if mc.buffer_type != ttnn.BufferType.DRAM or mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        raise ValueError(f"g6_tilize_with_zero_padding: input must be DRAM interleaved, got {mc!r}")


def validate(input_tensor):
    _validate_structure(input_tensor)

    axes = {
        "dtype": input_tensor.dtype,
        "layout": input_tensor.layout,
    }
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger((tuple(input_tensor.shape),), axes)

    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"g6_tilize_with_zero_padding: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")

    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"g6_tilize_with_zero_padding: unsupported combination (refinement candidate): {exc}")


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def g6_tilize_with_zero_padding(input_tensor: ttnn.Tensor) -> ttnn.Tensor:
    """Tilize a bf16 ROW_MAJOR DRAM tensor, zero-padding H and W up to multiples of 32."""
    validate(input_tensor)

    device = input_tensor.device()
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape(list(padded_shape(tuple(input_tensor.shape)))),
        input_tensor.dtype,
        ttnn.TILE_LAYOUT,
        device,
        input_tensor.memory_config(),
    )
    descriptor = get_program_descriptor(device, input_tensor, out)
    return ttnn.generic_op([input_tensor, out], descriptor)
