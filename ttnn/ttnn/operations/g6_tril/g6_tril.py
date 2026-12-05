# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""g6_tril: torch.tril(x, diagonal) on a bfloat16 TILE DRAM-interleaved [1, 1, H, W] tensor.

One device program per call (ttnn.generic_op), two dataflow kernels and no compute kernel
(regime "store_route", op_design.md): the reader reads only the input tiles the result keeps
and zeroes the dropped positions of the cut tiles with RISC stores in L1; the writer writes every
output tile, the all-zero ones from one resident zero page. Kept elements are bit-exact.
"""

from __future__ import annotations

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from .g6_tril_program_descriptor import G6TrilPlan, compute_plan, create_program_descriptor


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS
# ---------------------------------------------------------------------------


def tag_alignment(inputs, axes):
    """(shape, diagonal) -> "tile_aligned" | "w_non_aligned" | "h_non_aligned"."""
    shape = inputs[0]
    H, W = shape[-2], shape[-1]
    if H % 32 == 0 and W % 32 == 0:
        return "tile_aligned"
    if W % 32 != 0:
        return "w_non_aligned"
    return "h_non_aligned"


INPUT_TAGGERS = {
    "alignment": tag_alignment,
}


# ---------------------------------------------------------------------------
# 2. SUPPORTED
# ---------------------------------------------------------------------------

SUPPORTED = {
    "dtype": [ttnn.bfloat16],
    "layout": [ttnn.TILE_LAYOUT],
    "alignment": ["tile_aligned"],
}


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS
# ---------------------------------------------------------------------------

EXCLUSIONS = []


PROPERTIES = {
    "multi_core": {"value": True, "source": "declared"},
}


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------


def _validate_structure(input_tensor, diagonal):
    if not isinstance(input_tensor, ttnn.Tensor):
        raise ValueError(f"g6_tril: input_tensor must be a ttnn.Tensor, got {type(input_tensor).__name__}")
    if isinstance(diagonal, bool) or not isinstance(diagonal, int):
        raise ValueError(f"g6_tril: diagonal must be a Python int (not bool), got {type(diagonal).__name__}")
    shape = tuple(input_tensor.shape)
    if len(shape) != 4 or shape[0] != 1 or shape[1] != 1:
        raise ValueError(f"g6_tril: input_tensor must have shape [1, 1, H, W], got {list(shape)}")
    if not ttnn.is_tensor_storage_on_device(input_tensor):
        raise ValueError("g6_tril: input_tensor must be on device")
    mc = input_tensor.memory_config()
    if mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED or mc.buffer_type != ttnn.BufferType.DRAM:
        raise ValueError("g6_tril: input_tensor must be DRAM interleaved")


def validate(input_tensor, diagonal=0):
    _validate_structure(input_tensor, diagonal)

    axes = {
        "dtype": input_tensor.dtype,
        "layout": input_tensor.layout,
    }
    inputs = (tuple(int(s) for s in input_tensor.shape), diagonal)
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger(inputs, axes)

    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"g6_tril: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")

    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"g6_tril: unsupported combination (refinement candidate): {exc}")


# ---------------------------------------------------------------------------
# Plan (BB-08: reportable)
# ---------------------------------------------------------------------------


def g6_tril_plan(input_tensor, diagonal=0) -> G6TrilPlan:
    """The frozen plan a call uses (regime, tile geometry, cores, block knobs, L1 footprint)."""
    H, W = int(input_tensor.shape[-2]), int(input_tensor.shape[-1])
    grid = input_tensor.device().compute_with_storage_grid_size()
    tile_bytes = int(input_tensor.tile.get_tile_size(input_tensor.dtype))
    return compute_plan(H, W, (int(grid.x), int(grid.y)), tile_bytes)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def g6_tril(input_tensor: ttnn.Tensor, diagonal: int = 0) -> ttnn.Tensor:
    validate(input_tensor, diagonal)

    plan = g6_tril_plan(input_tensor, diagonal)
    # Rule 6: clamp the unbounded Python int before any narrowing; every j - i lies in
    # [-(H-1), W-1], so the clamp leaves the result unchanged.
    d_eff = max(-plan.H, min(diagonal, plan.W - 1))
    output_tensor = ttnn.allocate_tensor_on_device(
        input_tensor.shape,
        input_tensor.dtype,
        input_tensor.layout,
        input_tensor.device(),
        input_tensor.memory_config(),
    )
    program_descriptor = create_program_descriptor(plan, input_tensor, output_tensor, d_eff)
    return ttnn.generic_op([input_tensor, output_tensor], program_descriptor)
