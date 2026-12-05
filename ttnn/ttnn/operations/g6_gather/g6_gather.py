# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""g6_gather: torch.gather(x, 3, idx) on TILE / DRAM-interleaved tensors, bit for bit.

One device program per call (ttnn.generic_op) with two dataflow kernels: the reader reads the
index on device and addresses x from it, the writer selects the elements and stores the result.
No compute kernel: nothing is computed, every bit is copied by RISC-V integer loads/stores.
See op_design.md (Blocking Model: regime A "window_lookup" / regime B "row_group_stream").
"""

from __future__ import annotations

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from .g6_gather_program_descriptor import G6GatherPlan, compute_plan, create_program_descriptor


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS
# ---------------------------------------------------------------------------


def tag_alignment(inputs, axes):
    """(x_shape, index_shape) -> "w_non_aligned" | "h_non_aligned" | "tile_aligned"."""
    x_shape, idx_shape = inputs[0], inputs[1]
    if x_shape[-1] % 32 or idx_shape[-1] % 32:
        return "w_non_aligned"
    if x_shape[-2] % 32 or idx_shape[-2] % 32:
        return "h_non_aligned"
    return "tile_aligned"


INPUT_TAGGERS = {
    "alignment": tag_alignment,
}


# ---------------------------------------------------------------------------
# 2. SUPPORTED
# ---------------------------------------------------------------------------

SUPPORTED = {
    "dtype": [ttnn.bfloat16, ttnn.float32],
    "layout": [ttnn.TILE_LAYOUT],
    "alignment": ["tile_aligned"],
    "dim": [3],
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


def _is_dram_interleaved(t) -> bool:
    mc = t.memory_config()
    return mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED and mc.buffer_type == ttnn.BufferType.DRAM


def _validate_structure(input_tensor, dim, index):
    """Structural ValueErrors (not axes): rank, index dtype/layout, dim range, N/C/H, placement."""
    if len(input_tensor.shape) != 4 or len(index.shape) != 4:
        raise ValueError(
            f"g6_gather: input_tensor and index must have rank 4, got {len(input_tensor.shape)} and {len(index.shape)}"
        )
    if index.dtype != ttnn.uint32:
        raise ValueError(f"g6_gather: index must be ttnn.uint32, got {index.dtype}")
    if index.layout != ttnn.TILE_LAYOUT:
        raise ValueError(f"g6_gather: index must be TILE layout, got {index.layout}")
    if not isinstance(dim, int) or not (-4 <= dim < 4):
        raise ValueError(f"g6_gather: dim must be in [-4, 4), got {dim}")
    if tuple(index.shape)[:3] != tuple(input_tensor.shape)[:3]:
        raise ValueError(
            f"g6_gather: index N, C, H {tuple(index.shape)[:3]} must equal input_tensor's {tuple(input_tensor.shape)[:3]}"
        )
    for name, t in (("input_tensor", input_tensor), ("index", index)):
        if not ttnn.is_tensor_storage_on_device(t):
            raise ValueError(f"g6_gather: {name} must be on device")
        if not _is_dram_interleaved(t):
            raise ValueError(f"g6_gather: {name} must be DRAM interleaved")


def validate(input_tensor, dim, index):
    _validate_structure(input_tensor, dim, index)

    axes = {
        "dtype": input_tensor.dtype,
        "layout": input_tensor.layout,
        "dim": dim % 4,
    }
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger((tuple(input_tensor.shape), tuple(index.shape)), axes)

    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"g6_gather: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")

    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"g6_gather: unsupported combination (refinement candidate): {exc}")

    # Page-id cap and BB-05 L1 bound (ValueError) are checked by the plan.
    g6_gather_plan(input_tensor, dim, index)


# ---------------------------------------------------------------------------
# Plan (BB-08: reportable)
# ---------------------------------------------------------------------------


def g6_gather_plan(input_tensor, dim, index) -> G6GatherPlan:
    """The frozen plan a call selects (regime, block knobs, cores, footprint)."""
    device = input_tensor.device()
    grid = device.compute_with_storage_grid_size()
    return compute_plan(
        tuple(int(s) for s in input_tensor.shape),
        tuple(int(s) for s in index.shape),
        int(input_tensor.element_size()),
        (int(grid.x), int(grid.y)),
        int(ttnn.get_dram_alignment()),
    )


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def g6_gather(input_tensor: ttnn.Tensor, dim: int, index: ttnn.Tensor) -> ttnn.Tensor:
    validate(input_tensor, dim, index)

    plan = g6_gather_plan(input_tensor, dim, index)
    device = input_tensor.device()
    output_tensor = ttnn.allocate_tensor_on_device(
        ttnn.Shape(list(index.shape)),
        input_tensor.dtype,
        ttnn.TILE_LAYOUT,
        device,
        input_tensor.memory_config(),
    )
    program_descriptor = create_program_descriptor(plan, input_tensor, index, output_tensor)
    return ttnn.generic_op([input_tensor, index, output_tensor], program_descriptor)
