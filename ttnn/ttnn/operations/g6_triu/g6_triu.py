# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""g6_triu: torch.triu(x, diagonal) on a (1, 1, H, W) bfloat16 TILE DRAM-interleaved tensor, bit for bit.

One device program per call (ttnn.generic_op), two data-movement kernels, no compute kernel:
tiles are classified keep / edge / zero from their position and `diagonal`; zero tiles are never
read and are written from a core-local +0.0 page, edge tiles get their row prefixes cleared in L1
by RISC-V stores, so no kept value passes through an engine. See op_design.md.
"""

from __future__ import annotations

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from . import g6_triu_program_descriptor as _pd
from .g6_triu_program_descriptor import TILE_DIM, G6TriuPlan, compute_plan, create_program_descriptor


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS
# ---------------------------------------------------------------------------


def tag_dtype(inputs, axes):
    return inputs[0]["dtype"]


def tag_layout(inputs, axes):
    return inputs[0]["layout"]


INPUT_TAGGERS = {
    "dtype": tag_dtype,
    "layout": tag_layout,
}


# ---------------------------------------------------------------------------
# 2. SUPPORTED
# ---------------------------------------------------------------------------

SUPPORTED = {
    "dtype": [ttnn.bfloat16],
    "layout": [ttnn.TILE_LAYOUT],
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
        raise ValueError(f"g6_triu: input_tensor must be a ttnn.Tensor, got {type(input_tensor).__name__}")
    if isinstance(diagonal, bool) or not isinstance(diagonal, int):
        raise ValueError(f"g6_triu: diagonal must be an int, got {type(diagonal).__name__}")
    if not ttnn.is_tensor_storage_on_device(input_tensor):
        raise ValueError("g6_triu: input_tensor must be on device")
    mc = input_tensor.memory_config()
    if mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED or mc.buffer_type != ttnn.BufferType.DRAM:
        raise ValueError(f"g6_triu: input_tensor must be DRAM interleaved, got {mc}")
    shape = tuple(input_tensor.shape)
    if len(shape) != 4 or shape[0] != 1 or shape[1] != 1:
        raise ValueError(f"g6_triu: input_tensor must have shape (1, 1, H, W), got {shape}")
    H, W = shape[-2], shape[-1]
    if H <= 0 or W <= 0 or H % TILE_DIM or W % TILE_DIM:
        raise ValueError(f"g6_triu: H and W must be positive multiples of {TILE_DIM}, got {H} x {W}")
    if input_tensor.layout == ttnn.TILE_LAYOUT and tuple(input_tensor.tile.tile_shape) != (TILE_DIM, TILE_DIM):
        raise ValueError(f"g6_triu: tile shape must be (32, 32), got {tuple(input_tensor.tile.tile_shape)}")


def validate(input_tensor, diagonal=0):
    axes = {
        "dtype": input_tensor.dtype,
        "layout": input_tensor.layout,
    }

    # 1. SUPPORTED — per-axis
    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"g6_triu: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")

    # 2. EXCLUSIONS — cell-level inside SUPPORTED
    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"g6_triu: unsupported combination (refinement candidate): {exc}")

    # 3. Structural — ValueError
    _validate_structure(input_tensor, diagonal)


# ---------------------------------------------------------------------------
# Plan (BB-08: reportable)
# ---------------------------------------------------------------------------


def g6_triu_plan(input_tensor) -> G6TriuPlan:
    """The plan a call selects: num_cores, block_tiles, eff_depth, num_blocks_max, footprint."""
    grid = input_tensor.device().compute_with_storage_grid_size()
    return compute_plan(
        tuple(int(s) for s in input_tensor.shape),
        int(input_tensor.buffer_page_size()),
        (int(grid.x), int(grid.y)),
        _pd.CB_DEPTH_BLOCKS,
        _pd.MIN_TILES_PER_CORE,
        _pd.BLOCK_TILES_REQUEST,
        _pd.CORE_ASSIGNMENT,
        _pd.READER_ZERO_SHARE,
        _pd.READER_NZ_SHARE,
        _pd.EDGE_MASK_RISC,
        _pd.SHARE_DEN,
        _dram_banks(input_tensor) if _pd.BANK_STAGGER else 0,
    )


def _dram_banks(input_tensor) -> int:
    g = input_tensor.device().dram_grid_size()
    return int(g.x) * int(g.y)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def g6_triu(input_tensor: ttnn.Tensor, diagonal: int = 0) -> ttnn.Tensor:
    validate(input_tensor, diagonal)

    H, W = int(input_tensor.shape[-2]), int(input_tensor.shape[-1])
    d = max(-H, min(W, diagonal))  # R5: any Python int -> [-H, W], same result as torch

    plan = g6_triu_plan(input_tensor)
    output_tensor = ttnn.allocate_tensor_on_device(
        ttnn.Shape(list(input_tensor.shape)),
        input_tensor.dtype,
        input_tensor.layout,
        input_tensor.device(),
        input_tensor.memory_config(),
    )
    program_descriptor = create_program_descriptor(plan, input_tensor, output_tensor, d)
    return ttnn.generic_op([input_tensor, output_tensor], program_descriptor)
