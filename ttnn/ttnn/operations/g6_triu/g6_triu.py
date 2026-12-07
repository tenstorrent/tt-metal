# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""g6_triu: ttnn.triu, answered by its own device program (bit copy of the kept elements, +0.0 elsewhere).

One device program per call (ttnn.generic_op), two data-movement kernels, no compute kernel:
tiles are classified keep / edge / zero from their position and `diagonal`; zero tiles are never
read and are written from a core-local +0.0 page, edge tiles get their row prefixes cleared in L1
by RISC-V stores, so no kept value passes through an engine. See op_design.md.

R4: takes every call stock ttnn.triu takes (signature: input_tensor, *, diagonal=0, memory_config=None):
any rank, any shape (TILE; ROW_MAJOR needs tile-aligned last two dims, as stock), the dtypes stock takes
(bfloat16, float32, bfloat8_b, bfloat4_b, int32, uint32), DRAM / L1, interleaved / sharded inputs and output
memory configs, zero-volume shapes. The output is always TILE (stock tilizes a ROW_MAJOR input), shaped like the
input, in `memory_config` or else the input's memory config.

Two call contracts (they never overlap: stock takes `diagonal` by keyword only, a positional one is a TypeError):
  * stock form `g6_triu(x)` / `g6_triu(x, diagonal=d, memory_config=mc)`: stock's contract above, diagonal an
    int32 (bool taken as int, TypeError otherwise) with stock's mask j >= int32(i + diagonal);
  * the op's frozen Phase-0 form `g6_triu(x, d)` (positional diagonal, what the golden suite calls): the Phase-0
    contract, unchanged: x is (1, 1, H, W) DRAM interleaved with H, W multiples of 32, d any Python int (not
    bool) clamped to [-H, W] (torch.triu), ValueError otherwise.
"""

from __future__ import annotations

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from . import g6_triu_program_descriptor as _pd
from .g6_triu_program_descriptor import TILE_DIM, G6TriuPlan, compute_plan, create_program_descriptor


class DiagonalTypeError(TypeError, ValueError):
    """`diagonal` is not an int in int32 range: stock raises TypeError (its binding takes an int32); the
    Phase-0 contract (and the golden suite) expects ValueError, so this is both."""


_INT32_MIN, _INT32_MAX = -(2**31), 2**31 - 1
_UNSET = object()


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
    # R4: every dtype stock ttnn.triu takes (uint16 / uint8 are refused by stock with RuntimeError; so are they
    # here: UnsupportedAxisValue is a NotImplementedError, a RuntimeError).
    "dtype": [ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b, ttnn.bfloat4_b, ttnn.int32, ttnn.uint32],
    "layout": [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT],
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


def _validate_structure(input_tensor, diagonal, memory_config):
    # Same kinds of error as stock: TypeError for a bad argument type, RuntimeError for a tensor stock refuses.
    if not isinstance(input_tensor, ttnn.Tensor):
        raise TypeError(f"g6_triu: input_tensor must be a ttnn.Tensor, got {type(input_tensor).__name__}")
    if not isinstance(diagonal, int):  # bool is an int (stock takes True as 1)
        raise DiagonalTypeError(f"g6_triu: diagonal must be an int, got {type(diagonal).__name__}")
    if not _INT32_MIN <= diagonal <= _INT32_MAX:
        raise DiagonalTypeError(f"g6_triu: diagonal {diagonal} does not fit in int32")
    if memory_config is not None and not isinstance(memory_config, ttnn.MemoryConfig):
        raise TypeError(
            f"g6_triu: memory_config must be a ttnn.MemoryConfig or None, got {type(memory_config).__name__}"
        )
    if not ttnn.is_tensor_storage_on_device(input_tensor):
        raise RuntimeError("g6_triu: input_tensor must be on device")
    shape = tuple(input_tensor.shape)
    if input_tensor.layout == ttnn.ROW_MAJOR_LAYOUT:
        # stock tilizes a ROW_MAJOR input: rank >= 2 always, tile-aligned last two dims unless zero-volume
        if len(shape) < 2 or (_volume(shape) != 0 and (shape[-2] % TILE_DIM or shape[-1] % TILE_DIM)):
            raise RuntimeError(
                f"g6_triu: a ROW_MAJOR input needs rank >= 2 and tile-aligned last two dims, got {shape}"
            )
    if input_tensor.layout == ttnn.TILE_LAYOUT and tuple(input_tensor.tile.tile_shape) != (TILE_DIM, TILE_DIM):
        raise RuntimeError(f"g6_triu: tile shape must be (32, 32), got {tuple(input_tensor.tile.tile_shape)}")


def _validate_phase0(input_tensor, diagonal):
    """The Phase-0 contract of the positional form (golden suite test_validation / unit test validation)."""
    if isinstance(diagonal, bool) or not isinstance(diagonal, int):
        raise ValueError(f"g6_triu: diagonal must be an int, got {type(diagonal).__name__}")
    if not ttnn.is_tensor_storage_on_device(input_tensor):
        raise ValueError("g6_triu: input_tensor must be on device")
    mc = input_tensor.memory_config()
    if mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED or mc.buffer_type != ttnn.BufferType.DRAM:
        raise ValueError(f"g6_triu: the positional form takes a DRAM interleaved input, got {mc}")
    shape = tuple(input_tensor.shape)
    if len(shape) != 4 or shape[0] != 1 or shape[1] != 1:
        raise ValueError(f"g6_triu: the positional form takes shape (1, 1, H, W), got {shape}")
    H, W = shape[-2], shape[-1]
    if H <= 0 or W <= 0 or H % TILE_DIM or W % TILE_DIM:
        raise ValueError(f"g6_triu: H and W must be positive multiples of {TILE_DIM}, got {H} x {W}")


def _volume(shape):
    v = 1
    for s in shape:
        v *= int(s)
    return v


def validate(input_tensor, diagonal=0, memory_config=None, positional=False):
    if not isinstance(input_tensor, ttnn.Tensor):
        raise TypeError(f"g6_triu: input_tensor must be a ttnn.Tensor, got {type(input_tensor).__name__}")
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

    # 3. Structural
    if positional:
        _validate_phase0(input_tensor, diagonal)
    _validate_structure(input_tensor, diagonal if not positional else 0, memory_config)


# ---------------------------------------------------------------------------
# Plan (BB-08: reportable)
# ---------------------------------------------------------------------------


def _rm_tilize(input_tensor):
    """(rm_mode, in_page_bytes, in_pages_per_row) of the input (R4)."""
    if input_tensor.layout == ttnn.TILE_LAYOUT:
        return _pd.RM_TILE, int(input_tensor.buffer_page_size()), 1
    elem_bytes = _pd.TILE_FORMATS[input_tensor.dtype][0] // 8
    in_page = int(input_tensor.buffer_page_size())
    row_bytes = int(input_tensor.shape[-1]) * elem_bytes
    seg = 16 * elem_bytes  # one face-row segment
    in_l1 = input_tensor.memory_config().buffer_type == ttnn.BufferType.L1
    aligned = seg % (_pd.NOC_L1_READ_ALIGN if in_l1 else _pd.NOC_DRAM_READ_ALIGN) == 0
    knob = _pd.RM_TILIZE
    if knob not in _pd._RM_TILIZE_MODES:
        raise ValueError(f"g6_triu: RM_TILIZE must be one of {_pd._RM_TILIZE_MODES}, got {knob!r}")
    if knob == "staged":
        mode = _pd.RM_STAGED
    elif knob == "direct" and aligned:
        mode = _pd.RM_DIRECT
    else:
        mode = _pd.RM_COMPUTE
    return mode, in_page, row_bytes // in_page


def g6_triu_plan(input_tensor, output_tensor=None, row_split=False) -> G6TriuPlan:
    """The plan a call selects: num_cores, block_tiles, eff_depth, num_blocks_max, footprint.

    The tile grid is the (TILE) output's padded shape; without an output it is the input's (a TILE input)."""
    tiled = output_tensor if output_tensor is not None else input_tensor
    grid = input_tensor.device().compute_with_storage_grid_size()
    rm_mode, in_page, in_ppr = _rm_tilize(input_tensor)
    return compute_plan(
        tuple(int(s) for s in tiled.padded_shape),
        int(tiled.buffer_page_size()) if output_tensor is not None else int(input_tensor.buffer_page_size()),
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
        _pd.TILE_FORMATS[input_tensor.dtype],
        rm_mode,
        in_page,
        in_ppr,
        row_split,
        _pd.RM_COMPUTE_BLOCK_TILES,
    )


def _dram_banks(input_tensor) -> int:
    g = input_tensor.device().dram_grid_size()
    return int(g.x) * int(g.y)


def _mask_args(shape, diagonal, wrap=True):
    """(d, split): the kernel's diagonal and row-split threshold reproducing stock's mask.

    Stock keeps (i, j) iff j >= int32(i + diagonal). Without int32 overflow that is torch.triu, and d is clamped
    to [-H, W] (same result, keeps the kernel's tile deltas in range). When i + diagonal overflows for some row
    (diagonal > 2**31 - H), rows i >= 2**31 - diagonal wrap negative and are kept whole, every other row is
    zeroed whole: the row-split plan (split = 2**31 - diagonal), else split = 0 (unused)."""
    H = int(shape[-2]) if len(shape) >= 2 else 1
    W = int(shape[-1]) if len(shape) >= 1 else 1
    if wrap and diagonal > 0 and (H - 1) + diagonal > _INT32_MAX:
        return W, 2**31 - diagonal
    return max(-H, min(W, diagonal)), 0


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def g6_triu(input_tensor: ttnn.Tensor, *args, diagonal=_UNSET, memory_config: ttnn.MemoryConfig = None) -> ttnn.Tensor:
    if len(args) > 1:
        raise TypeError(f"g6_triu: takes at most 2 positional arguments, got {1 + len(args)}")
    positional = len(args) == 1
    if positional:
        if diagonal is not _UNSET:
            raise TypeError("g6_triu: got multiple values for argument 'diagonal'")
        diagonal = args[0]
    elif diagonal is _UNSET:
        diagonal = 0
    validate(input_tensor, diagonal, memory_config, positional=positional)

    shape = tuple(int(s) for s in input_tensor.shape)
    output_tensor = ttnn.allocate_tensor_on_device(
        ttnn.Shape(list(shape)),
        input_tensor.dtype,
        ttnn.TILE_LAYOUT,  # stock returns TILE for a ROW_MAJOR input too
        input_tensor.device(),
        memory_config if memory_config is not None else input_tensor.memory_config(),
    )
    if _volume(shape) == 0:
        return output_tensor  # nothing to compute: no program, as stock

    d, split = _mask_args(shape, int(diagonal), wrap=not positional)
    plan = g6_triu_plan(input_tensor, output_tensor, row_split=split != 0)
    program_descriptor = create_program_descriptor(plan, input_tensor, output_tensor, d, split)
    return ttnn.generic_op([input_tensor, output_tensor], program_descriptor)
