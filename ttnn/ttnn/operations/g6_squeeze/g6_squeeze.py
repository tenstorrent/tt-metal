# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""g6_squeeze(input_tensor, dim) — torch.squeeze(x, dim) for one size-1 dim, bit-exact.

Regime R-copy-bank (op_design.md → Regimes): one device program, a reader and a
writer per core, no compute kernel. Under the storage condition the output's pages
are the input's pages in the same order, so the program is a page-for-page DRAM copy
walked in bank-major order and coalesced into bank-local contiguous blocks.
"""

from __future__ import annotations

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from .g6_squeeze_program_descriptor import STAGE_BUDGET_BYTES, STAGE_DEPTH, create_program_descriptor

# BB-08: the plan is constant (one built regime).
PLAN = "copy_bank"


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS
# ---------------------------------------------------------------------------


def tag_layout(inputs, axes):
    """The scenario's layout (each production case comes in exactly one layout)."""
    return inputs[0]["layout"]


INPUT_TAGGERS = {
    "layout": tag_layout,
}


# ---------------------------------------------------------------------------
# 2. SUPPORTED
# ---------------------------------------------------------------------------

SUPPORTED = {
    "dtype": [ttnn.bfloat16],
    "layout": [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT],
}


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS
# ---------------------------------------------------------------------------

EXCLUSIONS = []


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------


def _canonical_dim(input_tensor, dim) -> int:
    if isinstance(dim, bool) or not isinstance(dim, int):
        raise ValueError(f"g6_squeeze: dim must be an int, got {type(dim).__name__}")
    n = len(input_tensor.shape)
    if not (-n <= dim < n):
        raise ValueError(f"g6_squeeze: dim {dim} out of range [{-n}, {n - 1}] for rank {n}")
    return dim + n if dim < 0 else dim


def validate(input_tensor, dim) -> int:
    """Gate the call; return the canonical dim."""
    d = _canonical_dim(input_tensor, dim)

    if input_tensor.storage_type() != ttnn.StorageType.DEVICE:
        raise ValueError("g6_squeeze: input_tensor must be on device")
    mem = input_tensor.memory_config()
    if mem.buffer_type != ttnn.BufferType.DRAM or mem.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        raise ValueError(f"g6_squeeze: input_tensor must be DRAM interleaved, got {mem}")

    shape = tuple(input_tensor.shape)
    n = len(shape)
    if n not in (3, 4, 5):
        raise ValueError(f"g6_squeeze: rank must be 3..5, got {n}")
    if shape[d] != 1:
        raise ValueError(f"g6_squeeze: dim {dim} has size {shape[d]}, not 1")

    layout = input_tensor.layout
    # Storage condition: the output's pages are the input's pages in the same order.
    plane_dims = 2 if layout == ttnn.TILE_LAYOUT else 1
    if d >= n - plane_dims:
        raise ValueError(
            f"g6_squeeze: squeezing dim {d} of a rank-{n} {layout} tensor changes its page layout "
            "(storage condition fails)"
        )

    axes = {"dtype": input_tensor.dtype}
    scenario = ({"input_shape": shape, "dim": dim, "layout": layout},)
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger(scenario, axes)

    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"g6_squeeze: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")
    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"g6_squeeze: unsupported combination (refinement candidate): {exc}")

    # BB-05: one page must be double-buffered inside the op's L1 stage budget.
    aligned_page = input_tensor.buffer_aligned_page_size()
    if STAGE_DEPTH * aligned_page > STAGE_BUDGET_BYTES:
        raise ValueError(
            f"g6_squeeze: page of {aligned_page} B cannot be staged {STAGE_DEPTH}-deep in {STAGE_BUDGET_BYTES} B of L1"
        )
    return d


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def g6_squeeze(input_tensor: ttnn.Tensor, dim: int) -> ttnn.Tensor:
    d = validate(input_tensor, dim)

    shape = list(input_tensor.shape)
    out_shape = shape[:d] + shape[d + 1 :]

    # CRITICAL: allocate_tensor_on_device takes positional args.
    output_tensor = ttnn.allocate_tensor_on_device(
        ttnn.Shape(out_shape),
        input_tensor.dtype,
        input_tensor.layout,
        input_tensor.device(),
        input_tensor.memory_config(),
    )

    program_descriptor = create_program_descriptor(input_tensor, output_tensor)
    # Output tensor last.
    return ttnn.generic_op([input_tensor, output_tensor], program_descriptor)
