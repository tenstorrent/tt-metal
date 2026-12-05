# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""g6_squeeze(input_tensor, dim) — torch.squeeze(x, dim) for one size-1 dim, bit-exact.

Plan "view" (Perf 1): under the storage condition (the output's pages are the input's pages in
the same order, eval/prompts/g6_squeeze.txt "## Programs and storage") the call launches NO
device program. validate() gates the call, then the output is the input's own device buffer under
the squeezed shape (tt::tt_metal::view via ttnn._ttnn.tensor.experimental_tensor_view): metadata
only, no allocation, no value moved or read, the input stays valid and unchanged. validate()
refuses every call outside the storage condition, so this is the op's one path.

The host path is the whole cost of the call, so it avoids the slow pybind accessors measured in
Perf 1 (iterating a ttnn.Shape: ~2 us; the view binding itself: ~3 us): shapes are indexed and
re-ranked with Shape.to_rank, never converted to Python sequences on the hot path.
"""

from __future__ import annotations

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

# BB-08: the plan is constant (one built regime).
PLAN = "view"

# Kept refusal (from the retired copy program, BB-05): a page must fit STAGE_DEPTH-deep in
# STAGE_BUDGET_BYTES of L1. The view path stages nothing; the refusal is kept so the op refuses
# exactly what it refused before.
STAGE_BUDGET_BYTES = 1 << 20
STAGE_DEPTH = 2
_MAX_ALIGNED_PAGE = STAGE_BUDGET_BYTES // STAGE_DEPTH

_DEVICE = ttnn.StorageType.DEVICE
_DRAM = ttnn.BufferType.DRAM
_INTERLEAVED = ttnn.TensorMemoryLayout.INTERLEAVED
_TILE = ttnn.TILE_LAYOUT
_view = ttnn._ttnn.tensor.experimental_tensor_view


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


def _refuse_memory(mem):
    if mem.buffer_type != _DRAM or mem.memory_layout != _INTERLEAVED:
        raise ValueError(f"g6_squeeze: input_tensor must be DRAM interleaved, got {mem}")


def _validate(input_tensor, dim, _DEVICE=_DEVICE, _DRAM_MC=ttnn.DRAM_MEMORY_CONFIG, _TILE=_TILE):
    """Gate the call; return (canonical dim, input logical shape, rank, layout).

    Hot path: every check below is one pybind accessor and a compare (Perf 1 host budget)."""
    shape = input_tensor.shape
    n = len(shape)
    if type(dim) is int and -n <= dim < n:
        d = dim + n if dim < 0 else dim
    else:
        d = _canonical_dim(input_tensor, dim)  # raises on a bad dim; accepts int subclasses

    if input_tensor.storage_type() != _DEVICE:
        raise ValueError("g6_squeeze: input_tensor must be on device")
    mem = input_tensor.memory_config()
    if mem != _DRAM_MC:  # one compare on the hot path; the field check decides otherwise
        _refuse_memory(mem)

    if n < 3 or n > 5:
        raise ValueError(f"g6_squeeze: rank must be 3..5, got {n}")
    if shape[d] != 1:
        raise ValueError(f"g6_squeeze: dim {dim} has size {shape[d]}, not 1")

    layout = input_tensor.layout
    # Storage condition: the output's pages are the input's pages in the same order.
    if d >= n - (2 if layout == _TILE else 1):
        raise ValueError(
            f"g6_squeeze: squeezing dim {d} of a rank-{n} {layout} tensor changes its page layout "
            "(storage condition fails)"
        )

    # Registry gate. Equivalent to projecting INPUT_TAGGERS over the scenario: tag_layout is the
    # scenario's layout, and EXCLUSIONS is matched on the same (dtype, layout) axes.
    dtype = input_tensor.dtype
    if dtype not in SUPPORTED["dtype"]:
        raise UnsupportedAxisValue(f"g6_squeeze: dtype={dtype!r} not in SUPPORTED {SUPPORTED['dtype']}")
    if layout not in SUPPORTED["layout"]:
        raise UnsupportedAxisValue(f"g6_squeeze: layout={layout!r} not in SUPPORTED {SUPPORTED['layout']}")
    if EXCLUSIONS:
        axes = {"dtype": dtype, "layout": layout}
        for exc in EXCLUSIONS:
            if all(axes.get(k) == v for k, v in exc.items()):
                raise ExcludedCell(f"g6_squeeze: unsupported combination (refinement candidate): {exc}")

    if input_tensor.buffer_aligned_page_size() > _MAX_ALIGNED_PAGE:
        raise ValueError(
            f"g6_squeeze: page of {input_tensor.buffer_aligned_page_size()} B cannot be staged "
            f"{STAGE_DEPTH}-deep in {STAGE_BUDGET_BYTES} B of L1"
        )
    return d, shape, n, layout


def validate(input_tensor, dim) -> int:
    """Gate the call; return the canonical dim."""
    return _validate(input_tensor, dim)[0]


def _drop_dim(shape, n, d):
    """`shape` without its size-1 dim d, as a ttnn.Shape (no Python iteration of the Shape)."""
    if d:
        for i in range(d):
            if shape[i] != 1:
                return ttnn.Shape([shape[i] for i in range(n) if i != d])
    # Every dim up to and including d is 1: dropping d == dropping one leading 1.
    return shape.to_rank(n - 1)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def g6_squeeze(input_tensor: ttnn.Tensor, dim: int) -> ttnn.Tensor:
    d, shape, n, layout = _validate(input_tensor, dim)
    # Logical: dim d dropped. Padded: ROW_MAJOR = logical; TILE = the input's padded shape without
    # dim d (last two dims rounded up to whole tiles; d lies outside them by the storage condition).
    if d == 0:  # every production case but one: dropping a leading 1
        logical = shape.to_rank(n - 1)
        padded = input_tensor.padded_shape.to_rank(n - 1) if layout == _TILE else logical
    else:
        logical = _drop_dim(shape, n, d)
        padded = _drop_dim(input_tensor.padded_shape, n, d) if layout == _TILE else logical
    return _view(input_tensor, logical, padded)
