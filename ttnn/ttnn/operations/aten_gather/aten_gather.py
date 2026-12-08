# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""aten_gather — torch.gather / torch.index_select / F.embedding on ttnn device tensors, as one fused program.

Registry model (eval/op_template.py): INPUT_TAGGERS, SUPPORTED, EXCLUSIONS and validate() are declared inline below;
the public entry point calls validate() first. INVALID is not declared here (it lives in the golden feature_spec.py).

Built regimes (bfloat16 / float32 / int32, tile-aligned and non-aligned widths), one compile-time variant each, chosen
by select_variant from the tags:
- `row_gather` (Phase 0 + R1 + R4 + Perf 1): embedding with ids of any shape (one output matrix per ids row) and
  index_select along x's rows over any leading dims. A table whose tile columns fit L1 and are re-used by enough
  selected rows takes the column-resident realization (Perf 1: one group of cores per table tile column, the group's
  root reads the column whole and multicasts it, rows are placed from L1); otherwise spans: bf16 one 544-B span per
  (output row, x tile) carries both face rows of the selected row; 4-byte dtypes: the two 64-B face rows are read
  straight into the output tile.
- `tile_gather` (R1): index_select along an outer dim — whole tiles move; each distinct source tile of a block is read
  once and written to every output position that repeats it.
- `col_select` (R1): index_select along the last dim — single columns move by RISC element copies from staged x tiles.
- `gather_cols_staged_row`, `gather_rows`, `gather_outer` (R2): gather along cols / rows / an outer dim — every output
  element picks one element of x by its own index entry; the x block several output tiles share (x's tile row / tile
  column / the x.size(d) tiles at one tile position) is staged once per core-block and the elements are picked by RISC
  loads / stores on both data-movement RISCs. select_variant admits them only when that stage fits the resident L1
  budget (from shapes; the streamed regimes are deferred). R5: when one x tile row feeds the whole rectangle (HF
  top-p's vocabulary row), the program descriptor swaps the stage to its shared realization (`gather_cols_shared_row`:
  each core reads 1/P of the row, one root gathers the slices and multicasts the row once), and an output of <= 16
  valid rows per tile writes its padding rows to DRAM while the stage is in flight (sparse writes).
x is read in place, as stored (TILE, DRAM interleaved); the output is a new TILE tensor with zeros in its tile padding
(R4: a width ending mid-tile moves only its valid columns; the padding rows and columns are zeroed in every regime).
See op_design.md (Blocking Model) for the full scheme and the deferred regimes.
"""

from __future__ import annotations

import math

import ttnn

from ttnn.operations._op_contract import ExcludedCell, SupportRefusal, UnsupportedAxisValue

from .aten_gather_program_descriptor import RESIDENT_BUDGET_BYTES, create_program_descriptor, gather_geometry


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS (copied verbatim from the prompt: feature_spec.py's expected tags come from this code)
# ---------------------------------------------------------------------------

TILE = 32


def _dim(inputs):
    """The indexed dim of x in [0, rank): a negative dim counts from the end."""
    mode, x_shape, dim, index_shape = inputs
    return dim + len(x_shape) if dim < 0 else dim


def output_shape(inputs):
    """gather: the index's shape; index_select: x's with size len(index) at dim; embedding: index.shape + (D,)."""
    mode, x_shape, dim, index_shape = inputs
    if mode == "embedding":
        return tuple(index_shape) + (x_shape[-1],)
    if mode == "index_select":
        d = _dim(inputs)
        return tuple(x_shape[:d]) + (index_shape[0],) + tuple(x_shape[d + 1 :])
    return tuple(index_shape)


def tag_mode(inputs, axes):
    """The mode argument: "embedding" | "index_select" | "gather"."""
    return inputs[0]


def tag_dim_kind(inputs, axes):
    """rows: x's second-to-last dim (embedding: dim 0 of the table); cols: x's last dim; outer: one before them."""
    rank = len(inputs[1])
    d = _dim(inputs)
    return "cols" if d == rank - 1 else "rows" if d == rank - 2 else "outer"


def tag_index_rows(inputs, axes):
    """one: every dim of the index before its last is 1; else many."""
    return "one" if math.prod(inputs[3][:-1]) == 1 else "many"


def tag_alignment(inputs, axes):
    """tile_aligned: x's last dim and the output's last dim are multiples of 32 and, for an index_select along an
    outer dim (whole tiles move), x's second-to-last dim too; else non_aligned."""
    x_shape = inputs[1]
    ok = x_shape[-1] % TILE == 0 and output_shape(inputs)[-1] % TILE == 0
    if axes["mode"] == "index_select" and axes["dim_kind"] == "outer":
        ok = ok and x_shape[-2] % TILE == 0
    return "tile_aligned" if ok else "non_aligned"


INPUT_TAGGERS = {"mode": tag_mode, "dim_kind": tag_dim_kind, "index_rows": tag_index_rows, "alignment": tag_alignment}


# ---------------------------------------------------------------------------
# 2. SUPPORTED — Phase 0 + R1 + R2 + R4: embedding, index_select and gather on every dim (regimes `row_gather`,
#    `tile_gather`, `col_select`, `gather_cols_staged_row`, `gather_rows`, `gather_outer`), in 2- and 4-byte dtypes
#    (the face / tile geometry is a compile-time function of x's element size; bits never pass a float path), on
#    tile-aligned and non-aligned widths (only the valid columns of the last tile column move; the output's padding
#    columns and rows are zeroed). SUPPORTED == TARGET on every axis.
#    (index_select x many and embedding x cols / outer cannot arise from a real call: a 1-D index is always "one", an
#    embedding table is always indexed along its rows.)
# ---------------------------------------------------------------------------

SUPPORTED = {
    "dtype": [ttnn.bfloat16, ttnn.float32, ttnn.int32],
    "layout": [ttnn.TILE_LAYOUT],
    "mode": ["embedding", "index_select", "gather"],
    "dim_kind": ["rows", "cols", "outer"],
    "index_rows": ["one", "many"],
    "alignment": ["tile_aligned", "non_aligned"],
}


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS — none.
# ---------------------------------------------------------------------------

EXCLUSIONS = []


PROPERTIES = {
    "multi_core": {"value": True, "source": "declared"},
    "bounded_cb": {"value": True, "source": "declared"},
}


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------

_MODES = ("gather", "index_select", "embedding")
_X_DTYPES = (ttnn.bfloat16, ttnn.float32, ttnn.int32)
_MAX_RANK = 8


def _is_device_tensor(t):
    return ttnn.is_tensor_storage_on_device(t)


def _check_contract(x, dim, index, mode, memory_config):
    """The call's contract: every violation is a ValueError (never NotImplementedError — torch-tt falls back on it)."""
    if mode not in _MODES:
        raise ValueError(f"aten_gather: mode must be one of {_MODES}, got {mode!r}")
    if not isinstance(x, ttnn.Tensor):
        raise ValueError(f"aten_gather: x must be a ttnn.Tensor, got {type(x).__name__}")
    if x.dtype not in _X_DTYPES:
        raise ValueError(f"aten_gather: x must be held in bfloat16, float32 or int32, got {x.dtype}")
    if not isinstance(index, ttnn.Tensor):
        raise ValueError(f"aten_gather: index must be a ttnn.Tensor, got {type(index).__name__}")
    if index.dtype != ttnn.int32:
        raise ValueError(f"aten_gather: index must be held in int32, got {index.dtype}")
    if not _is_device_tensor(x) or not _is_device_tensor(index):
        raise ValueError("aten_gather: x and index must be on device")
    x_shape = tuple(x.shape)
    index_shape = tuple(index.shape)
    rank = len(x_shape)
    if rank == 0 or rank > _MAX_RANK:
        raise ValueError(f"aten_gather: x must have rank 1..{_MAX_RANK}, got {rank}")
    if len(index_shape) == 0:
        raise ValueError("aten_gather: index must have rank >= 1")
    if any(s == 0 for s in x_shape) or any(s == 0 for s in index_shape):
        raise ValueError(f"aten_gather: x {x_shape} and index {index_shape} must have no dim of size 0")
    if isinstance(dim, bool) or not isinstance(dim, int):
        raise ValueError(f"aten_gather: dim must be an int, got {dim!r}")
    if not -rank <= dim < rank:
        raise ValueError(f"aten_gather: dim {dim} outside [{-rank}, {rank}) for x of rank {rank}")
    d = dim + rank if dim < 0 else dim
    if mode == "gather":
        if len(index_shape) != rank:
            raise ValueError(f"aten_gather: gather index of rank {len(index_shape)} for x of rank {rank}")
        for k in range(rank):
            if k != d and index_shape[k] > x_shape[k]:
                raise ValueError(
                    f"aten_gather: gather index {index_shape} larger than x {x_shape} along dim {k} (dim is {d})"
                )
    elif mode == "index_select":
        if len(index_shape) != 1:
            raise ValueError(f"aten_gather: index_select index must be 1-D, got shape {index_shape}")
    else:  # embedding
        if rank != 2:
            raise ValueError(f"aten_gather: embedding table must be 2-D, got shape {x_shape}")
        if d != 0:
            raise ValueError(f"aten_gather: embedding dim must be 0 (or -2), got {dim}")
    if x.is_sharded() or index.is_sharded():
        raise ValueError("aten_gather: x and index must be interleaved, not sharded")
    if memory_config is not None:
        if not isinstance(memory_config, ttnn.MemoryConfig):
            raise ValueError(f"aten_gather: memory_config must be a ttnn.MemoryConfig, got {type(memory_config)}")
        if memory_config.is_sharded():
            raise ValueError("aten_gather: the output memory_config must be interleaved, not sharded")


def _inputs(x, dim, index, mode):
    return (mode, tuple(x.shape), int(dim), tuple(index.shape))


def _classify(x, dim, index, mode):
    """The axes dict, built the way the harness builds it (axes.classify_call)."""
    layout = index.layout if x.layout == ttnn.TILE_LAYOUT else x.layout
    axes = {"dtype": x.dtype, "layout": layout}
    inputs = _inputs(x, dim, index, mode)
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger(inputs, axes)
    return axes


def validate(x, dim, index, *, mode, memory_config=None):
    """Contract (ValueError), then SUPPORTED (UnsupportedAxisValue), then EXCLUSIONS (ExcludedCell).

    Never reads device data. Returns the call's axes dict.
    """
    _check_contract(x, dim, index, mode, memory_config)
    axes = _classify(x, dim, index, mode)

    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"aten_gather: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")

    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"aten_gather: unsupported combination (refinement candidate): {exc}")
    return axes


# ---------------------------------------------------------------------------
# Regime selection (host, compile time; reads tags and shapes only — never the grid, never index values)
# ---------------------------------------------------------------------------

_GATHER_REGIMES = {"cols": "gather_cols_staged_row", "rows": "gather_rows", "outer": "gather_outer"}


def select_variant(axes, inputs, elem_bytes):
    """The regime of a SUPPORTED cell. gather: the staged regime of its dim kind, admitted only when the block it
    stages (x's tile row / tile column / the x.size(d) tiles at one tile position) is resident in L1 — the resident
    predicate, from shapes (the streamed regimes, e.g. gather_cols_streamed_row, are deferred: a support refusal)."""
    if axes["mode"] == "gather":
        regime = _GATHER_REGIMES[axes["dim_kind"]]
        _, x_shape, dim, index_shape = inputs
        stage = gather_geometry(regime, x_shape, index_shape, dim, elem_bytes)["stage_bytes"]
        if stage > RESIDENT_BUDGET_BYTES:
            raise SupportRefusal(
                f"aten_gather: {regime} stages {stage} B per block, over the {RESIDENT_BUDGET_BYTES}-B resident budget "
                "(the streamed regime is deferred)"
            )
        return regime
    if axes["dim_kind"] == "rows" and axes["mode"] in ("embedding", "index_select"):
        return "row_gather"  # rows of x's matrices (the table) move
    if axes["mode"] == "index_select" and axes["dim_kind"] == "outer":
        return "tile_gather"  # whole tiles move
    if axes["mode"] == "index_select" and axes["dim_kind"] == "cols":
        return "col_select"  # single columns move
    raise AssertionError(f"aten_gather: unreachable: validate() refused the cell {axes}")


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def aten_gather(
    x: ttnn.Tensor,
    dim: int,
    index: ttnn.Tensor,
    *,
    mode: str,
    memory_config: ttnn.MemoryConfig = None,
) -> ttnn.Tensor:
    """torch.gather / torch.index_select / F.embedding (mode) on device tensors, bit for bit, as one program."""
    axes = validate(x, dim, index, mode=mode, memory_config=memory_config)

    device = x.device()
    out_shape = output_shape(_inputs(x, dim, index, mode))
    output = ttnn.allocate_tensor_on_device(
        ttnn.Shape(list(out_shape)),
        x.dtype,
        ttnn.TILE_LAYOUT,
        device,
        memory_config if memory_config is not None else ttnn.DRAM_MEMORY_CONFIG,
    )

    variant = select_variant(axes, _inputs(x, dim, index, mode), x.element_size())
    descriptor = create_program_descriptor(variant, x, int(dim), index, output, mode)
    # Output tensor last.
    return ttnn.generic_op([x, index, output], descriptor)
