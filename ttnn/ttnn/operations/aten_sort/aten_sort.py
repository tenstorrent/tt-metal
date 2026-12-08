# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""aten_sort — torch.sort(stable=True) / torch.topk on device tensors as one fused program per call.

Registry model (eval/op_template.py): INPUT_TAGGERS, SUPPORTED, EXCLUSIONS and validate() below are the single source
of truth for what the op accepts today; the entry point calls validate() first, allocates both outputs and dispatches
exactly one ttnn.generic_op. Design: op_design.md (Blocking Model), L1 plan: l1_ledger.md.
"""

from __future__ import annotations

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from .aten_sort_program_descriptor import create_program_descriptor

# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS (verbatim from the task: feature_spec.py's expected tags come from this code)
# ---------------------------------------------------------------------------
TILE = 32
LONG_ROW_TILES = 64


def _dim(inputs):
    """dim as an index into x's shape (validate() has checked -rank <= dim < rank)."""
    mode, shape, dim, k = inputs
    return dim % len(shape)


def tag_mode(inputs, axes):
    """The mode argument: "sort" | "topk"."""
    return inputs[0]


def tag_dim_kind(inputs, axes):
    """last | second_last | outer: where a line along dim lies in x's tiles (rank 1: last)."""
    rank = len(inputs[1])
    d = _dim(inputs)
    return "last" if d == rank - 1 else "second_last" if d == rank - 2 else "outer"


def tag_alignment(inputs, axes):
    """non_aligned when a line ends mid-tile (along the last two dims, x.shape[dim] % 32 != 0): x's tile padding
    lies along it. Reads axes["dim_kind"]."""
    n = inputs[1][_dim(inputs)]
    if axes["dim_kind"] == "outer":
        return "tile_aligned"
    return "tile_aligned" if n % TILE == 0 else "non_aligned"


def tag_row_length(inputs, axes):
    """long when a line spans more than LONG_ROW_TILES tiles: ceil(n / 32) along the last two dims, n along an
    outer dim. Reads axes["dim_kind"]."""
    n = inputs[1][_dim(inputs)]
    tiles = n if axes["dim_kind"] == "outer" else -(-n // TILE)
    return "long" if tiles > LONG_ROW_TILES else "short"


INPUT_TAGGERS = {
    "mode": tag_mode,
    "dim_kind": tag_dim_kind,
    "alignment": tag_alignment,
    "row_length": tag_row_length,
}

# ---------------------------------------------------------------------------
# 2. SUPPORTED
# ---------------------------------------------------------------------------
# Phase 0 built the descending order (the DESCENDING compile-time flag: sentinel key, tie bit, network directions,
# nan_patch edge) and lines ending mid-tile (per-element sentinel test on the partial last tile; sentinels sort past
# the line's end and restore to (0, 0), which zeroes the padding columns of both outputs) into every regime; the
# verifier promoted both values on golden + stress evidence (verification_report.md, Registry Conformance).
# Refinement 7: bfloat16 and int32 on every regime — the keys are the same canonical 32-bit words (bfloat16 widened to
# its float32 word, int32 mapped to sign-magnitude), only canonicalize / restore and the x / values CB formats change.
SUPPORTED = {
    "dtype": [ttnn.float32, ttnn.bfloat16, ttnn.int32],
    "layout": [ttnn.TILE_LAYOUT],
    "mode": ["sort", "topk"],
    "order": ["ascending", "descending"],
    "dim_kind": ["last", "second_last", "outer"],
    "alignment": ["tile_aligned", "non_aligned"],
    "row_length": ["short", "long"],
}

# ---------------------------------------------------------------------------
# 3. EXCLUSIONS
# ---------------------------------------------------------------------------
# Long lines along the last dim are split over a group of cores: long_line_sort (Refinement 2: a splitter exchange) for
# sort and for topk with k > 64, long_line_topk (Refinement 4: per-core select + candidate gather) for topk with k <= 64.
# Refinement 5 built the other dims for short lines (down_columns: tile columns; across_tiles: tile-position sets, one
# core per unit, the whole line resident); Refinement 5b their long lines (long_merge_split: the unit's line split into
# tile ranges over a group of cores, merged by whole-range exchanges between partner cores). Nothing is excluded.
EXCLUSIONS = []

PROPERTIES = {
    "multi_core": {"value": True, "source": "declared"},
    "bounded_cb": {"value": True, "source": "declared"},
}

_MODES = ("sort", "topk")
_CONTRACT_DTYPES = (ttnn.bfloat16, ttnn.float32, ttnn.int32)
_MAX_RANK = 8


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _is_sharded(memory_config):
    return memory_config is not None and memory_config.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED


def order_of(mode, descending, largest):
    """ "descending" for a descending sort or a topk of the k largest (the descending comparator), else ascending."""
    return "descending" if (descending if mode == "sort" else largest) else "ascending"


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------
def validate(x, *, mode, dim=-1, k=None, descending=False, largest=True, sorted=True, memory_config=None):
    """Contract checks (ValueError) in the design's order, then the support gate (UnsupportedAxisValue /
    ExcludedCell). Returns the axes dict of the call."""
    # 1. mode
    if mode not in _MODES:
        raise ValueError(f"aten_sort: mode must be 'sort' or 'topk', got {mode!r}")
    # 2. x a ttnn tensor (before reading any attribute)
    if not isinstance(x, ttnn.Tensor):
        raise ValueError(f"aten_sort: x must be a ttnn.Tensor, got {type(x).__name__}")
    # 3. dtype
    if x.dtype not in _CONTRACT_DTYPES:
        raise ValueError(f"aten_sort: x dtype must be bfloat16, float32 or int32, got {x.dtype}")
    # 4. rank and sizes
    shape = tuple(int(s) for s in x.shape)
    rank = len(shape)
    if rank == 0 or rank > _MAX_RANK:
        raise ValueError(f"aten_sort: x rank must be 1..{_MAX_RANK}, got {rank}")
    if any(s == 0 for s in shape):
        raise ValueError(f"aten_sort: x has a dim of size 0: {list(shape)}")
    # 5. dim
    if not _is_int(dim) or not (-rank <= dim < rank):
        raise ValueError(f"aten_sort: dim must be an int in [{-rank}, {rank}), got {dim!r}")
    # 6. flags are bools
    for name, val in (("descending", descending), ("largest", largest), ("sorted", sorted)):
        if not isinstance(val, bool):
            raise ValueError(f"aten_sort: {name} must be a bool, got {val!r}")
    # 7. arguments of the other mode
    if mode == "sort":
        if k is not None:
            raise ValueError("aten_sort: k is a topk argument; it must be None for mode='sort'")
        if largest is False:
            raise ValueError("aten_sort: largest=False is a topk argument; not valid for mode='sort'")
        if sorted is False:
            raise ValueError("aten_sort: sorted=False is a topk argument; not valid for mode='sort'")
    elif descending is True:
        raise ValueError("aten_sort: descending=True is a sort argument; use largest for mode='topk'")
    # 8. topk's k
    d = dim % rank
    if mode == "topk":
        if k is None or not _is_int(k):
            raise ValueError(f"aten_sort: topk needs an int k, got {k!r}")
        if k < 1 or k > shape[d]:
            raise ValueError(f"aten_sort: selected index k out of range: k={k}, x.shape[{d}]={shape[d]}")
    # 9. interleaved only
    if x.is_sharded():
        raise ValueError("aten_sort: sharded x is not accepted (interleaved only)")
    if _is_sharded(memory_config):
        raise ValueError("aten_sort: sharded output memory_config is not accepted (interleaved only)")

    # 10. support gate: pinned axes + taggers, then SUPPORTED per axis, then EXCLUSIONS
    axes = {"dtype": x.dtype, "layout": x.layout, "order": order_of(mode, descending, largest)}
    inputs = (mode, shape, dim, k)
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger(inputs, axes)
    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"aten_sort: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")
    for exc in EXCLUSIONS:
        if all(axes.get(key) == val for key, val in exc.items()):
            raise ExcludedCell(f"aten_sort: unsupported combination (refinement candidate): {exc}")
    return axes


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def aten_sort(x, *, mode, dim=-1, k=None, descending=False, largest=True, sorted=True, memory_config=None):
    """(values, indices) = torch.sort(x, dim, descending, stable=True) for mode "sort", torch.topk(x, k, dim, largest,
    sorted) for mode "topk". values: x's dtype, bit-exact copies of x's elements; indices: int32. TILE, interleaved
    (memory_config, default DRAM), new buffers with zeros in their tile padding. One device program per call."""
    axes = validate(
        x,
        mode=mode,
        dim=dim,
        k=k,
        descending=descending,
        largest=largest,
        sorted=sorted,
        memory_config=memory_config,
    )
    shape = [int(s) for s in x.shape]
    d = dim % len(shape)
    out_memory_config = memory_config if memory_config is not None else ttnn.DRAM_MEMORY_CONFIG
    out_shape = list(shape)
    if mode == "topk":
        out_shape[d] = k
    device = x.device()

    # allocate_tensor_on_device takes positional args only.
    values = ttnn.allocate_tensor_on_device(ttnn.Shape(out_shape), x.dtype, ttnn.TILE_LAYOUT, device, out_memory_config)
    indices = ttnn.allocate_tensor_on_device(
        ttnn.Shape(out_shape), ttnn.int32, ttnn.TILE_LAYOUT, device, out_memory_config
    )

    # topk: k is a compile-time argument; sorted=False takes the sorted program (a sorted result is a valid answer
    # to an unsorted topk), so it compiles nothing of its own.
    program_descriptor = create_program_descriptor(
        x, values, indices, dim=d, descending=(axes["order"] == "descending"), k=(k if mode == "topk" else None)
    )
    ttnn.generic_op([x, values, indices], program_descriptor)
    return values, indices
