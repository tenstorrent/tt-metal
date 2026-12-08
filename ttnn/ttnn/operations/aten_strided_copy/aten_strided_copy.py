# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""aten_strided_copy: materialize a strided view of a TILE storage as a new contiguous TILE tensor.

    out[i_0, ..., i_{n-1}] = flat(src)[storage_offset + sum_k i_k * stride[k]]

bit for bit, with zeros in the output's tile padding, as exactly one native device program per call
(ttnn.generic_op over the descriptor built in aten_strided_copy_program_descriptor.py).

Registry model (eval/op_template.py): INPUT_TAGGERS, SUPPORTED, EXCLUSIONS, validate(). INVALID lives in
eval/golden_tests/aten_strided_copy/feature_spec.py, not here.

Built regimes (op_design.md -> Blocking Model -> Regimes), one program variant each:
- `tile_copy` (Phase 0, tile_aligned): every output tile is one source tile at identical in-tile positions, moved by
  a reader (valid face-row bands from DRAM + zero fills from MEM_ZEROS) and a writer (whole-tile DRAM writes).
- `row_gather` (Refinement 1, h_non_aligned): an output tile gathers its rows, as 32-element pieces, from several
  source tiles; a separate reader stages the source bands and moves the pieces locally. Also serves a row repeated
  inside a tile (expand, bias_rows) and a row picked mid-tile (slice, last_token).
- `tile_copy_repeat` (Refinement 2, tile_aligned with a stride-0 dim: expand, and slices that narrow an expand):
  tile_copy's reader over the distinct source tiles only (each read once per core), and a writer that writes each
  slot to every output page of its repeat group.
- `tile_transpose` (Refinement 4, transpose views: the last two dims swapped, K^T): the regime of the pre-transpose view
  (the output's last two dims swapped back: tile_copy, tile_copy_repeat, or row_gather for a window that starts
  mid-tile) assembles each pre-transpose tile, its padding zeroed in pre-transpose coordinates, and a compute stage
  transposes it in L1 (integer CB formats: bit-exact) before the writer stores it at its transposed page. The op's only
  compute kernel.
- `element_gather_tile` (Refinement 5, w_non_aligned: output runs that start mid-tile, head dim 80, x[..., 16:]): an
  element-space walk in output order and one of two mechanisms per view. FACE, for views aligned at face granularity (a
  16-element shift): every output face is one source face, read from DRAM straight into its slot face. SEGMENT, any
  other shift: source tiles staged whole, elements moved by RISC copies in runs. A transpose whose runs start mid-tile is
  this regime on its pre-transpose view plus the transpose stage.
- `element_gather_general` (Refinement 5, general views: a step along the last dim, a channels-last permute): the
  SEGMENT mechanism over a strided source walk. Selected only for general views; the tile paths are separate kernels.
Slices (offsets, narrowed dims) ride these regimes: tile_aligned ones run tile_copy from the narrowed walk.
Every regime serves bfloat16, float32 and int32 (Refinement 7): the kernels derive every size from the tile page size
(4-KiB tiles, 64-B face rows for 4-byte elements), and tile_transpose moves 4-byte elements through the 32-bit
unpack-to-DEST path (no float conversion, no 19-bit source registers).
"""

from __future__ import annotations

import math
from typing import Sequence

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from .aten_strided_copy_program_descriptor import (
    create_program_descriptor,
    create_row_light_descriptor,
    create_row_shuffle_descriptor,
    create_transpose_window_descriptor,
    row_light_applies,
    row_shuffle_plan,
    transpose_window_applies,
)

MAX_RANK = 8  # len(size) bound from the contract (validate step 2)


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS — copied verbatim from the prompt (feature_spec.py's expected tags come from it)
# ---------------------------------------------------------------------------

# fmt: off
TILE = 32


def _covers_storage_once(dims, offset, numel):
    """True when the (size, stride) pairs, from offset 0, address every storage element exactly once."""
    if offset != 0:
        return False
    expect = 1
    for z, t in sorted(dims, key=lambda d: d[1]):
        if t != expect:
            return False
        expect *= z
    return expect == numel


def tag_view_kind(inputs, axes):
    """The first that applies of general, transpose, slice, expand; else rows."""
    src_shape, size, stride, offset = inputs
    W_o, t_w = size[-1], stride[-1]
    H_o, t_h = (size[-2], stride[-2]) if len(size) > 1 else (1, 0)
    if W_o > 1 and t_w != 1:  # an output row is not one run of storage
        if t_w > 1 and H_o > 1 and t_h == 1:  # but an output column is: the last two dims swapped
            return "transpose"
        return "general"
    live = [(z, t) for z, t in zip(size, stride) if z > 1 and t != 0]  # a size-1 dim's stride means nothing
    if not _covers_storage_once(live, offset, math.prod(src_shape)):
        return "slice"
    if any(z > 1 and t == 0 for z, t in zip(size, stride)):
        return "expand"
    return "rows"


def tag_alignment(inputs, axes):
    """tile_aligned | h_non_aligned | w_non_aligned, against src's tile grid. Reads axes["view_kind"]."""
    src_shape, size, stride, offset = inputs
    kind = axes["view_kind"]
    if kind == "general":
        return "w_non_aligned"
    W = src_shape[-1]
    H = src_shape[-2] if len(src_shape) > 1 else 1
    H_o, t_h = (size[-2], stride[-2]) if len(size) > 1 else (1, 0)
    # A run is a stretch of the output that is contiguous in storage: an output row, or an output column for
    # transpose. L = run length, M = runs per output matrix, s = storage step from one run to the next.
    L, M, s = (H_o, size[-1], stride[-1]) if kind == "transpose" else (size[-1], H_o, t_h)
    outer = [(z, t) for z, t in zip(size[:-2], stride[:-2]) if z > 1]
    steps = outer + ([(M, s)] if M > 1 else [])
    # w: every run is made of 32-element pieces, each on a 32-aligned column of one src row
    if W % TILE == 0:
        w_ok = offset % TILE == 0 and all(t % TILE == 0 for _, t in steps)
    else:  # src rows end mid-tile, so a run must also stay inside one src row
        w_ok = (all(x % W % TILE == 0 for x in [offset] + [t for _, t in steps])
                and offset % W + sum((z - 1) * (t % W) for z, t in steps) + L <= W)
    if not w_ok:
        return "w_non_aligned"
    # h: every output tile is one src tile: consecutive runs are consecutive src rows, every run stays inside one
    # src row, and the first run of every output tile starts on a 32-aligned src row
    if M > 1 and s != W:
        return "h_non_aligned"
    if H == 1:  # each src row is a matrix of its own, alone in its tiles
        return "tile_aligned" if M == 1 else "h_non_aligned"
    if offset % W + sum((z - 1) * (t % W) for z, t in outer) + L > W:
        return "h_non_aligned"
    if H % TILE == 0:
        rows_ok = offset // W % TILE == 0 and all(t // W % TILE == 0 for _, t in outer)
    else:  # src matrices end mid-tile, so the runs must also stay inside one src matrix
        rows_ok = (all(x // W % H % TILE == 0 for x in [offset] + [t for _, t in outer])
                   and offset // W % H + sum((z - 1) * (t // W % H) for z, t in outer) + M <= H)
    return "tile_aligned" if rows_ok else "h_non_aligned"


INPUT_TAGGERS = {"view_kind": tag_view_kind, "alignment": tag_alignment}
# fmt: on


# ---------------------------------------------------------------------------
# 2. SUPPORTED — one entry for every axis feature_spec.TARGET enumerates (h_non_aligned: Refinement 1, row_gather;
#    expand + slice: Refinement 2, tile_copy_repeat + the existing regimes; transpose: Refinement 4, tile_transpose;
#    w_non_aligned + general: Refinement 5, element_gather_tile + element_gather_general; float32 + int32: Refinement 7,
#    every regime — the data-movement kernels derive every size from tile_bytes, and tile_transpose takes the 32-bit
#    unpack-to-DEST path, `_transpose_compute_format`)
# ---------------------------------------------------------------------------

SUPPORTED = {
    "dtype": [ttnn.bfloat16, ttnn.float32, ttnn.int32],
    "layout": [ttnn.TILE_LAYOUT],
    "view_kind": ["rows", "expand", "slice", "transpose", "general"],
    "alignment": ["tile_aligned", "h_non_aligned", "w_non_aligned"],
}


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS
# ---------------------------------------------------------------------------

EXCLUSIONS = []


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------


def validate(src, size, stride, storage_offset=0, *, memory_config=None):
    """Contract (ValueError) -> tags -> SUPPORTED -> tile shape -> EXCLUSIONS. Returns the axes dict.

    Malformed views raise ValueError before any tagging: the taggers assume a well-formed view, and torch-tt
    falls back on NotImplementedError (a support refusal), never on a caller bug.
    """
    size = [int(z) for z in size]
    stride = [int(t) for t in stride]
    storage_offset = int(storage_offset)

    # 1-6. contract
    if len(size) != len(stride):
        raise ValueError(f"aten_strided_copy: len(size)={len(size)} != len(stride)={len(stride)}")
    if len(size) == 0 or len(size) > MAX_RANK:
        raise ValueError(f"aten_strided_copy: view rank {len(size)} outside [1, {MAX_RANK}]")
    if any(z < 1 for z in size):
        raise ValueError(f"aten_strided_copy: every size must be >= 1, got {size}")
    if any(t < 0 for t in stride) or storage_offset < 0:
        raise ValueError(
            f"aten_strided_copy: strides and storage_offset must be >= 0, got stride={stride}, "
            f"storage_offset={storage_offset}"
        )
    src_shape = tuple(int(d) for d in src.shape)
    numel = math.prod(src_shape)
    last = storage_offset + sum((z - 1) * t for z, t in zip(size, stride))
    if last >= numel:
        raise ValueError(
            f"aten_strided_copy: the view addresses element {last}, outside the storage of {numel} elements"
        )
    if src.memory_config().is_sharded():
        raise ValueError("aten_strided_copy: src must be interleaved, got a sharded tensor")
    if memory_config is not None and memory_config.is_sharded():
        raise ValueError("aten_strided_copy: the output memory_config must be interleaved, got a sharded one")

    # 7. axes: tensor properties, then the taggers in declaration order
    axes = {"dtype": src.dtype, "layout": src.layout}
    inputs = (src_shape, tuple(size), tuple(stride), storage_offset)
    for name, tagger in INPUT_TAGGERS.items():
        axes[name] = tagger(inputs, axes)

    # 8. SUPPORTED, per axis
    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"aten_strided_copy: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")

    # 9. the face-band arithmetic assumes 32x32 tiles of 16x16 faces
    if tuple(src.tile.tile_shape) != (TILE, TILE):
        raise UnsupportedAxisValue(
            f"aten_strided_copy: tile shape {tuple(src.tile.tile_shape)} is not ({TILE}, {TILE})"
        )

    # 10. EXCLUSIONS, cell-level
    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"aten_strided_copy: unsupported combination (refinement candidate): {exc}")

    return axes


# ---------------------------------------------------------------------------
# Regime selection (op_design.md -> Blocking Model -> Regime selection function; pinned)
# ---------------------------------------------------------------------------


def select_regime(axes, size, stride):
    kind, align = axes["view_kind"], axes["alignment"]
    repeat = any(z > 1 and t == 0 for z, t in zip(size, stride))
    if kind == "general":
        return "element_gather_general"  # R7
    if align == "w_non_aligned":
        return "element_gather_tile"  # R5
    if kind == "transpose":
        return "tile_transpose"  # R4
    if align == "h_non_aligned":
        return "row_gather"  # R1
    if repeat:
        return "tile_copy_repeat"  # R2
    return "tile_copy"  # Phase 0


_BUILT_REGIMES = {
    "tile_copy",
    "row_gather",
    "tile_copy_repeat",
    "tile_transpose",
    "element_gather_tile",
    "element_gather_general",
}


def pre_transpose_view(src_shape, size, stride, storage_offset, axes):
    """A transpose view (tile_transpose; element_gather_tile when its runs start mid-tile): the view before the transpose — the output's last two dims swapped back, so out[..., i, j] =
    pre[..., j, i] — and its data-movement regime. A transpose view has an output column that is one run of storage
    (stride[-2] == 1), so the pre-transpose view's output rows are runs: a rows / slice / expand view with the same runs,
    hence the same alignment (asserted). Returns (pre_size, pre_stride, regime of the pre-transpose view)."""
    pre_size = list(size[:-2]) + [size[-1], size[-2]]
    pre_stride = list(stride[:-2]) + [stride[-1], stride[-2]]
    pre_axes = dict(axes)
    inputs = (tuple(src_shape), tuple(pre_size), tuple(pre_stride), storage_offset)
    for name, tagger in INPUT_TAGGERS.items():
        pre_axes[name] = tagger(inputs, pre_axes)
    assert pre_axes["view_kind"] not in ("transpose", "general"), pre_axes
    assert pre_axes["alignment"] == axes["alignment"], (pre_axes, axes)
    return pre_size, pre_stride, select_regime(pre_axes, pre_size, pre_stride)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def aten_strided_copy(
    src: ttnn.Tensor,
    size: Sequence[int],
    stride: Sequence[int],
    storage_offset: int = 0,
    *,
    memory_config: ttnn.MemoryConfig = None,
) -> ttnn.Tensor:
    """torch.as_strided(flat(src), size, stride, storage_offset).contiguous(), on device, bit for bit."""
    axes = validate(src, size, stride, storage_offset, memory_config=memory_config)

    size = [int(z) for z in size]
    stride = [int(t) for t in stride]
    storage_offset = int(storage_offset)

    regime = select_regime(axes, size, stride)
    if regime not in _BUILT_REGIMES:  # unreachable: validate refuses every cell outside the built regimes
        raise UnsupportedAxisValue(f"aten_strided_copy: regime {regime!r} is not built yet")

    output_memory_config = memory_config if memory_config is not None else ttnn.DRAM_MEMORY_CONFIG
    device = src.device()
    # allocate_tensor_on_device takes positional args only
    output = ttnn.allocate_tensor_on_device(
        ttnn.Shape(size),
        src.dtype,
        ttnn.TILE_LAYOUT,
        device,
        output_memory_config,
    )

    if axes["view_kind"] == "transpose":
        # tile_transpose, or element_gather_tile for a w_non_aligned transpose: the pre-transpose view's regime, plus the
        # compute stage that transposes each tile into the output
        pre_size, pre_stride, inner = pre_transpose_view(src.shape, size, stride, storage_offset, axes)
        if inner == "row_gather" and transpose_window_applies(src.shape, pre_size, pre_stride, storage_offset):
            # a K^T window starting mid-tile (consecutive source rows): the transposed-window path (Perf 2)
            program_descriptor = create_transpose_window_descriptor(src, output, pre_size, pre_stride, storage_offset)
        else:
            program_descriptor = create_program_descriptor(
                src, output, pre_size, pre_stride, storage_offset, inner, transpose=True
            )
    else:
        # row_gather views that are a head split / merge (any token / head count: the last 16-row block may be partial,
        # perf_experiments/rs_partial) go through the row_shuffle regime (Perf 1: a compute-engine row shuffle instead of
        # NoC piece moves), except one-row views (decode), which the light row path serves faster (measured: qwen3 decode
        # bf16 1610 vs 2565 ns); the views its unit mapping cannot express (windows, offsets, partial columns) keep
        # row_gather
        shuffle = (
            row_shuffle_plan(list(src.shape), size, stride, storage_offset)
            if regime == "row_gather" and not row_light_applies(size)
            else None
        )
        if shuffle is not None:
            program_descriptor = create_row_shuffle_descriptor(src, output, shuffle)
        elif regime in ("row_gather", "tile_copy", "tile_copy_repeat") and row_light_applies(size):
            # one valid row per output tile (decode head splits — row_gather or tile-aligned —, last-token slices,
            # single-row selects): the light row path (Perf 2), one kernel, each row read straight from DRAM into a
            # shifted slot
            program_descriptor = create_row_light_descriptor(src, output, size, stride, storage_offset)
        else:
            program_descriptor = create_program_descriptor(src, output, size, stride, storage_offset, regime)
    # the output tensor must be last
    return ttnn.generic_op([src, output], program_descriptor)
