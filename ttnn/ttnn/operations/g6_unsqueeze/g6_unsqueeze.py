# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""g6_unsqueeze: insert a size-1 axis at any position of a rank-1..4 tensor.

Two paths, chosen exactly as native ttnn.unsqueeze (= ttnn.reshape) chooses them:

* view — the inserted axis leaves the last dim (and, in TILE, the second-to-last dim) unchanged, so the
  page layout is identical: return ttnn.view of the input buffer, launch no program (Refinement 4; every
  FLUX.2-dev dim=0 / dim=1 call, any leading dims, fp32/bf16, TILE/ROW_MAJOR, DRAM/L1 interleaved).
* program — a new last axis on a one-logical-row float32 TILE DRAM tensor (rank 1..4 -> 2..5):
  out[0,...,0, w, 0] = x[0,...,0, w], one device program (ttnn.generic_op), values moved bit for bit by NoC
  transfers and 32-bit RISC stores only (no compute kernel).
* row_split (Refinement 5) — TILE, a new axis just before the last dim of a multi-row input:
  out[..., h, 0, w] = x[..., h, w]; every input row becomes row 0 of its own output tile row (zero padding,
  as native). bfloat16/float32, DRAM or L1 interleaved.
* elem_scatter (Refinement 5) — ROW_MAJOR, a new last axis: one element per output page. bfloat16/float32,
  DRAM or L1 interleaved.

Every call ttnn's own tests make to ttnn.unsqueeze is answered here; there is no native fallback.
"""

from __future__ import annotations

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from .g6_unsqueeze_program_descriptor import get_program_descriptor, get_relayout_program_descriptor


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS — the golden harness hands a scenario dict
#    {"input_shape", "dim", "dtype", "layout"}; dtype and layout are projected off it.
# ---------------------------------------------------------------------------


def tag_dtype(inputs, axes):
    return inputs[0]["dtype"]


def tag_layout(inputs, axes):
    return inputs[0]["layout"]


def _canonical_dim(dim, rank):
    if isinstance(dim, bool) or not isinstance(dim, int):
        raise ValueError(f"g6_unsqueeze: dim must be an int, got {dim!r}")
    if not -(rank + 1) <= dim <= rank:
        # RuntimeError + "Dimension out of range", as native ttnn.unsqueeze raises it.
        raise RuntimeError(
            f"g6_unsqueeze: Dimension out of range (expected to be in range of [{-(rank + 1)}, {rank}], but got {dim})"
        )
    return dim if dim >= 0 else dim + rank + 1


def _out_shape(shape, k):
    return tuple(shape[:k]) + (1,) + tuple(shape[k:])


def is_view(shape, k, layout):
    """True iff native unsqueeze returns a view (no program): the last dim is unchanged and, in TILE, the
    second-to-last dim (1 for a rank-1 input) is unchanged too, so every page keeps its bytes and index."""
    out = _out_shape(shape, k)
    if out[-1] != shape[-1]:
        return False
    if layout == ttnn.ROW_MAJOR_LAYOUT:
        return True
    in_h = shape[-2] if len(shape) >= 2 else 1
    return out[-2] == in_h


def tag_path(inputs, axes):
    """'view' (no program, same buffer), 'program' (TILE new last axis: the face-move kernels),
    'row_split' (TILE new axis before the last dim) or 'elem_scatter' (ROW_MAJOR new last axis)."""
    sc = inputs[0]
    shape = tuple(int(s) for s in sc["input_shape"])
    k = _canonical_dim(sc["dim"], len(shape))
    if is_view(shape, k, axes["layout"]):
        return "view"
    if axes["layout"] == ttnn.ROW_MAJOR_LAYOUT:
        return "elem_scatter"  # only a new last axis changes a ROW_MAJOR page
    return "program" if k == len(shape) else "row_split"


INPUT_TAGGERS = {
    "dtype": tag_dtype,
    "layout": tag_layout,
    "path": tag_path,  # reads the sibling "layout" axis
}


# ---------------------------------------------------------------------------
# 2. SUPPORTED (= feature_spec TARGET)
# ---------------------------------------------------------------------------

SUPPORTED = {
    "dtype": [ttnn.float32, ttnn.bfloat16],
    "layout": [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT],
    "path": ["view", "program", "row_split", "elem_scatter"],
}


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS
# ---------------------------------------------------------------------------

# The program path (TILE new last axis, the face-move kernels) moves float32 only: the models call it with
# nothing else, and no ttnn test calls it in bfloat16. row_split / elem_scatter take both dtypes.
EXCLUSIONS = [
    {"path": "program", "dtype": ttnn.bfloat16},
]


PROPERTIES = {
    "multi_core": {"value": True, "source": "declared"},
    "bounded_cb": {"value": True, "source": "declared"},
}


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------


def validate(input_tensor, dim):
    """Returns the path (view, program, row_split, elem_scatter) after every host-side check; raises before any dispatch."""
    shape = tuple(int(s) for s in input_tensor.shape)
    rank = len(shape)
    if not 1 <= rank <= 4:
        raise ValueError(f"g6_unsqueeze: input rank must be 1..4, got {rank} ({list(shape)})")

    # dim first (canonicalized; positive and negative aliases of a position both pass).
    _canonical_dim(dim, rank)

    # Registry axes: tensor properties projected through the op's own taggers.
    scenario = {"input_shape": shape, "dim": dim, "dtype": input_tensor.dtype, "layout": input_tensor.layout}
    axes = {}
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger((scenario,), axes)
    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"g6_unsqueeze: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")
    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"g6_unsqueeze: unsupported combination (refinement candidate): {exc}")

    if input_tensor.storage_type() != ttnn.StorageType.DEVICE:
        raise ValueError("g6_unsqueeze: input must be on device")
    if 0 in shape:
        raise ValueError(f"g6_unsqueeze: empty input {list(shape)}")
    mc = input_tensor.memory_config()
    if mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        raise ValueError(f"g6_unsqueeze: input must be interleaved, got {mc.memory_layout}")
    if axes["path"] == "view":
        return "view"
    if axes["path"] in ("row_split", "elem_scatter"):
        return axes["path"]  # any interleaved buffer (DRAM / L1), any leading dims

    # Program path contract: a new last axis on one logical row, in DRAM. (A new axis just before the
    # last dim with H > 1, or any multi-row input, is a TILE re-layout no model calls.)
    k = _canonical_dim(dim, rank)
    if k != rank:
        raise ValueError(
            f"g6_unsqueeze: a new axis at {k} of {list(shape)} changes the tile layout; only the new last axis "
            f"is moved by a program"
        )
    if any(s != 1 for s in shape[:-1]):
        raise ValueError(f"g6_unsqueeze: a new last axis needs every dim but the last to be 1, got {list(shape)}")
    if mc.buffer_type != ttnn.BufferType.DRAM:
        raise ValueError(f"g6_unsqueeze: the new last axis needs a DRAM input, got {mc.buffer_type}")
    return "program"


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def g6_unsqueeze(input_tensor, dim):
    path = validate(input_tensor, dim)

    shape = tuple(int(s) for s in input_tensor.shape)
    out_shape = list(_out_shape(shape, _canonical_dim(dim, len(shape))))
    if path == "view":
        # Native ttnn.unsqueeze is ttnn.reshape, which returns a view of the input buffer (no program) when
        # the page layout is unchanged (is_view). Return the same view. This covers every FLUX.2-dev call
        # with dim 0/1 (Refinement 4) and the single-element new-last-axis case W == 1 (Refinement 5).
        return _metadata_view(input_tensor, out_shape)
    output_tensor = ttnn.allocate_tensor_on_device(
        ttnn.Shape(out_shape),
        input_tensor.dtype,
        input_tensor.layout,
        input_tensor.device(),
        input_tensor.memory_config(),
    )
    if path == "program":
        _, program_descriptor = get_program_descriptor(input_tensor, output_tensor)
    else:
        _, program_descriptor = get_relayout_program_descriptor(path, input_tensor, output_tensor)
    return ttnn.generic_op([input_tensor, output_tensor], program_descriptor)


# --- metadata views, without a native ttnn op ---------------------------------------------------------------------------
# tt::tt_metal::view, bound as ttnn._ttnn.tensor.experimental_tensor_view (the tt-metal change in this op's outside.patch):
# the input's buffer and tensor topology under a new (logical, padded) spec, no device program. This is what ttnn.view
# returns: the padded shape of a TILE tensor is the logical shape with its last two dims up to the tile, of a ROW_MAJOR
# tensor the logical shape itself.
_tensor_view = getattr(ttnn._ttnn.tensor, "experimental_tensor_view", None)


def _metadata_view(input_tensor, out_shape, padded_shape=None):
    out_shape = [int(d) for d in out_shape]
    if padded_shape is None:
        padded = list(out_shape)
        if input_tensor.layout == ttnn.TILE_LAYOUT:
            tile_h, tile_w = (int(d) for d in input_tensor.tile.tile_shape)
            while len(padded) < 2:
                padded.insert(0, 1)
            padded[-2] = -(-padded[-2] // tile_h) * tile_h
            padded[-1] = -(-padded[-1] // tile_w) * tile_w
    else:
        padded = [int(d) for d in padded_shape]
    if out_shape == [int(d) for d in input_tensor.shape] and padded == [int(d) for d in input_tensor.padded_shape]:
        return input_tensor
    if _tensor_view is None:
        raise RuntimeError(
            "g6_unsqueeze: this ttnn build lacks ttnn._ttnn.tensor.experimental_tensor_view, the metadata view the op returns "
            "where ttnn returns a view (ops/g6_unsqueeze/outside.patch; the library's setup applies it)"
        )
    return _tensor_view(input_tensor, ttnn.Shape(out_shape), ttnn.Shape(padded))
