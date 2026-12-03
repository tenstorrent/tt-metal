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
"""

from __future__ import annotations

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from .g6_unsqueeze_program_descriptor import get_program_descriptor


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
        raise ValueError(f"g6_unsqueeze: dim {dim} out of range [{-(rank + 1)}, {rank}] for rank {rank}")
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
    """'view' (no program, same buffer) or 'program' (the face-move kernels)."""
    sc = inputs[0]
    shape = tuple(int(s) for s in sc["input_shape"])
    k = _canonical_dim(sc["dim"], len(shape))
    return "view" if is_view(shape, k, axes["layout"]) else "program"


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
    "path": ["view", "program"],
}


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS
# ---------------------------------------------------------------------------

# The program path (a new last axis, native launches a program) moves float32 TILE only: the models call it
# with nothing else. Every dtype/layout above is served on the view path.
EXCLUSIONS = [
    {"path": "program", "dtype": ttnn.bfloat16},
    {"path": "program", "layout": ttnn.ROW_MAJOR_LAYOUT},
]


PROPERTIES = {
    "multi_core": {"value": True, "source": "declared"},
    "bounded_cb": {"value": True, "source": "declared"},
}


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------


def validate(input_tensor, dim):
    """Returns the path ("view" or "program") after every host-side check; raises before any dispatch."""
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


def _g6_unsqueeze_strict(input_tensor, dim):
    path = validate(input_tensor, dim)

    shape = tuple(int(s) for s in input_tensor.shape)
    out_shape = list(_out_shape(shape, _canonical_dim(dim, len(shape))))
    if path == "view":
        # Native ttnn.unsqueeze is ttnn.reshape, which returns a view of the input buffer (no program) when
        # the page layout is unchanged (is_view). Return the same view. This covers every FLUX.2-dev call
        # with dim 0/1 (Refinement 4) and the single-element new-last-axis case W == 1 (Refinement 5).
        return ttnn.view(input_tensor, ttnn.Shape(out_shape))
    output_tensor = ttnn.allocate_tensor_on_device(
        ttnn.Shape(out_shape),
        input_tensor.dtype,
        input_tensor.layout,
        input_tensor.device(),
        input_tensor.memory_config(),
    )
    _, program_descriptor = get_program_descriptor(input_tensor, output_tensor)
    return ttnn.generic_op([input_tensor, output_tensor], program_descriptor)


# --- native fallback (2026-12-03) ---
import functools as _functools

from ttnn.operations._op_contract import ExcludedCell as _ExcludedCell, UnsupportedAxisValue as _UnsupportedAxisValue

# True: a call this op cannot take (refused before any program is built: unsupported dtype, layout, rank, placement, an argument it does not
# have, ...) runs ttnn's own unsqueeze and returns what ttnn returns, so the op takes every call ttnn takes. False: the strict contract of the
# golden suite, a refusal raises (the golden suites and the unit tests of this op set it).
NATIVE_FALLBACK = True
FALLBACK_CALLS = 0  # calls that ran ttnn's own op
_FALLBACK_ERRORS = (_ExcludedCell, _UnsupportedAxisValue, ValueError, TypeError, NotImplementedError, AttributeError, KeyError, IndexError)

def _prefer_native(args, kwargs):
    return False


@_functools.wraps(_g6_unsqueeze_strict)
def g6_unsqueeze(*args, **kwargs):
    global FALLBACK_CALLS
    if not NATIVE_FALLBACK:
        return _g6_unsqueeze_strict(*args, **kwargs)
    if _prefer_native(args, kwargs):
        FALLBACK_CALLS += 1
        return ttnn.unsqueeze(*args, **kwargs)
    try:
        return _g6_unsqueeze_strict(*args, **kwargs)
    except _FALLBACK_ERRORS:
        FALLBACK_CALLS += 1
        return ttnn.unsqueeze(*args, **kwargs)
    except RuntimeError as exc:  # a refusal of this op's own validation, raised before any program is built
        if not str(exc).startswith("g6_"):
            raise
        FALLBACK_CALLS += 1
        return ttnn.unsqueeze(*args, **kwargs)
