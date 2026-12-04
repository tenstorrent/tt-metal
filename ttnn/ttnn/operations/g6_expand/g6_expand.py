# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""g6_expand: the expand of ttnn (input_tensor, sizes) — x.expand(*sizes).contiguous() — answered in full.

Three ways a call is served, each with at most one device program:
- view: where ttnn.expand returns the input's own buffer (only leading 1-dims added, nothing
  expanded), the same view (ttnn.view metadata, no program); a zero-volume output is allocated and
  returned without a program.
- R1 (op_design.md): the production shape — 4-D bf16 TILE DRAM-interleaved x with only dim 2
  expanded from 1. Column-major linear split of the output tiles over the grid; each core fetches
  row 0 of every input page its range touches, replicates it in place into a broadcast tile and
  writes it to its column segment.
- RG (Refinement 4): every other call — any rank (sizes right-aligned, new leading dims), dtype of 2
  or 4 bytes, TILE or ROW_MAJOR, any expanded dims, DRAM or L1 interleaved. Strided page copy with
  the last-two-dim broadcast done in place in L1.
Pure byte movement, bit-exact.
"""

from __future__ import annotations

import math

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from .g6_expand_program_descriptor import get_generic_program, get_program


# ---------------------------------------------------------------------------
# sizes semantics (ttnn.expand's): sizes right-aligned to the input's dims; a new leading dim takes
# any size >= 0; an aligned dim takes -1 (keep) or, when the input's dim is 1, any size >= 0, and
# otherwise must equal the input's dim.
# ---------------------------------------------------------------------------


def _out_shape(shape, sizes):
    """The output shape (sizes right-aligned, -1 replaced by the input's dim). Lenient: the tagger
    calls it before the sizes are checked."""
    shape, sizes = [int(d) for d in shape], [int(s) for s in sizes]
    lead = len(sizes) - len(shape)
    return [s if k < lead or s != -1 else shape[k - lead] for k, s in enumerate(sizes)]


def _check_sizes(shape, sizes):
    """ttnn.expand's argument checks (same error type and message stems); returns the output shape."""
    shape, sizes = [int(d) for d in shape], [int(s) for s in sizes]
    if len(sizes) < len(shape):
        raise RuntimeError(f"g6_expand: source_rank <= new_rank required: input rank {len(shape)}, sizes {sizes}")
    lead = len(sizes) - len(shape)
    for k, s in enumerate(sizes):
        if k < lead:
            if s < 0:
                raise RuntimeError(f"g6_expand: Leading dimension must be non-negative, got sizes[{k}]={s}")
            continue
        d = shape[k - lead]
        if s < -1:
            raise RuntimeError(f"g6_expand: Expand dimension size must be -1 or non-negative, got sizes[{k}]={s}")
        if s != -1 and d != 1 and s != d:
            raise RuntimeError(f"g6_expand: Only size 1 dimensions can be expanded: sizes[{k}]={s} vs input dim {d}")
    return _out_shape(shape, sizes)


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS
# ---------------------------------------------------------------------------


def tag_alignment(inputs, axes):
    """Tag on the OUTPUT shape (sizes right-aligned, -1 replaced by the input's dim)."""
    scenario = inputs[0]
    out = _out_shape(scenario["shape"], scenario["sizes"])
    if len(out) < 1:
        return "tile_aligned"
    if out[-1] % 32:
        return "w_non_aligned"
    if len(out) >= 2 and out[-2] % 32:
        return "h_non_aligned"
    return "tile_aligned"


INPUT_TAGGERS = {
    "alignment": tag_alignment,
}


# ---------------------------------------------------------------------------
# 2. SUPPORTED
# ---------------------------------------------------------------------------

SUPPORTED = {
    # Pure byte movement: every 2- or 4-byte dtype (block formats and 1-byte uint8 are not).
    "dtype": [ttnn.bfloat16, ttnn.float32, ttnn.int32, ttnn.uint32, ttnn.uint16],
    "layout": [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT],
    "alignment": ["tile_aligned", "w_non_aligned", "h_non_aligned"],
}

# Placement gate (not a golden-suite axis: every golden case is DRAM interleaved): DRAM or L1
# interleaved input and output; sharded placements are refused.
SUPPORTED_MEMORY_LAYOUTS = [ttnn.TensorMemoryLayout.INTERLEAVED]


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS
# ---------------------------------------------------------------------------

EXCLUSIONS = []


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------


def validate(input_tensor, sizes, memory_config=None):
    scenario = {"shape": list(input_tensor.shape), "sizes": list(sizes)}
    axes = {
        "dtype": input_tensor.dtype,
        "layout": input_tensor.layout,
    }
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger((scenario,), axes)

    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"g6_expand: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")
    for mc in (input_tensor.memory_config(), memory_config):
        if mc is not None and mc.memory_layout not in SUPPORTED_MEMORY_LAYOUTS:
            raise UnsupportedAxisValue(
                f"g6_expand: memory_layout={mc.memory_layout!r} not in SUPPORTED {SUPPORTED_MEMORY_LAYOUTS}"
            )

    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"g6_expand: unsupported combination (refinement candidate): {exc}")


def _is_r1(input_tensor, in_shape, out_shape, memory_config):
    """The production regime R1: 4-D bf16 TILE DRAM-interleaved, only dim 2 expanded from 1."""
    mc = input_tensor.memory_config()
    return (
        input_tensor.dtype == ttnn.bfloat16
        and input_tensor.layout == ttnn.TILE_LAYOUT
        and len(in_shape) == 4
        and len(out_shape) == 4
        and in_shape[2] == 1
        and out_shape[2] > 1
        and [in_shape[k] for k in (0, 1, 3)] == [out_shape[k] for k in (0, 1, 3)]
        and mc.buffer_type == ttnn.BufferType.DRAM
        and memory_config == mc
    )


def _is_stock_view(in_shape, out_shape):
    """ttnn.expand returns the input's own buffer: only leading 1-dims added, nothing expanded."""
    lead = len(out_shape) - len(in_shape)
    return all(d == 1 for d in out_shape[:lead]) and list(out_shape[lead:]) == list(in_shape)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

last_plan = {}


def g6_expand(input_tensor: ttnn.Tensor, sizes, *, memory_config=None) -> ttnn.Tensor:
    if not ttnn.is_tensor_storage_on_device(input_tensor):
        raise RuntimeError("g6_expand: input_tensor must be on device")
    sizes = [int(s) for s in sizes]
    in_shape = [int(d) for d in input_tensor.shape]
    out_shape = _check_sizes(in_shape, sizes)
    validate(input_tensor, sizes, memory_config)
    in_mc = input_tensor.memory_config()
    out_mc = in_mc if memory_config is None else memory_config

    last_plan.clear()
    if out_mc == in_mc and _is_stock_view(in_shape, out_shape):
        last_plan["regime"] = "view"
        if out_shape == in_shape:
            return input_tensor
        return _metadata_view(input_tensor, out_shape)

    device = input_tensor.device()
    output_tensor = ttnn.allocate_tensor_on_device(
        ttnn.Shape(out_shape),
        input_tensor.dtype,
        input_tensor.layout,
        device,
        out_mc,
    )
    if math.prod(out_shape) == 0:
        last_plan["regime"] = "empty"
        return output_tensor

    if _is_r1(input_tensor, in_shape, out_shape, out_mc):
        program_descriptor, plan = get_program(input_tensor, output_tensor)
    else:
        program_descriptor, plan = get_generic_program(input_tensor, output_tensor)
    last_plan.update(plan)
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
            "g6_expand: this ttnn build lacks ttnn._ttnn.tensor.experimental_tensor_view, the metadata view the op returns "
            "where ttnn returns a view (ops/g6_expand/outside.patch; the library's setup applies it)"
        )
    return _tensor_view(input_tensor, ttnn.Shape(out_shape), ttnn.Shape(padded))
