# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""gen_repeat: out = x.repeat(reps), materialized bit for bit in one device program.

Contract (every call form ttnn.repeat takes in ttnn's own tests): x of any rank on a device,
INTERLEAVED in DRAM or L1, TILE or ROW_MAJOR, dtype bfloat16 / float32 / int32 / uint32 /
uint16 (both layouts) or bfloat8_b (TILE); reps a list / tuple / ttnn.Shape of non-negative
ints. A reps shorter than x's rank is padded with 1s at the front, a longer one adds leading
dims. Keywords: memory_config (interleaved DRAM or L1; None keeps x's) and
optional_output_tensor (the out shape, dtype and layout).

Returns what ttnn.repeat returns: an empty out (a 0 in reps or in x's shape) is allocated with
no program; every rep 1 with x's placement returns x itself (same rank) or a view of its buffer
(more dims); every other call launches exactly one program (regimes in
gen_repeat_program_descriptor.py).
"""

from __future__ import annotations

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from .gen_repeat_program_descriptor import get_program, plan_report as _plan_report

TILE_DIM = 32


def canonical_call(shape, reps):
    """(x shape, reps) padded with leading 1s to one rank, as ints."""
    shape = [int(d) for d in shape]
    reps = [int(r) for r in reps]
    n = max(len(shape), len(reps))
    return [1] * (n - len(shape)) + shape, [1] * (n - len(reps)) + reps


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS
# ---------------------------------------------------------------------------


def tag_alignment(inputs, axes):
    """Alignment of the OUTPUT shape (x's shape times reps, dim by dim, after padding the
    shorter of the two with leading 1s)."""
    scenario = inputs[0]
    shape, reps = canonical_call(scenario["shape"], scenario["reps"])
    out = [d * r for d, r in zip(shape, reps)]
    h_out = out[-2] if len(out) > 1 else 1
    if out[-1] % TILE_DIM:
        return "w_non_aligned"
    if h_out % TILE_DIM:
        return "h_non_aligned"
    return "tile_aligned"


INPUT_TAGGERS = {
    "alignment": tag_alignment,
}


# ---------------------------------------------------------------------------
# 2. SUPPORTED
# ---------------------------------------------------------------------------

SUPPORTED = {
    "dtype": [ttnn.bfloat16, ttnn.float32, ttnn.int32, ttnn.uint32, ttnn.uint16, ttnn.bfloat8_b],
    "layout": [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT],
    "alignment": ["tile_aligned", "h_non_aligned", "w_non_aligned"],
}


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS
# ---------------------------------------------------------------------------

EXCLUSIONS = []


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------


def _refuse(message):
    raise ValueError(f"gen_repeat: {message}")


_PLACEMENTS = (ttnn.BufferType.DRAM, ttnn.BufferType.L1)


def _check_placement(what, mc):
    if mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED or mc.buffer_type not in _PLACEMENTS:
        _refuse(f"{what} must be interleaved in DRAM or L1, got {mc.memory_layout} in {mc.buffer_type}")


def _check_contract(input_tensor, reps, memory_config=None):
    """Contract checks (ValueError) that run before the SUPPORTED gate. Returns the canonical
    (x shape, reps)."""
    if isinstance(reps, ttnn.Shape):
        reps = list(reps)
    if not isinstance(reps, (list, tuple)):
        _refuse(f"reps must be a list, tuple or ttnn.Shape of ints, got {type(reps).__name__}")
    try:
        reps = [int(r) for r in reps]
    except (TypeError, ValueError):
        _refuse(f"reps must hold ints, got {reps!r}")
    if len(reps) == 0:
        _refuse("reps must hold at least one repetition count")
    if any(r < 0 for r in reps):
        _refuse(f"every repetition count must be non-negative, got {reps}")
    shape = list(input_tensor.shape)
    if len(shape) == 0:
        _refuse("input must have rank >= 1")
    if not ttnn.is_tensor_storage_on_device(input_tensor):
        _refuse("input must be on a device")
    _check_placement("input", input_tensor.memory_config())
    if memory_config is not None:
        _check_placement("memory_config", memory_config)
    if input_tensor.layout == ttnn.TILE_LAYOUT and tuple(input_tensor.tile.tile_shape) != (TILE_DIM, TILE_DIM):
        _refuse(f"TILE input must use {TILE_DIM}x{TILE_DIM} tiles, got {tuple(input_tensor.tile.tile_shape)}")
    if input_tensor.layout == ttnn.ROW_MAJOR_LAYOUT and input_tensor.dtype == ttnn.bfloat8_b:
        _refuse("bfloat8_b has no ROW_MAJOR form")
    return canonical_call(shape, reps)


def validate(input_tensor, reps, memory_config=None):
    shape, reps = _check_contract(input_tensor, reps, memory_config)

    axes = {
        "dtype": input_tensor.dtype,
        "layout": input_tensor.layout,
    }
    scenario = {"shape": shape, "reps": reps}
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger((scenario,), axes)

    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"gen_repeat: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")

    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"gen_repeat: unsupported combination (refinement candidate): {exc}")

    return shape, reps


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def _check_output_tensor(output_tensor, out_shape, input_tensor):
    if list(output_tensor.shape) != list(out_shape):
        _refuse(f"optional_output_tensor has shape {list(output_tensor.shape)}, the out shape is {out_shape}")
    if output_tensor.dtype != input_tensor.dtype or output_tensor.layout != input_tensor.layout:
        _refuse("optional_output_tensor must have the input's dtype and layout")
    if not ttnn.is_tensor_storage_on_device(output_tensor):
        _refuse("optional_output_tensor must be on a device")
    _check_placement("optional_output_tensor", output_tensor.memory_config())


def gen_repeat(input_tensor, reps=None, *, repeat_dims=None, memory_config=None, optional_output_tensor=None):
    """out = input_tensor.repeat(*reps) with ttnn.repeat's call forms and returns: dtype and
    layout of the input; memory_config (None: the input's); optional_output_tensor."""
    reps = repeat_dims if reps is None else reps
    if reps is not None and not isinstance(reps, (list, tuple, ttnn.Shape)):
        try:
            reps = [int(r) for r in reps]  # other sequences of ints
        except (TypeError, ValueError):
            _refuse(f"reps must be a sequence of ints, got {type(reps).__name__}")
    if reps is None:
        _refuse("reps (repeat_dims) is required")
    shape, reps = validate(input_tensor, reps, memory_config)
    out_shape = [d * r for d, r in zip(shape, reps)]

    if optional_output_tensor is not None:
        _check_output_tensor(optional_output_tensor, out_shape, input_tensor)
        output_mc = optional_output_tensor.memory_config()
    else:
        output_mc = memory_config if memory_config is not None else input_tensor.memory_config()

    if 0 in out_shape:
        # Nothing to move: native allocates the empty out and launches no program.
        if optional_output_tensor is not None:
            return optional_output_tensor
        return ttnn.allocate_tensor_on_device(
            ttnn.Shape(out_shape), input_tensor.dtype, input_tensor.layout, input_tensor.device(), output_mc
        )

    if all(r == 1 for r in reps) and optional_output_tensor is None and output_mc == input_tensor.memory_config():
        # Native returns the input's buffer: the input itself, or a view when reps adds dims.
        if len(out_shape) == len(input_tensor.shape):
            return input_tensor
        return _metadata_view(input_tensor, out_shape)

    if optional_output_tensor is not None:
        output_tensor = optional_output_tensor
    else:
        output_tensor = ttnn.allocate_tensor_on_device(
            ttnn.Shape(out_shape), input_tensor.dtype, input_tensor.layout, input_tensor.device(), output_mc
        )

    program_descriptor = get_program(input_tensor, output_tensor, shape, reps)
    return ttnn.generic_op([input_tensor, output_tensor], program_descriptor)


def plan_report(input_tensor: ttnn.Tensor, reps, memory_config=None) -> dict:
    """The plan a program-launching call with these inputs selects (BB-08): regime, cores,
    block sizes and every core's work range."""
    shape, reps = validate(input_tensor, reps, memory_config)
    out_shape = [d * r for d, r in zip(shape, reps)]
    output_tensor = ttnn.allocate_tensor_on_device(
        ttnn.Shape(out_shape),
        input_tensor.dtype,
        input_tensor.layout,
        input_tensor.device(),
        memory_config if memory_config is not None else input_tensor.memory_config(),
    )
    return _plan_report(input_tensor, output_tensor, shape, reps)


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
            "gen_repeat: this ttnn build lacks ttnn._ttnn.tensor.experimental_tensor_view, the metadata view the op returns "
            "where ttnn returns a view (ops/gen_repeat/outside.patch; the library's setup applies it)"
        )
    return _tensor_view(input_tensor, ttnn.Shape(out_shape), ttnn.Shape(padded))
