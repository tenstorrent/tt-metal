# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""g6_empty_like: a newly allocated device tensor like ``input_tensor``.

Design (op_design.md, regime R-alloc): the result's values are unspecified, so
the minimal correct work is zero. The op is one host-side allocation from
``input_tensor.spec`` (shape, dtype, layout, full MemoryConfig incl. shard spec)
on ``input_tensor.device()``. No program descriptor, no kernel, no device
dispatch, no read of x's data. Every call allocates a fresh buffer (no pooling).
"""

from __future__ import annotations

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS — project off the scenario dict
#    {"input_shape", "dtype", "layout", "memory": "<BUF>/<SCHEME>"}
# ---------------------------------------------------------------------------


def tag_dtype(inputs, axes):
    return inputs[0]["dtype"]


def tag_layout(inputs, axes):
    return inputs[0]["layout"]


def tag_in_buffer(inputs, axes):
    return inputs[0]["memory"].split("/", 1)[0].lower()


def tag_in_scheme(inputs, axes):
    return inputs[0]["memory"].split("/", 1)[1].lower()


INPUT_TAGGERS = {
    "dtype": tag_dtype,
    "layout": tag_layout,
    "in_buffer": tag_in_buffer,
    "in_scheme": tag_in_scheme,
}


# ---------------------------------------------------------------------------
# 2. SUPPORTED (== feature_spec TARGET on every axis)
# ---------------------------------------------------------------------------

SUPPORTED = {
    "dtype": [ttnn.bfloat16],
    "layout": [ttnn.TILE_LAYOUT],
    "in_buffer": ["dram", "l1"],
    "in_scheme": ["interleaved", "width_sharded"],
}


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS
# ---------------------------------------------------------------------------

EXCLUSIONS = []


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------

_BUFFER_NAME = {ttnn.BufferType.DRAM: "DRAM", ttnn.BufferType.L1: "L1"}


def _memory_string(memory_config):
    """Same form as axes.memory_string: "DRAM/INTERLEAVED", "L1/WIDTH_SHARDED", ..."""
    buffer = _BUFFER_NAME.get(memory_config.buffer_type, str(memory_config.buffer_type))
    layout = memory_config.memory_layout
    scheme = getattr(layout, "name", None) or str(layout).split(".")[-1]
    return f"{buffer}/{scheme}"


def _check_cell(spec):
    """Full registry check from a TensorSpec: taggers -> SUPPORTED -> EXCLUSIONS.

    Returns None when the cell is supported, else the SupportRefusal to raise.
    """
    scenario = {
        "input_shape": tuple(int(d) for d in spec.shape),
        "dtype": spec.dtype,
        "layout": spec.layout,
        "memory": _memory_string(spec.memory_config),
    }
    axes = {}
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger((scenario,), axes)

    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            return UnsupportedAxisValue(f"g6_empty_like: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")

    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            return ExcludedCell(f"g6_empty_like: unsupported combination (refinement candidate): {exc}")
    return None


# Per-cell verdict cache. The whole op is a host allocation, so validate() is a
# large share of its cost (op_design.md, Perf lamps). The verdict depends only
# on what the taggers read -- dtype, layout and the memory string (buffer type +
# memory layout); no tagger reads the shape (the spec forbids a size/rank axis)
# -- so it is cached under those four cheap enums. Every call still validates:
# a miss runs the full tagger path once, a hit re-raises the cached refusal.
_VERDICTS = {}


def validate(input_tensor):
    """Raise for unsupported input; return input_tensor.spec (the entry point reuses it)."""
    # Device / rank checks first so a host tensor never reaches memory_config().
    if not ttnn.is_tensor_storage_on_device(input_tensor):
        raise ValueError("g6_empty_like: input_tensor must be a device tensor")
    spec = input_tensor.spec
    rank = spec.shape.rank
    if rank != 4:
        raise ValueError(f"g6_empty_like: input_tensor must be rank 4, got rank {rank}")

    memory_config = spec.memory_config
    key = (spec.dtype, spec.layout, memory_config.buffer_type, memory_config.memory_layout)
    try:
        refusal = _VERDICTS[key]
    except KeyError:
        refusal = _VERDICTS[key] = _check_cell(spec)
    if refusal is not None:
        raise type(refusal)(*refusal.args)
    return spec


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def g6_empty_like(input_tensor):
    spec = validate(input_tensor)
    # One fresh allocation from x's own TensorSpec: placement (shard spec
    # included) is x's by construction. Zero device programs.
    return ttnn.allocate_tensor_on_device(spec, input_tensor.device())
