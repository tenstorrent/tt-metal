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
# -- so it is cached per (dtype, layout, buffer_type, memory_layout). Every call
# still validates: a miss runs the full tagger path once, a hit re-raises the
# cached refusal.
#
# Cost (Refinement 1): these four are Python ``enum.Enum`` members, whose
# ``__hash__`` is Python-level (~0.19 us each), so a tuple-of-enums dict key cost
# ~0.65 us per call in hashing alone. Enum members are process-lifetime
# singletons (``spec.dtype is spec.dtype``), so their ``id()`` is a stable,
# collision-free identity: the key is the tuple of the four ids (C-level int
# hashes). The enum objects themselves are kept in the value so the ids can
# never be recycled while the entry exists.
_VERDICTS = {}

# Last-supported-spec fast path (Refinement 1). TensorSpec has a C++ content
# ``__eq__`` (~60 ns) but an identity ``__hash__``, so it cannot key a dict; it
# can, however, be compared against the most recent spec that passed the full
# checks below. Spec equality implies equal rank, dtype, layout, buffer type and
# memory layout -- everything the rank check and the per-cell verdict read -- so
# an equal spec has the identical (supported) verdict. Only supported specs are
# stored; any refusal, and any spec that differs, takes the full path. The spec
# returned (and allocated from) is always the caller's own. (Before the first
# supported call ``spec == None`` is simply False.)
_last_supported_spec = None


def validate(input_tensor):
    """Raise for unsupported input; return (input_tensor.spec, input_tensor.device()).

    The entry point allocates from exactly these two reads, so each binding
    crossing is paid once per call.
    """
    global _last_supported_spec
    # Device check first so a host tensor never reaches the spec / memory config.
    # A host-storage tensor has no device (``device()`` is None); the device is
    # needed for the allocation anyway, so the check costs no extra crossing.
    device = input_tensor.device()
    if device is None:
        raise ValueError("g6_empty_like: input_tensor must be a device tensor")
    spec = input_tensor.spec
    if spec == _last_supported_spec:
        return spec, device

    rank = spec.shape.rank
    if rank != 4:
        raise ValueError(f"g6_empty_like: input_tensor must be rank 4, got rank {rank}")

    memory_config = spec.memory_config
    dtype = spec.dtype
    layout = spec.layout
    buffer_type = memory_config.buffer_type
    memory_layout = memory_config.memory_layout
    key = (id(dtype), id(layout), id(buffer_type), id(memory_layout))
    try:
        refusal = _VERDICTS[key][0]
    except KeyError:
        refusal = _check_cell(spec)
        _VERDICTS[key] = (refusal, dtype, layout, buffer_type, memory_layout)
    if refusal is not None:
        raise type(refusal)(*refusal.args)
    _last_supported_spec = spec
    return spec, device


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def g6_empty_like(input_tensor):
    spec, device = validate(input_tensor)
    # One fresh allocation from x's own TensorSpec on x's device: placement
    # (shard spec included) is x's by construction. Zero device programs.
    return ttnn.allocate_tensor_on_device(spec, device)
