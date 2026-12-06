# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""g6_ones: allocate a DRAM-interleaved tensor and fill it with the pattern of 1.

One device program per call (one ttnn.generic_op dispatch, SPMD over a mesh).
The program is writer-only: every active core fills one L1 page of ones and
writes its contiguous range of output pages from it. See op_design.md.
"""

from __future__ import annotations

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from .g6_ones_program_descriptor import get_program_descriptor_entry, knob_key, patch_dst_addr


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS — project the scenario dict {"shape", "dtype", "layout"}.
# ---------------------------------------------------------------------------


def tag_dtype(inputs, axes):
    return inputs[0]["dtype"]


def tag_layout(inputs, axes):
    return inputs[0]["layout"]


INPUT_TAGGERS = {
    "dtype": tag_dtype,
    "layout": tag_layout,
}


# ---------------------------------------------------------------------------
# 2. SUPPORTED (Phase 0 + Refinement 1: float32, uint32 + Refinement 2: ROW_MAJOR)
# ---------------------------------------------------------------------------

SUPPORTED = {
    "dtype": [ttnn.bfloat16, ttnn.float32, ttnn.uint32],
    "layout": [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT],
}


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS
# ---------------------------------------------------------------------------

EXCLUSIONS = []


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------


# Resolved once per process: the device classes a call may pass, the memory config a call usually
# passes, and the SUPPORTED values (a per-call getattr over ttnn and nanobind attribute reads on the
# memory config were most of validate()'s host time).
_DEVICE_TYPES = tuple(
    cls for cls in (getattr(ttnn, name, None) for name in ("MeshDevice", "Device", "IDevice")) if isinstance(cls, type)
)
_DRAM_MEMORY_CONFIG = ttnn.DRAM_MEMORY_CONFIG


def _is_device(device):
    return device is not None and isinstance(device, _DEVICE_TYPES)


def _validate_arguments(shape, dtype, layout, device, memory_config):
    if not isinstance(shape, (list, tuple)):
        raise ValueError(f"g6_ones: shape must be a list or tuple of ints, got {type(shape).__name__}")
    if len(shape) not in (3, 4):
        raise ValueError(f"g6_ones: shape must have rank 3 or 4, got rank {len(shape)}")
    for d in shape:
        # type(d) is int: the common case (bool is its own type), no further type check.
        if (type(d) is not int and (isinstance(d, bool) or not isinstance(d, int))) or d < 1:
            raise ValueError(f"g6_ones: every shape entry must be an int >= 1, got {shape!r}")
    if not isinstance(dtype, ttnn.DataType):
        raise ValueError(f"g6_ones: dtype must be a ttnn.DataType, got {dtype!r}")
    if not isinstance(layout, ttnn.Layout):
        raise ValueError(f"g6_ones: layout must be a ttnn.Layout, got {layout!r}")
    if memory_config is not None and memory_config is not _DRAM_MEMORY_CONFIG:
        if not isinstance(memory_config, ttnn.MemoryConfig) or not (
            memory_config.buffer_type == ttnn.BufferType.DRAM
            and memory_config.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
        ):
            raise ValueError(f"g6_ones: memory_config must be None or DRAM interleaved, got {memory_config!r}")
    if not _is_device(device):
        raise ValueError(f"g6_ones: device must be an open ttnn device / mesh device, got {device!r}")


def validate(shape, *, dtype, layout, device, memory_config=None):
    _validate_arguments(shape, dtype, layout, device, memory_config)

    scenario = {"shape": tuple(shape), "dtype": dtype, "layout": layout}
    axes = {}
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger((scenario,), axes)

    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"g6_ones: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")

    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"g6_ones: unsupported combination (refinement candidate): {exc}")


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


# Per-call cache: (device, shape, dtype, layout, grid) -> (knobs, TensorSpec, descriptor entry).
# A repeat call skips the TensorSpec build and the descriptor-cache key build (several nanobind
# queries); it still allocates a new buffer and patches its address (one common arg per kernel).
_CALL_CACHE = {}


# Call signatures that validate() already accepted (element types included, so a bool or float entry never reuses an
# int signature): a repeat call skips validate().
_VALIDATED = set()


def g6_ones(shape, *, dtype, layout, device, memory_config=None):
    """Return a new DRAM-interleaved tensor of `shape`/`dtype`/`layout` filled with 1."""
    vkey = (type(shape), tuple(shape) if isinstance(shape, (list, tuple)) else None,
            tuple(type(d) for d in shape) if isinstance(shape, (list, tuple)) else None, dtype, layout, id(device),
            id(memory_config) if memory_config is not None else None)
    if vkey not in _VALIDATED:
        validate(shape, dtype=dtype, layout=layout, device=device, memory_config=memory_config)
        _VALIDATED.add(vkey)

    grid = device.compute_with_storage_grid_size()
    call_key = (id(device), tuple(shape), dtype, layout, grid.x, grid.y)
    knobs = knob_key()
    hit = _CALL_CACHE.get(call_key)
    if hit is not None and hit[0] == knobs:
        _, spec, (descriptor, kernels) = hit
        out = ttnn.allocate_tensor_on_device(spec, device)
        patch_dst_addr(kernels, out.buffer_address())
        return ttnn.generic_op([out], descriptor)

    spec = ttnn.TensorSpec(ttnn.Shape(list(shape)), dtype, layout, ttnn.DRAM_MEMORY_CONFIG)
    out = ttnn.allocate_tensor_on_device(spec, device)
    entry = get_program_descriptor_entry(device, out)
    _CALL_CACHE[call_key] = (knobs, spec, entry)
    return ttnn.generic_op([out], entry[0])
