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

from .g6_ones_program_descriptor import (
    _CALL_CACHE,
    RT_DST_ADDR,
    dst_addr_slots,
    get_program_descriptor,
    get_program_descriptor_entry,
    knob_key,
)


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


# Resolved once: the device classes a call may pass, and the one memory config a call usually
# passes. A per-call getattr over ttnn (and nanobind attribute reads on the memory config) was
# most of validate()'s host time.
_DEVICE_TYPES = tuple(
    cls for cls in (getattr(ttnn, name, None) for name in ("MeshDevice", "Device", "IDevice")) if isinstance(cls, type)
)
_DRAM_MEMORY_CONFIG = ttnn.DRAM_MEMORY_CONFIG
_SUPPORTED_DTYPES = tuple(SUPPORTED["dtype"])
_SUPPORTED_LAYOUTS = tuple(SUPPORTED["layout"])


def _is_device(device):
    return device is not None and isinstance(device, _DEVICE_TYPES)


def _validate_arguments(shape, dtype, layout, device, memory_config):
    if not isinstance(shape, (list, tuple)):
        raise ValueError(f"g6_ones: shape must be a list or tuple of ints, got {type(shape).__name__}")
    if len(shape) not in (3, 4):
        raise ValueError(f"g6_ones: shape must have rank 3 or 4, got rank {len(shape)}")
    for d in shape:
        # type(d) is int: the common case, no bool (bool is its own type), no further check.
        if type(d) is not int and (isinstance(d, bool) or not isinstance(d, int)) or d < 1:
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
    # Fast accept: the axes INPUT_TAGGERS project are the dtype and layout themselves.
    if dtype in _SUPPORTED_DTYPES and layout in _SUPPORTED_LAYOUTS and not EXCLUSIONS:
        return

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


# Variant switches (bench only; the proposed diff keeps the defaults).
USE_CALL_CACHE = True
# False: through ttnn's FastOperation wrappers. True: the bound functions directly.
# "guarded": directly only when the wrappers would take their plain path anyway (fast runtime
# mode, no comparison mode, no logging, no python-IO graph recording) - one check per call
# instead of one per wrapped op, and the wrapper otherwise.
USE_RAW_BINDINGS = "guarded"
_RAW_ALLOCATE = ttnn.allocate_tensor_on_device.function
_RAW_GENERIC_OP = ttnn.generic_op.function
_CONFIG = ttnn.CONFIG
_is_python_io_recording_enabled = ttnn.graph.is_python_io_recording_enabled


def _wrappers_are_plain():
    return (
        _CONFIG.enable_fast_runtime_mode
        and not _CONFIG.enable_comparison_mode
        and not _CONFIG.enable_logging
        and not _is_python_io_recording_enabled()
    )


def g6_ones(shape, *, dtype, layout, device, memory_config=None):
    """Return a new DRAM-interleaved tensor of `shape`/`dtype`/`layout` filled with 1."""
    validate(shape, dtype=dtype, layout=layout, device=device, memory_config=memory_config)

    if USE_CALL_CACHE:
        # validate() admitted only ints >= 1 (no bool) and enum members (singletons, so id()).
        call_key = (id(device), tuple(shape), id(dtype), id(layout))
        hit = _CALL_CACHE.get(call_key)
        if hit is not None:
            knobs, spec, descriptor, slots = hit
            if knobs == knob_key():
                raw = USE_RAW_BINDINGS is True or (USE_RAW_BINDINGS == "guarded" and _wrappers_are_plain())
                out = (_RAW_ALLOCATE if raw else ttnn.allocate_tensor_on_device)(spec, device)
                dst_addr = out.buffer_address()
                for slot in slots:
                    slot[RT_DST_ADDR] = dst_addr
                return (_RAW_GENERIC_OP if raw else ttnn.generic_op)([out], descriptor)

        spec = ttnn.TensorSpec(ttnn.Shape(list(shape)), dtype, layout, ttnn.DRAM_MEMORY_CONFIG)
        out = ttnn.allocate_tensor_on_device(spec, device)
        descriptor, entry = get_program_descriptor_entry(device, out)
        _CALL_CACHE[call_key] = (knob_key(), spec, descriptor, dst_addr_slots(entry))
        return ttnn.generic_op([out], descriptor)

    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape(list(shape)),
        dtype,
        layout,
        device,
        ttnn.DRAM_MEMORY_CONFIG,
    )
    descriptor = get_program_descriptor(device, out)
    return ttnn.generic_op([out], descriptor)
