# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""g6_ones: a new tensor of `shape` filled with the pattern of 1 — every call ttnn.ones takes.

Signature, defaults and result match ttnn.ones (Refinement 5): ones(shape, dtype=None, layout=None,
device=None, memory_config=None). dtype defaults to bfloat16, layout to ROW_MAJOR (TILE for the
block-float dtypes), memory_config to DRAM interleaved. A call without a device returns a host
tensor (what ttnn.ones returns for it). A device call runs one device program (one
ttnn.generic_op dispatch, SPMD over a mesh); a zero-volume output launches none.

The program is writer-only: every active core fills one L1 source of ones and writes its range of
output pages from it — interleaved DRAM/L1 through a TensorAccessor, sharded DRAM as per-bank
regions, sharded L1 as each core's own resident region. See op_design.md.
"""

from __future__ import annotations

import operator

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
# 2. SUPPORTED (Phase 0 + R1: float32, uint32 + R2: ROW_MAJOR + R5: every dtype ttnn.ones takes)
# ---------------------------------------------------------------------------

SUPPORTED = {
    "dtype": [
        ttnn.bfloat16,
        ttnn.float32,
        ttnn.uint32,
        ttnn.bfloat8_b,
        ttnn.bfloat4_b,
        ttnn.uint8,
        ttnn.uint16,
        ttnn.int32,
        ttnn.int8,
    ],
    "layout": [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT],
}


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS
# ---------------------------------------------------------------------------

# bfloat8_b / bfloat4_b in ROW_MAJOR cannot be stored at all (ttnn.ones raises RuntimeError from the
# TensorSpec); the op raises the same error from the same TensorSpec, so no EXCLUSIONS entry.
EXCLUSIONS = []


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------

_DEVICE_TYPES = tuple(
    cls for cls in (getattr(ttnn, name, None) for name in ("MeshDevice", "Device", "IDevice")) if isinstance(cls, type)
)
_DRAM_MEMORY_CONFIG = ttnn.DRAM_MEMORY_CONFIG
_BLOCK_FLOAT = (ttnn.bfloat8_b, ttnn.bfloat4_b)
_UINT32_MAX = (1 << 32) - 1

# torch element type (name) of the host result per dtype (block floats are made from float32).
_TORCH_DTYPE_NAME = {
    ttnn.bfloat16: "bfloat16",
    ttnn.float32: "float32",
    ttnn.bfloat8_b: "float32",
    ttnn.bfloat4_b: "float32",
    ttnn.uint8: "uint8",
    ttnn.uint16: "uint16",
    ttnn.uint32: "uint32",
    ttnn.int32: "int32",
    ttnn.int8: "int8",
}


def _incompatible(what):
    # ttnn.ones rejects a call its binding cannot convert with TypeError ("incompatible function arguments").
    return TypeError(f"g6_ones(): incompatible function arguments: {what}")


def _normalize_shape(shape):
    """Sequence[int] like the ttnn.ones binding: list/tuple/ttnn.Shape/torch.Size of ints >= 0 (bool is an int)."""
    if isinstance(shape, ttnn.Shape):
        return tuple(shape)
    if isinstance(shape, (str, bytes)) or not hasattr(shape, "__len__") or not hasattr(shape, "__iter__"):
        raise _incompatible(f"shape must be a sequence of ints, got {type(shape).__name__}")
    dims = []
    for d in shape:
        if isinstance(d, float) or not hasattr(d, "__index__"):
            raise _incompatible(f"every shape entry must be an int, got {shape!r}")
        v = operator.index(d)
        if v < 0 or v > _UINT32_MAX:
            raise _incompatible(f"every shape entry must be an int in [0, 2^32), got {shape!r}")
        dims.append(v)
    return tuple(dims)


def _normalize(shape, dtype, layout, device, memory_config):
    """Apply ttnn.ones' argument conversion and defaults. Returns (shape, dtype, layout, device, memory_config)."""
    shape = _normalize_shape(shape)
    if dtype is None:
        dtype = ttnn.bfloat16
    elif not isinstance(dtype, ttnn.DataType):
        raise _incompatible(f"dtype must be a ttnn.DataType or None, got {dtype!r}")
    if layout is None:
        layout = ttnn.TILE_LAYOUT if dtype in _BLOCK_FLOAT else ttnn.ROW_MAJOR_LAYOUT
    elif not isinstance(layout, ttnn.Layout):
        raise _incompatible(f"layout must be a ttnn.Layout or None, got {layout!r}")
    if device is not None and not isinstance(device, _DEVICE_TYPES):
        raise _incompatible(f"device must be a ttnn device / mesh device or None, got {device!r}")
    if memory_config is None:
        memory_config = _DRAM_MEMORY_CONFIG
    elif not isinstance(memory_config, ttnn.MemoryConfig):
        raise _incompatible(f"memory_config must be a ttnn.MemoryConfig or None, got {memory_config!r}")
    return shape, dtype, layout, device, memory_config


def validate(shape, dtype=None, layout=None, device=None, memory_config=None):
    shape, dtype, layout, device, memory_config = _normalize(shape, dtype, layout, device, memory_config)

    scenario = {"shape": shape, "dtype": dtype, "layout": layout}
    axes = {}
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger((scenario,), axes)

    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"g6_ones: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")

    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"g6_ones: unsupported combination (refinement candidate): {exc}")
    return shape, dtype, layout, device, memory_config


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


# Per-call cache: (device, shape, dtype, layout, memory_config, grid) -> (knobs, TensorSpec, descriptor entry).
# A repeat call skips the TensorSpec build and the descriptor-cache key build (several nanobind
# queries); it still allocates a new buffer and patches its address (one common arg per kernel).
_CALL_CACHE = {}


# Call signatures that validate() already accepted (element types included, so a bool or float entry never reuses an
# int signature), mapped to the normalized arguments: a repeat call skips validate().
_VALIDATED = {}


def _host_ones(shape, dtype, layout):
    # ttnn.ones without a device returns a host tensor; the TensorSpec raises what ttnn.ones raises
    # for a layout the dtype cannot be stored in.
    import torch  # host path only (no global torch import in ttnn)

    ttnn.TensorSpec(ttnn.Shape(list(shape)), dtype, layout)
    torch_dtype = getattr(torch, _TORCH_DTYPE_NAME[dtype])
    return ttnn.from_torch(torch.ones(shape, dtype=torch_dtype), dtype=dtype, layout=layout)


# Name under which a call is recorded in graph capture / python-io reports: the op answers ttnn.ones
# calls, so a report reads the same with the op switched in.
TRACE_NAME = "ttnn.ones"


def g6_ones(shape, dtype=None, layout=None, device=None, memory_config=None, *, queue_id=None):
    """Return a new tensor of `shape` filled with 1, as ttnn.ones(shape, dtype, layout, device, memory_config).

    `queue_id` selects the command queue, as for every ttnn operation."""
    if ttnn.graph.is_python_io_recording_enabled():
        return _recorded_call(shape, dtype, layout, device, memory_config, queue_id)
    if queue_id is not None:
        with ttnn.command_queue(queue_id):
            return _g6_ones(shape, dtype, layout, device, memory_config)
    return _g6_ones(shape, dtype, layout, device, memory_config)


def _recorded_call(shape, dtype, layout, device, memory_config, queue_id):
    # The bookkeeping ttnn's FastOperation does around a call, under TRACE_NAME.
    from ttnn.decorators import get_all_tensors, get_output_tensor_ids, set_tensor_id

    args = (shape,)
    kwargs = {"dtype": dtype, "layout": layout, "device": device, "memory_config": memory_config}
    ttnn.graph.track_function_start(TRACE_NAME)
    record = None
    try:
        record = ttnn.graph.append_python_io_record(TRACE_NAME)
        ttnn.graph.record_python_operation(TRACE_NAME, args, kwargs, record=record)
        if queue_id is not None:
            with ttnn.command_queue(queue_id):
                result = _g6_ones(shape, dtype, layout, device, memory_config)
        else:
            result = _g6_ones(shape, dtype, layout, device, memory_config)
    except Exception as exception:
        ttnn.graph.record_python_operation_error(record, type(exception).__name__, str(exception))
        raise
    finally:
        ttnn.graph.track_function_end()
    set_tensor_id(get_all_tensors(result), force=True)
    ttnn.graph.store_output_tensor_ids(get_output_tensor_ids(result))
    return result


def _g6_ones(shape, dtype, layout, device, memory_config):
    try:
        vkey = (
            type(shape),
            tuple(shape) if isinstance(shape, (list, tuple)) else None,
            tuple(type(d) for d in shape) if isinstance(shape, (list, tuple)) else None,
            dtype,
            layout,
            id(device) if device is not None else None,
            memory_config,
        )
        hit = _VALIDATED.get(vkey) if vkey[1] is not None else None
    except TypeError:  # an unhashable argument: take the full path
        vkey, hit = None, None
    if hit is None:
        hit = validate(shape, dtype, layout, device, memory_config)
        if vkey is not None and vkey[1] is not None:
            _VALIDATED[vkey] = hit
    shape, dtype, layout, device, memory_config = hit

    if device is None:
        return _host_ones(shape, dtype, layout)

    grid = device.compute_with_storage_grid_size()
    call_key = (id(device), shape, dtype, layout, memory_config, grid.x, grid.y)
    knobs = knob_key()
    cached = _CALL_CACHE.get(call_key)
    if cached is not None and cached[0] == knobs:
        _, spec, entry = cached
        out = ttnn.allocate_tensor_on_device(spec, device)
        if entry is None:  # zero volume: nothing to write, no program
            return out
        patch_dst_addr(entry[1], out.buffer_address())
        return ttnn.generic_op([out], entry[0])

    spec = ttnn.TensorSpec(ttnn.Shape(list(shape)), dtype, layout, memory_config)
    out = ttnn.allocate_tensor_on_device(spec, device)
    if out.buffer_num_pages() == 0:
        _CALL_CACHE[call_key] = (knobs, spec, None)
        return out
    entry = get_program_descriptor_entry(device, out)
    _CALL_CACHE[call_key] = (knobs, spec, entry)
    return ttnn.generic_op([out], entry[0])
