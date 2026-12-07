# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""g6_arange — ttnn.arange, made on device by the op's own program (op_design.md).

Takes every call ttnn.arange takes (Refinement 2): `arange(end)`, `arange(start, end, step=1)`, keyword
forms, dtype (bfloat16 default, float32, uint16, uint32, int32), layout (ROW_MAJOR default, TILE),
memory_config (DRAM/L1, interleaved or sharded), device (None -> a host tensor, as stock returns),
Errors are the kind stock raises: TypeError for an argument stock's binding rejects, RuntimeError for a
value its checks reject. Three exceptions, pinned by the read-only golden suite although stock answers them
(Refinement 2b): a bool scalar, an empty range (start == end) and a uint32 value outside [0, 2**32) raise
ValueError.

One device program per non-empty device call (ttnn.generic_op, SPMD over the whole mesh): a single
data-movement kernel per used core makes its column units' values in L1 and writes them to the
output. No input tensor is read; no other ttnn op is dispatched; no device data is built on the host.
"""

from __future__ import annotations

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

import operator

from .g6_arange_program_descriptor import (
    DTYPE_ENCODING,
    UNIT_ELEMS,
    common_args,
    create_program_descriptor,
    memory_config_key,
    row_page_elems,
)
from . import g6_arange_program_descriptor as _pd

_INT64_MIN = -(2**63)
_INT64_MAX_EXCL = 2**63
_UINT32_EXCL = 2**32


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS — both TARGET axes are projected off the scenario dict.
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
# 2. SUPPORTED (Phase 0: R-TILE float32; Refinement 1: uint32 + R-RM; Refinement 2: every ttnn.arange dtype)
# ---------------------------------------------------------------------------

SUPPORTED = {
    "dtype": [ttnn.bfloat16, ttnn.float32, ttnn.uint16, ttnn.uint32, ttnn.int32],
    "layout": [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT],
}


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS
# ---------------------------------------------------------------------------

EXCLUSIONS = []


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------


class ArangeArgumentError(TypeError, ValueError):
    """An argument stock's binding rejects (stock: TypeError). Also a ValueError for older callers."""


def _as_int64(name, value):
    """pybind int64 semantics: anything with __index__ (int, bool, numpy / torch integer), in int64 range."""
    if isinstance(value, float):
        raise ArangeArgumentError(f"g6_arange: {name} must be an integer, got float {value!r}")
    try:
        v = operator.index(value)
    except TypeError:
        raise ArangeArgumentError(f"g6_arange: {name} must be an integer, got {value!r}") from None
    if not (_INT64_MIN <= v < _INT64_MAX_EXCL):
        raise ArangeArgumentError(f"g6_arange: {name} {v} does not fit int64")
    return v


def _num_elements(start, end, step):
    # exact integer ceil((end - start) / step); 0 when start == end
    return -((start - end) // step)


def _check_arguments(start, end, step, dtype, layout, memory_config, device):
    """Stock's checks, in stock's order: argument types (TypeError), then dtype, step, direction (RuntimeError)."""
    if not isinstance(dtype, ttnn.DataType):
        raise ArangeArgumentError(f"g6_arange: dtype must be a ttnn.DataType, got {dtype!r}")
    if not isinstance(layout, ttnn.Layout):
        raise ArangeArgumentError(f"g6_arange: layout must be a ttnn.Layout, got {layout!r}")
    if not isinstance(memory_config, ttnn.MemoryConfig):
        raise ArangeArgumentError(f"g6_arange: memory_config must be a ttnn.MemoryConfig, got {memory_config!r}")
    if device is not None and not hasattr(device, "compute_with_storage_grid_size"):
        raise ArangeArgumentError(f"g6_arange: device must be a ttnn device / MeshDevice or None, got {device!r}")
    if dtype not in DTYPE_ENCODING:
        raise RuntimeError(f"g6_arange: Unsupported dtype {dtype!r}")
    if layout not in (ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT):
        raise RuntimeError(f"g6_arange: Unsupported layout {layout!r}")
    if step == 0:
        raise RuntimeError("g6_arange: Step must be nonzero")
    if (step > 0 and start > end) or (step < 0 and start < end):
        raise RuntimeError("g6_arange: Invalid range: Step direction does not match range bounds")
    n = _num_elements(start, end, step)
    if n >= _UINT32_EXCL:
        raise MemoryError(f"g6_arange: N = {n} elements")
    return n


def _check_golden_contract(start, end, step, dtype):
    """The three refusals the op's golden suite pins (test_regression.py::test_refused_calls, read-only).

    Stock ttnn.arange answers these, so here the op knowingly differs from stock (the golden contract wins;
    see changelog Refinement 2 / 2b): a bool scalar, an empty range (start == end), and a uint32 value outside
    [0, 2**32). The bool check runs first (a bool passes __index__); the other two run after stock's
    argument checks, once N is known. All raise ValueError.
    """
    for name, value in (("start", start), ("end", end), ("step", step)):
        if isinstance(value, bool):
            raise ValueError(f"g6_arange: {name} must be an int, not bool")


def validate(start, end, step=1, *, dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=None, memory_config=None):
    """Argument checks (stock's error kinds), then the registry gate. Returns N."""
    if memory_config is None:
        memory_config = ttnn.DRAM_MEMORY_CONFIG
    _check_golden_contract(start, end, step, dtype)
    start, end, step = _as_int64("start", start), _as_int64("end", end), _as_int64("step", step)
    n = _check_arguments(start, end, step, dtype, layout, memory_config, device)
    if n == 0:
        raise ValueError("g6_arange: start == end gives an empty result")
    if dtype == ttnn.uint32:
        last = start + (n - 1) * step
        if not (0 <= start < _UINT32_EXCL and 0 <= last < _UINT32_EXCL):
            raise ValueError(f"g6_arange: uint32 values must lie in [0, 2**32), got [{start}, {last}]")

    inputs = ({"start": start, "end": end, "step": step, "dtype": dtype, "layout": layout},)
    axes = {}
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger(inputs, axes)

    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"g6_arange: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")

    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"g6_arange: unsupported combination (refinement candidate): {exc}")
    return n


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

_OPTION_KWARGS = ("dtype", "device", "layout", "memory_config", "queue_id", "cq_id")
_RANGE_KWARGS = ("start", "end", "step")


def _bind(args, kwargs):
    """Stock's two overloads: (end, *, ...) and (start, end, step=1, *, ...)."""
    for k in kwargs:
        if k not in _OPTION_KWARGS and k not in _RANGE_KWARGS:
            raise ArangeArgumentError(f"g6_arange() got an unexpected keyword argument {k!r}")
    if len(args) > 3:
        raise ArangeArgumentError(f"g6_arange() takes at most 3 positional arguments ({len(args)} given)")
    range_kw = [k for k in _RANGE_KWARGS if k in kwargs]
    if (len(args) == 1 and not range_kw) or (not args and range_kw == ["end"]):
        return 0, (args[0] if args else kwargs["end"]), 1  # arange(end)
    bound = dict(zip(_RANGE_KWARGS, args))
    for k in range_kw:
        if k in bound:
            raise ArangeArgumentError(f"g6_arange() got multiple values for argument {k!r}")
        bound[k] = kwargs[k]
    if "start" not in bound or "end" not in bound:
        raise ArangeArgumentError("g6_arange() missing required argument 'start' or 'end'")
    return bound["start"], bound["end"], bound.get("step", 1)


# Call signatures that validate() already accepted (element types included: a bool or float never reuses an int
# signature): a repeat call skips validate().
_VALIDATED = {}


def g6_arange(*args, **kwargs):
    start, end, step = _bind(args, kwargs)
    dtype = kwargs.get("dtype", ttnn.bfloat16)
    layout = kwargs.get("layout", ttnn.ROW_MAJOR_LAYOUT)
    memory_config = kwargs.get("memory_config", ttnn.DRAM_MEMORY_CONFIG)
    device = kwargs.get("device")
    try:
        vkey = (
            start,
            end,
            step,
            type(start),
            type(end),
            type(step),
            dtype,
            layout,
            memory_config_key(memory_config),
            id(device),
        )
        n = _VALIDATED.get(vkey)
    except TypeError:  # an unhashable argument: validate() reports it
        vkey, n = None, None
    if n is None:
        n = validate(start, end, step, dtype=dtype, layout=layout, device=device, memory_config=memory_config)
        if vkey is not None:
            _VALIDATED[vkey] = n
    start, step = operator.index(start), operator.index(step)
    if device is None:
        return _host_tensor(start, step, n, dtype, layout)
    return _dispatch(start, step, n, dtype, layout, memory_config, device)


def _host_tensor(start, step, n, dtype, layout):
    """No device: stock returns a host tensor; make the same one (no device, no program, nothing uploaded)."""
    import torch

    ramp = torch.arange(n, dtype=torch.int64) * step + start  # wrapping int64, as stock's int64 math
    if dtype == ttnn.float32:
        values = ramp.to(torch.float32)
    elif dtype == ttnn.bfloat16:
        values = ramp.to(torch.float32).to(torch.bfloat16)  # RNE(RNE_binary32(v)), as stock
    elif dtype == ttnn.uint16:
        values = (ramp & 0xFFFF).to(torch.int32)
    else:  # uint32 / int32: the low 32 bits
        values = ramp.to(torch.int32)
    return ttnn.from_torch(values, dtype=dtype, layout=layout)


# Per-signature memo: (device, grid, dtype, layout, memory config, n) -> (TensorSpec, ProgramDescriptor). A repeat
# call skips the TensorSpec build and the descriptor build; it allocates a new buffer and patches the scalar common
# args (buffer address, start, step as 64-bit words, n, row page elements) of the data-movement kernels.
_CALL_CACHE = {}


def _dispatch(start, step, n, dtype, layout, memory_config, device):
    grid = device.compute_with_storage_grid_size()
    key = (
        id(device),
        grid.x,
        grid.y,
        dtype,
        layout,
        memory_config_key(memory_config),
        n,
        (_pd.MAX_BLOCK_UNITS, _pd.STAGING_DEPTH, _pd.MIN_UNITS_PER_CORE, _pd.NUM_DM_RISCS),
    )
    hit = _CALL_CACHE.get(key)
    if hit is not None:
        spec, descriptor = hit
        output = ttnn.allocate_tensor_on_device(spec, device)
        if descriptor is None:  # zero-volume: stock launches nothing, nor do we
            return output
        common = common_args(output.buffer_address(), start, step, n, row_page_elems(memory_config, n))
        kernels = descriptor.kernels
        for kernel in kernels:
            kernel.common_runtime_args = common
        descriptor.kernels = kernels
        return ttnn.generic_op([output], descriptor)

    spec = ttnn.TensorSpec(ttnn.Shape([n]), dtype, layout, memory_config)
    output = ttnn.allocate_tensor_on_device(spec, device)
    if n == 0:
        _CALL_CACHE[key] = (spec, None)
        return output
    program_descriptor = create_program_descriptor(output, start, step, n, device)
    _CALL_CACHE[key] = (spec, program_descriptor)
    return ttnn.generic_op([output], program_descriptor)
