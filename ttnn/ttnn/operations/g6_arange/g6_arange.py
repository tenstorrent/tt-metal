# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""g6_arange — torch.arange(start, end, step) made on device (op_design.md).

One device program per call (ttnn.generic_op, SPMD over the whole mesh): a single
data-movement kernel per used core makes its column units' values in L1 and writes them
to the DRAM-interleaved output. No input tensor is read; no other ttnn op is dispatched.
"""

from __future__ import annotations

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from .g6_arange_program_descriptor import UNIT_ELEMS, create_program_descriptor, _split_word64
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
# 2. SUPPORTED (Phase 0: R-TILE float32; Refinement 1: uint32 + R-RM)
# ---------------------------------------------------------------------------

SUPPORTED = {
    "dtype": [ttnn.float32, ttnn.uint32],
    "layout": [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT],
}


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS
# ---------------------------------------------------------------------------

EXCLUSIONS = []


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------


def _is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def _num_elements(start, end, step):
    # exact integer ceil((end - start) / step)
    return -((start - end) // step)


def _check_arguments(start, end, step, dtype, layout, device):
    for name, value in (("start", start), ("end", end), ("step", step)):
        if not _is_int(value):
            raise ValueError(f"g6_arange: {name} must be a Python int (not bool/float), got {value!r}")
    if step == 0:
        raise ValueError("g6_arange: step must be non-zero")
    if start == end:
        raise ValueError("g6_arange: start == end gives an empty result")
    if (end - start > 0) != (step > 0):
        raise ValueError(f"g6_arange: end - start ({end - start}) and step ({step}) must have the same sign")
    if dtype not in (ttnn.float32, ttnn.uint32):
        raise ValueError(f"g6_arange: dtype must be ttnn.float32 or ttnn.uint32, got {dtype!r}")
    if layout not in (ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT):
        raise ValueError(f"g6_arange: layout must be TILE_LAYOUT or ROW_MAJOR_LAYOUT, got {layout!r}")
    n = _num_elements(start, end, step)
    if dtype == ttnn.uint32:
        last = start + (n - 1) * step
        if not (0 <= start < _UINT32_EXCL and 0 <= last < _UINT32_EXCL):
            raise ValueError(f"g6_arange: uint32 values must lie in [0, 2**32); got first {start}, last {last}")
    if n >= _UINT32_EXCL:
        raise ValueError(f"g6_arange: N = {n} elements must be < 2**32")
    tensor_units = -(-n // UNIT_ELEMS)
    last_padded = start + (tensor_units * UNIT_ELEMS - 1) * step
    for name, value in (("start", start), ("last padded value", last_padded)):
        if not (_INT64_MIN <= value < _INT64_MAX_EXCL):
            raise ValueError(f"g6_arange: {name} {value} outside the int64 range of the value generator")
    if device is None or not hasattr(device, "compute_with_storage_grid_size"):
        raise ValueError(f"g6_arange: device must be an open ttnn device / MeshDevice, got {device!r}")


def validate(start, end, step=1, *, dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device):
    # (1) argument checks -> ValueError
    _check_arguments(start, end, step, dtype, layout, device)

    # (2) registry gate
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


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


# Call signatures that validate() already accepted (element types included: a bool or float never reuses an int
# signature): a repeat call skips validate().
_VALIDATED = set()


def g6_arange(start, end, step=1, *, dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device):
    vkey = (start, end, step, type(start), type(end), type(step), dtype, layout, id(device))
    if vkey not in _VALIDATED:
        validate(start, end, step, dtype=dtype, layout=layout, device=device)
        _VALIDATED.add(vkey)
    return _dispatch(start, end, step, dtype, layout, device)


# Per-signature memo: (device, grid, dtype, layout, n) -> (TensorSpec, ProgramDescriptor). A repeat call skips the
# TensorSpec build and the descriptor build; it allocates a new buffer and patches the five scalar common args
# (buffer address, start, step as 64-bit words, n) of the two data-movement kernels.
_CALL_CACHE = {}


def _dispatch(start, end, step, dtype, layout, device):
    n = _num_elements(start, end, step)
    grid = device.compute_with_storage_grid_size()
    key = (id(device), grid.x, grid.y, dtype, layout, n, (_pd.MAX_BLOCK_UNITS, _pd.STAGING_DEPTH, _pd.MIN_UNITS_PER_CORE, _pd.NUM_DM_RISCS))
    hit = _CALL_CACHE.get(key)
    if hit is not None:
        spec, descriptor = hit
        output = ttnn.allocate_tensor_on_device(spec, device)
        start_lo, start_hi = _split_word64(start)
        step_lo, step_hi = _split_word64(step)
        common = [output.buffer_address(), start_lo, start_hi, step_lo, step_hi, n]
        kernels = descriptor.kernels
        for kernel in kernels:
            kernel.common_runtime_args = common
        descriptor.kernels = kernels
        return ttnn.generic_op([output], descriptor)

    spec = ttnn.TensorSpec(ttnn.Shape([n]), dtype, layout, ttnn.DRAM_MEMORY_CONFIG)
    output = ttnn.allocate_tensor_on_device(spec, device)
    program_descriptor = create_program_descriptor(output, start, step, n, device)
    _CALL_CACHE[key] = (spec, program_descriptor)
    return ttnn.generic_op([output], program_descriptor)
