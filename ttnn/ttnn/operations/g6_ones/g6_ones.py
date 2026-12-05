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

from .g6_ones_program_descriptor import get_program_descriptor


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


def _is_device(device):
    if device is None:
        return False
    for name in ("MeshDevice", "Device", "IDevice"):
        cls = getattr(ttnn, name, None)
        if isinstance(cls, type) and isinstance(device, cls):
            return True
    return False


def _validate_arguments(shape, dtype, layout, device, memory_config):
    if not isinstance(shape, (list, tuple)):
        raise ValueError(f"g6_ones: shape must be a list or tuple of ints, got {type(shape).__name__}")
    if len(shape) not in (3, 4):
        raise ValueError(f"g6_ones: shape must have rank 3 or 4, got rank {len(shape)}")
    for d in shape:
        if isinstance(d, bool) or not isinstance(d, int) or d < 1:
            raise ValueError(f"g6_ones: every shape entry must be an int >= 1, got {shape!r}")
    if not isinstance(dtype, ttnn.DataType):
        raise ValueError(f"g6_ones: dtype must be a ttnn.DataType, got {dtype!r}")
    if not isinstance(layout, ttnn.Layout):
        raise ValueError(f"g6_ones: layout must be a ttnn.Layout, got {layout!r}")
    if memory_config is not None:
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


def g6_ones(shape, *, dtype, layout, device, memory_config=None):
    """Return a new DRAM-interleaved tensor of `shape`/`dtype`/`layout` filled with 1."""
    validate(shape, dtype=dtype, layout=layout, device=device, memory_config=memory_config)

    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape(list(shape)),
        dtype,
        layout,
        device,
        ttnn.DRAM_MEMORY_CONFIG,
    )
    descriptor = get_program_descriptor(device, out)
    return ttnn.generic_op([out], descriptor)
