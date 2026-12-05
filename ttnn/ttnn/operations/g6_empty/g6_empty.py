# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""g6_empty — allocate a new device tensor with unspecified content.

Design: op_design.md (binding). The op is the degenerate case of the blocking
model: zero work units, so there is NO device program, NO kernel, NO CB and NO
program descriptor. A call validates on the host, then makes one
``ttnn.allocate_tensor_on_device`` call (replicated over every device of the
mesh) and returns. Spec rules forbid launching a program, writing/reading any
page, host<->device transfers, waiting on the device, or delegating to an
existing creation op (ttnn.empty / zeros / full / ...).
"""

from __future__ import annotations

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

_TILE = 32


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS — inputs is (scenario,), scenario = {"shape", "dtype",
#    "layout", "memory_config"}.
# ---------------------------------------------------------------------------


def tag_dtype(inputs, axes):
    return inputs[0]["dtype"]


def tag_layout(inputs, axes):
    return inputs[0]["layout"]


def tag_out_scheme(inputs, axes):
    mc = inputs[0]["memory_config"]
    if mc.memory_layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED:
        return "width_sharded"
    return "interleaved"


INPUT_TAGGERS = {
    "dtype": tag_dtype,
    "layout": tag_layout,
    "out_scheme": tag_out_scheme,
}


# ---------------------------------------------------------------------------
# 2. SUPPORTED
#    "width_sharded" added at verification (drift fix): it is the same
#    allocation call with the caller's L1 width-sharded memory_config; c3
#    verified on device (exact shard spec, zero programs).
# ---------------------------------------------------------------------------

SUPPORTED = {
    "dtype": [ttnn.bfloat16],
    "layout": [ttnn.TILE_LAYOUT],
    "out_scheme": ["interleaved", "width_sharded"],
}


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS
# ---------------------------------------------------------------------------

EXCLUSIONS = []


PROPERTIES = {
    # No device program exists: zero cores, zero CBs.
    "multi_core": {"value": False, "source": "declared"},
}


# ---------------------------------------------------------------------------
# Malformed-request checks (ValueError, before the support check)
# ---------------------------------------------------------------------------


def _check_request(shape, device, memory_config):
    # (a) shape: list/tuple of exactly 4 ints (not bool), each >= 1
    if not isinstance(shape, (list, tuple)) or len(shape) != 4:
        raise ValueError(f"g6_empty: shape must be a list/tuple of 4 ints, got {shape!r}")
    for d in shape:
        if isinstance(d, bool) or not isinstance(d, int) or d < 1:
            raise ValueError(f"g6_empty: every dimension of shape must be an int >= 1, got {shape!r}")

    # (b) device: an open mesh device
    if not isinstance(device, ttnn.MeshDevice):
        raise ValueError(f"g6_empty: device must be a ttnn.MeshDevice, got {type(device).__name__}")

    # (c) memory_config: DRAM interleaved or L1 width-sharded with a shard spec
    if not isinstance(memory_config, ttnn.MemoryConfig):
        raise ValueError(f"g6_empty: memory_config must be a ttnn.MemoryConfig, got {type(memory_config).__name__}")
    bt, ml = memory_config.buffer_type, memory_config.memory_layout
    is_dram_interleaved = bt == ttnn.BufferType.DRAM and ml == ttnn.TensorMemoryLayout.INTERLEAVED
    is_l1_width_sharded = bt == ttnn.BufferType.L1 and ml == ttnn.TensorMemoryLayout.WIDTH_SHARDED
    if not (is_dram_interleaved or is_l1_width_sharded):
        raise ValueError(f"g6_empty: memory_config must be DRAM interleaved or L1 width-sharded, got ({bt}, {ml})")

    # (d) width-sharded: the shard spec must cover the tile-padded shape exactly
    if is_l1_width_sharded:
        spec = memory_config.shard_spec
        if spec is None:
            raise ValueError("g6_empty: L1 width-sharded memory_config has no shard spec")
        d0, d1, d2, d3 = shape
        shard_h, shard_w = (int(x) for x in spec.shape)
        padded_h = d0 * d1 * (-(-d2 // _TILE)) * _TILE
        if shard_h != padded_h:
            raise ValueError(f"g6_empty: shard height {shard_h} != padded height {padded_h} for shape {tuple(shape)}")
        num_cores = spec.grid.num_cores()
        if shard_w * num_cores != d3:
            raise ValueError(
                f"g6_empty: shard width {shard_w} x {num_cores} cores != last dimension {d3} for shape {tuple(shape)}"
            )


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------


def validate(shape, *, dtype, layout, device, memory_config):
    _check_request(shape, device, memory_config)

    inputs = ({"shape": tuple(shape), "dtype": dtype, "layout": layout, "memory_config": memory_config},)
    axes = {}
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger(inputs, axes)

    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"g6_empty: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")

    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"g6_empty: unsupported combination (refinement candidate): {exc}")


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def g6_empty(shape, *, dtype, layout, device, memory_config):
    validate(shape, dtype=dtype, layout=layout, device=device, memory_config=memory_config)
    # One allocation, replicated over every device of the mesh; the caller's
    # memory_config is passed through unchanged (never None). No program, no
    # write, no wait.
    return ttnn.allocate_tensor_on_device(ttnn.Shape(list(shape)), dtype, layout, device, memory_config)
