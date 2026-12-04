# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""g6_sharded_to_interleaved — move a height/width/block-sharded L1 tensor (TILE or ROW_MAJOR),
bit for bit, into a newly allocated interleaved tensor in the buffer type ``memory_config`` names
(default DRAM), optionally converting a TILE tensor to ``output_dtype``.

One device program per call (regime ``owner_writes``): every shard core writes its own
resident pages straight to their interleaved output pages; each page crosses the NoC once.
A ROW_MAJOR output page is one logical row (shard-width padding dropped), as ttnn returns it.
"""

from __future__ import annotations

import hashlib

import ttnn
from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from .g6_sharded_to_interleaved_program_descriptor import (
    CONVERT_KNOBS,
    TILE,
    Knobs,
    bind_call,
    build_program_descriptor,
    core_roles,
    select_knobs,
)

_OP = "g6_sharded_to_interleaved"


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS — inputs is (scenario,)
# ---------------------------------------------------------------------------


def tag_dtype(inputs, axes):
    return inputs[0]["dtype"]


def tag_layout(inputs, axes):
    return inputs[0]["layout"]


def tag_in_scheme(inputs, axes):
    return inputs[0]["in_scheme"]


def tag_buffer(inputs, axes):
    return inputs[0]["buffer"]


INPUT_TAGGERS = {
    "dtype": tag_dtype,
    "layout": tag_layout,
    "in_scheme": tag_in_scheme,
    "buffer": tag_buffer,
}


# ---------------------------------------------------------------------------
# 2. SUPPORTED (Refinement 1: == TARGET). bfloat8_b only changes the page size (shared
#    exponents travel verbatim as raw page bytes); height_sharded only changes the host-computed
#    shard origin RT args; l1 only changes TensorAccessorArgs(output).
# ---------------------------------------------------------------------------

# Refinement 4: every call form of ttnn's own tests. The store moves raw page bytes, so any dtype
# works on either layout (block-float dtypes exist only as TILE; from_torch refuses them as RM).
SUPPORTED = {
    "dtype": [
        ttnn.bfloat16,
        ttnn.bfloat8_b,
        ttnn.bfloat4_b,
        ttnn.float32,
        ttnn.uint8,
        ttnn.uint16,
        ttnn.uint32,
        ttnn.int32,
    ],
    "layout": [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT],
    "in_scheme": ["width_sharded", "height_sharded", "block_sharded"],
    "buffer": ["dram", "l1"],
}

# output_dtype != input dtype (TILE only): unpack -> DEST -> pack in the output format.
CONVERT_DTYPES = (ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b, ttnn.float32)


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS — none
# ---------------------------------------------------------------------------

EXCLUSIONS = []


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------

_SCHEME_NAME = {
    ttnn.TensorMemoryLayout.WIDTH_SHARDED: "width_sharded",
    ttnn.TensorMemoryLayout.HEIGHT_SHARDED: "height_sharded",
    ttnn.TensorMemoryLayout.BLOCK_SHARDED: "block_sharded",
}
_L1_ALIGNMENT = 16  # bytes; a ROW_MAJOR segment lands at shard_col * shard-width bytes into its page
_BUFFER_NAME = {ttnn.BufferType.DRAM: "dram", ttnn.BufferType.L1: "l1"}
_ORIENT_NAME = {ttnn.ShardOrientation.ROW_MAJOR: "row_major", ttnn.ShardOrientation.COL_MAJOR: "column_major"}


def _grid_tuple(grid):
    return tuple(((r.start.x, r.start.y), (r.end.x, r.end.y)) for r in grid.ranges())


def _structural_checks(input_tensor, memory_config, output_dtype):
    if not ttnn.is_tensor_storage_on_device(input_tensor):
        raise ValueError(f"{_OP}: input_tensor must be on device")
    layout = input_tensor.layout
    if layout not in (ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT):
        raise ValueError(f"{_OP}: input_tensor layout must be TILE or ROW_MAJOR, got {layout}")
    in_mc = input_tensor.memory_config()
    if in_mc.memory_layout not in _SCHEME_NAME:
        raise ValueError(f"{_OP}: input_tensor must be HEIGHT, WIDTH or BLOCK sharded, got {in_mc.memory_layout}")
    if in_mc.buffer_type != ttnn.BufferType.L1:
        raise ValueError(f"{_OP}: input_tensor must be sharded in L1, got {in_mc.buffer_type}")
    spec = in_mc.shard_spec
    if spec is None:
        raise ValueError(f"{_OP}: input_tensor has no shard spec")
    if len(input_tensor.shape) < 1:
        raise ValueError(f"{_OP}: input rank must be at least 1")
    if in_mc.memory_layout == ttnn.TensorMemoryLayout.BLOCK_SHARDED and len(list(spec.grid.ranges())) != 1:
        raise ValueError(f"{_OP}: a block-sharded input must sit on one core range")
    if layout == ttnn.TILE_LAYOUT:
        tile = input_tensor.tile.tile_shape
        if tuple(tile) != (TILE, TILE):
            raise ValueError(f"{_OP}: tile shape {tuple(tile)} is not {TILE}x{TILE}")
        if spec.shape[0] % TILE != 0 or spec.shape[1] % TILE != 0:
            raise ValueError(f"{_OP}: shard shape {tuple(spec.shape)} is not a whole number of {TILE}x{TILE} tiles")
        logical, padded = tuple(input_tensor.shape), tuple(input_tensor.padded_shape)
        tile_rounded = logical[:-2] + tuple(-(-d // TILE) * TILE for d in logical[-2:])
        if len(logical) >= 2 and padded != tile_rounded:
            # The output is allocated from the logical shape: its padded shape is the tile-rounded one.
            raise ValueError(f"{_OP}: TILE input padded to {padded} beyond its tile-rounded shape {tile_rounded}")
    else:
        if tuple(input_tensor.padded_shape)[:-1] != tuple(input_tensor.shape)[:-1]:
            raise ValueError(f"{_OP}: a ROW_MAJOR input padded beyond its rows is not supported")
        if (
            in_mc.memory_layout != ttnn.TensorMemoryLayout.HEIGHT_SHARDED
            and (spec.shape[1] * input_tensor.element_size()) % _L1_ALIGNMENT != 0
            and spec.shape[1] < input_tensor.shape[-1]
        ):
            raise ValueError(f"{_OP}: ROW_MAJOR shard width {spec.shape[1]} is not a multiple of {_L1_ALIGNMENT} bytes")
    if output_dtype is not None and output_dtype != input_tensor.dtype:
        if layout != ttnn.TILE_LAYOUT:
            raise ValueError(f"{_OP}: output_dtype conversion needs a TILE input, got {layout}")
        if output_dtype not in CONVERT_DTYPES or input_tensor.dtype not in CONVERT_DTYPES:
            raise ValueError(f"{_OP}: output_dtype conversion {input_tensor.dtype} -> {output_dtype} is not supported")
    if memory_config.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        raise ValueError(f"{_OP}: memory_config must be INTERLEAVED, got {memory_config.memory_layout}")
    if memory_config.buffer_type not in _BUFFER_NAME:
        raise ValueError(f"{_OP}: output buffer type must be DRAM or L1, got {memory_config.buffer_type}")


def _scenario(input_tensor, memory_config):
    in_mc = input_tensor.memory_config()
    spec = in_mc.shard_spec
    return {
        "shape": tuple(input_tensor.shape),
        "dtype": input_tensor.dtype,
        "layout": input_tensor.layout,
        "in_scheme": _SCHEME_NAME[in_mc.memory_layout],
        "shard_shape": tuple(spec.shape),
        "grid": _grid_tuple(spec.grid),
        "orientation": _ORIENT_NAME[spec.orientation],
        "buffer": _BUFFER_NAME[memory_config.buffer_type],
    }


def validate(input_tensor, memory_config=None, output_dtype=None):
    if memory_config is None:
        memory_config = ttnn.DRAM_MEMORY_CONFIG
    _structural_checks(input_tensor, memory_config, output_dtype)
    inputs = (_scenario(input_tensor, memory_config),)
    axes = {}
    for axis, tagger in INPUT_TAGGERS.items():
        axes[axis] = tagger(inputs, axes)
    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"{_OP}: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")
    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"{_OP}: unsupported combination (refinement candidate): {exc}")
    return inputs[0]


# ---------------------------------------------------------------------------
# Program cache (BB-07): build once per key, patch per call.
# ---------------------------------------------------------------------------

_BUILD_CACHE = {}
_LAST_PLAN = None


def _cache_key(scenario, input_tensor, knobs, output_dtype):
    return (
        scenario["shape"],
        tuple(input_tensor.padded_shape),
        str(scenario["dtype"]),
        str(output_dtype),
        str(scenario["layout"]),
        scenario["in_scheme"],
        scenario["shard_shape"],
        scenario["grid"],
        scenario["orientation"],
        scenario["buffer"],
        knobs,
    )


def _program_hash(key):
    digest = hashlib.sha256(repr((_OP,) + key).encode()).digest()
    return int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)


def last_plan():
    """BB-08: the plan the most recent call selected."""
    return _LAST_PLAN


def roles(input_tensor):
    """BB-21: core -> role map for a given input."""
    return core_roles(input_tensor)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def g6_sharded_to_interleaved(
    input_tensor: ttnn.Tensor,
    memory_config: ttnn.MemoryConfig | None = None,
    output_dtype: ttnn.DataType | None = None,
    *,
    _knobs: Knobs | None = None,
) -> ttnn.Tensor:
    """ttnn.sharded_to_interleaved's contract: ``memory_config`` defaults to DRAM interleaved,
    ``output_dtype`` (positional or keyword) defaults to the input's dtype."""
    if memory_config is None:
        memory_config = ttnn.DRAM_MEMORY_CONFIG
    scenario = validate(input_tensor, memory_config, output_dtype)
    out_dtype = input_tensor.dtype if output_dtype is None else output_dtype
    convert = out_dtype != input_tensor.dtype
    global _LAST_PLAN
    if _knobs is None:
        padded = tuple(input_tensor.padded_shape)
        if input_tensor.layout == ttnn.TILE_LAYOUT:
            num_pages = (padded[-1] // TILE) * (padded[-2] // TILE)
            for d in padded[:-2]:
                num_pages *= d
        else:
            num_pages = 1
            for d in padded[:-1]:
                num_pages *= d
        _knobs = select_knobs(memory_config.buffer_type, num_pages, input_tensor.layout == ttnn.ROW_MAJOR_LAYOUT)
        if convert:
            _knobs = CONVERT_KNOBS

    output_tensor = ttnn.allocate_tensor_on_device(
        input_tensor.shape,
        out_dtype,
        input_tensor.layout,
        input_tensor.device(),
        memory_config,
    )

    key = _cache_key(scenario, input_tensor, _knobs, out_dtype)
    entry = _BUILD_CACHE.get(key)
    if entry is None:
        kernels, plan = build_program_descriptor(input_tensor, output_tensor, _knobs)
        entry = (kernels, plan, _program_hash(key))
        _BUILD_CACHE[key] = entry
    kernels, plan, program_hash = entry
    _LAST_PLAN = plan

    desc = bind_call(
        kernels,
        input_tensor,
        output_tensor,
        program_hash,
        plan["common_tail"],
        plan["extra_cbs"],
        plan["writer_lanes"],
    )
    return ttnn.generic_op([input_tensor, output_tensor], desc)
