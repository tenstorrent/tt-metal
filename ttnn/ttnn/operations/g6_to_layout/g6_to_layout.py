# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""g6_to_layout: return input_tensor's logical values in the other layout, in one device program.

TILE -> ROW_MAJOR into an interleaved DRAM/L1 output: a bfloat16 input interleaved in DRAM/L1
(regimes staged_reorder and face_direct), a bfloat8_b input interleaved (packer_untilize) or
HEIGHT/BLOCK sharded in L1 (sharded_in_place).
ROW_MAJOR -> TILE from a bfloat16 input interleaved in DRAM/L1: a bfloat16 output
(row_major_to_tile) or a bfloat8_b output (packer_tilize). See g6_to_layout_program_descriptor.py.
A target layout equal to the input's returns the input itself and dispatches nothing (stock's no-op).
Every other device call (any dtype of 1, 2 or 4 bytes, any rank, sharded or ND-sharded on either side,
a pad value, sub_core_grids, a dtype change) runs generic_relayout (g6_to_layout_generic_descriptor.py);
a host tensor is converted on the host. Nothing falls back to ttnn.to_layout.
"""

from __future__ import annotations

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from .g6_to_layout_program_descriptor import G6ToLayoutProgram, ShardPlacement, compute_plan
from . import g6_to_layout_program_descriptor as descriptor_module
from .g6_to_layout_generic_descriptor import BLOCK_FLOAT, ELEM_BYTES, G6GenericProgram, worker_cores

# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS — every axis is projected from the scenario dict `(scenario,)`
# ---------------------------------------------------------------------------


def tag_dtype(inputs, axes):
    return inputs[0]["dtype"]


def tag_layout(inputs, axes):
    return inputs[0]["layout"]


def tag_output_dtype(inputs, axes):
    scenario = inputs[0]
    if scenario["out_dtype"] is not None:
        return scenario["out_dtype"]
    if scenario["dtype"] in (ttnn.bfloat8_b, ttnn.bfloat4_b) and scenario["target_layout"] == ttnn.ROW_MAJOR_LAYOUT:
        return ttnn.bfloat16
    return scenario["dtype"]


def tag_memory_layout(inputs, axes):
    return inputs[0]["memory_layout"]


def tag_alignment(inputs, axes):
    shape = inputs[0]["shape"]
    width = shape[-1] if len(shape) >= 1 else 1
    height = shape[-2] if len(shape) >= 2 else 1
    if width % 32 != 0:
        return "w_non_aligned"
    if height % 32 != 0:
        return "h_non_aligned"
    return "tile_aligned"


def tag_rank(inputs, axes):
    return len(inputs[0]["shape"])


INPUT_TAGGERS = {
    "dtype": tag_dtype,
    "layout": tag_layout,
    "output_dtype": tag_output_dtype,
    "memory_layout": tag_memory_layout,
    "alignment": tag_alignment,
    "rank": tag_rank,
}


# ---------------------------------------------------------------------------
# 2. SUPPORTED
# ---------------------------------------------------------------------------

_ALL_DTYPES = [
    ttnn.bfloat16,
    ttnn.bfloat8_b,
    ttnn.bfloat4_b,
    ttnn.float32,
    ttnn.int32,
    ttnn.uint32,
    ttnn.uint16,
    ttnn.int8,
    ttnn.uint8,
    ttnn.fp8_e4m3,
]

SUPPORTED = {
    "dtype": list(_ALL_DTYPES),
    "layout": [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT],
    "output_dtype": list(_ALL_DTYPES),
    "memory_layout": [
        ttnn.TensorMemoryLayout.INTERLEAVED,
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.TensorMemoryLayout.BLOCK_SHARDED,
        ttnn.TensorMemoryLayout.ND_SHARDED,
    ],
    "alignment": ["tile_aligned", "w_non_aligned", "h_non_aligned"],
    "rank": [0, 1, 2, 3, 4, 5, 6, 7, 8],
}


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS
# ---------------------------------------------------------------------------

# A bfloat16 shard is served by generic_relayout (a byte copy on the dataflow RISCs), not by the packer of
# sharded_in_place, so it comes out bit-identical: no excluded cell.
EXCLUSIONS = []


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------


def _on_device(tensor):
    return ttnn.is_tensor_storage_on_device(tensor)


def _shard_spec_of(memory_config):
    spec = memory_config.shard_spec
    if spec is None:
        return None
    return {
        "grid": [((r.start.x, r.start.y), (r.end.x, r.end.y)) for r in spec.grid.ranges()],
        "shard_shape": tuple(spec.shape),
        "orientation": spec.orientation,
    }


def _scenario(input_tensor, layout, dtype, memory_config):
    on_device = _on_device(input_tensor)
    tensor_memory = input_tensor.memory_config() if on_device else None
    return {
        "shape": tuple(input_tensor.shape),
        "dtype": input_tensor.dtype,
        "layout": input_tensor.layout,
        "memory_layout": tensor_memory.memory_layout if on_device else ttnn.TensorMemoryLayout.INTERLEAVED,
        "buffer": tensor_memory.buffer_type if on_device else None,
        "shard_spec": _shard_spec_of(tensor_memory) if on_device else None,
        "target_layout": layout,
        "out_dtype": dtype,
        "memory_config": memory_config,
    }


def _axes_of(scenario):
    axes = {}
    for axis, tagger in INPUT_TAGGERS.items():
        axes[axis] = tagger((scenario,), axes)
    return axes


def _stock_errors(input_tensor, layout, memory_config):
    """The calls stock ttnn.to_layout answers with an error, answered with the same error (ttnn's own tests expect it,
    xfail strict). A TILE -> ROW_MAJOR call whose input carries tile padding goes through untilize_with_unpadding, which
    refuses an interleaved input with a sharded output."""
    if layout != ttnn.ROW_MAJOR_LAYOUT or memory_config is None or not _on_device(input_tensor):
        return
    if memory_config.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED:
        return
    if input_tensor.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        return
    if tuple(input_tensor.shape) != tuple(input_tensor.padded_shape):
        raise RuntimeError(
            "g6_to_layout: Output memory config layout must be INTERLEAVED (as stock ttnn.to_layout: "
            "untilize_with_unpadding does not support interleaved-input -> sharded-output)"
        )


def validate(input_tensor, layout, *, dtype=None, memory_config=None):
    if layout not in (ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT):
        raise ValueError(f"g6_to_layout: target layout {layout} is neither ROW_MAJOR_LAYOUT nor TILE_LAYOUT")
    if layout == input_tensor.layout:
        # Stock's no-op: served by g6_to_layout without a program (see _same_layout).
        return
    if layout == ttnn.ROW_MAJOR_LAYOUT and dtype in BLOCK_FLOAT:
        raise ValueError(f"g6_to_layout: dtype {dtype} has no ROW_MAJOR_LAYOUT form")

    _stock_errors(input_tensor, layout, memory_config)

    axes = _axes_of(_scenario(input_tensor, layout, dtype, memory_config))
    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"g6_to_layout: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")
    for exclusion in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exclusion.items()):
            raise ExcludedCell(f"g6_to_layout: unsupported combination (refinement candidate): {exclusion}")


# ---------------------------------------------------------------------------
# Plan + program cache (BB-07, BB-08)
# ---------------------------------------------------------------------------

_PLAN_CACHE = {}
_PROGRAM_CACHE = {}
_GENERIC_CACHE = {}


def _output_dtype(input_tensor, layout, dtype):
    return tag_output_dtype(({"out_dtype": dtype, "dtype": input_tensor.dtype, "target_layout": layout},), {})


def _output_memory_config(input_tensor, memory_config):
    return memory_config if memory_config is not None else input_tensor.memory_config()


def _grid_of(device):
    grid = device.compute_with_storage_grid_size()
    return (int(grid.x), int(grid.y))


def _geometry_shape(shape):
    """The specialised regimes' view of a rank-0 / rank-1 tensor: one row ([1, W] / [1, 1])."""
    shape = tuple(shape)
    return (1,) * max(0, 2 - len(shape)) + shape


def _shard_key(memory_config):
    spec = _shard_spec_of(memory_config)
    if spec is None:
        return None
    return (tuple(spec["grid"]), spec["shard_shape"], str(spec["orientation"]))


def _cache_key(input_tensor, layout, out_dtype, out_memory_config, grid):
    in_memory = input_tensor.memory_config()
    return (
        tuple(input_tensor.shape),
        input_tensor.dtype,
        input_tensor.layout,
        in_memory.memory_layout,
        in_memory.buffer_type,
        _shard_key(in_memory),
        layout,
        out_dtype,
        out_memory_config.memory_layout,
        out_memory_config.buffer_type,
        grid,
        # the NoC split knobs decide the cores of the launch: a change of a knob must not hit a plan or program built before it
        (
            descriptor_module.NOC_CHECKERBOARD,
            descriptor_module.NOC_BAND_TO_ROW,
            descriptor_module.NOC_BAND_TO_TILE,
            descriptor_module.NOC_BAND_TO_TILE_MIN_BYTES,
            descriptor_module.NOC_BIG_TILE_PATTERN,
        ),
    )


def _plan(input_tensor, layout, out_dtype, out_memory_config):
    device = input_tensor.device()
    grid = _grid_of(device)
    key = _cache_key(input_tensor, layout, out_dtype, out_memory_config, grid)
    cached = _PLAN_CACHE.get(key)
    if cached is None:
        output_in_l1 = out_memory_config.buffer_type == ttnn.BufferType.L1
        in_memory = input_tensor.memory_config()
        to_tile = layout == ttnn.TILE_LAYOUT
        cached = compute_plan(
            _geometry_shape(input_tensor.shape),
            grid,
            output_in_l1=output_in_l1,
            input_in_l1=in_memory.buffer_type == ttnn.BufferType.L1,
            num_l1_banks=ttnn.get_memory_view(device, ttnn.BufferType.L1).num_banks if output_in_l1 else 1,
            out_alignment=ttnn.get_l1_alignment() if output_in_l1 else ttnn.get_dram_alignment(),
            dtype=input_tensor.dtype,
            in_tile_bytes=ttnn.tile_size(input_tensor.dtype),
            shard=ShardPlacement.of(in_memory) if in_memory.shard_spec is not None else None,
            to_tile=to_tile,
            out_dtype=out_dtype,
            out_tile_bytes=ttnn.tile_size(out_dtype),
        )
        _PLAN_CACHE[key] = cached
    return key, cached


def _same_layout(input_tensor, layout):
    """A call whose target layout is the input's: stock ttnn.to_layout returns the input itself (same
    buffer, no program, `dtype` / `memory_config` ignored with a warning), and so does g6_to_layout."""
    return layout == input_tensor.layout


def _is_zero(pad_value):
    return pad_value is None or pad_value == 0


def _specialised(input_tensor, layout, out_dtype, out_memory_config, pad_value, sub_core_grids):
    """True when one of the specialised regimes (g6_to_layout_program_descriptor.py) takes the call: bfloat16 /
    bfloat8_b, an interleaved output, an interleaved input (or a bfloat8_b TILE input height / block sharded in
    L1 in whole tiles), zero padding, the whole grid. Everything else runs generic_relayout."""
    to_tile = layout == ttnn.TILE_LAYOUT
    if sub_core_grids is not None or (to_tile and not _is_zero(pad_value)):
        return False
    if out_memory_config.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        return False
    if to_tile:
        if input_tensor.dtype != ttnn.bfloat16 or out_dtype not in (ttnn.bfloat16, ttnn.bfloat8_b):
            return False
    elif input_tensor.dtype not in (ttnn.bfloat16, ttnn.bfloat8_b) or out_dtype != ttnn.bfloat16:
        return False
    in_memory = input_tensor.memory_config()
    if in_memory.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED:
        return True
    spec = in_memory.shard_spec
    return (
        not to_tile
        and input_tensor.dtype == ttnn.bfloat8_b
        and in_memory.memory_layout in (ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.TensorMemoryLayout.BLOCK_SHARDED)
        and in_memory.buffer_type == ttnn.BufferType.L1
        and spec is not None
        and spec.shape[0] % 32 == 0
        and spec.shape[1] % 32 == 0
    )


def _generic_key(input_tensor, layout, out_dtype, out_memory_config, pad_value, sub_core_grids):
    return (
        tuple(input_tensor.shape),
        input_tensor.dtype,
        input_tensor.layout,
        str(input_tensor.memory_config()),
        layout,
        out_dtype,
        str(out_memory_config),
        None if _is_zero(pad_value) or layout != ttnn.TILE_LAYOUT else float(pad_value),
        None if sub_core_grids is None else str(sub_core_grids),
        _grid_of(input_tensor.device()),
    )


def _route(input_tensor, layout, dtype, memory_config, pad_value, sub_core_grids):
    if _same_layout(input_tensor, layout):
        return "same_layout"
    if not _on_device(input_tensor):
        return "host"
    out_dtype = _output_dtype(input_tensor, layout, dtype)
    out_memory_config = _output_memory_config(input_tensor, memory_config)
    if _specialised(input_tensor, layout, out_dtype, out_memory_config, pad_value, sub_core_grids):
        try:
            _plan(input_tensor, layout, out_dtype, out_memory_config)
            return "specialised"
        except RuntimeError:  # an L1 output that leaves no room for a block: the generic CBs are smaller
            pass
    return "generic"


def select_plan(input_tensor, layout, *, dtype=None, memory_config=None, pad_value=0.0, sub_core_grids=None) -> dict:
    """The plan a call selects (BB-08), with every core's roles (BB-21); dispatches nothing."""
    validate(input_tensor, layout, dtype=dtype, memory_config=memory_config)
    route = _route(input_tensor, layout, dtype, memory_config, pad_value, sub_core_grids)
    if route == "same_layout":
        return {"regime": "same_layout", "num_cores": 0}
    if route == "host":
        return {"regime": "host", "num_cores": 0}
    out_dtype = _output_dtype(input_tensor, layout, dtype)
    out_memory_config = _output_memory_config(input_tensor, memory_config)
    if route == "specialised":
        _, selected = _plan(input_tensor, layout, out_dtype, out_memory_config)
        return selected.report()
    program = _generic_program(input_tensor, layout, out_dtype, out_memory_config, pad_value, sub_core_grids)
    return program.plan.report(program.num_cores)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def _allocate_output(input_tensor, layout, out_dtype, out_memory_config):
    return ttnn.allocate_tensor_on_device(
        ttnn.Shape(list(input_tensor.shape)),
        out_dtype,
        layout,
        input_tensor.device(),
        out_memory_config,
    )


def _generic_program(input_tensor, layout, out_dtype, out_memory_config, pad_value, sub_core_grids, output_tensor=None):
    key = _generic_key(input_tensor, layout, out_dtype, out_memory_config, pad_value, sub_core_grids)
    program = _GENERIC_CACHE.get(key)
    if program is None:
        if output_tensor is None:
            output_tensor = _allocate_output(input_tensor, layout, out_dtype, out_memory_config)
        program = G6GenericProgram(
            input_tensor,
            output_tensor,
            layout == ttnn.TILE_LAYOUT,
            pad_value,
            worker_cores(input_tensor.device(), sub_core_grids),
        )
        _GENERIC_CACHE[key] = program
    return program


def _host(input_tensor, layout, out_dtype, pad_value):
    """A host tensor: no device, so no program; its values are re-laid out on the host (torch view of the logical
    values, rebuilt in the target layout, the tile padding filled with pad_value)."""
    values = ttnn.to_torch(input_tensor)
    kwargs = {"dtype": out_dtype, "layout": layout}
    if layout == ttnn.TILE_LAYOUT:
        kwargs["pad_value"] = 0.0 if pad_value is None else pad_value
        kwargs["tile"] = input_tensor.tile
    return ttnn.from_torch(values, **kwargs)


def g6_to_layout(
    input_tensor: ttnn.Tensor,
    layout: ttnn.Layout,
    dtype: ttnn.DataType = None,
    memory_config: ttnn.MemoryConfig = None,
    sub_core_grids: ttnn.CoreRangeSet = None,
    pad_value: float = 0.0,
) -> ttnn.Tensor:
    """ttnn.to_layout's signature and result, always from this op's own program(s) (or none where stock launches none)."""
    validate(input_tensor, layout, dtype=dtype, memory_config=memory_config)
    route = _route(input_tensor, layout, dtype, memory_config, pad_value, sub_core_grids)
    if route == "same_layout":
        return input_tensor
    out_dtype = _output_dtype(input_tensor, layout, dtype)
    if route == "host":
        return _host(input_tensor, layout, out_dtype, pad_value)
    out_memory_config = _output_memory_config(input_tensor, memory_config)
    output_tensor = _allocate_output(input_tensor, layout, out_dtype, out_memory_config)
    if input_tensor.logical_volume() == 0:
        return output_tensor

    if route == "specialised":
        key, selected = _plan(input_tensor, layout, out_dtype, out_memory_config)
        program = _PROGRAM_CACHE.get(key)
        if program is None:
            program = G6ToLayoutProgram(selected, input_tensor, output_tensor)
            _PROGRAM_CACHE[key] = program
    else:
        program = _generic_program(
            input_tensor, layout, out_dtype, out_memory_config, pad_value, sub_core_grids, output_tensor
        )
    return ttnn.generic_op([input_tensor, output_tensor], program.descriptor_for(input_tensor, output_tensor))
