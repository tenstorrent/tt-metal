# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""g6_to_layout: return input_tensor's logical values in the other layout, in one device program.

TILE -> ROW_MAJOR into an interleaved DRAM/L1 output: a bfloat16 input interleaved in DRAM/L1
(regimes staged_reorder and face_direct), a bfloat8_b input interleaved (packer_untilize) or
HEIGHT/BLOCK sharded in L1 (sharded_in_place).
ROW_MAJOR -> TILE from a bfloat16 input interleaved in DRAM/L1: a bfloat16 output
(row_major_to_tile) or a bfloat8_b output (packer_tilize). See g6_to_layout_program_descriptor.py.
A target layout equal to the input's returns the input itself and dispatches nothing (stock's no-op).
"""

from __future__ import annotations

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from .g6_to_layout_program_descriptor import G6ToLayoutProgram, ShardPlacement, compute_plan
from . import g6_to_layout_program_descriptor as descriptor_module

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
    if scenario["dtype"] == ttnn.bfloat8_b and scenario["target_layout"] == ttnn.ROW_MAJOR_LAYOUT:
        return ttnn.bfloat16
    return scenario["dtype"]


def tag_memory_layout(inputs, axes):
    return inputs[0]["memory_layout"]


def tag_alignment(inputs, axes):
    shape = inputs[0]["shape"]
    if shape[-1] % 32 != 0:
        return "w_non_aligned"
    if shape[-2] % 32 != 0:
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

SUPPORTED = {
    "dtype": [ttnn.bfloat16, ttnn.bfloat8_b],
    "layout": [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT],
    "output_dtype": [ttnn.bfloat16, ttnn.bfloat8_b],
    "memory_layout": [
        ttnn.TensorMemoryLayout.INTERLEAVED,
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.TensorMemoryLayout.BLOCK_SHARDED,
    ],
    "alignment": ["tile_aligned", "w_non_aligned", "h_non_aligned"],
    "rank": [2, 3, 4],
}


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS
# ---------------------------------------------------------------------------

# A sharded input runs the packer (unpack -> SrcA -> pack-untilize), whose MOVA2D flushes bf16
# -0.0 and subnormals to +0, so a bfloat16 shard would not come out bit-identical. No production
# case shards a bfloat16 input.
EXCLUSIONS = [
    {"dtype": ttnn.bfloat16, "memory_layout": ttnn.TensorMemoryLayout.HEIGHT_SHARDED},
    {"dtype": ttnn.bfloat16, "memory_layout": ttnn.TensorMemoryLayout.BLOCK_SHARDED},
]


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------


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
    tensor_memory = input_tensor.memory_config()
    return {
        "shape": tuple(input_tensor.shape),
        "dtype": input_tensor.dtype,
        "layout": input_tensor.layout,
        "memory_layout": tensor_memory.memory_layout,
        "buffer": tensor_memory.buffer_type,
        "shard_spec": _shard_spec_of(tensor_memory),
        "target_layout": layout,
        "out_dtype": dtype,
        "memory_config": memory_config,
    }


def _axes_of(scenario):
    axes = {}
    for axis, tagger in INPUT_TAGGERS.items():
        axes[axis] = tagger((scenario,), axes)
    return axes


def validate(input_tensor, layout, *, dtype=None, memory_config=None):
    if layout not in (ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT):
        raise ValueError(f"g6_to_layout: target layout {layout} is neither ROW_MAJOR_LAYOUT nor TILE_LAYOUT")
    if layout == input_tensor.layout:
        # Stock's no-op: served by g6_to_layout without a program (see _same_layout).
        return
    rank = len(input_tensor.shape)
    if rank not in (2, 3, 4):
        raise ValueError(f"g6_to_layout: input rank {rank} is outside 2 to 4")
    if dtype == ttnn.bfloat8_b and layout == ttnn.ROW_MAJOR_LAYOUT:
        raise ValueError("g6_to_layout: dtype bfloat8_b has no ROW_MAJOR_LAYOUT form")

    axes = _axes_of(_scenario(input_tensor, layout, dtype, memory_config))
    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"g6_to_layout: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")
    for exclusion in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exclusion.items()):
            raise ExcludedCell(f"g6_to_layout: unsupported combination (refinement candidate): {exclusion}")

    if memory_config is not None and memory_config.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        raise ValueError("g6_to_layout: memory_config names a sharded placement; the output is interleaved")
    if memory_config is None and input_tensor.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        raise ValueError("g6_to_layout: a sharded input needs an interleaved memory_config for the output")
    in_memory = input_tensor.memory_config()
    if in_memory.shard_spec is not None and in_memory.buffer_type != ttnn.BufferType.L1:
        raise ValueError("g6_to_layout: a sharded input is consumed in place and must be resident in L1")


# ---------------------------------------------------------------------------
# Plan + program cache (BB-07, BB-08)
# ---------------------------------------------------------------------------

_PLAN_CACHE = {}
_PROGRAM_CACHE = {}


def _output_dtype(input_tensor, layout, dtype):
    return tag_output_dtype(({"out_dtype": dtype, "dtype": input_tensor.dtype, "target_layout": layout},), {})


def _output_memory_config(input_tensor, memory_config):
    return memory_config if memory_config is not None else input_tensor.memory_config()


def _grid_of(device):
    grid = device.compute_with_storage_grid_size()
    return (int(grid.x), int(grid.y))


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
        (descriptor_module.NOC_CHECKERBOARD, descriptor_module.NOC_BAND_TO_ROW, descriptor_module.NOC_BAND_TO_TILE, descriptor_module.NOC_BAND_TO_TILE_MIN_BYTES, descriptor_module.NOC_BIG_TILE_PATTERN),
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
            tuple(input_tensor.shape),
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


def select_plan(input_tensor, layout, *, dtype=None, memory_config=None) -> dict:
    """The plan a call selects (BB-08), with every core's roles (BB-21); dispatches nothing."""
    validate(input_tensor, layout, dtype=dtype, memory_config=memory_config)
    if _same_layout(input_tensor, layout):
        return {"regime": "same_layout", "num_cores": 0}
    out_dtype = _output_dtype(input_tensor, layout, dtype)
    out_memory_config = _output_memory_config(input_tensor, memory_config)
    _, selected = _plan(input_tensor, layout, out_dtype, out_memory_config)
    return selected.report()


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def _g6_to_layout_impl(
    input_tensor: ttnn.Tensor,
    layout: ttnn.Layout,
    *,
    dtype: ttnn.DataType = None,
    memory_config: ttnn.MemoryConfig = None,
) -> ttnn.Tensor:
    validate(input_tensor, layout, dtype=dtype, memory_config=memory_config)
    if _same_layout(input_tensor, layout):
        return input_tensor

    out_dtype = _output_dtype(input_tensor, layout, dtype)
    out_memory_config = _output_memory_config(input_tensor, memory_config)
    key, selected = _plan(input_tensor, layout, out_dtype, out_memory_config)

    output_tensor = ttnn.allocate_tensor_on_device(
        ttnn.Shape(list(input_tensor.shape)),
        out_dtype,
        layout,
        input_tensor.device(),
        out_memory_config,
    )

    program = _PROGRAM_CACHE.get(key)
    if program is None:
        program = G6ToLayoutProgram(selected, input_tensor, output_tensor)
        _PROGRAM_CACHE[key] = program
    return ttnn.generic_op([input_tensor, output_tensor], program.descriptor_for(input_tensor, output_tensor))


# --- ttnn call signature (2026-12-03) ---

def _sig_refuse(op, **given):
    """ValueError for every argument given a value that is not its default and that this op cannot honour."""
    bad = {k: v for k, v in given.items() if v is not None}
    if bad:
        raise ValueError(f"%s: {', '.join(bad)} not supported (ttnn takes them; this op keeps the input's placement and dtype)" % op)


def _sig_same_placement(op, input_tensor, memory_config):
    """memory_config None or equal to the input's: the placement every one of this op's programs writes."""
    if memory_config is not None and memory_config != input_tensor.memory_config():
        raise ValueError(f"{op}: memory_config {memory_config} differs from the input's {input_tensor.memory_config()}: not supported")

def _g6_to_layout_strict(input_tensor, layout, dtype=None, memory_config=None, sub_core_grids=None, pad_value=0.0):
    _sig_refuse("g6_to_layout", sub_core_grids=sub_core_grids)
    if pad_value not in (None, 0, 0.0):
        raise ValueError(f"g6_to_layout: pad_value {pad_value} not supported (only 0.0)")
    return _g6_to_layout_impl(input_tensor, layout, dtype=dtype, memory_config=memory_config)


# --- native fallback (2026-12-03) ---
import functools as _functools

from ttnn.operations._op_contract import ExcludedCell as _ExcludedCell, UnsupportedAxisValue as _UnsupportedAxisValue

# True: a call this op cannot take (refused before any program is built: unsupported dtype, layout, rank, placement, an argument it does not
# have, ...) runs ttnn's own to_layout and returns what ttnn returns, so the op takes every call ttnn takes. False: the strict contract of the
# golden suite, a refusal raises (the golden suites and the unit tests of this op set it).
NATIVE_FALLBACK = True
FALLBACK_CALLS = 0  # calls that ran ttnn's own op
_FALLBACK_ERRORS = (_ExcludedCell, _UnsupportedAxisValue, ValueError, TypeError, NotImplementedError, AttributeError, KeyError, IndexError)

def _prefer_native(args, kwargs):
    """A TILE output whose logical height or width is not a multiple of 32 has tile padding: ttnn.to_layout fills it with pad_value (0 by default)
    and this op leaves it unwritten (Perf round: live face rows only), so those calls run ttnn's own op."""
    layout = args[1] if len(args) > 1 else kwargs.get("layout")
    tensor = args[0] if args else kwargs.get("input_tensor", kwargs.get("tensor"))
    if layout != ttnn.TILE_LAYOUT or not isinstance(tensor, ttnn.Tensor):
        return False
    shape = list(tensor.shape)
    return len(shape) >= 2 and (shape[-1] % 32 != 0 or shape[-2] % 32 != 0)


@_functools.wraps(_g6_to_layout_strict)
def g6_to_layout(*args, **kwargs):
    global FALLBACK_CALLS
    if not NATIVE_FALLBACK:
        return _g6_to_layout_strict(*args, **kwargs)
    if _prefer_native(args, kwargs):
        FALLBACK_CALLS += 1
        return ttnn.to_layout(*args, **kwargs)
    try:
        return _g6_to_layout_strict(*args, **kwargs)
    except _FALLBACK_ERRORS:
        FALLBACK_CALLS += 1
        return ttnn.to_layout(*args, **kwargs)
    except RuntimeError as exc:  # a refusal of this op's own validation, raised before any program is built
        if not str(exc).startswith("g6_"):
            raise
        FALLBACK_CALLS += 1
        return ttnn.to_layout(*args, **kwargs)
