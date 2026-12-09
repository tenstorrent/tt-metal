# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""gen_interleaved_to_sharded: move an interleaved tensor (DRAM or L1, TILE or ROW_MAJOR) into the
height, width or block shards (L1 or DRAM) that the sharded memory config names, optionally changing
its float dtype, in one device program. Answers every call form of ttnn.interleaved_to_sharded itself.

Two programs, one dispatch per call:
- owner-fetch: TILE moved unchanged into L1 height/width shards - each shard owner reads its own
  tiles straight into its shard (the production FLUX cases);
- gather: everything else - pages split over the compute grid, reader -> [convert] -> writer through
  the output's own TensorAccessor.

Registry model: INPUT_TAGGERS, SUPPORTED, EXCLUSIONS and validate() are declared here; INVALID
lives in eval/golden_tests/gen_interleaved_to_sharded/feature_spec.py.
"""

from __future__ import annotations

import copy

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from . import gen_interleaved_to_sharded_program_descriptor as _descriptor


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS — each reads inputs[0], the scenario dict of one call.
# ---------------------------------------------------------------------------


def tag_dtype(inputs, axes):
    return inputs[0]["dtype"]


def tag_layout(inputs, axes):
    return inputs[0]["layout"]


def tag_rank(inputs, axes):
    return int(len(inputs[0]["shape"]))


def tag_alignment(inputs, axes):
    shape = inputs[0]["shape"]
    H, W = shape[-2], shape[-1]
    if H % 32 == 0 and W % 32 == 0:
        return "tile_aligned"
    if W % 32 != 0:
        return "w_non_aligned"
    return "h_non_aligned"


def tag_out_scheme(inputs, axes):
    return inputs[0]["out_memory"]["scheme"]


# Buffer placement (DRAM / L1 in and out) is not a registry axis: every value is supported, and an
# extra tagger would rename every golden cell id. The dtype change is checked in validate() below.
def _dtype_change(scenario):
    """none: output dtype = input dtype; float_cast: between bfloat16 / float32 / bfloat8_b."""
    out_dtype = scenario.get("output_dtype")
    if out_dtype is None or out_dtype == scenario["dtype"]:
        return "none"
    if scenario["dtype"] in _FLOAT_DTYPES and out_dtype in _FLOAT_DTYPES:
        return "float_cast"
    return "other_cast"


_SUPPORTED_DTYPE_CHANGES = ("none", "float_cast")
_FLOAT_DTYPES = (ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b)

INPUT_TAGGERS = {
    "dtype": tag_dtype,
    "layout": tag_layout,
    "rank": tag_rank,
    "alignment": tag_alignment,
    "out_scheme": tag_out_scheme,
}


# ---------------------------------------------------------------------------
# 2. SUPPORTED
# ---------------------------------------------------------------------------

SUPPORTED = {
    # Pages are moved as bytes: any dtype moves unchanged; float dtypes also convert (TILE).
    "dtype": [ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b, ttnn.uint32, ttnn.int32, ttnn.uint16, ttnn.uint8],
    "layout": [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT],
    "rank": [1, 2, 3, 4, 5],
    "alignment": ["tile_aligned", "h_non_aligned", "w_non_aligned"],
    "out_scheme": ["width_sharded", "height_sharded", "block_sharded"],
}


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS
# ---------------------------------------------------------------------------

EXCLUSIONS = []


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------

_SCHEME_NAME = {
    ttnn.TensorMemoryLayout.HEIGHT_SHARDED: "height_sharded",
    ttnn.TensorMemoryLayout.WIDTH_SHARDED: "width_sharded",
    ttnn.TensorMemoryLayout.BLOCK_SHARDED: "block_sharded",
}
_ORIENTATION_NAME = {
    ttnn.ShardOrientation.ROW_MAJOR: "row_major",
    ttnn.ShardOrientation.COL_MAJOR: "col_major",
}
_BUFFER_NAME = {ttnn.BufferType.DRAM: "dram", ttnn.BufferType.L1: "l1"}


def _refuse(message):
    raise ValueError(f"gen_interleaved_to_sharded: {message}")


def _ttnn_error(message):
    """A request ttnn.interleaved_to_sharded itself rejects: the same error type and text."""
    raise RuntimeError(message)


def _check_requests_ttnn_rejects(input_tensor, memory_config, output_dtype):
    """The checks ttnn.interleaved_to_sharded makes before any program, with its messages."""
    shard_spec = memory_config.shard_spec
    if shard_spec is not None and (shard_spec.shape[0] == 0 or shard_spec.shape[1] == 0):
        _ttnn_error("shard_shape must be greater than 0")
    if len(input_tensor.shape) and input_tensor.shape[-1] == 0:
        _ttnn_error("Input tensor width must be greater than 0")
    if output_dtype != input_tensor.dtype and input_tensor.layout != ttnn.TILE_LAYOUT:
        _ttnn_error("Input tensor layout must be TILE when dtype conversion is needed")


def _check_malformed(input_tensor, memory_config):
    """Malformed requests (ValueError), checked before any support decision."""
    if not isinstance(input_tensor, ttnn.Tensor):
        _refuse(f"input_tensor must be a ttnn.Tensor, got {type(input_tensor).__name__}")
    if not ttnn.is_tensor_storage_on_device(input_tensor):
        _refuse("input_tensor is not on a device")
    in_mc = input_tensor.memory_config()
    if in_mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        _refuse(f"input_tensor must be interleaved, got {in_mc.memory_layout}")
    if not isinstance(memory_config, ttnn.MemoryConfig):
        _refuse(f"memory_config must be a ttnn.MemoryConfig, got {type(memory_config).__name__}")
    if not memory_config.is_sharded():
        _refuse(f"memory_config must be sharded, got {memory_config.memory_layout}")
    if memory_config.memory_layout == ttnn.TensorMemoryLayout.ND_SHARDED:
        # An ND spec that does not fold to a 2D height/width/block spec (the same message as ttnn).
        _ttnn_error(
            "interleaved_to_sharded does not support ND sharding. Please use ttnn.to_memory_config or ttnn.copy instead."
        )
    if memory_config.shard_spec is None:
        _refuse("memory_config has no shard_spec")

    if input_tensor.layout != ttnn.TILE_LAYOUT or memory_config.memory_layout == ttnn.TensorMemoryLayout.BLOCK_SHARDED:
        return  # the output's tensor spec checks these placements when it is built
    if tuple(input_tensor.tile.tile_shape) != (32, 32) or tuple(input_tensor.tile.face_shape) != (16, 16):
        _refuse(f"input tile must be 32x32 with 16x16 faces, got {input_tensor.tile.tile_shape}")
    shard_h, shard_w = memory_config.shard_spec.shape
    tile_h, tile_w = input_tensor.tile.tile_shape
    if shard_h % tile_h or shard_w % tile_w:
        _refuse(
            f"shard shape {list(memory_config.shard_spec.shape)} is not a positive multiple of the {tile_h}x{tile_w} tile"
        )

    geom = _descriptor.compute_geometry(input_tensor, memory_config)
    # A shorter/narrower shard leaves tiles without an owner; a taller/wider one cannot be
    # allocated at all (TensorSpec requires equality on the unsharded dim).
    if geom.scheme == _descriptor.WIDTH and geom.shard_tile_rows != geom.tensor_tile_rows:
        _refuse(
            f"width shard of {geom.shard_tile_rows} tile rows does not match the tensor's "
            f"{geom.tensor_tile_rows} tile rows"
        )
    if geom.scheme == _descriptor.HEIGHT and geom.shard_tile_cols != geom.tensor_tile_cols:
        _refuse(
            f"height shard of {geom.shard_tile_cols} tile columns does not match the tensor's "
            f"{geom.tensor_tile_cols} tile columns"
        )
    if geom.num_shards > len(geom.cores):
        _refuse(f"{geom.num_shards} shards need more cores than the grid's {len(geom.cores)}")
    if memory_config.buffer_type == ttnn.BufferType.L1:
        shard_bytes = geom.shard_tile_rows * geom.shard_tile_cols * geom.tile_bytes
        if shard_bytes > _descriptor.L1_BUDGET_BYTES:
            _refuse(f"shard of {shard_bytes} B exceeds the per-core L1 budget of {_descriptor.L1_BUDGET_BYTES} B")


def _resolve_memory_config(input_tensor, memory_config):
    """An ND shard spec that folds to 2D resolves to its height/width/block form (host-only tensor
    spec, the same rule ttnn applies); one that does not stays ND_SHARDED and is refused."""
    if not isinstance(memory_config, ttnn.MemoryConfig) or not isinstance(input_tensor, ttnn.Tensor):
        return memory_config
    if memory_config.memory_layout != ttnn.TensorMemoryLayout.ND_SHARDED:
        return memory_config
    spec = ttnn.TensorSpec(ttnn.Shape(list(input_tensor.shape)), input_tensor.dtype, input_tensor.layout, memory_config)
    return spec.memory_config


def _scenario(input_tensor, memory_config, output_dtype=None):
    """The live call as the scenario dict the taggers read (one tagging source)."""
    shard_spec = memory_config.shard_spec
    box = shard_spec.grid.bounding_box()
    return {
        "shape": list(input_tensor.shape),
        "dtype": input_tensor.dtype,
        "layout": input_tensor.layout,
        "output_dtype": output_dtype,
        "in_memory": {"buffer": _BUFFER_NAME[input_tensor.memory_config().buffer_type], "scheme": "interleaved"},
        "out_memory": {
            "buffer": _BUFFER_NAME[memory_config.buffer_type],
            "scheme": _SCHEME_NAME[memory_config.memory_layout],
            "grid": [[box.start.x, box.start.y], [box.end.x, box.end.y]],
            "shard_shape": list(shard_spec.shape),
            "orientation": _ORIENTATION_NAME[shard_spec.orientation],
        },
    }


def validate(input_tensor, memory_config, output_dtype=None):
    if output_dtype is None and isinstance(input_tensor, ttnn.Tensor):
        output_dtype = input_tensor.dtype
    _check_malformed(input_tensor, memory_config)
    _check_requests_ttnn_rejects(input_tensor, memory_config, output_dtype)

    inputs = (_scenario(input_tensor, memory_config, output_dtype),)
    axes = {}
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger(inputs, axes)

    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"gen_interleaved_to_sharded: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")

    change = _dtype_change(inputs[0])
    if change not in _SUPPORTED_DTYPE_CHANGES:
        raise UnsupportedAxisValue(
            f"gen_interleaved_to_sharded: dtype change {inputs[0]['dtype']} -> {output_dtype} ({change}) not supported"
        )

    for cell in EXCLUSIONS:
        if all(axes.get(key) == value for key, value in cell.items()):
            raise ExcludedCell(f"gen_interleaved_to_sharded: unsupported combination (refinement candidate): {cell}")


# ---------------------------------------------------------------------------
# Path choice, plan report and public entry point
# ---------------------------------------------------------------------------


def _owner_fetch_takes(input_tensor, memory_config, output_dtype):
    """The owner-fetch program takes 32x32 TILE moved unchanged into L1 height/width shards, or
    block shards on one rectangular grid: every shard is one rectangle of tiles its owner reads."""
    if not (
        input_tensor.layout == ttnn.TILE_LAYOUT
        and output_dtype == input_tensor.dtype
        and memory_config.buffer_type == ttnn.BufferType.L1
        and memory_config.memory_layout in _SCHEME_NAME
        and tuple(input_tensor.tile.tile_shape) == (32, 32)
    ):
        return False
    if (
        memory_config.memory_layout == ttnn.TensorMemoryLayout.BLOCK_SHARDED
        and len(memory_config.shard_spec.grid.ranges()) != 1
    ):
        return False
    return bool(_descriptor.owner_cores(_descriptor.compute_geometry(input_tensor, memory_config)))


def _allocate_output(input_tensor, memory_config, output_dtype):
    return ttnn.allocate_tensor_on_device(
        ttnn.Shape(list(input_tensor.shape)),
        output_dtype,
        input_tensor.layout,
        input_tensor.device(),
        memory_config,
    )


def describe_plan(input_tensor, memory_config, output_dtype=None) -> dict:
    """The plan a call with these arguments runs (BB-08, BB-21), from the same cached planning step."""
    output_dtype = input_tensor.dtype if output_dtype is None else output_dtype
    validate(input_tensor, memory_config, output_dtype)
    # A copy: the cached plan must not change under a caller that edits the report.
    if _owner_fetch_takes(input_tensor, memory_config, output_dtype):
        return copy.deepcopy(_descriptor.get_program(input_tensor, memory_config).plan)
    output_tensor = _allocate_output(input_tensor, memory_config, output_dtype)
    plan = copy.deepcopy(_descriptor.get_gather_program(input_tensor, output_tensor).plan)
    ttnn.deallocate(output_tensor)
    return plan


def _gen_interleaved_to_sharded_impl(input_tensor, memory_config, output_dtype, preallocated_output=None):
    validate(input_tensor, memory_config, output_dtype)

    if preallocated_output is not None:
        if (
            list(preallocated_output.shape) != list(input_tensor.shape)
            or preallocated_output.dtype != output_dtype
            or preallocated_output.layout != input_tensor.layout
            or not preallocated_output.memory_config().is_sharded()
        ):
            _refuse("preallocated_output must be a sharded tensor of the input's shape and layout and the output dtype")
        output_tensor = preallocated_output
    else:
        output_tensor = _allocate_output(input_tensor, memory_config, output_dtype)
    out_mc = output_tensor.memory_config()

    if _descriptor.num_pages(input_tensor) == 0:
        return output_tensor  # nothing to move: no program, as for any empty tensor
    if _owner_fetch_takes(input_tensor, out_mc, output_dtype) and _descriptor.owner_fetch_aligned(
        input_tensor, output_tensor
    ):
        cached = _descriptor.get_program(input_tensor, out_mc)
        program = _descriptor.create_program_descriptor(cached, input_tensor, output_tensor)
    else:
        cached = _descriptor.get_gather_program(input_tensor, output_tensor)
        program = _descriptor.create_gather_program_descriptor(cached, input_tensor, output_tensor)
    return ttnn.generic_op([input_tensor, output_tensor], program)


def _grid_from_size(input_tensor, grid_size, shard_shape, scheme, orientation):
    """ttnn's (grid size, shard shape) form: the first num_shards cores of a grid_size grid."""
    if shard_shape[0] == 0 or shard_shape[1] == 0:
        _ttnn_error("shard_shape must be greater than 0")
    if len(input_tensor.shape) and input_tensor.shape[-1] == 0:
        _ttnn_error("Input tensor width must be greater than 0")
    padded = list(input_tensor.padded_shape)
    width = padded[-1]
    height = 1
    for dim in padded[:-1]:
        height *= dim
    shards_h = -(-height // shard_shape[0])
    shards_w = -(-width // shard_shape[1])
    row_wise = orientation == ttnn.ShardOrientation.ROW_MAJOR
    if scheme == ttnn.TensorMemoryLayout.HEIGHT_SHARDED:
        return ttnn.num_cores_to_corerangeset(shards_h, grid_size, row_wise)
    if scheme == ttnn.TensorMemoryLayout.WIDTH_SHARDED:
        return ttnn.num_cores_to_corerangeset(shards_w, grid_size, row_wise)
    across, down = (shards_w, shards_h) if row_wise else (shards_h, shards_w)
    return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(across - 1, down - 1))})


def gen_interleaved_to_sharded(input_tensor, *args, output_dtype=None, keep_l1_aligned=False, preallocated_output=None):
    """ttnn.interleaved_to_sharded(input, sharded_memory_config, output_dtype=None, *, keep_l1_aligned, preallocated_output)
    and (input, grid, shard_shape, shard_scheme, shard_orientation, output_dtype=None, *, keep_l1_aligned).

    keep_l1_aligned is taken and has no effect on the result: the output's tensor spec fixes its page
    alignment, the same with either value.
    """
    if not args:
        raise TypeError("gen_interleaved_to_sharded() missing the sharded memory config")
    if isinstance(args[0], ttnn.MemoryConfig):
        memory_config = args[0]
        if len(args) > 1 and args[1] is not None:
            output_dtype = args[1]
    else:
        grid, shard_shape, scheme, orientation = args[:4]
        if len(args) > 4 and args[4] is not None:
            output_dtype = args[4]
        if isinstance(grid, ttnn.CoreCoord):
            grid = _grid_from_size(input_tensor, grid, list(shard_shape), scheme, orientation)
        elif isinstance(grid, ttnn.CoreRange):
            grid = ttnn.CoreRangeSet({grid})
        memory_config = ttnn.MemoryConfig(
            scheme, ttnn.BufferType.L1, ttnn.ShardSpec(grid, list(shard_shape), orientation)
        )
    if output_dtype is None and isinstance(input_tensor, ttnn.Tensor):
        output_dtype = input_tensor.dtype
    memory_config = _resolve_memory_config(input_tensor, memory_config)
    return _gen_interleaved_to_sharded_impl(input_tensor, memory_config, output_dtype, preallocated_output)
