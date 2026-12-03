# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""g6_untilize: TILE tensor -> new ROW_MAJOR tensor, the same values (ttnn.untilize semantics).

Takes every call form of ttnn.untilize: any rank, dtype (block floats untilize to bfloat16), input placement
(interleaved or sharded, legacy or ND, DRAM or L1), output memory_config, use_multicore and sub_core_grids.
One generic_op dispatch of this op's own program per call (row_gather or tile_untilize, see the program
descriptor); a zero-volume input dispatches nothing and returns an empty ROW_MAJOR tensor, as ttnn does.
"""

from __future__ import annotations

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from .g6_untilize_program_descriptor import describe_plan, get_program_descriptor, output_dtype


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS — inputs = (scenario,), scenario = {"input_shape", "dtype", "layout"}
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
# 2. SUPPORTED
# ---------------------------------------------------------------------------

SUPPORTED = {
    # 4-byte dtypes take the row_gather regime, the rest tile_untilize (bfloat8_b -> bfloat16 output).
    "dtype": [ttnn.uint32, ttnn.int32, ttnn.float32, ttnn.bfloat16, ttnn.bfloat8_b, ttnn.uint16, ttnn.uint8],
    "layout": [ttnn.TILE_LAYOUT],
}


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS
# ---------------------------------------------------------------------------

EXCLUSIONS = []


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------


def _physical_height(shape):
    height = 1
    for d in shape[:-1]:
        height *= d
    return height


def _check_call(input_tensor, memory_config, use_multicore, sub_core_grids):
    """The call-level preconditions of ttnn.untilize; each raises the RuntimeError ttnn raises."""
    if not isinstance(input_tensor, ttnn.Tensor):
        raise TypeError(f"g6_untilize: input_tensor must be a ttnn.Tensor, got {type(input_tensor).__name__}")
    if not ttnn.is_tensor_storage_on_device(input_tensor):
        raise RuntimeError("g6_untilize: untilize: input tensor must be allocated on a device")
    if input_tensor.layout != ttnn.TILE_LAYOUT:
        raise RuntimeError("g6_untilize: Can only untilize tile major data")
    if sub_core_grids is not None and not use_multicore:
        raise RuntimeError(
            "g6_untilize: sub_core_grid implementation only supported when use_multicore flag argument is set to true"
        )
    out_mc = memory_config
    if out_mc is not None and out_mc.is_sharded():
        if out_mc.memory_layout == ttnn.TensorMemoryLayout.BLOCK_SHARDED and out_mc.buffer_type == ttnn.BufferType.DRAM:
            raise RuntimeError("g6_untilize: We don't support DRAM block sharding")
        if not use_multicore and out_mc.shard_spec is not None and out_mc.shard_spec.shape[1] % 32 != 0:
            raise RuntimeError(
                f"g6_untilize: Output shard width {out_mc.shard_spec.shape[1]} must be a multiple of tile width 32 "
                "for single core implementation"
            )
    if sub_core_grids is not None:
        height = _physical_height(tuple(input_tensor.padded_shape))
        if height not in (0, input_tensor.tile.tile_shape[0]):
            raise RuntimeError(
                f"g6_untilize: sub_core_grid untilize only supports tensor_height == 0 or tile height, got {height}"
            )
    # The kernels walk 32x32 tiles; another input tile would mis-place every row.
    if tuple(input_tensor.tile.tile_shape) != (32, 32):
        raise ValueError(f"g6_untilize: input_tensor must use 32x32 tiles, got {tuple(input_tensor.tile.tile_shape)}")


def validate(input_tensor, *, memory_config=None, use_multicore=True, sub_core_grids=None):
    _check_call(input_tensor, memory_config, use_multicore, sub_core_grids)

    scenario = {
        "input_shape": tuple(input_tensor.shape),
        "dtype": input_tensor.dtype,
        "layout": input_tensor.layout,
    }
    axes = {}
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger((scenario,), axes)

    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"g6_untilize: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")

    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"g6_untilize: unsupported combination (refinement candidate): {exc}")


# ---------------------------------------------------------------------------
# Output spec
# ---------------------------------------------------------------------------


def output_memory_config(input_tensor, memory_config=None):
    """The output's MemoryConfig: the requested one (default: the input's), as ttnn.untilize derives it.

    A WIDTH_SHARDED shard spans the whole physical height of the row-major output, so its shard height is
    set to that height.
    """
    mc = memory_config if memory_config is not None else input_tensor.memory_config()
    if mc.memory_layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED and mc.shard_spec is not None:
        height = _physical_height(tuple(input_tensor.shape))
        spec = mc.shard_spec
        if spec.shape[0] != height:
            mc = ttnn.MemoryConfig(
                mc.memory_layout,
                mc.buffer_type,
                ttnn.ShardSpec(spec.grid, [height, spec.shape[1]], spec.orientation),
            )
    return mc


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def g6_untilize(input_tensor, *, memory_config=None, use_multicore=True, sub_core_grids=None):
    """Untilize ``input_tensor`` (TILE) into a new ROW_MAJOR tensor: ``ttnn.untilize`` semantics.

    Args:
        input_tensor: device tensor in TILE layout (32x32 tiles), any rank.
        memory_config: output placement (default: the input's).
        use_multicore: accepted for ttnn.untilize compatibility; the program always spreads over cores.
        sub_core_grids: the cores the program may use (a tensor one tile row tall, multicore only).

    Returns:
        A ROW_MAJOR tensor with the input's logical shape and values; bfloat8_b input untilizes to bfloat16.

    Supported dtypes and layouts

    .. list-table::
        :header-rows: 1

        * - Dtypes
          - Layouts
        * - BFLOAT16, BFLOAT8_B, FLOAT32, INT32, UINT32, UINT16, UINT8
          - TILE

    Memory Support:
        - Interleaved: DRAM and L1
        - Sharded input and output: height, width, block and ND sharding (DRAM block sharding of the output is
          refused, as by ttnn.untilize)
    """
    validate(input_tensor, memory_config=memory_config, use_multicore=use_multicore, sub_core_grids=sub_core_grids)
    output_tensor = ttnn.allocate_tensor_on_device(
        input_tensor.shape,
        output_dtype(input_tensor.dtype),
        ttnn.ROW_MAJOR_LAYOUT,
        input_tensor.device(),
        output_memory_config(input_tensor, memory_config),
    )
    if input_tensor.logical_volume() == 0:
        return output_tensor
    descriptor = get_program_descriptor(input_tensor, output_tensor, sub_core_grids)
    return ttnn.generic_op([input_tensor, output_tensor], descriptor)


__all__ = [
    "g6_untilize",
    "describe_plan",
    "validate",
    "output_memory_config",
    "INPUT_TAGGERS",
    "SUPPORTED",
    "EXCLUSIONS",
]
