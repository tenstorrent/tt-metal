# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""gen_reshard: move every page of a sharded tensor (TILE or ROW_MAJOR; HEIGHT, WIDTH
or BLOCK sharded; L1 or DRAM), as stored, into a new tensor sharded in L1 on the
placement `memory_config` names.

One `ttnn.generic_op` dispatch per call (PULL: each out-block holder reads its
pieces of in0 straight into its own out shard). See op_design.md.
"""

from __future__ import annotations

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from .gen_reshard_program_descriptor import (
    ISSUERS_PER_CORE,
    L1_FREE_BYTES,
    describe_plan,
    get_program_descriptor,
    placement_of,
    scratch_layout,
)


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS — placements are arguments, not axes: no shape-derived axis.
# ---------------------------------------------------------------------------

INPUT_TAGGERS = {}


# ---------------------------------------------------------------------------
# 2. SUPPORTED
# ---------------------------------------------------------------------------

# The kernel copies whole tile pages as stored (page size from
# buffer_aligned_page_size()), so every tiled dtype moves the same way. ROW_MAJOR
# moves element runs of pages (a page is one shard row); the block dtypes have no
# ROW_MAJOR form, so ttnn never hands one over.
SUPPORTED = {
    "dtype": [
        ttnn.bfloat8_b,
        ttnn.bfloat4_b,
        ttnn.bfloat16,
        ttnn.float32,
        ttnn.uint8,
        ttnn.uint16,
        ttnn.uint32,
        ttnn.int32,
    ],
    "layout": [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT],
}


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS
# ---------------------------------------------------------------------------

EXCLUSIONS = []


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------


def validate(input_tensor, memory_config):
    axes = {
        "dtype": input_tensor.dtype,
        "layout": input_tensor.layout,
    }
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger((input_tensor.shape,), axes)

    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"gen_reshard: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")

    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"gen_reshard: unsupported combination (refinement candidate): {exc}")


# ---------------------------------------------------------------------------
# Input validation (after validate(), before any device work)
# ---------------------------------------------------------------------------


_SHARDED = (
    ttnn.TensorMemoryLayout.BLOCK_SHARDED,
    ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
    ttnn.TensorMemoryLayout.WIDTH_SHARDED,
)


def _check_sharded(memory_config, what, buffer_types):
    if memory_config.memory_layout not in _SHARDED:
        raise ValueError(f"gen_reshard: {what} must be sharded, got {memory_config.memory_layout}")
    if memory_config.buffer_type not in buffer_types:
        raise ValueError(f"gen_reshard: {what} must live in {buffer_types}, got {memory_config.buffer_type}")
    if memory_config.shard_spec is None:
        raise ValueError(f"gen_reshard: {what} has no shard spec")


def _check_grid(placement, memory_config, worker, what):
    grid = memory_config.shard_spec.grid
    box = grid.bounding_box()
    if worker is not None and (box.end.x >= worker.x or box.end.y >= worker.y):
        raise ValueError(f"gen_reshard: {what} core grid {grid} lies outside the {worker.x}x{worker.y} worker grid")
    if placement.kind != "block":
        blocks = placement.num_block_rows * placement.num_block_cols
        if len(placement.cores) < blocks:
            raise ValueError(f"gen_reshard: {what} grid of {len(placement.cores)} cores cannot hold {blocks} shards")
        return
    box_cores = (box.end.x - box.start.x + 1) * (box.end.y - box.start.y + 1)
    if grid.num_cores() != box_cores:
        raise ValueError(f"gen_reshard: {what} core grid {grid} is not one rectangle")
    grid_cols = box.end.x - box.start.x + 1
    grid_rows = box.end.y - box.start.y + 1
    if placement.orientation == ttnn.ShardOrientation.ROW_MAJOR:
        need_cols, need_rows = placement.num_block_cols, placement.num_block_rows
    else:
        need_cols, need_rows = placement.num_block_rows, placement.num_block_cols
    if grid_cols < need_cols or grid_rows < need_rows:
        raise ValueError(
            f"gen_reshard: {what} grid {grid_cols}x{grid_rows} (cols x rows) cannot hold "
            f"{placement.num_block_rows}x{placement.num_block_cols} blocks in {placement.orientation}"
        )


def _check_inputs(input_tensor, memory_config):
    if not ttnn.is_tensor_storage_on_device(input_tensor):
        raise ValueError("gen_reshard: input_tensor must be on a device")
    # PULL: each out shard holder reads into its own L1 shard, so the output lives in L1.
    _check_sharded(input_tensor.memory_config(), "input_tensor", (ttnn.BufferType.L1, ttnn.BufferType.DRAM))
    _check_sharded(memory_config, "memory_config", (ttnn.BufferType.L1,))

    shape = list(input_tensor.shape)
    if len(shape) != 4:
        raise ValueError(f"gen_reshard: input_tensor must be rank 4, got shape {shape}")
    height = shape[0] * shape[1] * shape[2]
    width = shape[3]
    shard_h, shard_w = (int(d) for d in memory_config.shard_spec.shape)
    if shard_h <= 0 or shard_w <= 0:
        raise ValueError(f"gen_reshard: memory_config shard shape ({shard_h}, {shard_w}) must be positive")
    if input_tensor.layout == ttnn.TILE_LAYOUT:
        if height % 32 != 0 or width % 32 != 0:
            raise ValueError(f"gen_reshard: the 2-D view ({height}, {width}) must have H and W multiples of 32")
        if shard_h % 32 != 0 or shard_w % 32 != 0:
            raise ValueError(f"gen_reshard: memory_config shard shape ({shard_h}, {shard_w}) must be multiples of 32")

    worker = input_tensor.device().compute_with_storage_grid_size()
    in_p = placement_of(input_tensor, input_tensor.memory_config())
    out = placement_of(input_tensor, memory_config)
    _check_grid(in_p, input_tensor.memory_config(), None if in_p.is_dram else worker, "input_tensor")
    _check_grid(out, memory_config, worker, "memory_config")

    # Worst case: the out shard plus the scratch path's buffer (only a DRAM or ROW_MAJOR input can need it).
    scratch_bytes = 0
    if in_p.is_dram or input_tensor.layout == ttnn.ROW_MAJOR_LAYOUT:
        scratch_bytes = scratch_layout(in_p, ISSUERS_PER_CORE)[2]
    if out.block_height_tiles * out.row_stride_bytes + scratch_bytes > L1_FREE_BYTES:
        raise RuntimeError(
            f"gen_reshard: an out shard of {out.block_height_tiles}x{out.block_width_tiles} units exceeds "
            f"the {L1_FREE_BYTES} B of L1 the model leaves free"
        )


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

_last_plan = None


def gen_reshard(
    input_tensor: ttnn.Tensor,
    memory_config: ttnn.MemoryConfig = None,
    output_tensor: ttnn.Tensor = None,
    *,
    output_memory_config: ttnn.MemoryConfig = None,
) -> ttnn.Tensor:
    """ttnn.reshard's call forms: (input_tensor, output_memory_config, output_tensor=None);
    the placement may be passed positionally, as memory_config= or as output_memory_config=."""
    if memory_config is not None and output_memory_config is not None:
        raise TypeError("gen_reshard: pass the placement once (memory_config or output_memory_config)")
    if memory_config is None:
        memory_config = output_memory_config
    if memory_config is None:
        if output_tensor is None:
            raise TypeError("gen_reshard: missing the output memory config")
        memory_config = output_tensor.memory_config()

    validate(input_tensor, memory_config)
    _check_inputs(input_tensor, memory_config)

    if output_tensor is None:
        output_tensor = ttnn.allocate_tensor_on_device(
            input_tensor.shape,
            input_tensor.dtype,
            input_tensor.layout,
            input_tensor.device(),
            memory_config,
        )
    else:
        if (
            output_tensor.memory_config() != memory_config
            or list(output_tensor.shape) != list(input_tensor.shape)
            or output_tensor.dtype != input_tensor.dtype
            or output_tensor.layout != input_tensor.layout
        ):
            raise ValueError("gen_reshard: output_tensor must match input_tensor and the output memory config")
    if output_tensor.layout == ttnn.TILE_LAYOUT:
        if output_tensor.buffer_aligned_page_size() != input_tensor.buffer_aligned_page_size():
            raise RuntimeError("gen_reshard: input and output tile slots differ in size")
    elif output_tensor.buffer_aligned_page_size() != placement_of(input_tensor, memory_config).row_stride_bytes:
        raise RuntimeError("gen_reshard: the output page stride differs from the modeled one")

    global _last_plan
    program_descriptor, _last_plan = get_program_descriptor(input_tensor, output_tensor, memory_config)
    return ttnn.generic_op([input_tensor, output_tensor], program_descriptor)


def last_plan():
    """Plan of the last call (BB-08): regime and each issuer's rectangle per core."""
    return _last_plan


def dump_roles(input_tensor, memory_config):
    """Per-core role of the kernel range (BB-21): out block, issuer row ranges, piece counts."""
    return describe_plan(input_tensor, memory_config)["roles"]


def __getattr__(name):
    # The native fallback is gone (Refinement 3): every call runs this op's own
    # program or raises. The golden conftest still saves and restores the old
    # switch by name, so the removed name reads as "off" instead of raising.
    if name == "NATIVE_FALLBACK":
        return False
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
