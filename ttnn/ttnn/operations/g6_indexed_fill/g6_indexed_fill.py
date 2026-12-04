# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""g6_indexed_fill: input_tensor with the slices along `dim` that batch_ids names replaced by
value_tensor's slices.

    y[.., b, ..] = s[.., i, ..]   if b == ids[i] < input_tensor.shape[dim] (the largest such i)
    y[.., b, ..] = x[.., b, ..]   otherwise

batch_ids is read on the device in every run (unsigned; an entry >= the extent writes nothing).
One device program per call, one data-movement kernel per work core: the page-routing kernel when
every filled slice is whole pages of one geometry in all three tensors (the production case), the
element-patch kernel otherwise; see op_design.md. Every dtype, layout, rank >= 2, dim and memory
placement (DRAM / L1, interleaved / HEIGHT / WIDTH / BLOCK / ND sharded) ttnn.indexed_fill takes is
answered here; there is no fallback to ttnn.indexed_fill.
"""

from __future__ import annotations

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from .g6_indexed_fill_program_descriptor import plan_for, program_descriptor


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS
# ---------------------------------------------------------------------------


def tag_alignment(inputs, axes):
    """input_tensor [..., H, W] read as the plane [H, W]; W misalignment takes precedence."""
    _, input_shape, _ = inputs
    d2, W = int(input_shape[-2]), int(input_shape[-1])
    if W % 32 != 0:
        return "w_non_aligned"
    if d2 % 32 != 0:
        return "h_non_aligned"
    return "tile_aligned"


INPUT_TAGGERS = {
    "alignment": tag_alignment,
}


# ---------------------------------------------------------------------------
# 2. SUPPORTED
# ---------------------------------------------------------------------------

SUPPORTED = {
    # Values are moved, never computed: the page-routing kernel copies pages of any format; the
    # element-patch kernel moves 1-, 2- or 4-byte elements (block-float formats share exponents
    # across a face row, so they are not in this list).
    "dtype": [ttnn.uint32, ttnn.int32, ttnn.bfloat16, ttnn.float32, ttnn.uint16, ttnn.uint8],
    "layout": [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT],
    # ROW_MAJOR pages carry no padding and TILE padding is copied with its tile (page path) or never
    # read (patch path), so no kernel refuses an alignment.
    "alignment": ["h_non_aligned", "w_non_aligned", "tile_aligned"],
}


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS
# ---------------------------------------------------------------------------

EXCLUSIONS = []


PROPERTIES = {
    "multi_core": {"value": True, "source": "declared"},
}


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------


def _ids_entries(batch_ids):
    """batch_ids' entry count K: [K] or [1, ..., 1, K] (one row-major page)."""
    shape = [int(v) for v in batch_ids.shape]
    if not shape or any(v != 1 for v in shape[:-1]):
        raise ValueError(f"g6_indexed_fill: batch_ids must have shape [K] or [1, ..., 1, K], got {shape}")
    return shape[-1]


def normalize_dim(dim, rank):
    if not -rank <= dim < rank:
        raise RuntimeError(f"g6_indexed_fill: dim {dim} is out of bounds for rank {rank}")
    return dim % rank


def validate(batch_ids, input_tensor, value_tensor, *, dim=0, memory_config=None):
    """Refuse every call the kernels cannot serve. No check reads a value of batch_ids."""
    rank = len(input_tensor.shape)
    if rank < 2:
        raise ValueError(f"g6_indexed_fill: input_tensor must have rank >= 2, got shape {list(input_tensor.shape)}")
    dim = normalize_dim(int(dim), rank)
    K = _ids_entries(batch_ids)

    axes = {
        "dtype": input_tensor.dtype,
        "layout": input_tensor.layout,
    }
    inputs = (tuple(batch_ids.shape), tuple(input_tensor.shape), tuple(value_tensor.shape))
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger(inputs, axes)

    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"g6_indexed_fill: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")
    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"g6_indexed_fill: unsupported combination (refinement candidate): {exc}")

    if batch_ids.dtype not in (ttnn.uint32, ttnn.int32):
        raise ValueError(f"g6_indexed_fill: batch_ids must be uint32, got {batch_ids.dtype}")
    if batch_ids.layout != ttnn.ROW_MAJOR_LAYOUT:
        raise ValueError(f"g6_indexed_fill: batch_ids must be ROW_MAJOR, got {batch_ids.layout}")
    if value_tensor.dtype != input_tensor.dtype:
        raise ValueError(
            f"g6_indexed_fill: value_tensor dtype {value_tensor.dtype} != input_tensor dtype {input_tensor.dtype}"
        )
    if value_tensor.layout != input_tensor.layout:
        raise ValueError(
            f"g6_indexed_fill: value_tensor layout {value_tensor.layout} != input_tensor layout {input_tensor.layout}"
        )
    if input_tensor.layout == ttnn.TILE_LAYOUT:
        for name, tensor in (("input_tensor", input_tensor), ("value_tensor", value_tensor)):
            if list(tensor.tile.tile_shape) != [32, 32]:
                raise ValueError(f"g6_indexed_fill: {name} tile {tensor.tile.tile_shape} is not 32x32")

    if K < 1:
        raise ValueError("g6_indexed_fill: batch_ids must hold at least one entry")
    input_shape, value_shape = [int(v) for v in input_tensor.shape], [int(v) for v in value_tensor.shape]
    expected = list(input_shape)
    expected[dim] = K
    if value_shape != expected:
        raise ValueError(
            f"g6_indexed_fill: value_tensor shape {value_shape} must equal input_tensor shape {input_shape} "
            f"with dim {dim} = {K} (the entries of batch_ids)"
        )
    if any(v < 1 for v in input_shape):
        raise ValueError(f"g6_indexed_fill: every extent of input_tensor must be >= 1, got {input_shape}")

    tensors = (("batch_ids", batch_ids), ("input_tensor", input_tensor), ("value_tensor", value_tensor))
    for name, tensor in tensors:
        if not ttnn.is_tensor_storage_on_device(tensor):
            raise ValueError(f"g6_indexed_fill: {name} must be on the device")
    device_id = input_tensor.device().id()
    for name, tensor in tensors:
        if tensor.device().id() != device_id:
            raise ValueError(f"g6_indexed_fill: {name} is on another device than input_tensor")
    if batch_ids.memory_config().is_sharded():
        raise ValueError(f"g6_indexed_fill: batch_ids must be interleaved, got {batch_ids.memory_config()}")
    return dim


# ---------------------------------------------------------------------------
# Output placement
# ---------------------------------------------------------------------------


def _specless_shard_config(memory_config, input_tensor):
    """A sharded memory_config given without a shard spec: the populated-shard grid ttnn builds
    (shards of whole tiles / rows over the compute grid, ROW_MAJOR orientation)."""
    padded = [int(v) for v in input_tensor.padded_shape]
    height, width = 1, padded[-1]
    for v in padded[:-1]:
        height *= v
    tile_h, tile_w = (32, 32) if input_tensor.layout == ttnn.TILE_LAYOUT else (1, 1)
    grid = input_tensor.device().compute_with_storage_grid_size()
    layout = memory_config.memory_layout

    def split(extent, parts, unit):
        shard = -(-(-(-extent // parts)) // unit) * unit
        return shard, -(-extent // shard)

    if layout == ttnn.TensorMemoryLayout.HEIGHT_SHARDED:
        shard_h, cores = split(height, grid.x * grid.y, tile_h)
        core_set, shape = ttnn.num_cores_to_corerangeset(cores, grid, True), (shard_h, width)
    elif layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED:
        shard_w, cores = split(width, grid.x * grid.y, tile_w)
        core_set, shape = ttnn.num_cores_to_corerangeset(cores, grid, True), (height, shard_w)
    elif layout == ttnn.TensorMemoryLayout.BLOCK_SHARDED:
        shard_h, ny = split(height, grid.y, tile_h)
        shard_w, nx = split(width, grid.x, tile_w)
        core_set = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(nx - 1, ny - 1))])
        shape = (shard_h, shard_w)
    else:
        raise ValueError(f"g6_indexed_fill: cannot build a shard spec for {memory_config}")
    spec = ttnn.ShardSpec(core_set, shape, ttnn.ShardOrientation.ROW_MAJOR)
    return ttnn.MemoryConfig(layout, memory_config.buffer_type, spec)


def output_memory_config(input_tensor, memory_config):
    """ttnn's rule: the input's placement when none is given; a sharded one without a spec gets one."""
    if memory_config is None:
        return input_tensor.memory_config()
    if memory_config.is_sharded() and memory_config.shard_spec is None and memory_config.nd_shard_spec is None:
        return _specless_shard_config(memory_config, input_tensor)
    return memory_config


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------


def _allocate_output(input_tensor, memory_config):
    return ttnn.allocate_tensor_on_device(
        ttnn.Shape(list(input_tensor.shape)),
        input_tensor.dtype,
        input_tensor.layout,
        input_tensor.device(),
        output_memory_config(input_tensor, memory_config),
    )


def g6_indexed_fill(
    batch_ids: ttnn.Tensor,
    input_tensor: ttnn.Tensor,
    value_tensor: ttnn.Tensor,
    *,
    memory_config: ttnn.MemoryConfig | None = None,
    dim: int = 0,
) -> ttnn.Tensor:
    dim = validate(batch_ids, input_tensor, value_tensor, dim=dim, memory_config=memory_config)
    output_tensor = _allocate_output(input_tensor, memory_config)
    descriptor = program_descriptor(batch_ids, input_tensor, value_tensor, output_tensor, dim)
    return ttnn.generic_op([batch_ids, input_tensor, value_tensor, output_tensor], descriptor)


def describe_plan(batch_ids, input_tensor, value_tensor, *, dim=0, memory_config=None):
    """The plan the same call would dispatch (path, regime, cores, blocks, L1 use, per-core roles)."""
    dim = validate(batch_ids, input_tensor, value_tensor, dim=dim, memory_config=memory_config)
    output_tensor = _allocate_output(input_tensor, memory_config)
    return plan_for(batch_ids, input_tensor, value_tensor, output_tensor, dim).describe()
