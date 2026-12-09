# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""gen_clone: out = clone(x, dtype=..., memory_config=..., compute_kernel_config=..., sub_core_grids=...)
as one device program.

The output is a newly allocated tensor with x's shape, layout and tile, in `dtype` (default x's) and
`memory_config` (default x's): DRAM or L1, interleaved or sharded. Regimes (gen_clone_program_descriptor):
- local_shard: input and output share a shard spec; every core clones the shard resident in its own L1
  (no NoC traffic between cores, no TensorAccessor on the shard).
- page copy (bank_affine_runs / flat_page_range / logical_rows_partial_tile): page p of x is page p of
  out, read and written through TensorAccessors, so any pair of placements with the same page geometry
  (every TILE pair; ROW_MAJOR when both pages are whole rows) works. A partial TILE page moves only its
  logical face rows. The bank regimes need both tensors DRAM interleaved; sub_core_grids keeps the flat
  split on its cores.
Same dtype: no compute kernel runs, so every bit pattern of every dtype survives. Another dtype (TILE,
32x32 tiles): each tile is unpacked and packed in the new format by a compute kernel.
"""

from __future__ import annotations

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from .gen_clone_program_descriptor import (
    REGIME_LOCAL_SHARD,
    compute_plan,
    create_local_shard_descriptor,
    create_program_descriptor,
    patch_addresses,
    patch_local_shard,
    tile_geometry,
    zone_build,
)


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS — `inputs` is (scenario,), scenario = {"input_shape", "dtype", "layout"}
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

# Axes the golden suite enumerates. Placements (DRAM/L1, interleaved/sharded), rank, the output dtype
# and the keyword arguments are not axes: validate() gates them structurally (see the module docstring).
SUPPORTED = {
    "dtype": [
        ttnn.float32,
        ttnn.bfloat16,
        ttnn.int32,
        ttnn.uint32,
        ttnn.uint16,
        ttnn.uint8,
        ttnn.bfloat8_b,
        ttnn.bfloat4_b,
    ],
    "layout": [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT],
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


# dtype conversion: TILE layout, 32x32 tiles, any pair of these (the unpacker and packer convert; between
# a float and an integer dtype that is ttnn.clone's bit reinterpretation, matched bit for bit).
CONVERTIBLE_DTYPES = (
    ttnn.float32,
    ttnn.bfloat16,
    ttnn.bfloat8_b,
    ttnn.bfloat4_b,
    ttnn.int32,
    ttnn.uint32,
    ttnn.uint16,
    ttnn.uint8,
)


def _is_sharded(memory_config) -> bool:
    return memory_config.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED


def _page_count(tensor_spec_like, layout, tile) -> int | None:
    """Pages of the TensorAccessor page grid: a page is one tile (TILE), one whole padded row
    (ROW_MAJOR interleaved / height sharded) or one shard-width piece of a row (ROW_MAJOR width / block
    sharded, the last piece of a row padded to the shard width)."""
    padded = [int(d) for d in tensor_spec_like.padded_shape]
    if layout == ttnn.TILE_LAYOUT:
        tile_h, tile_w = (int(d) for d in tile.tile_shape)
        lead = 1
        for d in padded[:-2]:
            lead *= d
        height = padded[-2] if len(padded) >= 2 else 1
        return lead * (height // tile_h) * (padded[-1] // tile_w)
    rows = 1
    for d in padded[:-1]:
        rows *= d
    memory_config = tensor_spec_like.memory_config()
    if _is_sharded(memory_config) and not _rm_pages_are_rows(tensor_spec_like):
        shard_width = int(memory_config.shard_spec.shape[1])
        return rows * -(-padded[-1] // shard_width)
    return rows


def _rm_pages_are_rows(tensor) -> bool:
    memory_config = tensor.memory_config()
    if memory_config.memory_layout in (ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.TensorMemoryLayout.HEIGHT_SHARDED):
        return True
    return False


def _same_shard_pages(input_tensor, out_memory_config) -> bool:
    """Both sides sharded alike (layout, grid, shard shape, orientation; the buffer type may differ), so
    page p of x and page p of out hold the same elements even when a page is a partial row."""
    in_memory_config = input_tensor.memory_config()
    return (
        _is_sharded(in_memory_config)
        and _is_sharded(out_memory_config)
        and in_memory_config.memory_layout == out_memory_config.memory_layout
        and in_memory_config.shard_spec is not None
        and in_memory_config.shard_spec == out_memory_config.shard_spec
    )


def _out_dtype(input_tensor, dtype):
    return input_tensor.dtype if dtype is None else dtype


def _out_memory_config(input_tensor, memory_config):
    return input_tensor.memory_config() if memory_config is None else memory_config


def _local_shard(input_tensor, out_memory_config, sub_core_grids) -> bool:
    """Input and output share a legacy L1 shard spec: each core clones the shard resident in its own L1.
    A DRAM shard is not resident on any core (its address is a DRAM bank offset), so DRAM-sharded
    tensors take the page copy through sharded TensorAccessors; read as L1, that address scribbles over
    the core's own L1 (firmware included) and hangs the device."""
    in_memory_config = input_tensor.memory_config()
    return (
        sub_core_grids is None
        and _is_sharded(in_memory_config)
        and in_memory_config.buffer_type == ttnn.BufferType.L1
        and in_memory_config.shard_spec is not None
        and out_memory_config == in_memory_config
    )


def validate(input_tensor, dtype=None, memory_config=None, sub_core_grids=None):
    if not isinstance(input_tensor, ttnn.Tensor) or not ttnn.is_tensor_storage_on_device(input_tensor):
        raise ValueError("gen_clone: input_tensor must be a device tensor")
    if len(input_tensor.shape) < 1:
        raise ValueError(f"gen_clone: input_tensor rank must be at least 1, got {len(input_tensor.shape)}")

    scenario = {
        "input_shape": tuple(int(d) for d in input_tensor.shape),
        "dtype": input_tensor.dtype,
        "layout": input_tensor.layout,
    }
    axes = {"dtype": input_tensor.dtype, "layout": input_tensor.layout}
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger((scenario,), axes)

    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"gen_clone: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")

    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"gen_clone: unsupported combination (refinement candidate): {exc}")

    out_dtype = _out_dtype(input_tensor, dtype)
    if out_dtype != input_tensor.dtype:
        if input_tensor.layout != ttnn.TILE_LAYOUT:
            raise UnsupportedAxisValue(f"gen_clone: dtype conversion needs TILE layout, got {input_tensor.layout}")
        if input_tensor.dtype not in CONVERTIBLE_DTYPES or out_dtype not in CONVERTIBLE_DTYPES:
            raise UnsupportedAxisValue(f"gen_clone: dtype conversion {input_tensor.dtype} -> {out_dtype} not supported")
        if tuple(int(d) for d in input_tensor.tile.tile_shape) != (32, 32):
            # ttnn.clone refuses it too, with this wording (its unit test matches on it).
            raise UnsupportedAxisValue(
                f"gen_clone: dtype conversion supports only 32x32 tiles, got {input_tensor.tile.tile_shape}"
            )
    out_memory_config = _out_memory_config(input_tensor, memory_config)
    if sub_core_grids is not None and not isinstance(sub_core_grids, ttnn.CoreRangeSet):
        raise ValueError(f"gen_clone: sub_core_grids must be a CoreRangeSet, got {type(sub_core_grids)}")
    if _local_shard(input_tensor, out_memory_config, sub_core_grids):
        return
    # Page copy: page p of x is page p of out through TensorAccessors.
    if input_tensor.layout == ttnn.ROW_MAJOR_LAYOUT and not _same_shard_pages(input_tensor, out_memory_config):
        if not _rm_pages_are_rows(input_tensor) or out_memory_config.memory_layout not in (
            ttnn.TensorMemoryLayout.INTERLEAVED,
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ):
            raise UnsupportedAxisValue(
                f"gen_clone: ROW_MAJOR {input_tensor.memory_config().memory_layout} -> "
                f"{out_memory_config.memory_layout} with different shard specs: pages are not whole rows"
            )


# ---------------------------------------------------------------------------
# Plan report and program cache
# ---------------------------------------------------------------------------

# Everything in a cached descriptor is a function of this key; only the buffer addresses vary per
# call and are patched in place. The tile geometry selects the regime and the logical-rows pieces:
# [1,1,1,62080] and [1,1,32,62080] share page count and page size.
_DESCRIPTOR_CACHE = {}


def _placement_key(memory_config):
    if not _is_sharded(memory_config):
        return (memory_config.buffer_type, memory_config.memory_layout)
    return (memory_config.buffer_type, memory_config.memory_layout, str(memory_config))


def _cache_key(
    input_tensor,
    out_dtype=None,
    out_memory_config=None,
    sub_core_grids=None,
    fp32_dest_acc_en=False,
    out_page_bytes=None,
):
    device = input_tensor.device()
    grid = device.compute_with_storage_grid_size()
    memory_config = input_tensor.memory_config()
    out_dtype = input_tensor.dtype if out_dtype is None else out_dtype
    out_memory_config = memory_config if out_memory_config is None else out_memory_config
    return (
        device.id(),
        grid.x,
        grid.y,
        input_tensor.dtype,
        input_tensor.layout,
        _placement_key(memory_config),
        input_tensor.buffer_num_pages(),
        input_tensor.buffer_aligned_page_size(),
        tile_geometry(input_tensor),
        zone_build(),
        out_dtype,
        _placement_key(out_memory_config),
        None if sub_core_grids is None else str(sub_core_grids),
        fp32_dest_acc_en,
        # The output's aligned page is the writer's transfer and CB slot; across placements it is not a
        # function of the input's (a 20 B row: 64 B in DRAM, 32 B in L1).
        input_tensor.buffer_aligned_page_size() if out_page_bytes is None else out_page_bytes,
    )


def _both_dram_interleaved(input_tensor, out_memory_config) -> bool:
    return all(
        mc.buffer_type == ttnn.BufferType.DRAM and mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
        for mc in (input_tensor.memory_config(), out_memory_config)
    )


def _plan(input_tensor, output_tensor=None, sub_core_grids=None):
    # The one place the plan's inputs are read off the tensors: the entry point and the plan report
    # must agree on them (BB-08), and every input that changes the plan must also be in _cache_key
    # (the DRAM bank count and placement are functions of the device id).
    device = input_tensor.device()
    if output_tensor is None:
        out_memory_config, out_page_bytes, convert = input_tensor.memory_config(), None, False
    else:
        out_memory_config = output_tensor.memory_config()
        out_page_bytes = output_tensor.buffer_aligned_page_size()
        convert = output_tensor.dtype != input_tensor.dtype
    both_interleaved = not _is_sharded(input_tensor.memory_config()) and not _is_sharded(out_memory_config)
    tensor_pages = (
        input_tensor.buffer_num_pages()
        if both_interleaved
        else _page_count(input_tensor, input_tensor.layout, input_tensor.tile)
    )
    return compute_plan(
        device,
        tensor_pages,
        input_tensor.buffer_aligned_page_size(),
        tile_geometry(input_tensor),
        ttnn.get_memory_view(device, ttnn.BufferType.DRAM).num_banks,
        out_page_bytes=out_page_bytes,
        convert=convert,
        cores=sub_core_grids,
        bank_affine=_both_dram_interleaved(input_tensor, out_memory_config),
        l1_staged=any(mc.buffer_type == ttnn.BufferType.L1 for mc in (input_tensor.memory_config(), out_memory_config)),
    )


def gen_clone_plan(input_tensor: ttnn.Tensor) -> dict:
    """The plan a same-placement, same-dtype call on `input_tensor` runs: regime, grid, work split,
    block knobs, per-core roles."""
    validate(input_tensor)
    if _local_shard(input_tensor, input_tensor.memory_config(), None):
        return {"regime": REGIME_LOCAL_SHARD, "core_ranges": input_tensor.memory_config().shard_spec.grid}
    return _plan(input_tensor)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


INT32_DTYPES = (ttnn.int32, ttnn.uint32)


def _fp32_dest_acc_en(input_dtype, out_dtype, compute_kernel_config) -> bool:
    """DEST width of a conversion: the caller's compute_kernel_config when given, else a 16-bit DEST,
    ttnn.clone's default: float32 -> bfloat16 then truncates the mantissa as stock does (measured bit
    for bit against ttnn.clone; a float32 DEST would round to nearest even instead).

    A conversion with a 32-bit integer side always takes a 32-bit DEST: a 16-bit DEST cannot hold the
    integer, and ttnn.clone's 16-bit answer there is not a function of the input (its low 16 bits
    differ between processes for the same tensor). The 32-bit answer is ttnn.clone's own under
    fp32_dest_acc_en, bit for bit."""
    if input_dtype in INT32_DTYPES or out_dtype in INT32_DTYPES:
        return True
    if compute_kernel_config is None:
        return False
    return bool(getattr(compute_kernel_config, "fp32_dest_acc_en", False))


def gen_clone(input_tensor, *, dtype=None, memory_config=None, compute_kernel_config=None, sub_core_grids=None):
    """ttnn.clone's signature and output: a new tensor holding x's values, in `dtype` (default x's) and
    `memory_config` (default x's), computed by one program on x's device (all cores, or the cores of
    `sub_core_grids`). compute_kernel_config sets the DEST width of a dtype conversion; a same-dtype
    clone runs no compute kernel, so it has nothing to configure."""
    validate(input_tensor, dtype=dtype, memory_config=memory_config, sub_core_grids=sub_core_grids)
    out_dtype = _out_dtype(input_tensor, dtype)
    out_memory_config = _out_memory_config(input_tensor, memory_config)
    convert = out_dtype != input_tensor.dtype
    fp32_dest_acc_en = _fp32_dest_acc_en(input_tensor.dtype, out_dtype, compute_kernel_config) if convert else False
    device = input_tensor.device()

    if out_dtype == input_tensor.dtype and out_memory_config == input_tensor.memory_config():
        output_spec = input_tensor.spec
    else:
        output_spec = ttnn.TensorSpec(
            input_tensor.shape, out_dtype, input_tensor.layout, out_memory_config, tile=input_tensor.tile
        )
    output_tensor = ttnn.allocate_tensor_on_device(output_spec, device)
    if list(output_tensor.padded_shape) != list(input_tensor.padded_shape):
        raise RuntimeError(
            f"gen_clone: output padded shape {output_tensor.padded_shape} differs from the input's "
            f"{input_tensor.padded_shape}"
        )

    key = _cache_key(
        input_tensor,
        out_dtype,
        out_memory_config,
        sub_core_grids,
        fp32_dest_acc_en,
        output_tensor.buffer_aligned_page_size(),
    )
    descriptor = _DESCRIPTOR_CACHE.get(key)
    if _local_shard(input_tensor, out_memory_config, sub_core_grids):
        if descriptor is None:
            descriptor = create_local_shard_descriptor(input_tensor, output_tensor, convert, fp32_dest_acc_en)
            _DESCRIPTOR_CACHE[key] = descriptor
        else:
            patch_local_shard(descriptor, input_tensor, output_tensor, convert)
        return ttnn.generic_op([input_tensor, output_tensor], descriptor)

    if descriptor is None:
        plan = _plan(input_tensor, output_tensor, sub_core_grids)
        if _page_count(output_tensor, output_tensor.layout, output_tensor.tile) != _page_count(
            input_tensor, input_tensor.layout, input_tensor.tile
        ):
            raise RuntimeError("gen_clone: input and output page grids differ")
        descriptor = create_program_descriptor(input_tensor, output_tensor, plan, fp32_dest_acc_en)
        _DESCRIPTOR_CACHE[key] = descriptor
    else:
        patch_addresses(descriptor, input_tensor, output_tensor)

    try:
        return ttnn.generic_op([input_tensor, output_tensor], descriptor)
    except RuntimeError as exc:
        # A loaded sub-device manager whose sub-devices do not cover the program's cores refuses it at
        # placement (program.cpp: num_intersections == num_cores), before anything runs. Python cannot
        # query the sub-devices' cores, so the call reruns on SUB_DEVICE_RETRY_CORE alone (core (0, 0)
        # lies in every partition that starts at the grid origin).
        if sub_core_grids is not None or SUB_DEVICE_PLACEMENT_ERROR not in str(exc):
            raise
        return gen_clone(
            input_tensor,
            dtype=dtype,
            memory_config=memory_config,
            compute_kernel_config=compute_kernel_config,
            sub_core_grids=ttnn.CoreRangeSet([ttnn.CoreRange(SUB_DEVICE_RETRY_CORE, SUB_DEVICE_RETRY_CORE)]),
        )


SUB_DEVICE_PLACEMENT_ERROR = "num_intersections == num_cores"
SUB_DEVICE_RETRY_CORE = ttnn.CoreCoord(0, 0)


def __getattr__(name):
    # The golden suite's conftest (eval/golden_tests/gen_clone/conftest.py, read-only to this op) saves and
    # restores the flag that used to switch on the removed native fallback. There is no fallback: every
    # call is answered by gen_clone or refused, so that read sees False (strict), the only behaviour left.
    if name == "NATIVE_FALLBACK":
        return False
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
