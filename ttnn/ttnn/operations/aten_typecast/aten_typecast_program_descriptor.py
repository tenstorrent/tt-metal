# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""aten_typecast — ProgramDescriptor (regime ``stream_convert``).

reader (NCRISC / NoC0) -> cb_input_tiles -> compute (unpack -> recipe in DEST -> pack) -> cb_output_tiles
-> writer (BRISC / NoC1). Every axis is independent, so the work is contiguous ranges of the flattened tile axis over
the fewest cores that reach the full-grid makespan, one kernel binary per RISC over the whole core set.

Blocking knobs (op_design.md -> Blocking Model). Each is defined exactly once here; every dependent quantity (core
count, block extent, CB page counts, loop trip counts) is derived from them:
  MIN_TILES_PER_CORE   lower bound on a core's assignment (grid-synchronization lamp)
  BLOCK_TILES_CAP      L1 residency cap on block_tiles
  BUFFER_DEPTH_BLOCKS  CB depth in blocks when a core owns >= 2 blocks (overlap)
"""

from __future__ import annotations

from pathlib import Path

import ttnn


KERNEL_DIR = Path(__file__).parent / "kernels"

# ---- blocking knobs (single sources) ----------------------------------------------------------------------------
MIN_TILES_PER_CORE = 1
BLOCK_TILES_CAP = 32
BUFFER_DEPTH_BLOCKS = 2

# ---- circular buffer slots --------------------------------------------------------------------------------------
CB_INPUT_TILES = 0  # holder(src) tiles read from x
CB_OUTPUT_TILES = 1  # holder(dst) tiles packed for out
NUM_CIRCULAR_BUFFERS = 64  # length of the per-CB unpack_to_dest_mode vector

# ---- convert_block recipes ----------------------------------------------------------------------------------------
# The ids are defined only here. The compute kernel gets every id as a named compile-time arg
# ("recipe_<name>", see _recipe_named_ct_args) plus the selected id as positional CT arg 2, and switches on the names.
# So a new recipe is a new entry here plus one `if constexpr` branch in the kernel, and the numbers cannot drift.
RECIPE_COPY = 0  # identity in DEST; unpack / pack formats do any (exact) widening
RECIPE_RNE_BF16 = 1  # f32 -> bf16, round to nearest, ties to even, in DEST (the Float16_b pack is then exact)
RECIPE_TRUNC = 2  # f32 / bf16 -> int32, toward zero, on the fp32 DEST value
RECIPE_I2F = 3  # int32 -> f32, round to nearest even
RECIPE_I2F_RNE_BF16 = 4  # int32 -> f32 -> bf16, torch's two roundings (never one direct Int32 -> Float16_b rounding)
_RECIPE_IDS = {
    "copy": RECIPE_COPY,
    "rne_bf16": RECIPE_RNE_BF16,
    "trunc": RECIPE_TRUNC,
    "i2f": RECIPE_I2F,
    "i2f_rne_bf16": RECIPE_I2F_RNE_BF16,
}
assert len(set(_RECIPE_IDS.values())) == len(_RECIPE_IDS), "aten_typecast: recipe ids must be distinct"

# The one (src, dst) -> recipe table: the {float32, bfloat16, int32} square (Phase 0 + Refinement 1).
_RECIPE = {
    ("float32", "float32"): RECIPE_COPY,
    ("float32", "bfloat16"): RECIPE_RNE_BF16,
    ("float32", "int32"): RECIPE_TRUNC,
    ("bfloat16", "float32"): RECIPE_COPY,
    ("bfloat16", "bfloat16"): RECIPE_COPY,
    ("bfloat16", "int32"): RECIPE_TRUNC,
    ("int32", "float32"): RECIPE_I2F,
    ("int32", "bfloat16"): RECIPE_I2F_RNE_BF16,
    ("int32", "int32"): RECIPE_COPY,  # raw Int32 bits: UnpackToDestFp32 into DEST, Int32 pack
}


def select_recipe(src: str, dst: str) -> int:
    try:
        return _RECIPE[(src, dst)]
    except KeyError:
        raise NotImplementedError(f"aten_typecast: no convert_block recipe for {src} -> {dst}") from None


def _recipe_named_ct_args() -> list:
    """Every recipe id as a named compile-time arg, so the compute kernel's switch never restates a number."""
    return [(f"recipe_{name}", rid) for name, rid in _RECIPE_IDS.items()]


def _div_up(a: int, b: int) -> int:
    return -(-a // b)


def plan_work(num_tiles: int, grid_cores: int) -> dict:
    """The Work Distribution table of op_design.md, derived from the three knobs."""
    tiles_per_core = max(MIN_TILES_PER_CORE, _div_up(num_tiles, grid_cores))
    num_cores = max(1, _div_up(num_tiles, tiles_per_core))
    num_blocks_per_core = max(1, _div_up(tiles_per_core, BLOCK_TILES_CAP))
    block_tiles = _div_up(tiles_per_core, num_blocks_per_core)
    cb_depth_blocks = min(BUFFER_DEPTH_BLOCKS, num_blocks_per_core)
    return {
        "tiles_per_core": tiles_per_core,
        "num_cores": num_cores,
        "num_blocks_per_core": num_blocks_per_core,
        "block_tiles": block_tiles,
        "cb_depth_blocks": cb_depth_blocks,
    }


def create_program_descriptor(x: ttnn.Tensor, out: ttnn.Tensor, recipe: int) -> ttnn.ProgramDescriptor:
    # ---- tensor metadata (input and output queried separately: page sizes differ for f32 <-> bf16) ----
    in_page = x.buffer_page_size()
    out_page = out.buffer_page_size()
    num_tiles = x.buffer_num_pages()
    assert (
        out.buffer_num_pages() == num_tiles
    ), f"aten_typecast: output page count {out.buffer_num_pages()} != input page count {num_tiles}"

    # ---- work distribution: contiguous tile ranges, row-major core order ----
    device = x.device()
    grid = device.compute_with_storage_grid_size()
    plan = plan_work(num_tiles, grid.x * grid.y)
    tiles_per_core = plan["tiles_per_core"]
    num_cores = plan["num_cores"]
    block_tiles = plan["block_tiles"]
    cb_depth_blocks = plan["cb_depth_blocks"]

    core_set = ttnn.num_cores_to_corerangeset(num_cores, grid, True)
    cores = ttnn.corerange_to_cores(core_set, None, True)
    assert len(cores) == num_cores

    # ---- circular buffers: cb_depth_blocks blocks of block_tiles pages each ----
    cb_pages = cb_depth_blocks * block_tiles
    cb_input_tiles = ttnn.CBDescriptor(
        total_size=cb_pages * in_page,
        core_ranges=core_set,
        format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=CB_INPUT_TILES, data_format=x.dtype, page_size=in_page)
        ],
    )
    cb_output_tiles = ttnn.CBDescriptor(
        total_size=cb_pages * out_page,
        core_ranges=core_set,
        format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=CB_OUTPUT_TILES, data_format=out.dtype, page_size=out_page)
        ],
    )

    # ---- per-core runtime args ----
    reader_rt = ttnn.RuntimeArgs()
    writer_rt = ttnn.RuntimeArgs()
    compute_rt = ttnn.RuntimeArgs()
    x_addr = x.buffer_address()
    out_addr = out.buffer_address()
    for k, core in enumerate(cores):
        start_tile = k * tiles_per_core
        core_tiles = min(tiles_per_core, num_tiles - start_tile)
        num_blocks_this_core = _div_up(core_tiles, block_tiles)
        reader_rt[core.x][core.y] = [x_addr, start_tile, core_tiles, num_blocks_this_core, block_tiles]
        writer_rt[core.x][core.y] = [out_addr, start_tile, core_tiles, num_blocks_this_core, block_tiles]
        compute_rt[core.x][core.y] = [num_blocks_this_core, block_tiles]

    # ---- kernels: one descriptor per RISC over the whole core set; CT args are core-uniform ----
    reader_ct = [CB_INPUT_TILES, in_page]
    reader_ct.extend(ttnn.TensorAccessorArgs(x).get_compile_time_args())
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "aten_typecast_reader.cpp"),
        core_ranges=core_set,
        compile_time_args=reader_ct,
        runtime_args=reader_rt,
        config=ttnn.ReaderConfigDescriptor(),
    )

    writer_ct = [CB_OUTPUT_TILES, out_page]
    writer_ct.extend(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "aten_typecast_writer.cpp"),
        core_ranges=core_set,
        compile_time_args=writer_ct,
        runtime_args=writer_rt,
        config=ttnn.WriterConfigDescriptor(),
    )

    compute_config = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        dst_full_sync_en=False,
    )
    if x.dtype in (ttnn.float32, ttnn.int32):
        # Without unpack-to-DEST a Float32 / Int32 CB unpacks through srcA (TF32) and loses mantissa bits.
        modes = [ttnn.UnpackToDestMode.Default] * NUM_CIRCULAR_BUFFERS
        modes[CB_INPUT_TILES] = ttnn.UnpackToDestMode.UnpackToDestFp32
        compute_config.unpack_to_dest_mode = modes
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "aten_typecast_compute.cpp"),
        core_ranges=core_set,
        compile_time_args=[CB_INPUT_TILES, CB_OUTPUT_TILES, recipe],
        named_compile_time_args=_recipe_named_ct_args(),
        runtime_args=compute_rt,
        config=compute_config,
    )

    return ttnn.ProgramDescriptor(
        kernels=[reader, writer, compute],
        semaphores=[],
        cbs=[cb_input_tiles, cb_output_tiles],
    )
