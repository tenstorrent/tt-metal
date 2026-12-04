# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""trunc_fast bake-off: program descriptors for the float -> int32 truncation variants (kernels/trunc_sfpu.hpp).

Three harnesses:
  * iso:   one core, one tile in DEST, the truncation applied `reps` times (kernels/trunc_iso.cpp) -> SFPU ns / tile;
  * bench: compute-only, input / output height-sharded in L1, compute publishes its resident shard (no reader / writer),
           one chain per core synchronized per block (kernels/trunc_compute.cpp with TRUNC_SELF_FEED);
  * op:    the op's own ProgramDescriptor (reader / writer / CBs / work split untouched) with only the compute kernel
           swapped for kernels/trunc_compute.cpp at the chosen variant.
"""

from __future__ import annotations

from pathlib import Path

import ttnn

from ttnn.operations.aten_typecast import aten_typecast_program_descriptor as op_pd
from ttnn.operations.aten_typecast.aten_typecast import HOLDER

HERE = Path(__file__).resolve().parent
KERNEL = str(HERE / "kernels" / "trunc_compute.cpp")
ISO_KERNEL = str(HERE / "kernels" / "trunc_iso.cpp")
TILE = 32

# id -> name (trunc_sfpu.hpp)
VARIANTS = {0: "baseline", 1: "plain_cc", 2: "lm6", 3: "lm6t", 4: "plain_cct"}
VARIANT_ID = {v: k for k, v in VARIANTS.items()}

TTNN_DT = {"float32": ttnn.float32, "bfloat16": ttnn.bfloat16, "int32": ttnn.int32}
DF = {"float32": 0, "bfloat16": 5}  # tt::DataFormat::Float32 / Float16_b


def _compute_config(src_holder):
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        dst_full_sync_en=False,
    )
    if src_holder in (ttnn.float32, ttnn.int32):
        modes = [ttnn.UnpackToDestMode.Default] * op_pd.NUM_CIRCULAR_BUFFERS
        modes[op_pd.CB_INPUT_TILES] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cfg.unpack_to_dest_mode = modes
    return cfg


# ---------------------------------------------------------------------------------------------------------------------
# op harness (the op's own program, compute kernel swapped)
# ---------------------------------------------------------------------------------------------------------------------
def op_descriptor(x, out, *, src: str, dst: str, variant: str):
    desc = op_pd.create_program_descriptor(x, out, op_pd.select_recipe(src, dst))
    kernels = list(desc.kernels)
    idx = [i for i, k in enumerate(kernels) if str(k.kernel_source).endswith("aten_typecast_compute.cpp")]
    assert len(idx) == 1, "expected exactly one compute kernel in the op descriptor"
    k = kernels[idx[0]]
    k.kernel_source = KERNEL
    k.defines = [("TRUNC_VARIANT", str(VARIANT_ID[variant]))]
    kernels[idx[0]] = k
    desc.kernels = kernels
    return desc


def run_op(x_dev, device, *, src: str, dst: str, variant: str):
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape(list(x_dev.shape)), HOLDER[dst], ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    return ttnn.generic_op([x_dev, out], op_descriptor(x_dev, out, src=src, dst=dst, variant=variant))


# ---------------------------------------------------------------------------------------------------------------------
# compute-only bench (sharded L1)
# ---------------------------------------------------------------------------------------------------------------------
def grid_for(num_cores: int) -> ttnn.CoreGrid:
    x = min(num_cores, 8)
    assert num_cores % x == 0
    return ttnn.CoreGrid(y=num_cores // x, x=x)


def shard_config(tiles_per_core: int, num_cores: int) -> ttnn.MemoryConfig:
    return ttnn.create_sharded_memory_config(
        shape=(tiles_per_core * TILE, TILE),
        core_grid=grid_for(num_cores),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )


def bench_descriptor(x, out, *, src: str, variant: str, tiles_per_core: int, num_cores: int, block_tiles: int):
    assert tiles_per_core % block_tiles == 0
    g = grid_for(num_cores)
    core_set = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))])
    rt = ttnn.RuntimeArgs()
    for cy in range(g.y):
        for cx in range(g.x):
            rt[cx][cy] = [tiles_per_core // block_tiles, block_tiles]
    compute = ttnn.KernelDescriptor(
        kernel_source=KERNEL,
        core_ranges=core_set,
        compile_time_args=[op_pd.CB_INPUT_TILES, op_pd.CB_OUTPUT_TILES, op_pd.select_recipe(src, "int32")],
        named_compile_time_args=op_pd._recipe_named_ct_args(),
        runtime_args=rt,
        config=_compute_config(x.dtype),
    )
    compute.defines = [("TRUNC_VARIANT", str(VARIANT_ID[variant])), ("TRUNC_SELF_FEED", "1")]
    cbs = [
        ttnn.cb_descriptor_from_sharded_tensor(op_pd.CB_INPUT_TILES, x),
        ttnn.cb_descriptor_from_sharded_tensor(op_pd.CB_OUTPUT_TILES, out),
    ]
    return ttnn.ProgramDescriptor(kernels=[compute], semaphores=[], cbs=cbs)


def bench_tensors(x_torch: torch.Tensor, device, *, src: str, num_cores: int):
    rows = x_torch.shape[0]
    assert x_torch.shape[1] == TILE and rows % (TILE * num_cores) == 0
    tiles_per_core = rows // TILE // num_cores
    mem = shard_config(tiles_per_core, num_cores)
    x = ttnn.from_torch(x_torch, dtype=TTNN_DT[src], layout=ttnn.TILE_LAYOUT, device=device, memory_config=mem)
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([rows, TILE]), ttnn.int32, ttnn.TILE_LAYOUT, device, mem)
    return x, out, tiles_per_core


# ---------------------------------------------------------------------------------------------------------------------
# isolated SFPU (one core, one tile, reps)
# ---------------------------------------------------------------------------------------------------------------------
def _single_core():
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])


def iso_sharded_cfg():
    return ttnn.create_sharded_memory_config(
        shape=(TILE, TILE),
        core_grid=_single_core(),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )


def run_iso(x_dev, device, *, src: str, variant: str, reps: int, reinit: bool):
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([TILE, TILE]), ttnn.int32, ttnn.TILE_LAYOUT, device, iso_sharded_cfg()
    )
    cfg = _compute_config(x_dev.dtype)
    modes = None
    if x_dev.dtype == ttnn.float32:
        modes = [ttnn.UnpackToDestMode.Default] * op_pd.NUM_CIRCULAR_BUFFERS
        modes[0] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cfg.unpack_to_dest_mode = modes
    k = ttnn.KernelDescriptor(
        kernel_source=ISO_KERNEL,
        core_ranges=_single_core(),
        compile_time_args=[1 if reinit else 0, DF[src]],
        defines=[("TRUNC_VARIANT", str(VARIANT_ID[variant]))],
        runtime_args=[(ttnn.CoreCoord(0, 0), [reps])],
        config=cfg,
    )
    cbs = [ttnn.cb_descriptor_from_sharded_tensor(0, x_dev), ttnn.cb_descriptor_from_sharded_tensor(16, out)]
    return ttnn.generic_op([x_dev, out], ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=cbs))
