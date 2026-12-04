# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""fuse_i2f_round bake-off: program descriptors for the int32 -> bfloat16 / float8_e4m3fn variants.

Two harnesses share one compute kernel (kernels/fuse_compute.cpp, op-compatible signature):
  * compute-only bench: input / output height-sharded in L1, compute publishes its resident shard (no reader / writer),
    one chain per core synchronized per block -> isolates unpack + SFPU + pack;
  * op harness: the op's own ProgramDescriptor (reader / writer / CBs / work split untouched) with only the compute
    kernel swapped for the bench kernel at the chosen variant.
"""

from __future__ import annotations

from pathlib import Path

import ttnn

from ttnn.operations.aten_typecast import aten_typecast_program_descriptor as op_pd

KERNEL = str(Path(__file__).parent / "kernels" / "fuse_compute.cpp")
TILE = 32

# name -> (FUSE_VARIANT, E4M3_IMPL)
VARIANTS = {
    "old_base": (0, 0),  # Typecast<I32,F32> + the op's current second element
    "base": (1, 5),  # Typecast<I32,F32> + this round's improved second element (m3t_rz / mad3nan_lm_tile)
    "fused_plain": (2, 5),
    "fused_lm6": (3, 5),  # bf16: period-6 load-macro element
    "fused_lm7": (3, 5),  # e4m3: period-7 load-macro element (same FUSE_VARIANT id, per-recipe implementation)
    "nosfpu": (9, 5),  # CopyTile + PackTile only: WRONG values by design (the SFPU-free floor)
}
EXACT_CLAIMED = ("old_base", "base", "fused_plain", "fused_lm6", "fused_lm7")
# variants implemented per destination
BY_DST = {
    "bfloat16": ("old_base", "base", "fused_plain", "fused_lm6", "nosfpu"),
    "float8_e4m3fn": ("old_base", "base", "fused_plain", "fused_lm7", "nosfpu"),
}


def _compute_config():
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        dst_full_sync_en=False,
    )
    modes = [ttnn.UnpackToDestMode.Default] * op_pd.NUM_CIRCULAR_BUFFERS
    modes[op_pd.CB_INPUT_TILES] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cfg.unpack_to_dest_mode = modes
    return cfg


def _defines(variant: str, self_feed: bool):
    fv, e4 = VARIANTS[variant]
    d = [("FUSE_VARIANT", str(fv)), ("E4M3_IMPL", str(e4))]
    if self_feed:
        d.append(("FUSE_SELF_FEED", "1"))
    return d


def recipe_for(dst: str) -> int:
    return op_pd.select_recipe("int32", dst)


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


def bench_descriptor(x, out, *, variant: str, dst: str, tiles_per_core: int, num_cores: int, block_tiles: int):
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
        compile_time_args=[op_pd.CB_INPUT_TILES, op_pd.CB_OUTPUT_TILES, recipe_for(dst)],
        named_compile_time_args=op_pd._recipe_named_ct_args(),
        runtime_args=rt,
        config=_compute_config(),
    )
    compute.defines = _defines(variant, self_feed=True)
    cbs = [
        ttnn.cb_descriptor_from_sharded_tensor(op_pd.CB_INPUT_TILES, x),
        ttnn.cb_descriptor_from_sharded_tensor(op_pd.CB_OUTPUT_TILES, out),
    ]
    return ttnn.ProgramDescriptor(kernels=[compute], semaphores=[], cbs=cbs)


def bench_tensors(x_torch: torch.Tensor, device, *, num_cores: int):
    import torch  # local: no module-level torch import under ttnn/

    rows = x_torch.shape[0]
    assert x_torch.dtype == torch.int32 and x_torch.shape[1] == TILE and rows % (TILE * num_cores) == 0
    tiles_per_core = rows // TILE // num_cores
    mem = shard_config(tiles_per_core, num_cores)
    x = ttnn.from_torch(x_torch, dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mem)
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([rows, TILE]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, mem)
    return x, out, tiles_per_core


def run_bench(x_torch: torch.Tensor, device, *, variant: str, dst: str, num_cores: int, block_tiles: int = 1):
    """x_torch: int32, shape (num_cores * tiles_per_core * 32, 32). Returns the holder (bfloat16) ttnn output."""
    x, out, tpc = bench_tensors(x_torch, device, num_cores=num_cores)
    desc = bench_descriptor(
        x, out, variant=variant, dst=dst, tiles_per_core=tpc, num_cores=num_cores, block_tiles=block_tiles
    )
    return ttnn.generic_op([x, out], desc)


# ---------------------------------------------------------------------------------------------------------------------
# op harness (the op's own program, compute kernel swapped)
# ---------------------------------------------------------------------------------------------------------------------
def op_descriptor(x, out, *, variant: str, dst: str):
    desc = op_pd.create_program_descriptor(x, out, recipe_for(dst))
    kernels = list(desc.kernels)
    idx = [i for i, k in enumerate(kernels) if str(k.kernel_source).endswith("aten_typecast_compute.cpp")]
    assert len(idx) == 1, "expected exactly one compute kernel in the op descriptor"
    k = kernels[idx[0]]
    k.kernel_source = KERNEL
    k.defines = _defines(variant, self_feed=False)
    kernels[idx[0]] = k
    desc.kernels = kernels
    return desc


def op_tensors(x_torch: torch.Tensor, device):
    x = ttnn.from_torch(
        x_torch, dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape(list(x_torch.shape)), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    return x, out


def run_op(x_torch: torch.Tensor, device, *, variant: str, dst: str):
    x, out = op_tensors(x_torch, device)
    return ttnn.generic_op([x, out], op_descriptor(x, out, variant=variant, dst=dst))
