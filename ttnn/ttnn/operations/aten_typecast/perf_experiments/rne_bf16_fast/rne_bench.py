# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""rne_bf16_fast bake-off: program descriptors for the float32 -> bfloat16 RNE variants.

Two harnesses share one compute kernel (kernels/rne_compute.cpp, op-compatible signature):
  * compute-only bench: input / output height-sharded in L1, compute publishes its resident shard (no reader / writer),
    one chain per core synchronized per block -> isolates unpack + RNE + pack;
  * op harness: the op's own ProgramDescriptor (reader / writer / CBs / work split untouched) with only the compute
    kernel swapped for the bench kernel at the chosen variant.
"""

from __future__ import annotations

from pathlib import Path

import ttnn

from ttnn.operations.aten_typecast import aten_typecast_program_descriptor as op_pd

KERNEL = str(Path(__file__).parent / "kernels" / "rne_compute.cpp")
TILE = 32

# id -> name (rne_sfpu.hpp)
VARIANTS = {
    0: "baseline",
    1: "packer",
    2: "unroll",
    3: "raw6",
    4: "stoch_near",
    5: "m3_rz",
    6: "m4_and",
    7: "m3_raw",
    8: "m3t_rz",
    9: "m3t_raw",
}
VARIANT_ID = {v: k for k, v in VARIANTS.items()}
# variants claimed bit-exact on the golden contract (the others are precision-cost options, measured as such)
EXACT_CLAIMED = ("baseline", "unroll", "raw6", "m3_rz", "m4_and", "m3_raw", "m3t_rz", "m3t_raw")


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
    d = [("RNE_VARIANT", str(VARIANT_ID[variant]))]
    if self_feed:
        d.append(("RNE_SELF_FEED", "1"))
    return d


def recipe_for(src_dtype) -> int:
    return op_pd.select_recipe("float32" if src_dtype == ttnn.float32 else "int32", "bfloat16")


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


def bench_descriptor(x, out, *, variant: str, tiles_per_core: int, num_cores: int, block_tiles: int):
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
        compile_time_args=[op_pd.CB_INPUT_TILES, op_pd.CB_OUTPUT_TILES, recipe_for(x.dtype)],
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


def run_bench(x_torch: torch.Tensor, device, *, variant: str, num_cores: int, block_tiles: int = 1):
    """x_torch: float32 or int32, shape (num_cores * tiles_per_core * 32, 32). Returns the bf16 ttnn output tensor."""
    import torch  # local: no module-level torch import under ttnn/

    rows = x_torch.shape[0]
    assert x_torch.shape[1] == TILE and rows % (TILE * num_cores) == 0
    tiles_per_core = rows // TILE // num_cores
    mem = shard_config(tiles_per_core, num_cores)
    dt = ttnn.float32 if x_torch.dtype == torch.float32 else ttnn.int32
    x = ttnn.from_torch(x_torch, dtype=dt, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mem)
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([rows, TILE]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, mem)
    desc = bench_descriptor(
        x, out, variant=variant, tiles_per_core=tiles_per_core, num_cores=num_cores, block_tiles=block_tiles
    )
    return ttnn.generic_op([x, out], desc)


# ---------------------------------------------------------------------------------------------------------------------
# op harness (the op's own program, compute kernel swapped)
# ---------------------------------------------------------------------------------------------------------------------
def op_descriptor(x, out, *, variant: str):
    desc = op_pd.create_program_descriptor(x, out, recipe_for(x.dtype))
    kernels = list(desc.kernels)
    idx = [i for i, k in enumerate(kernels) if str(k.kernel_source).endswith("aten_typecast_compute.cpp")]
    assert len(idx) == 1, "expected exactly one compute kernel in the op descriptor"
    k = kernels[idx[0]]
    k.kernel_source = KERNEL
    k.defines = _defines(variant, self_feed=False)
    kernels[idx[0]] = k
    desc.kernels = kernels
    return desc


def run_op(x_torch: torch.Tensor, device, *, variant: str):
    import torch  # local: no module-level torch import under ttnn/

    dt = ttnn.float32 if x_torch.dtype == torch.float32 else ttnn.int32
    x = ttnn.from_torch(
        x_torch, dtype=dt, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape(list(x_torch.shape)), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    return ttnn.generic_op([x, out], op_descriptor(x, out, variant=variant))
