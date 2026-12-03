# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""epilogue_sfpu_fast bench host side: one core, every operand resident in L1 (height-sharded, one shard), the
compute kernel alone (no data-movement kernels). out = R + s * (Z (+ bias)) * g over a BM x BN tile block, run ITERS
times per launch (the residual / output CBs are exactly one block deep, so each iteration re-reads the same pages)."""

from pathlib import Path

import ttnn

HERE = Path(__file__).parent
KERNEL = HERE / "kernels" / "epi_bench_compute.cpp"
TILE = 32

CB_P, CB_BIAS, CB_G, CB_R, CB_GT, CB_OUT = 24, 2, 3, 4, 5, 16
NUM_CBS = 64

METHODS = {
    "base": 0,
    "lreg": 1,
    "lreg2": 2,
    "cust3": 3,
    "nosfpu": 4,
    "sfpuonly": 5,
    "imm3": 6,
    "nopack": 7,
    "nogate": 8,
    "noZ": 9,
    "noR": 10,
    "fpumul4": 11,
    "fpumul2": 12,
    "fpuacc4": 13,
    "fpuacc2": 14,
    "lreg2ni": 15,
    "lreg2mat": 16,
    "matnosfpu": 17,
    "macromat": 18,
    "macro": 19,
}
DIAGNOSTIC = {
    "matnosfpu",
    "nosfpu",
    "sfpuonly",
    "nopack",
    "nogate",
    "noZ",
    "noR",
}  # wrong output by construction (ablations)


def core_grid():
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])


def shard_cfg(rows, cols):
    return ttnn.create_sharded_memory_config(
        shape=(rows, cols),
        core_grid=core_grid(),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )


def to_dev(t, dtype, device):
    rows, cols = t.shape[-2], t.shape[-1]
    return ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=shard_cfg(rows, cols))


def run(
    device,
    tensors,
    *,
    method,
    bm,
    bn,
    iters,
    scalar,
    fp32_dest=True,
    u2d_partials=False,
    u2d_residual=False,
    gate_full=False,
    gate_row_to_dest=False,
    math_fidelity=ttnn.MathFidelity.LoFi,
):
    """tensors: dict with Z (fp32), R, G (row tiles or full), optional BIAS. Returns the output tensor."""
    import struct

    Z, R, G, BIAS = tensors["Z"], tensors["R"], tensors["G"], tensors.get("BIAS")
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([bm * TILE, bn * TILE]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, shard_cfg(bm * TILE, bn * TILE)
    )
    cbs = [
        ttnn.cb_descriptor_from_sharded_tensor(CB_P, Z),
        ttnn.cb_descriptor_from_sharded_tensor(CB_R, R),
        ttnn.cb_descriptor_from_sharded_tensor(CB_GT if gate_full else CB_G, G),
        ttnn.cb_descriptor_from_sharded_tensor(CB_OUT, out),
    ]
    if BIAS is not None:
        cbs.append(ttnn.cb_descriptor_from_sharded_tensor(CB_BIAS, BIAS))
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=math_fidelity, fp32_dest_acc_en=fp32_dest, dst_full_sync_en=False, math_approx_mode=False
    )
    modes = [ttnn.UnpackToDestMode.Default] * NUM_CBS
    if u2d_partials:
        modes[CB_P] = ttnn.UnpackToDestMode.UnpackToDestFp32
    if u2d_residual:
        modes[CB_R] = ttnn.UnpackToDestMode.UnpackToDestFp32
    if gate_row_to_dest or (gate_full and G.dtype == ttnn.float32 and fp32_dest):
        modes[CB_GT if gate_full else CB_G] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cfg.unpack_to_dest_mode = modes
    scalar_bits = struct.unpack("<I", struct.pack("<f", float(scalar)))[0]
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL),
        core_ranges=core_grid(),
        compile_time_args=[
            bm,
            bn,
            iters,
            METHODS[method],
            int(BIAS is not None),
            int(gate_full),
            int(gate_row_to_dest),
        ],
        defines=[],
        runtime_args=[(ttnn.CoreCoord(0, 0), [scalar_bits])],
        config=cfg,
    )
    desc = ttnn.ProgramDescriptor(kernels=[compute], semaphores=[], cbs=cbs)
    io = [Z, R, G] + ([BIAS] if BIAS is not None else []) + [out]
    return ttnn.generic_op(io, desc)
