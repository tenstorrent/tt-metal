"""Probe: cycles per bfp8 weight tile of a decode matmul on one core, in1 resident in L1 (no DRAM in the loop).
in0 = [TH, 32] bf16 tiles (TH=16 as P4 runs), in1 = bfp8_b 32x32. MODE 0: matmul_tiles column by column (P4's
gate/up and down loops); MODE 1: matmul_block with ct_dim=CT (in0 tile reused over CT columns).
Usage: python tests/probe_mm_unpack.py   (prints cycles/tile per variant; 1.35 GHz)
"""
import time

import torch

import ttnn

KD = "models/autoports/google_gemma_4_12b_it/tests/kernels"


def run(mesh, mode, ct, fid, reps, KT=120, TH=16, NG=1):
    torch.manual_seed(0)
    nw1 = NG * ct * KT
    x = torch.randn(TH, KT * 32)
    w = torch.randn(32, nw1 * 32) * 0.05
    rep = ttnn.ReplicateTensorToMesh(mesh)
    dram = ttnn.DRAM_MEMORY_CONFIG
    t0 = ttnn.from_torch(
        x,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        tile=ttnn.Tile([TH, 32]),
        device=mesh,
        memory_config=dram,
        mesh_mapper=rep,
    )
    t1 = ttnn.from_torch(
        w, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=dram, mesh_mapper=rep
    )
    to = ttnn.from_torch(
        torch.zeros(TH, ct * 32),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        tile=ttnn.Tile([TH, 32]),
        device=mesh,
        memory_config=dram,
        mesh_mapper=rep,
    )
    T0, T1 = TH * 64, 1088
    core = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))})
    td = ttnn.TileDescriptor(TH, 32)
    cbs = [
        ttnn.CBDescriptor(
            total_size=T0 * KT,
            core_ranges=core,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=T0, tile=td)
            ],
        ),
        ttnn.CBDescriptor(
            total_size=T1 * nw1,
            core_ranges=core,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=1, data_format=ttnn.bfloat8_b, page_size=T1)],
        ),
        ttnn.CBDescriptor(
            total_size=T0 * 4,
            core_ranges=core,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=2, data_format=ttnn.bfloat16, page_size=T0, tile=td)
            ],
        ),
    ]
    ta = lambda t: ttnn.TensorAccessorArgs(t).get_compile_time_args()
    rd_rt, sk_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    rd_rt[0][0] = [t0.buffer_address(), t1.buffer_address()]
    sk_rt[0][0] = [to.buffer_address()]
    DM = ttnn.DataMovementConfigDescriptor
    FILE = ttnn.KernelDescriptor.SourceType.FILE_PATH
    nout = reps * NG * ct
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=f"{KD}/mmu_reader.cpp",
            source_type=FILE,
            core_ranges=core,
            compile_time_args=[0, 1, KT, nw1, T0, T1] + ta(t0) + ta(t1),
            runtime_args=rd_rt,
            config=DM(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.RISCV_0_default),
        ),
        ttnn.KernelDescriptor(
            kernel_source=f"{KD}/mmu_sink.cpp",
            source_type=FILE,
            core_ranges=core,
            compile_time_args=[2, nout, T0, ct] + ta(to),
            runtime_args=sk_rt,
            config=DM(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.RISCV_1_default),
        ),
        ttnn.KernelDescriptor(
            kernel_source=f"{KD}/mmu_compute.cpp",
            source_type=FILE,
            core_ranges=core,
            compile_time_args=[0, 1, 2, KT, ct, NG, reps, mode],
            runtime_args=ttnn.RuntimeArgs(),
            config=ttnn.ComputeConfigDescriptor(math_fidelity=fid, fp32_dest_acc_en=True, math_approx_mode=False),
        ),
    ]
    prog = ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=[])
    io = [t0, t1, to]
    ttnn.generic_op(io, prog)
    ttnn.synchronize_device(mesh)
    best = 1e9
    for _ in range(5):
        t = time.perf_counter()
        ttnn.generic_op(io, prog)
        ttnn.synchronize_device(mesh)
        best = min(best, time.perf_counter() - t)
    # check the last group against torch
    got = ttnn.to_torch(ttnn.get_device_tensors(to)[0]).float()
    xs = x.bfloat16().float()
    wq = ttnn.to_torch(ttnn.get_device_tensors(t1)[0]).float()
    g = NG - 1
    ref = []
    for c in range(ct):
        acc = torch.zeros(TH, 32)
        for k in range(KT):
            idx = (g * ct + c) * KT + k if mode == 0 else g * KT * ct + k * ct + c
            acc += xs[:, k * 32 : (k + 1) * 32] @ wq[:, idx * 32 : (idx + 1) * 32]
        ref.append(acc)
    ref = torch.cat(ref, 1)
    err = ((got - ref).norm() / ref.norm()).item()
    for t in (t0, t1, to):
        ttnn.deallocate(t)
    return best, err


def main():
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 2))
    try:
        for fid in (ttnn.MathFidelity.HiFi2, ttnn.MathFidelity.LoFi):
            for mode, ct in ((0, 2), (0, 5), (1, 2), (1, 4), (1, 5)):
                ta, _ = run(mesh, mode, ct, fid, 20)
                tb, err = run(mesh, mode, ct, fid, 220)
                tiles = 200 * ct * 120
                cyc = (tb - ta) / tiles * 1.35e9
                print(
                    f"{str(fid):24s} mode {mode} ct {ct}: {cyc:6.1f} cycles/in1 tile  (rel err {err:.2e})", flush=True
                )
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
