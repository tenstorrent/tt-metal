"""Prefill matmul probe: minimal_matmul (current) vs ttnn.matmul with a 1D in0-multicast config (each core reads its
own weight columns once: DRAM-bound at small M) on the per-chip prefill shapes, bfp8 weights, HiFi2, fp32 acc.
Prints µs per call, the weight-read floor (bytes / 512 GB/s), the FPU floor (32 cycles/tile, 110 cores, 1.35 GHz) and
the max |diff| between the two outputs. env: PM_M (256,512,1024)"""
import os
import time

import torch

import ttnn

SHAPES = {"gate": (3840, 7680), "down": (7680, 3840), "qkv_s": (3840, 4096), "o_s": (2048, 3840)}


def ck():
    return ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
    )


def cfg_1d(grid, M, K, N, in0_bw):
    Mt, Kt, Nt = M // 32, K // 32, N // 32
    cores = grid.x * grid.y
    pn = -(-Nt // cores)
    while Nt % pn:
        pn += 1
    sw = max(w for w in range(1, 5) if pn % w == 0)
    sh = max(h for h in range(1, 5) if Mt % h == 0 and h * sw <= 4)
    return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=(grid.x, grid.y),
        in0_block_w=in0_bw,
        out_subblock_h=sh,
        out_subblock_w=sw,
        out_block_h=Mt,
        out_block_w=pn,
        per_core_M=Mt,
        per_core_N=pn,
        fuse_batch=True,
        fused_activation=None,
        mcast_in0=True,
    )


def timeit(f, n=20):
    f()
    ttnn.synchronize_device(DEV)
    t = time.perf_counter()
    for _ in range(n):
        y = f()
        ttnn.deallocate(y)
    ttnn.synchronize_device(DEV)
    return (time.perf_counter() - t) / n * 1e6


def main():
    global DEV
    Ms = [int(x) for x in os.environ.get("PM_M", "256,512,1024").split(",")]
    DEV = ttnn.open_mesh_device(ttnn.MeshShape(1, 2))
    grid = DEV.compute_with_storage_grid_size()
    print("grid", grid.x, grid.y, flush=True)
    try:
        for name, (K, N) in SHAPES.items():
            w = ttnn.from_torch(
                torch.randn(K, N) * 0.02,
                dtype=ttnn.bfloat8_b,
                layout=ttnn.TILE_LAYOUT,
                device=DEV,
                mesh_mapper=ttnn.ReplicateTensorToMesh(DEV),
            )
            wbytes = K * N * 1088 / 1024
            for M in Ms:
                x = ttnn.from_torch(
                    torch.randn(1, 1, M, K),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    device=DEV,
                    mesh_mapper=ttnn.ReplicateTensorToMesh(DEV),
                )
                t0 = timeit(
                    lambda: ttnn.experimental.minimal_matmul(x, w, compute_kernel_config=ck(), dtype=ttnn.bfloat16)
                )
                y0 = ttnn.to_torch(
                    ttnn.get_device_tensors(
                        ttnn.experimental.minimal_matmul(x, w, compute_kernel_config=ck(), dtype=ttnn.bfloat16)
                    )[0]
                )
                fl_d = wbytes / 512e9 * 1e6
                fl_c = (M // 32) * (K // 32) * (N // 32) * 32 / (110 * 1.35e9) * 1e6
                line = f"{name:6s} M={M:5d} K={K} N={N}: minimal {t0:8.1f} us"
                for bw in (4, 8, 2):
                    if (K // 32) % bw:
                        continue
                    try:
                        pc = cfg_1d(grid, M, K, N, bw)
                        f = lambda: ttnn.matmul(  # noqa: E731
                            x,
                            w,
                            program_config=pc,
                            compute_kernel_config=ck(),
                            dtype=ttnn.bfloat16,
                            memory_config=ttnn.DRAM_MEMORY_CONFIG,
                        )
                        t1 = timeit(f)
                        d = (ttnn.to_torch(ttnn.get_device_tensors(f())[0]) - y0).abs().max().item()
                        line += f" | 1D bw{bw} {t1:8.1f} us (diff {d:.3g})"
                    except Exception as e:  # noqa: BLE001
                        line += f" | 1D bw{bw} failed: {str(e).splitlines()[0][:80]}"
                print(line + f" | floors DRAM {fl_d:.1f} FPU {fl_c:.1f} us", flush=True)
                ttnn.deallocate(x)
    finally:
        ttnn.close_mesh_device(DEV)


if __name__ == "__main__":
    main()
