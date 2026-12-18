"""Times the GDP prefill projection matmul shapes (per chip) under a few widths / fidelities / weight dtypes, to pick
the prefill projection layout. Synchronized wall time per op over N reps (device time dominates at these sizes)."""
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
import ttnn  # noqa: E402


def cfg(fid):
    return ttnn.WormholeComputeKernelConfig(math_fidelity=fid, math_approx_mode=False, fp32_dest_acc_en=True,
                                            packer_l1_acc=True)


def main():
    shape = tuple(int(v) for v in os.environ.get("NEMOCHONK_MESH", "1x4").split("x"))
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(*shape))
    rep = ttnn.ReplicateTensorToMesh(mesh)
    try:
        for T in (128, 2048, 8192):
            h = ttnn.from_torch(torch.randn(1, 1, T, 3072), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                device=mesh, mesh_mapper=rep)
            for (K, N) in ((3072, 4640), (3072, 4800), (3072, 5120), (384, 3072)):
                hin = h if K == 3072 else ttnn.slice(h, (0, 0, 0, 0), (1, 1, T, 384))
                for wdt, wname in ((ttnn.bfloat16, "bf16"), (ttnn.bfloat8_b, "bfp8")):
                    W = ttnn.from_torch(torch.randn(K, N) * 0.02, dtype=wdt, layout=ttnn.TILE_LAYOUT, device=mesh,
                                        mesh_mapper=rep)
                    for fid in (ttnn.MathFidelity.HiFi2, ttnn.MathFidelity.LoFi):
                        c = cfg(fid)
                        for _ in range(2):
                            ttnn.deallocate(ttnn.linear(hin, W, dtype=ttnn.bfloat16, compute_kernel_config=c))
                        ttnn.synchronize_device(mesh)
                        n = 10 if T < 8192 else 4
                        t0 = time.time()
                        for _ in range(n):
                            ttnn.deallocate(ttnn.linear(hin, W, dtype=ttnn.bfloat16, compute_kernel_config=c))
                        ttnn.synchronize_device(mesh)
                        ms = 1e3 * (time.time() - t0) / n
                        tf = 2 * T * K * N / (ms * 1e-3) / 1e12
                        print(f"[bench] T={T:5d} K={K} N={N} w={wname} {str(fid).split('.')[-1]:6s} "
                              f"{ms:7.3f} ms  {tf:6.1f} TFLOP/s", flush=True)
                    ttnn.deallocate(W)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
