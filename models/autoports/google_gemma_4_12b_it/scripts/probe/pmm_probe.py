# tt/pmm.py (bank-local weight reads) vs the ttnn matmul tt/prefill.py uses (mm_program): bit-exactness, device
# time per call against the floor max(weight bytes / 512 GB/s, FPU tiles at HiFi2), host time per call.
import os
import sys
import time

import torch

import ttnn
from models.autoports.google_gemma_4_12b_it.tt.pmm import ACT_GELU, PrefillMatmul
from models.autoports.google_gemma_4_12b_it.tt.prefill import mm_program

dev = ttnn.open_device(device_id=0)
g = dev.compute_with_storage_grid_size()
ck = ttnn.init_device_compute_kernel_config(
    dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
)
D = ttnn.DRAM_MEMORY_CONFIG
MS = [int(m) for m in os.environ.get("MS", "128,256,512,1024,2048").split(",")]
SHAPES = [
    (3840, 15360),
    (15360, 3840),
    (3840, 4096),
    (4096, 3840),
    (3840, 2048),
    (3840, 8192),
    (8192, 3840),
    (3840, 512),
]
if len(sys.argv) > 1:
    SHAPES = [tuple(int(v) for v in s.split("x")) for s in sys.argv[1:]]
pmm = PrefillMatmul(dev)
print("pmm mode", pmm.mode, flush=True)


def timeit(fn, reps=20):
    y = fn()
    ttnn.synchronize_device(dev)
    y.deallocate()
    t = time.perf_counter()
    for _ in range(reps):
        y = fn()
        y.deallocate()
    th = (time.perf_counter() - t) / reps
    ttnn.synchronize_device(dev)
    return (time.perf_counter() - t) / reps, th


tot = {"ttnn": 0.0, "pmm": 0.0}
for K, N in SHAPES:
    w = ttnn.from_torch(torch.randn(K, N) * 0.02, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
    for M in MS:
        x = ttnn.from_torch(torch.randn(1, 1, M, K) * 0.1, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        fpu = (M / 32) * (K / 32) * (N / 32) * 32 / (110 * 1350e6)
        floor = max(fpu, K * N * 1088 / 1024 / 512e9)
        gelu = (K, N) == (3840, 15360) and M == MS[0] and os.environ.get("NOGELU") != "1"
        for act in [None, ACT_GELU] if gelu else [None]:
            pc = mm_program(
                M, K, N, g.x, g.y, act=None if act is None else ttnn.UnaryWithParam(ttnn.UnaryOpType.GELU, 0.0)
            )
            ref = ttnn.to_torch(
                ttnn.matmul(x, w, compute_kernel_config=ck, dtype=ttnn.bfloat16, memory_config=D, program_config=pc)
            ).float()
            try:
                y = ttnn.to_torch(pmm(x, w, act=act)).float()
                d = float((y - ref).abs().max())
                if d != 0:
                    bad = ((y - ref).abs()[0, 0].reshape(M // 32, 32, N // 32, 32).amax(dim=(1, 3)) != 0).nonzero()
                    print(
                        f"  bad tiles {len(bad)}: cols {sorted(set(bad[:, 1].tolist()))[:20]} rows "
                        f"{sorted(set(bad[:, 0].tolist()))[:8]}",
                        flush=True,
                    )
                xt = ttnn.to_torch(x).float()[0, 0]
                wt = ttnn.to_torch(w).float()
                rel = float((y[0, 0] - xt @ wt).norm() / (xt @ wt).norm()) if act is None else float("nan")
            except Exception as e:
                print(f"M{M} K{K} N{N} act={act}: FAIL {str(e).splitlines()[0][:200]}", flush=True)
                continue
            if act is not None:
                print(f"M{M} K{K} N{N} GELU fused: max|d| vs ttnn {d}", flush=True)
                continue
            tt_, _ = timeit(
                lambda: ttnn.matmul(
                    x, w, compute_kernel_config=ck, dtype=ttnn.bfloat16, memory_config=D, program_config=pc
                )
            )
            tp, th = timeit(lambda: pmm(x, w))
            tot["ttnn"] += tt_
            tot["pmm"] += tp
            print(
                f"M{M} K{K} N{N}: floor {floor * 1e6:6.0f} us | ttnn {tt_ * 1e6:6.0f} ({floor / tt_:.2f}) | pmm "
                f"{tp * 1e6:6.0f} ({floor / tp:.2f}) host {th * 1e6:.0f} us | max|d| vs ttnn {d} rel err vs fp32 "
                f"{rel:.2e}",
                flush=True,
            )
        x.deallocate()
    w.deallocate()
print(f"sum: ttnn {tot['ttnn'] * 1e3:.2f} ms, pmm {tot['pmm'] * 1e3:.2f} ms")
ttnn.close_device(dev)
