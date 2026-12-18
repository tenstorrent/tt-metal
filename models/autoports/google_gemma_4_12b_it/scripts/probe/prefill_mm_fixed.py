# tt/prefill.py mm_program (fixed K blocking) vs the auto config, per model shape and M; and the bit-exactness that
# fixed blocking buys: rows [0, m) of an M-row product must equal the product of those m rows alone.
import os
import sys
import time

import torch

import ttnn
from models.autoports.google_gemma_4_12b_it.tt.prefill import mm_program

dev = ttnn.open_device(device_id=0)
g = dev.compute_with_storage_grid_size()
ck = ttnn.init_device_compute_kernel_config(
    dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
)
D = ttnn.DRAM_MEMORY_CONFIG
M_LIST = [int(x) for x in os.environ.get("MS", "128,256,384,512,1024,2048,4096").split(",")]
SHAPES = [
    (3840, 4096),
    (3840, 2048),
    (4096, 3840),
    (3840, 15360),
    (15360, 3840),
    (3840, 8192),
    (8192, 3840),
    (3840, 512),
]
if len(sys.argv) > 1:
    SHAPES = [tuple(int(v) for v in s.split("x")) for s in sys.argv[1:]]


def timeit(fn, reps=6):
    y = fn()
    ttnn.synchronize_device(dev)
    y.deallocate()
    t = time.perf_counter()
    for _ in range(reps):
        y = fn()
        y.deallocate()
    ttnn.synchronize_device(dev)
    return (time.perf_counter() - t) / reps


if os.environ.get("GRIDS"):
    # per weight shape: every 2D grid at the large Ms; best grid by summed time
    GM = [int(x) for x in os.environ["GRIDS"].split(",")]
    for K, N in SHAPES:
        w = ttnn.from_torch(torch.randn(K, N) * 0.02, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
        sums = {}
        for M in GM:
            x = ttnn.from_torch(torch.randn(1, 1, M, K) * 0.1, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
            ta = timeit(
                lambda: ttnn.matmul(
                    x,
                    w,
                    compute_kernel_config=ck,
                    dtype=ttnn.bfloat16,
                    memory_config=D,
                    core_grid=ttnn.CoreGrid(y=g.y, x=g.x),
                )
            )
            sums.setdefault("auto", 0.0)
            sums["auto"] += ta
            for gx in range(g.x, g.x - 4, -1):
                for gy in range(g.y, g.y - 3, -1):
                    pc = mm_program(M, K, N, g.x, g.y, grid=(gx, gy))
                    try:
                        t = timeit(
                            lambda: ttnn.matmul(
                                x, w, compute_kernel_config=ck, dtype=ttnn.bfloat16, memory_config=D, program_config=pc
                            ),
                            reps=3,
                        )
                    except Exception:
                        t = 1.0
                    sums[(gx, gy)] = sums.get((gx, gy), 0.0) + t
            x.deallocate()
        ranked = sorted(sums.items(), key=lambda kv: kv[1])
        print(
            f"K{K} N{N} Ms {GM}: "
            + ", ".join(f"{k}: {v * 1e3:.3f} ms" for k, v in ranked[:5])
            + f" | auto {sums['auto'] * 1e3:.3f} ms",
            flush=True,
        )
        w.deallocate()
    ttnn.close_device(dev)
    sys.exit(0)

tot = {"auto": 0.0, "fixed": 0.0}
for K, N in SHAPES:
    w = ttnn.from_torch(torch.randn(K, N) * 0.02, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
    xs = torch.randn(1, 1, max(M_LIST), K) * 0.1
    outs = {}
    for M in M_LIST:
        x = ttnn.from_torch(xs[:, :, :M], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        fpu = (M / 32) * (K / 32) * (N / 32) * 32 / (110 * 1350e6)
        dram = K * N * 1088 / 1024 / 512e9
        floor = max(fpu, dram)
        ta = timeit(
            lambda: ttnn.matmul(
                x,
                w,
                compute_kernel_config=ck,
                dtype=ttnn.bfloat16,
                memory_config=D,
                core_grid=ttnn.CoreGrid(y=g.y, x=g.x),
            )
        )
        pc = mm_program(M, K, N, g.x, g.y)
        try:
            tf = timeit(
                lambda: ttnn.matmul(
                    x, w, compute_kernel_config=ck, dtype=ttnn.bfloat16, memory_config=D, program_config=pc
                )
            )
            y = ttnn.matmul(x, w, compute_kernel_config=ck, dtype=ttnn.bfloat16, memory_config=D, program_config=pc)
            outs[M] = ttnn.to_torch(y).float()
            y.deallocate()
            err = ""
        except Exception as e:
            tf = float("nan")
            err = "FAIL " + str(e).splitlines()[0][:150]
        tot["auto"] += ta
        tot["fixed"] += tf if tf == tf else ta
        print(
            f"M{M} K{K} N{N}: floor {floor * 1e6:7.0f} us | auto {ta * 1e6:7.0f} ({floor / ta:.2f}) | fixed "
            f"{tf * 1e6:7.0f} ({floor / tf:.2f}) {err}",
            flush=True,
        )
        x.deallocate()
    ms = sorted(outs)
    for m in ms[:-1]:
        d = float((outs[ms[-1]][:, :, :m] - outs[m]).abs().max())
        print(f"   rows 0..{m} of M{ms[-1]} vs M{m} alone: max|d| {d}", flush=True)
    w.deallocate()
print(f"sum over shapes and M: auto {tot['auto'] * 1e3:.2f} ms, fixed {tot['fixed'] * 1e3:.2f} ms")
ttnn.close_device(dev)
