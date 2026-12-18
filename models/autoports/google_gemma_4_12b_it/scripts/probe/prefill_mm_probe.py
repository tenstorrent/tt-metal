# Can prefill matmuls read DRAM width-sharded (8 banks) bfp8 weights? Speed vs interleaved, FPU utilization.
import time

import torch

import ttnn

dev = ttnn.open_device(device_id=0)
g = dev.compute_with_storage_grid_size()


def wsharded(t, dtype=ttnn.bfloat8_b):
    K, N = t.shape[-2], t.shape[-1]
    mc = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.DRAM,
        ttnn.ShardSpec(
            ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 0))]),
            [K, N // 8],
            ttnn.ShardOrientation.ROW_MAJOR,
        ),
    )
    return ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc)


ck = ttnn.init_device_compute_kernel_config(
    dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
)
for M, K, N in [(2048, 3840, 15360), (2048, 15360, 3840), (4096, 3840, 8192), (128, 3840, 15360)]:
    x = torch.randn(1, 1, M, K) * 0.1
    w = torch.randn(K, N) * 0.02
    xt = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    ref = x[0, 0] @ w
    for name, wt in [
        ("interleaved", ttnn.from_torch(w, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)),
        ("dram-wsharded", wsharded(w)),
    ]:
        try:
            y = ttnn.matmul(xt, wt, compute_kernel_config=ck, core_grid=ttnn.CoreGrid(y=g.y, x=g.x))
            yt = ttnn.to_torch(y)[0, 0].float()
            pcc = torch.corrcoef(torch.stack([yt.flatten(), ref.flatten()]))[0, 1].item()
            ttnn.synchronize_device(dev)
            t = time.perf_counter()
            for _ in range(5):
                y2 = ttnn.matmul(xt, wt, compute_kernel_config=ck, core_grid=ttnn.CoreGrid(y=g.y, x=g.x))
                y2.deallocate()
            ttnn.synchronize_device(dev)
            dt = (time.perf_counter() - t) / 5
            tiles = (M // 32) * (K // 32) * (N // 32)
            floor = tiles * 32 / (110 * 1.35e9)  # HiFi2 32 cycles/tile, 110 cores, AICLK assumed 1.35 GHz
            print(
                f"M{M} K{K} N{N} {name}: pcc {pcc:.5f} {dt*1e3:.3f} ms  FPU floor(HiFi2) {floor*1e3:.3f} ms util {floor/dt:.2f}",
                flush=True,
            )
        except Exception as e:
            print(f"M{M} K{K} N{N} {name}: FAILED {str(e).splitlines()[0][:200]}", flush=True)
ttnn.close_device(dev)
