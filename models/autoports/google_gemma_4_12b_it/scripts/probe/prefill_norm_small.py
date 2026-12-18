# RMSNorm over hidden 3840 at short prompts (M = 128..512 rows): the interleaved op runs on M/32 cores. Compare it with
# width / block sharded L1 norms (incl. the moves in and out of L1). Times per call, max|d| vs interleaved.
import os
import time

import torch

import ttnn

dev = ttnn.open_device(device_id=0)
D = ttnn.DRAM_MEMORY_CONFIG
W = 3840
ck = ttnn.init_device_compute_kernel_config(
    dev.arch(),
    math_fidelity=ttnn.MathFidelity.HiFi4,
    math_approx_mode=False,
    fp32_dest_acc_en=True,
    packer_l1_acc=False,
)


def timeit(fn, reps=20):
    y = fn()
    ttnn.synchronize_device(dev)
    t = time.perf_counter()
    for _ in range(reps):
        y = fn()
    ttnn.synchronize_device(dev)
    return (time.perf_counter() - t) / reps, y


for M in [int(m) for m in os.environ.get("MS", "128,256,512").split(",")]:
    for dt in (ttnn.bfloat16, ttnn.float32):
        xt = torch.randn(1, 1, M, W)
        x = ttnn.from_torch(xt, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=D)
        gam = ttnn.from_torch(
            torch.rand(1, 1, W // 32, 32) + 0.5,
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=dev,
            memory_config=D,
        )
        t0, ref = timeit(lambda: ttnn.rms_norm(x, epsilon=1e-6, weight=gam, memory_config=D, compute_kernel_config=ck))
        ref = ttnn.to_torch(ref).float()
        print(f"M{M} {dt}: interleaved {t0 * 1e6:.1f} us", flush=True)
        for kind, gx, gy in [
            ("width", 10, 3),
            ("width", 10, 4),
            ("width", 10, 6),
            ("block", 10, M // 32),
            ("block", 8, M // 32),
            ("block", 6, M // 32),
        ]:
            ncores = gx * gy
            if kind == "width":
                if (W // 32) % ncores:
                    continue
                shard = (M, W // ncores)
                strat = ttnn.ShardStrategy.WIDTH
                block_h, block_w = M // 32, W // ncores // 32
            else:
                if gy > 10 or (W // 32) % gx:
                    continue
                shard = (32, W // gx)
                strat = ttnn.ShardStrategy.BLOCK
                block_h, block_w = 1, W // gx // 32
            crs = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))})
            mc = ttnn.create_sharded_memory_config(
                shape=shard, core_grid=crs, strategy=strat, use_height_and_width_as_shard_shape=True
            )
            sub = max(d for d in range(1, 5) if block_w % d == 0)
            pc = ttnn.LayerNormShardedMultiCoreProgramConfig(
                compute_with_storage_grid_size=(gx, gy), subblock_w=sub, block_h=block_h, block_w=block_w, inplace=False
            )
            try:
                xs = ttnn.to_memory_config(x, mc)
                tn, _ = timeit(
                    lambda: ttnn.rms_norm(
                        xs, epsilon=1e-6, weight=gam, memory_config=mc, program_config=pc, compute_kernel_config=ck
                    )
                )

                def full():
                    a = ttnn.to_memory_config(x, mc)
                    b = ttnn.rms_norm(
                        a, epsilon=1e-6, weight=gam, memory_config=mc, program_config=pc, compute_kernel_config=ck
                    )
                    a.deallocate()
                    c = ttnn.to_memory_config(b, D)
                    b.deallocate()
                    return c

                tf, y = timeit(full)
                d = float((ttnn.to_torch(y).float() - ref).abs().max())
                print(
                    f"   {kind} {gx}x{gy}: norm {tn * 1e6:.1f} us, with moves {tf * 1e6:.1f} us, max|d| {d:.2e}",
                    flush=True,
                )
                xs.deallocate()
            except Exception as e:
                print(f"   {kind} {gx}x{gy}: FAIL {str(e).splitlines()[0][:160]}", flush=True)
ttnn.close_device(dev)
