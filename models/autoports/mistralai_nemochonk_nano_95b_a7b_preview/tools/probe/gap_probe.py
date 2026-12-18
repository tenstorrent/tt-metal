import os, sys, torch, ttnn
from common import *
d = ttnn._ttnn.device.DEFAULT_WORKER_L1_SIZE
delta = int(os.environ.get("WL1_DELTA", "0"))
print("DEFAULT_WORKER_L1_SIZE", d, "using", d + delta, flush=True)
kw = {} if (d + delta) == 0 and "WL1_ABS" not in os.environ else {"worker_l1_size": int(os.environ.get("WL1_ABS", d + delta))}
print("open kw", kw, flush=True)
mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4), **kw)
try:
    grid = mesh.compute_with_storage_grid_size()
    cr = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))})
    mp = ttnn.ReplicateTensorToMesh(mesh)
    def dev(t, mem): return ttnn.to_device(ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=mp), mesh, memory_config=mem)
    small = dev(torch.randn(1, 1, 32, 32), ttnn.L1_MEMORY_CONFIG)
    small2 = dev(torch.randn(1, 1, 32, 32), ttnn.L1_MEMORY_CONFIG)
    # full-grid sharded eltwise: 110 cores x [32,32]
    nc = grid.x * grid.y
    sm = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1, ttnn.ShardSpec(cr, [32, 32], ttnn.ShardOrientation.ROW_MAJOR))
    big = dev(torch.randn(1, 1, 32, 32 * nc), sm); big2 = dev(torch.randn(1, 1, 32, 32 * nc), sm)
    # dram-sharded matmul 8 cores
    K, N, banks = 1024, 1024, 8
    dg = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(banks - 1, 0))})
    wm = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM, ttnn.ShardSpec(dg, [K, N // banks], ttnn.ShardOrientation.ROW_MAJOR))
    w = ttnn.to_device(ttnn.from_torch(torch.randn(K, N), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, mesh_mapper=mp), mesh, memory_config=wm)
    im = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1, ttnn.ShardSpec(ttnn.num_cores_to_corerangeset(8, grid, True), [32, K // 8], ttnn.ShardOrientation.ROW_MAJOR))
    x = dev(torch.randn(1, 1, 32, K), im)
    pc = ttnn.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig(in0_block_w=4, per_core_M=1, per_core_N=4, num_workers_per_dram_bank=1)
    ck = ttnn.init_device_compute_kernel_config(mesh.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=True)
    f_small = lambda: ttnn.add(small, small2, memory_config=ttnn.L1_MEMORY_CONFIG)
    f_big = lambda: ttnn.add(big, big2, memory_config=sm)
    f_mm = lambda: ttnn.linear(x, w, dtype=ttnn.bfloat16, memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG, program_config=pc, compute_kernel_config=ck)
    def alt(): f_big(); f_mm(); f_small()
    for name, fn, n in [("tiny add 1 core (32x32)", f_small, 1), ("110-core sharded add", f_big, 1),
                        ("dram-sharded mm 8 cores K1024 N1024 bf8", f_mm, 1), ("alternating big add / mm / tiny add (per op)", alt, 3)]:
        us = time_trace(mesh, fn, reps=100, iters=10) / n
        print(f"RES gap {name}: {us:.2f} us per op (wl1_delta={delta})", flush=True)
finally:
    ttnn.close_mesh_device(mesh)
