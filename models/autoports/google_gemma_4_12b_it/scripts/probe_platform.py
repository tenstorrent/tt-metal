"""Platform probe on the p300 (1x2): stock DRAM-sharded matmul bandwidth on the model's decode shapes,
CCL all-reduce latency between the two chips, and the gap between tiny programs. Times from traced loops."""
import time

import torch

import ttnn


def timed_trace(mesh, fn, iters=50):
    fn()
    ttnn.synchronize_device(mesh)
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    for _ in range(iters):
        fn()
    ttnn.end_trace_capture(mesh, tid, cq_id=0)
    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
    t0 = time.perf_counter()
    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
    dt = (time.perf_counter() - t0) / iters
    ttnn.release_trace(mesh, tid)
    return dt


def dram_sharded_mm(mesh, K, N, dtype, M=32, readers=1):
    banks = mesh.dram_grid_size().x
    grid = mesh.compute_with_storage_grid_size()
    align = 32 * banks * readers
    Np = (N + align - 1) // align * align
    w = torch.randn(K, Np) * 0.02
    dram_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(banks - 1, 0))})
    wmem = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.DRAM,
        ttnn.ShardSpec(dram_grid, [K, Np // banks], ttnn.ShardOrientation.ROW_MAJOR),
    )
    wt = ttnn.from_torch(
        w,
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=wmem,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )
    cores = banks * readers
    # input width-sharded over `cores` cores
    kt = K // 32
    while kt % cores:
        cores -= 1
    core_grid = ttnn.num_cores_to_corerangeset(cores, grid, row_wise=True)
    xmem = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(core_grid, [M, K // cores], ttnn.ShardOrientation.ROW_MAJOR),
    )
    x = ttnn.from_torch(
        torch.randn(1, 1, M, K),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=xmem,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )
    pc = (
        ttnn.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig(
            in0_block_w=K // 32 // cores,
            per_core_M=M // 32,
            per_core_N=Np // 32 // (banks * readers),
            num_workers_per_dram_bank=readers,
        )
        if readers > 1
        else ttnn.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig(
            in0_block_w=K // 32 // cores, per_core_M=M // 32, per_core_N=Np // 32 // banks
        )
    )
    cc = ttnn.init_device_compute_kernel_config(
        mesh.arch(), math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=False, packer_l1_acc=True
    )
    fn = lambda: ttnn.matmul(
        x, wt, program_config=pc, memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG, compute_kernel_config=cc
    )
    try:
        dt = timed_trace(mesh, fn)
    except Exception as e:  # noqa
        return None, str(e)[:200]
    nbytes = K * Np * (1088 / 1024 if dtype == ttnn.bfloat8_b else 576 / 1024)
    return dt, nbytes / dt / 1e9


def main():
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 2), l1_small_size=24576, trace_region_size=64 << 20)
    print("grid", mesh.compute_with_storage_grid_size(), "dram banks", mesh.dram_grid_size())
    for K, N, name in [
        (3840, 4096, "qkv_s"),
        (2048, 3840, "o_s"),
        (3840, 15360, "gate_up"),
        (7680, 3840, "down"),
        (3840, 131072 // 4, "head/4"),
    ]:
        for dt_ in (ttnn.bfloat8_b, ttnn.bfloat4_b):
            for M in (32,):
                t, bw = dram_sharded_mm(mesh, K, N, dt_, M=M)
                print(
                    f"mm {name:8s} K={K} N={N} {str(dt_):12s} M={M}: "
                    + (f"{t*1e6:8.1f} us  {bw:6.1f} GB/s" if t else f"FAIL {bw}"),
                    flush=True,
                )
    # tiny op gap
    a = ttnn.from_torch(
        torch.randn(1, 1, 32, 32),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.L1_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )
    t = timed_trace(mesh, lambda: ttnn.add(a, a), iters=200)
    print(f"tiny add program: {t*1e6:.2f} us per op", flush=True)
    # all-reduce latency
    for width in (3840,):
        x = ttnn.from_torch(
            torch.randn(1, 1, 32, width),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=ttnn.L1_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        try:
            t = timed_trace(mesh, lambda: ttnn.all_reduce(x, num_links=1, topology=ttnn.Topology.Linear), iters=50)
            print(f"ttnn.all_reduce [32,{width}] bf16: {t*1e6:.1f} us", flush=True)
        except Exception as e:  # noqa
            print("all_reduce failed:", str(e)[:300])
    ttnn.close_mesh_device(mesh)
    ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


if __name__ == "__main__":
    main()
