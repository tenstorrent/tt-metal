# DRAM read-rate probe on one Blackhole chip: rate by reader count, NOC, chunk size; program gap.
import time

import torch

import ttnn

K = __file__.replace("dram_probe.py", "dram_read_kernel.cpp")


def run(dev, cores, nbytes_per_core, buf, noc, CH=16384, RING=131072, iters=1, reps=10):
    nb = 8
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
    rt = ttnn.RuntimeArgs()
    for i, c in enumerate(cores):
        bank = i % nb
        slot = i // nb
        rt[c.x][c.y] = [bank, buf.buffer_address() + slot * nbytes_per_core, nbytes_per_core, iters]
    kd = ttnn.KernelDescriptor(
        kernel_source=K,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs,
        compile_time_args=[CH, RING],
        runtime_args=rt,
        config=ttnn.DataMovementConfigDescriptor(
            processor=ttnn.DataMovementProcessor.RISCV_1 if noc == 0 else ttnn.DataMovementProcessor.RISCV_0,
            noc=ttnn.NOC.NOC_0 if noc == 0 else ttnn.NOC.NOC_1,
        ),
    )
    cb = ttnn.CBDescriptor(
        total_size=RING,
        core_ranges=crs,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=RING)],
    )
    pd = ttnn.ProgramDescriptor(kernels=[kd], cbs=[cb], semaphores=[])
    ttnn.generic_op([buf, buf], pd)
    ttnn.synchronize_device(dev)
    t = time.perf_counter()
    for _ in range(reps):
        ttnn.generic_op([buf, buf], pd)
    ttnn.synchronize_device(dev)
    dt = (time.perf_counter() - t) / reps
    return dt, len(cores) * nbytes_per_core * iters / dt / 1e9


def main():
    dev = ttnn.open_device(device_id=0)
    g = dev.compute_with_storage_grid_size()
    print("grid", g.x, g.y, "dram banks", dev.dram_grid_size().x, flush=True)
    opt0 = dev.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0)
    print("optimal bank workers NOC0", [(c.x, c.y) for c in opt0])
    per_bank = 1 << 30  # 1 GiB per bank
    t = torch.zeros(1, 1, 8 * 32, per_bank // (8 * 32 * 2) // 1 * 1, dtype=torch.bfloat16) if False else None
    shard_w = per_bank // 2 // 32
    mc = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.DRAM,
        ttnn.ShardSpec(
            ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 0))]),
            [32, shard_w],
            ttnn.ShardOrientation.ROW_MAJOR,
        ),
    )
    buf = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, 32, shard_w * 8]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, dev, mc
    )
    allc = [ttnn.CoreCoord(x, y) for y in range(g.y) for x in range(g.x)]
    total = 512 << 20  # bytes read per run
    for noc in (0, 1):
        for n in (8, 16, 24, 32, 40, 48, 64, 96, len(allc)):
            # spread readers over the grid: column-major interleave
            step = max(1, len(allc) // n)
            cores = allc[::step][:n]
            per = (total // n) // 16384 * 16384
            dt, bw = run(dev, cores, per, buf, noc)
            print(f"noc{noc} readers={n:3d} {dt*1e3:7.3f} ms {bw:6.1f} GB/s", flush=True)
    for ring in (32768, 65536, 262144):
        cores = allc[:: max(1, len(allc) // 32)][:32]
        dt, bw = run(dev, cores, (total // 32) // 16384 * 16384, buf, 0, RING=ring)
        print(f"ring {ring} readers=32 {bw:6.1f} GB/s")
    cores = list(opt0)
    for mult in (1, 2, 3, 4):
        cs = []
        for k in range(mult):
            for c in opt0:
                cs.append(ttnn.CoreCoord(c.x, (c.y + k) % g.y))
        dt, bw = run(dev, cs, (total // len(cs)) // 16384 * 16384, buf, 0)
        print(f"bank-adjacent x{mult} readers={len(cs)} {bw:6.1f} GB/s")
    # program gap: tiny programs back to back
    cores = [ttnn.CoreCoord(0, 0)]
    dt, _ = run(dev, cores, 16384, buf, 0, reps=200)
    print(f"tiny program wall per launch (host enqueue, no trace): {dt*1e6:.1f} us")
    ttnn.close_device(dev)


main()
