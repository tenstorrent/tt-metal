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

    def adj(mult):
        cs, seen = [], set()
        for k in range(mult):
            for c in opt0:
                for dy in range(g.y):
                    y = (c.y + k + dy) % g.y
                    if (c.x, y) not in seen:
                        seen.add((c.x, y))
                        cs.append(ttnn.CoreCoord(c.x, y))
                        break
        return cs

    for mult in (1, 2, 3, 4, 6, 8):
        cs = adj(mult)
        for CH, RING in ((16384, 32768), (16384, 65536), (16384, 131072), (8192, 32768), (8192, 65536), (4096, 32768)):
            dt, bw = run(dev, cs, (total // len(cs)) // 16384 * 16384, buf, 0, CH=CH, RING=RING)
            print(f"bank-adjacent x{mult} readers={len(cs)} CH={CH} inflight={RING//CH} {bw:6.1f} GB/s", flush=True)
    for mult in (1, 2, 4):
        cs = adj(mult)
        dt, bw = run(dev, cs, (total // len(cs)) // 16384 * 16384, buf, 1, CH=16384, RING=65536)
        print(f"NOC1 bank-adjacent x{mult} readers={len(cs)} {bw:6.1f} GB/s", flush=True)
    # program gap: tiny programs back to back
    cores = [ttnn.CoreCoord(0, 0)]
    dt, _ = run(dev, cores, 16384, buf, 0, reps=200)
    print(f"tiny program wall per launch (host enqueue, no trace): {dt*1e6:.1f} us")
    ttnn.close_device(dev)


main()
