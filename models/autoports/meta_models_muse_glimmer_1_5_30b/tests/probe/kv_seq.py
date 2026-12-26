"""GB/s of the 64 SDPA cores reading the KV blocks of 16 users as the decode program does in a full-attention layer
(tt/kernels/probe/kv_seq.cpp), by bank order, NoC choice, window and packet size. No compute, no weights, no ring space to wait for."""
import torch, ttnn
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.placement import place
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.decode import HUBS, PREP, crs
KD = "models/autoports/meta_models_muse_glimmer_1_5_30b/tt/kernels/probe/kv_seq.cpp"
KVB, ROWS, RING, USERS, BLOCKS = 34816, 512, 5, 16, 32

if __name__ == "__main__":
    m = ttnn.open_device(device_id=0, l1_small_size=0)
    cores = [c for c in place()["free"] if c not in HUBS + PREP][:64]
    sh = lambda w: ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, ttnn.ShardSpec(crs(cores), [1, w], ttnn.ShardOrientation.ROW_MAJOR))  # noqa: E731
    z = lambda w: ttnn.from_torch(torch.zeros(64, w, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=m, memory_config=sh(w))  # noqa: E731
    res, buf = z(16), z(RING * KVB // 4)
    dram = ttnn.from_torch(torch.zeros(1, 1, 8 * ROWS, KVB // 4, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=m, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def run(table, noc, win, burst=16384, cap1=16):
        rt = ttnn.RuntimeArgs()
        for i, c in enumerate(cores):
            rt[c[0]][c[1]] = [i, dram.buffer_address(), buf.buffer_address(), res.buffer_address()]
        k = ttnn.KernelDescriptor(kernel_source=KD, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs(cores),
                                  compile_time_args=[USERS, BLOCKS, table, noc, win, burst, ROWS, RING, cap1], runtime_args=rt,
                                  config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.RISCV_0_default))
        ttnn.generic_op([dram, res, buf], ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[])); ttnn.synchronize_device(m)
        d = ttnn.to_torch(res).reshape(64, 16).to(torch.int64) & 0xFFFFFFFF
        t0 = d[:, 0].min(); each = (d[:, 1] - t0).double() / 1350; packets = USERS * BLOCKS * -(-KVB // burst)
        user = " ".join(f"{(d[:, 4 + u] - t0).min().item() / 1350:.0f}-{(d[:, 4 + u] - t0).max().item() / 1350:.0f}" for u in (0, 3, 7))
        n = 64 * USERS * BLOCKS * KVB
        print(f"KVSEQ banks {('j % 8', 'random', 'next')[table]:7s} noc {('0', '1', 'by block', 'by packet', 'free')[noc]:9s} window {win:2d} burst {burst} cap {cap1}: "
              f"{n / each.max().item() / 1e3:6.1f} GB/s, mean core {n / each.mean().item() / 1e3:6.1f}; cores done {each.min():.0f}-{each.max():.0f} us; users 0, 3, 7 {user}; NoC1 share {d[:, 2].double().mean() / packets:.2f}", flush=True)

    try:
        for table in (0, 1, 2):
            for noc, win in ((0, 4), (2, 4), (3, 4), (4, 4), (4, 8), (4, 12)):
                run(table, noc, win)
        for table in (0, 1):
            run(table, 2, 8); run(table, 4, 6, 11648); run(table, 4, 9, 11648); run(table, 4, 8, 8704); run(table, 4, 8, 16384, 2); run(table, 4, 8, 16384, 1)
    finally:
        ttnn.close_device(m)
