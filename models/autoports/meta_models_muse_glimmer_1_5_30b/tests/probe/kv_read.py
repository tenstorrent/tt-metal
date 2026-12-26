"""GB/s of 64 SDPA cores reading KV blocks from the 8 banks: bank pattern, window, burst, NoC, both RISCs at once."""
import torch, ttnn
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.placement import place, BANK_ROW
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.decode import HUBS, PREP, crs
m = ttnn.open_device(device_id=0, l1_small_size=0); CC = ttnn.CoreCoord
KD = "models/autoports/meta_models_muse_glimmer_1_5_30b/tt/kernels/probe/kv_rd.cpp"
free = [c for c in place()["free"] if c not in HUBS + PREP][:64]; order = [(c.x, c.y) for c in ttnn.corerange_to_cores(crs(free), None, True)]
sh = lambda w: ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, ttnn.ShardSpec(crs(free), [1, w], ttnn.ShardOrientation.ROW_MAJOR))
z = lambda w: ttnn.from_torch(torch.zeros(64, w, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=m, memory_config=sh(w))
res, buf = z(16), z(2 * 34816 // 4)
ROWS = 512
dram = ttnn.from_torch(torch.zeros(1, 1, 8 * ROWS, 34816 // 4, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=m, memory_config=ttnn.DRAM_MEMORY_CONFIG)
def run(label, mode, win, burst, nocs, vcs=4, n=64):
    ks = []
    for r in nocs:
        rt = ttnn.RuntimeArgs()
        for i, c in enumerate(free):
            home = min(range(8), key=lambda b: (abs(BANK_ROW[b] - c[1]), (b < 4) != (c[0] < 5)))
            rt[c[0]][c[1]] = [i, dram.buffer_address(), buf.buffer_address() + r * 34816, res.buffer_address() + 16 * r, i % vcs, home]
        cfg = ttnn.DataMovementConfigDescriptor(processor=(ttnn.DataMovementProcessor.RISCV_0, ttnn.DataMovementProcessor.RISCV_1)[r], noc=(ttnn.NOC.RISCV_0_default, ttnn.NOC.RISCV_1_default)[r])
        ks.append(ttnn.KernelDescriptor(kernel_source=KD, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs(free),
                                        compile_time_args=[n // len(nocs), mode, win, burst, 1, ROWS], runtime_args=rt, config=cfg))
    ttnn.generic_op([dram, res, buf], ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=[])); ttnn.synchronize_device(m)
    d = ttnn.to_torch(res).reshape(64, 4, 4)[:, list(nocs), :2].to(torch.int64) & 0xFFFFFFFF
    t = (d[..., 1].max() - d[..., 0].min()).item() / 1.35e9; each = (d[..., 1] - d[..., 0]).double() / 1350
    print(f"KVRD {label:34s} mode {mode} window {win} burst {burst} nocs {nocs} vcs {vcs}: {64*n*34816/t/1e9:6.1f} GB/s, core us {each.min():.0f}-{each.max():.0f}", flush=True)
try:
    for mode, l in enumerate(("same bank", "next bank each block", "random", "bank of its row")):
        run(l, mode, 4, 16384, (0,))
    for win in (2, 3, 8): run("random", 2, win, 16384, (0,))
    for win in (4, 8): run("random, 8K", 2, win, 8192, (0,))
    for vc in (1, 2): run("random", 2, 4, 16384, (0,), vc)
    for mode in range(4): run("NoC1", mode, 4, 16384, (1,))
    for mode in range(4): run("both NoCs", mode, 2, 16384, (0, 1))
    run("both NoCs", 2, 4, 16384, (0, 1)); run("both NoCs", 2, 1, 16384, (0, 1))
finally:
    ttnn.close_device(m)
