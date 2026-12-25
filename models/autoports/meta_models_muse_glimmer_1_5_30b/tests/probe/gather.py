"""Time of one all-gather of the hidden activations among the 26 stream cores, by scheme (kernels/probe/gather.cpp)."""
import torch, ttnn
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.placement import place
CC = ttnn.CoreCoord; crs = lambda cs: ttnn.CoreRangeSet([ttnn.CoreRange(CC(*c), CC(*c)) for c in cs])
KD = "models/autoports/meta_models_muse_glimmer_1_5_30b/tt/kernels/probe/gather.cpp"
IT = 50; m = ttnn.open_device(device_id=0, l1_small_size=0)
p = place(); st = [p["streams"][s] for s in range(26)]; allc = [(x, y) for x in range(11) for y in range(10)]
v = lambda c: m.worker_core_from_logical_core(CC(*c))
WORDS = (1024 + 26 * 8192) // 4
mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, ttnn.ShardSpec(crs(allc), [1, WORDS], ttnn.ShardOrientation.ROW_MAJOR))
order = [(int(c.x), int(c.y)) for c in ttnn.corerange_to_cores(crs(allc), None, True)]


def run(mode, noc, ln, grp=1, cols=((5, 0), (6, 0)), label=""):
    init = torch.zeros(110, WORDS, dtype=torch.int32)
    for s, c in enumerate(st): init[order.index(c), 256 + s * ln // 4 : 256 + (s + 1) * ln // 4] = torch.arange(ln // 4, dtype=torch.int32) + 100000 * (s + 1)
    t = ttnn.from_torch(init, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=m, memory_config=mc)
    want = init[:, 256 : 256 + 26 * ln // 4].sum(0)
    rects = []
    for a, b in p["strips"] + [((0, 0), (9, 9))]:
        lo, hi = v(a), v(b); f = (hi, lo) if noc == 1 else (lo, hi)
        rects += [f[0].x, f[0].y, f[1].x, f[1].y]
    rt = ttnn.RuntimeArgs(); cores = st + list(cols)
    for i, c in enumerate(cores):
        strip = 0 if c[0] <= 2 else 1 if 7 <= c[0] <= 9 else 2
        rt[c[0]][c[1]] = [t.buffer_address(), ln, i, strip] + rects + [q for k in cols for q in (v(k).x, v(k).y)] + [99]
    k = ttnn.KernelDescriptor(kernel_source=KD, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs(cores), compile_time_args=[mode, IT, grp], runtime_args=rt,
                              config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=(ttnn.NOC.RISCV_0_default, ttnn.NOC.RISCV_1_default)[noc]))
    ttnn.generic_op([t, t], ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[])); ttnn.synchronize_device(m)
    o = ttnn.to_torch(t).to(torch.int64).reshape(110, WORDS); ix = [order.index(c) for c in st]
    us = o[ix, 160].float() / IT / 1350; bad = int((o[ix, 256 : 256 + 26 * ln // 4] != want.to(torch.int64)).sum())
    print(f"GATHER mode {mode} noc{noc} slice {ln:5d} B group {grp:2d} {label:18s}: {us.max():6.2f} us  wrong words {bad}", flush=True)
    ttnn.deallocate(t)


try:
    for ln in (8192, 512):
        run(0, 1, ln); run(1, 1, ln)
        for mode in (2, 3, 4):
            for grp in (1, 2, 7, 26): 
                if grp * ln <= 16384 or grp in (7, 26): run(mode, 1, ln, grp)
    run(2, 1, 8192, 2, ((5, 5), (6, 5)), "collector (5,5)"); run(3, 1, 8192, 2, ((3, 9), (10, 9)), "coll. (3,9)(10,9)"); run(4, 1, 8192, 2, ((10, 9), (6, 0)), "collector (10,9)")
finally:
    ttnn.close_device(m)
