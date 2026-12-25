"""Is the probe's rate real? A known pattern in DRAM, read by the same kernel: the last window must hold exactly the
last bursts, and the time must scale with the bytes."""
import sys; exec(open("models/autoports/meta_models_muse_glimmer_1_5_30b/tests/probe/dram.py").read().split('if __name__')[0])
BURST, N = 16384, 1024
# 8 banks x 16 MB, width-sharded over the banks, page = one 16 KB burst, value = global word index
words = N * BURST // 4
dram = ttnn.CoreRangeSet([ttnn.CoreRange(CC(0, 0), CC(7, 0))])
x = torch.arange(8 * words, dtype=torch.int64).remainder(2**31 - 1).to(torch.int32).reshape(8, N, BURST // 4)
x = x.permute(1, 0, 2).reshape(1, 1, N, 8 * BURST // 4)
t = ttnn.from_torch(x, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=m, mesh_mapper=ttnn.ReplicateTensorToMesh(m),
    memory_config=ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM, ttnn.ShardSpec(dram, [N, BURST // 4], ttnn.ShardOrientation.ROW_MAJOR)))
A = t.buffer_address(); print("addr", hex(A))
src = open(KD).read()
def go(n, w=4):
    global BASE
    BASE = A
    # one stream per bank: `run` offsets stream i by i * 16 MB, so undo it with a per-stream base
    mpd = ttnn.MeshProgramDescriptor()
    for chip in range(4):
        rt = ttnn.RuntimeArgs(); st = near(chip, 0, 1)
        for c, _, b, p, vc in st: rt[c[0]][c[1]] = [0, b, A, n, BURST, w, W, vc, R]
        k = ttnn.KernelDescriptor(kernel_source=KD, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs([s[0] for s in st]), compile_time_args=[], runtime_args=rt, config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.RISCV_0_default))
        mc = ttnn.MeshCoordinate(0, chip); mpd[ttnn.MeshCoordinateRange(mc, mc)] = ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[])
    ttnn.generic_op([t, res, win], mpd); ttnn.synchronize_device(m)
    bad, rates = 0, []
    for chip, (tr, tw) in enumerate(zip(ttnn.get_device_tensors(res), ttnn.get_device_tensors(win))):
        d = ttnn.to_torch(tr).to(torch.int64).reshape(110, 16) & 0xFFFFFFFF; ww = ttnn.to_torch(tw).to(torch.int64).reshape(110, -1)
        ts = []
        for c, _, b, p, vc in near(chip, 0, 1):
            i = allc.index(c); ts.append((int(d[i, 0]), int(d[i, 1])))
            for k in range(n - w, n):
                exp = torch.arange((b * N + k) * BURST // 4, (b * N + k + 1) * BURST // 4).remainder(2**31 - 1)
                bad += int((ww[i, (k % w) * BURST // 4 : (k % w + 1) * BURST // 4] != exp).sum())
        rates.append(round(8 * n * BURST / (max(b for a, b in ts) - min(a for a, b in ts)) * 1.35, 1))
    print(f"n={n:5d} bytes/bank {n*BURST/1e6:.1f} MB  GB/s {rates}  wrong words in the last windows: {bad}", flush=True)
for n in (64, 256, 512, 1024): go(n)
ttnn.close_mesh_device(m)
