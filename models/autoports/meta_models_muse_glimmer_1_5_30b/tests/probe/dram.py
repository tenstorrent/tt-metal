"""DRAM stream rate by reader placement / NoC / port (chip 0..3, one program per run on a unit mesh view)."""
import sys, torch, ttnn, itertools
KD = "models/autoports/meta_models_muse_glimmer_1_5_30b/tt/kernels/probe/dram_rd.cpp"
m = ttnn.open_mesh_device(ttnn.MeshShape(1, 4), l1_small_size=0, trace_region_size=0)
CC = ttnn.CoreCoord
crs = lambda cs: ttnn.CoreRangeSet([ttnn.CoreRange(CC(*c), CC(*c)) for c in cs])
allc = [(x, y) for x in range(11) for y in range(10)]
def l1buf(words, cores):
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, ttnn.ShardSpec(crs(cores), [1, words], ttnn.ShardOrientation.ROW_MAJOR))
    return ttnn.from_torch(torch.zeros(len(cores), words, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=m, memory_config=mc, mesh_mapper=ttnn.ReplicateTensorToMesh(m))
res = l1buf(16, allc); win = l1buf(65536, allc)  # 256 KB window
R, W = res.buffer_address(), win.buffer_address()
BASE = 64 * 1024 * 1024
opt = [m.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0, ttnn.MeshCoordinate(0, c)) for c in range(4)]
def port_xy(bank, port): return (17 + bank // 4) | ((12 + (bank % 4) * 3 + port) << 8)
def run(streams_of, n=512, burst=16384, w=4, label=""):
    """streams_of(chip) -> [(core, noc, bank, port|None, vc)]"""
    mpd = ttnn.MeshProgramDescriptor(); info = {}
    for chip in range(4):
        st = streams_of(chip); info[chip] = st; ks = []
        for noc in (0, 1):
            sel = [(i, s) for i, s in enumerate(st) if s[1] == noc]
            if not sel: continue
            rt = ttnn.RuntimeArgs(); cnt = {}
            for i, (c, _, b, p, vc) in sel:
                rt[c[0]][c[1]] = [0 if p is None else port_xy(b, p), b, BASE + i * 16 * 1024 * 1024, n, burst, w, W, vc, R + 64 * 0 + 0]
            cfg = ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.RISCV_0_default if noc == 0 else ttnn.NOC.RISCV_1_default)
            ks.append(ttnn.KernelDescriptor(kernel_source=KD, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs([s[0] for _, s in sel]), compile_time_args=[], runtime_args=rt, config=cfg))
        mc = ttnn.MeshCoordinate(0, chip)
        mpd[ttnn.MeshCoordinateRange(mc, mc)] = ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=[])
    ttnn.generic_op([res, win], mpd); ttnn.synchronize_device(m)
    out = []; xy = None
    for chip, t in enumerate(ttnn.get_device_tensors(res)):
        d = ttnn.to_torch(t).to(torch.int64).reshape(110, 16) & 0xFFFFFFFF
        rows = [d[allc.index(s[0])] for s in info[chip]]
        t0 = min(int(r[0]) for r in rows); t1 = [int(r[1]) for r in rows]
        tot = n * burst * len(rows)
        per = sorted(n * burst / (int(r[1]) - int(r[0])) * 1.35 for r in rows)
        out.append((tot / (max(t1) - t0) * 1.35, per[0], per[-1]))
        if chip == 0: xy = [(s[2], s[1], hex(int(r[2]))) for s, r in zip(info[0], rows)]
    print(f"{label:46s} n={len(info[0]):3d} " + " ".join(f"{a:6.1f}({lo:4.1f}-{hi:4.1f})" for a, lo, hi in out), flush=True)
    return xy
def near(chip, noc, per_bank, cols_off=0, taken=()):
    """per bank `per_bank` cores nearest in the NoC's data direction: base = optimal core of the bank"""
    o = opt[chip]; ex = int(o[4].x) if hasattr(o, '__getitem__') else None
    out = []; tk = set(taken)
    for k in range(per_bank):
        for b in range(8):
            c = o[b]; x0, y0 = int(c.x), int(c.y)
            best = None
            for x in range(11):
                for y in range(10):
                    if (x, y) in tk: continue
                    if noc == 0: dx = (x - x0) if x >= x0 else 50 + (x0 - x); dy = (y - y0) % 10
                    else: dx = (x0 - 1 - x) % 11; dy = (y0 - y) % 10
                    d = dx * 1.0 + dy * 1.0
                    if best is None or d < best[0]: best = (d, (x, y))
            tk.add(best[1]); out.append((best[1], noc, b, None, b & 3))
    return out
if __name__ == "__main__":
    xy = run(lambda c: near(c, 0, 1), label="noc0 1/bank"); print(xy)
    xy = run(lambda c: near(c, 1, 1), label="noc1 1/bank"); print(xy)
    for w in (2, 3, 4, 8): run(lambda c: near(c, 0, 3), w=w, label=f"noc0 3/bank w{w}")
    for w in (2, 4, 8): run(lambda c: near(c, 1, 3), w=w, label=f"noc1 3/bank w{w}")
    for a, b in ((1, 1), (2, 1), (1, 2), (2, 2), (3, 1), (1, 3)):
        for w in (2, 4):
            def f(c, a=a, b=b):
                s = near(c, 0, a); return s + near(c, 1, b, taken=[q[0] for q in s])
            run(f, w=w, label=f"noc0 {a} + noc1 {b} /bank w{w}")
    for pat in ((0, 1, 2),):
        run(lambda c: [(s[0], s[1], s[2], pat[i // 8], s[4]) for i, s in enumerate(near(c, 0, 3))], label="noc0 3/bank ports 0,1,2")
        run(lambda c: [(s[0], s[1], s[2], pat[i // 8], s[4]) for i, s in enumerate(near(c, 1, 3))], label="noc1 3/bank ports 0,1,2")
    for perm in itertools.permutations((0, 1, 2)):
        def g(c):
            s = near(c, 0, 1); s = s + near(c, 1, 2, taken=[q[0] for q in s])
            return [(q[0], q[1], q[2], perm[i // 8], q[4]) for i, q in enumerate(s)]
        run(g, label=f"noc0 1 + noc1 2, ports {perm}")
    ttnn.close_mesh_device(m)
