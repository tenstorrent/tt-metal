"""b_dram's best placements with a data check and host-side timing. python b_check.py"""
import time
from models.autoports.tencent_hy4_1_flash.tools.probes.common import *
from models.autoports.tencent_hy4_1_flash.tools.probes.b_dram import place

P, PB, REPS = 16384, 1024, 40  # page bytes, pages per bank (16 MB), passes
with mesh() as m:
    x = (torch.arange(PB * P // 4, dtype=torch.int32).reshape(PB, 1, P // 4).expand(PB, 8, P // 4).reshape(1, 1, PB * 8, P // 4)).contiguous()
    t = ttnn.from_torch(x, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=m, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(m))
    slots = 4
    for n0, n1, side in ((1, 0, "wrap"), (2, 2, "wrap"), (2, 2, "same"), (3, 1, "same"), (2, 1, "same"), (4, 0, "wrap")):
        pl = place(n0, n1, side)
        k = n0 + n1
        nb = PB // k // slots * slots
        cores = [p[0] for p in pl]
        s = l1(m, cores, (slots * P + 256) // 4)
        a = s.buffer_address()
        args = {0: {}, 1: {}}
        for c, b, i, n in pl:
            args[n][c] = [a + slots * P, b, t.buffer_address() + i * nb * P, nb, a, i & 3, i * nb * P // 4, REPS]
        ks = [kernel("b_check.cpp", list(args[n]), args[n], [P, slots], risc=1 if n == 0 else 0, noc_id=n) for n in (0, 1) if args[n]]
        bld = lambda r, c: ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=[])
        run(m, bld, [t, s]); ttnn.synchronize_device(m)
        h0 = time.time(); run(m, bld, [t, s]); ttnn.synchronize_device(m); h1 = time.time() - h0
        h0 = time.time(); run(m, bld, [t, s]); ttnn.synchronize_device(m); h1 = min(h1, time.time() - h0)
        tot = len(pl) * nb * P * REPS
        res = [w.reshape(len(cores), -1)[:, slots * P // 4:] for w in read(s)]
        r = [tot / ((int(w[:, 1].max()) - int(w[:, 0].min())) / 1.35) for w in res]
        print(f"noc0 {n0} noc1 {n1} {side}: device clock {[round(v) for v in r]} GB/s, host clock {tot / h1 / 1e9:.0f} GB/s ({h1 * 1e3:.1f} ms), bad words {[int(w[:, 2].sum()) for w in res]}", flush=True)
        ttnn.deallocate(s)
