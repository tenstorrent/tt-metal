"""gap between consecutive generic_op programs in a trace; launch cost. python e_gap.py [ring growth in KB]"""
import sys
from models.autoports.tencent_hy4_1_flash.tools.probes.common import *

grow = int(sys.argv[1]) if len(sys.argv) > 1 else 0
NP = 8
kw = {}
if grow:
    kw["worker_l1_size"] = 1572864 - 112640 - grow * 1024  # the ring grows by what the worker L1 loses (a_info.py: 1,460,224 B by default)
with mesh("FABRIC_1D_RING", trace=20 << 20, **kw) as m:
    print("grow", grow, "L1 per core", ttnn.get_memory_view(m, ttnn.BufferType.L1).total_bytes_per_bank)
    grid = [(x, y) for y in range(10) for x in range(11)]
    t = l1(m, grid, 256)
    a = t.buffer_address()

    def prog(i, kb, groups, nargs, dur, ncb):
        """kb = (DM KB per RISC, TRISC KB each); `groups` column groups with their own binaries"""
        ks = []
        for g in range(groups):
            cs = [c for c in grid if c[0] % groups == g]
            pad = lambda k: f'"{int(k * 512)}"'  # one nop = 4 bytes, so a kernel has 2 x the KB given here (labels show the real size)
            for risc in (0, 1):
                ar = {c: [a + 4 * (64 * risc + 2 * i), int(dur * 1350)] + [7] * nargs for c in cs}
                ks.append(kernel("e_spin.cpp", cs, ar, [i, g], risc=risc, defines=[("PAD", pad(kb[0]))]))
            if kb[1]:
                ra = ttnn.RuntimeArgs()
                for x, y in cs:
                    ra[x][y] = [i] + [7] * nargs
                ks.append(ttnn.KernelDescriptor(kernel_source=open(f"{HERE}/kernels/e_compute.cpp").read(), source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                                                core_ranges=crs(cs), compile_time_args=[i, g], runtime_args=ra, defines=[("PAD", pad(kb[1]))], config=ttnn.ComputeConfigDescriptor()))
        cbs = [ttnn.CBDescriptor(total_size=2048, core_ranges=crs(grid), format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=j, data_format=ttnn.bfloat16, page_size=2048)]) for j in range(ncb)]
        return ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs)

    for label, kb, groups, nargs, ncb in (("small: 2 DM kernels, 2 args", (0.1, 0), 1, 0, 0), ("5 kernels x 8.6 KB = 43 KB per core", (4, 4), 1, 20, 8),
                                          ("5 kernels x 16.7 KB = 84 KB, 60 args", (8, 8), 1, 60, 16), ("same, 4 core groups, own binaries", (8, 8), 4, 60, 16)):
        for dur in (20, 100):
            try:
                ds = []
                for i in range(NP):
                    d = ttnn.MeshProgramDescriptor()
                    p = prog(i, kb, groups, nargs, dur, ncb)
                    d[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(0, 0), ttnn.MeshCoordinate(0, 3))] = p
                    ds.append(d)
                    ttnn.generic_op([t, t], d)
                tid = ttnn.begin_trace_capture(m, cq_id=0)
                for d in ds:
                    ttnn.generic_op([t, t], d)
                ttnn.end_trace_capture(m, tid, cq_id=0)
                h = []
                for _ in range(20):
                    h0 = time.time()
                    ttnn.execute_trace(m, tid, cq_id=0, blocking=True)
                    h.append(time.time() - h0)
                out = []
                for w in read(t):
                    w = w.reshape(len(grid), -1)
                    s = torch.minimum(w[:, 0:16:2], w[:, 64:80:2]); e = torch.maximum(w[:, 1:16:2], w[:, 65:80:2])
                    gap = (s.min(0).values[1:] - e.max(0).values[:-1]) / 1350
                    g2 = (s.max(0).values[1:] - e.max(0).values[:-1]) / 1350
                    out.append((round(float(gap.median()), 2), round(float(gap.max()), 2), round(float(g2.median()), 2), round(float(g2.max()), 2)))
                sizes = ""
                print(f"{label:38s} body {dur:3d} us: last end -> first start (median, max), -> last start (median, max) us, per chip {out}; trace of {NP}: {min(h) * 1e6:.0f} us host", flush=True)
                ttnn.release_trace(m, tid)
            except Exception as ex:
                print(label, dur, "FAILED", str(ex)[:300], flush=True)
