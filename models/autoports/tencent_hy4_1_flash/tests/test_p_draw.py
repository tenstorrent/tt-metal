"""How often an atomic add hands back a wrong number, in the traffic of the experts stage (tt/kernels/p_x_draw.cpp).

  python tests/test_p_draw.py [runs]      (tools/djob.sh)

78 workers draw from one counter for tasks on NoC 0 and, 32 at a time, from a counter on each of the 32 reader cores for rows on
NoC 1. Right is: every counter handed out 0 .. n - 1, each once. Cases: the task counter on worker 0, which draws too, and on reader 0,
which does not. Blackhole can send back a wrong number while an atomic of the counter's own core has its answer outstanding on the same
NoC (tt-isa-documentation, WormholeB0/NoC/Atomics.md, "a response can carry the wrong Result")."""
import sys, time
import numpy as np, ttnn
from models.autoports.tencent_hy4_1_flash.tools.probes.common import crs, mesh
from models.autoports.tencent_hy4_1_flash.tt.cores import w_cores
from models.autoports.tencent_hy4_1_flash.tt.prefill.device import GRID, Stage, dm, kernel

SIZE, TASKS, ROWS = 0x90000, 6000, 500


def wrong(v):
    """numbers handed out twice or more often, or out of range: how many of the answers v are not one of 0 .. n - 1 for the first time"""
    return len(v) - len(np.unique(v[v < len(v)]))


def main(runs):
    bad = 0
    with mesh("FABRIC_1D_RING", trace=1_000_000) as m:
        st, zero = Stage(m, SIZE), np.zeros((4, 110, SIZE // 4), np.uint32)
        st.write(zero)
        xy = lambda c: (lambda v: int(v.x) | int(v.y) << 8)(m.worker_core_from_logical_core(ttnn.CoreCoord(*c)))
        readers = [c for b in w_cores() for c, _ in b]
        workers = [c for c in GRID if c not in readers]
        ix, rx, B = [GRID.index(c) for c in workers], [xy(c) for c in readers], st.l1.buffer_address()
        for name, at in (("worker 0, which draws too", workers[0]), ("reader 0, which does not", readers[0])):
            ks = [kernel("p_x_draw.cpp", crs(workers), dm(1, 0), {}, [B, TASKS, xy(at)], [("TASKS", 1)]),
                  kernel("p_x_draw.cpp", crs(workers), dm(0, 1), {}, [B, ROWS, *rx], [("ROWS", 1)])]  # fmt: skip
            prog, t, r, n, k, t0, shown = ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=[]), 0, 0, 0, 0, time.time(), []
            for _ in range(runs):
                st.fill(zero)
                ttnn.generic_op([st.l1, st.l1], prog)
                x = st.read()[:, ix]
                a, b = x[:, :, 0x10000 // 4 :][:, :, :TASKS], x[:, :, 0x20000 // 4 :][:, :, : 32 * ROWS].reshape(4, len(ix), ROWS, 32)
                n, k = n + a.size, k + b.size
                for h in range(4):
                    w = wrong(a[h].ravel())
                    t += w
                    r += sum(wrong(b[h, :, :, d].ravel()) for d in range(32))
                    if w and len(shown) < 3:
                        v, c = np.unique(a[h], return_counts=True)
                        shown.append((h, v[c > 1][:4].tolist(), v[v >= a[h].size][:4].tolist()))
            print(f"RES task counter on {name}: {t} wrong of {n} task numbers, {r} wrong of {k} row numbers, {time.time() - t0:.0f} s; chip, given twice, out of range: {shown}", flush=True)
        bad = t + r
    print("RES", "FAIL" if bad else "PASS", "(the second case)")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 20)
