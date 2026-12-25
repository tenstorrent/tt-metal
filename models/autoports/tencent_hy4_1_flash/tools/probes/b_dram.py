"""DRAM read rate of N readers (contiguous per-bank streams). python b_dram.py [set]"""
import sys
from models.autoports.tencent_hy4_1_flash.tools.probes.common import *

GB = 1e9
MB_PER_CORE = 8
W, E = 0, 6  # first logical columns east of the DRAM columns
# bank -> (NOC0 worker row, NOC1 worker row): a_info.py
R0 = [9, 0, 7, 3, 9, 1, 6, 4]
R1 = [0, 8, 2, 5, 0, 8, 2, 5]


def near(bank, noc_id, k, used, side):
    """k free cores for `bank`: along the row from the DRAM column in the data's direction, then neighbour rows"""
    west = bank < 4
    row = (R0 if noc_id == 0 else R1)[bank]
    cols = (list(range(0, 6)) if west else list(range(6, 11)))
    if noc_id == 1 and side == "wrap":  # NOC1 data leaves the DRAM column towards -x: the last columns of the other half
        cols = list(range(10, 5, -1)) if west else list(range(5, -1, -1))
    out = []
    dy = [0, 1, -1, 2, -2, 3, -3, 4, -4] if noc_id == 0 else [0, -1, 1, -2, 2, -3, 3, -4, 4]
    cand = sorted(((abs(d) * 1.0 + 1.01 * i, (c, row + d)) for d in dy for i, c in enumerate(cols) if 0 <= row + d < 10), key=lambda v: v[0])
    for _, c in cand:
        if c not in used and len(out) < k:
            used.add(c); out.append(c)
    return out


def place(n0, n1, side="wrap"):
    """[(core, bank, idx, noc)]: n0 readers per bank on NOC0, n1 on NOC1"""
    used, out = set(), []
    for i in range(max(n0, n1)):
        for b in range(8):
            if i < n0:
                out += [(near(b, 0, 1, used, side)[0], b, 0)]
            if i < n1:
                out += [(near(b, 1, 1, used, side)[0], b, 1)]
    idx = {}
    r = []
    for c, b, n in out:
        r.append((c, b, idx.setdefault(b, 0), n)); idx[b] += 1
    return r


def bench(m, t, pl, burst, slots, vcf=lambda b, i: (i & 3), weights=None, label=""):
    ring = slots * burst
    cores = [p[0] for p in pl]
    s = l1(m, cores, (ring + 256) // 4)
    a = s.buffer_address()
    per = MB_PER_CORE << 20
    args = {0: {}, 1: {}}
    tot = 0
    nb = {}
    for c, b, i, n in pl:
        size = int(per * (weights[n] if weights else 1)) // burst * burst
        args[n][c] = [a + ring, b, t.buffer_address() + nb.get(b, 0), size // burst, a, vcf(b, i), 0]
        nb[b] = nb.get(b, 0) + size
        tot += size
    ks = [kernel("b_read.cpp", list(args[n]), args[n], [burst, slots], risc=1 if n == 0 else 0, noc_id=n) for n in (0, 1) if args[n]]
    with Clock() as ck:
        for _ in range(3):
            run(m, lambda r, c: ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=[]), [t, s])
        ttnn.synchronize_device(m)
    out = []
    fin = []
    for w in read(s):
        w = w.reshape(len(cores), -1)[:, ring // 4:]
        t0, t1 = w[:, 0].min(), w[:, 1].max()
        out.append(tot / ((int(t1) - int(t0)) / 1.35))
        d = (w[:, 1] - t0).float() / 1.35e3
        fin = [round(float(d[[j for j, p in enumerate(pl) if p[3] == n]].mean()), 1) if any(p[3] == n for p in pl) else 0 for n in (0, 1)]
    print(f"{label:34s} readers {len(pl):3d} burst {burst:5d} slots {slots:2d} -> GB/s per chip {[round(v) for v in out]}  mean finish us noc0/1 {fin}  clk {ck.summary()[0]}", flush=True)
    ttnn.deallocate(s)
    return min(out)


if __name__ == "__main__":
    with mesh() as m:
        P = 16384
        t = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 8 * (64 << 20) // P, P // 4]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, m, ttnn.DRAM_MEMORY_CONFIG)
        which = sys.argv[1] if len(sys.argv) > 1 else "1"
        if which == "1":
            for (n0, n1) in ((1, 0), (0, 1), (2, 0), (0, 2), (1, 1), (4, 0), (0, 4), (2, 2), (1, 3), (3, 1), (3, 0), (0, 3), (1, 2), (2, 1)):
                for side in (("wrap", "same") if n1 else ("wrap",)):
                    bench(m, t, place(n0, n1, side), 16384, 4, label=f"noc0 {n0} noc1 {n1} {side}")
            for sl in (2, 3, 6, 8, 12):
                bench(m, t, place(2, 2), 16384, sl, label="noc0 2 noc1 2 wrap")
            for bu in (4096, 8192):
                bench(m, t, place(2, 2), bu, 8, label="noc0 2 noc1 2 wrap")
