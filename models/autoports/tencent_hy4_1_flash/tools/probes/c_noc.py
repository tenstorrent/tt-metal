from models.autoports.tencent_hy4_1_flash.tools.probes.common import *
from models.autoports.tencent_hy4_1_flash.tools.probes.b_dram import place

ROUNDS = 64
MODES = dict(MCAST=0, UNICAST=1, GATHER=2, BARRIER=3, PINGPONG=4, TREE=5)


def go(m, mode, root, members, ln, groups=None, noc_id=1, label="", reserve=1, recv=None):
    """groups: logical rectangles [(x0, y0, x1, y1)] the root multicasts to"""
    cores = [root] + [c for c in members if c != root]
    t = l1(m, cores, (96 + 1024 + 65536) // 4)
    base = t.buffer_address(); data = base + 1152
    x0, x1 = min(c[0] for c in cores), max(c[0] for c in cores)
    y0, y1 = min(c[1] for c in cores), max(c[1] for c in cores)
    # the control multicast writes 4 B at `base` on every core of the box: keep the box inside the probe's own tensor range
    a, b = noc(m, (x0, y0)), noc(m, (x1, y1))
    gn = (x1 - x0 + 1) * (y1 - y0 + 1) - 1
    rn = noc(m, root)
    args = {}
    for i, c in enumerate(cores):
        ex = [0]
        if i == 0:
            if mode == "UNICAST":
                ex = [len(cores) - 1] + [v for d in cores[1:] for v in noc(m, d)]
            elif mode == "MCAST":
                ex = [len(groups)]
                for g in groups:
                    n = (g[2] - g[0] + 1) * (g[3] - g[1] + 1) - (g[0] <= root[0] <= g[2] and g[1] <= root[1] <= g[3])
                    ex += [*noc(m, g[:2]), *noc(m, g[2:]), n]
            elif mode == "TREE":
                pass
            elif mode == "PINGPONG":
                ex = [1, *noc(m, cores[1])]
        if mode == "TREE":
            ex = [0, x1 - x0 + 1, y1 - y0 + 1]
        args[c] = [base, data, int(i == 0), max(i - 1, 0), len(cores), ln if recv is None or i == 0 or c in recv else 0, *rn, *a, *b, gn, *ex]
    k = kernel("c_noc.cpp", cores, args, [MODES[mode], ROUNDS], risc=1 - noc_id, noc_id=noc_id, defines=[("RESERVE", reserve)])
    run(m, lambda r, c: ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[]), [t, t])
    out = []
    for w in read(t):
        w = w.reshape(len(cores), -1)[:, 24:24 + ROUNDS].float() / 1.35  # ns
        if recv is not None:
            w = torch.cat([w[:1], w[[i for i, c in enumerate(cores) if i and c in recv]]])
        if mode == "GATHER":
            v = w[0]
        elif mode == "PINGPONG":
            v = w[0] / 16
        else:
            v = w[1:].max(0).values
        v = v[4:]
        first = w[1:, 4:].min(0).values.median() if mode in ("MCAST", "UNICAST") else w[0, 4:].median()
        out.append((round(float(v.median())), round(float(v.max())), round(float(first))))
    print(f"{label or mode:46s} noc{noc_id} reserve {reserve} cores {len(cores):3d} len {ln:5d}: ns median/max/first-or-root per chip {out}", flush=True)
    ttnn.deallocate(t)


with mesh() as m:
    root = (5, 4)
    grid = [(x, y) for y in range(10) for x in range(11)]
    rd = [p[0] for p in place(2, 2, "same")]
    # horizontal runs of the 32 reader cores
    runs = []
    for y in range(10):
        xs = sorted(c[0] for c in rd if c[1] == y)
        while xs:
            j = 1
            while j < len(xs) and xs[j] == xs[0] + j:
                j += 1
            runs.append((xs[0], y, xs[j - 1], y)); xs = xs[j:]
    print("reader cores", sorted(rd), "runs", runs)
    import sys
    if len(sys.argv) > 1:
        for n in (0, 1):
            for res in (1, 0):
                for ln in (64, 6144, 12288) if sys.argv[1] == "x" else ():
                    go(m, "MCAST", root, grid, ln, [(0, 0, 10, 9)], n, "mcast, full 11x10 box", res)
                for ln in (6144, 12288):
                    go(m, "MCAST", root, grid, ln, runs, n, f"mcast to {len(runs)} row runs of 32 readers", res, set(rd))
                if sys.argv[1] != "x":
                    continue
                b50 = [(x, y) for y in range(5) for x in range(10)]
                go(m, "BARRIER", (5, 2), b50, 4, None, n, "barrier 50 cores (10x5), flat", res)
                go(m, "TREE", (5, 2), b50, 4, None, n, "barrier 50 cores (10x5), row tree", res)
                go(m, "TREE", root, grid, 4, None, n, "barrier 110 cores, row tree", res)
        sys.exit(0)
    for n in (0, 1):
        for ln in (6144, 12288):
            go(m, "MCAST", root, grid, ln, [(0, 0, 10, 9)], n, "mcast to the full 11x10 box")
            go(m, "MCAST", root, grid, ln, [(0, 0, 7, 3)], n, "mcast to an 8x4 box (flag of those only)") if False else None
        go(m, "MCAST", root, grid, 64, [(0, 0, 10, 9)], n, "mcast 64 B to the full 11x10 box")
    for n in (0, 1):
        for ln in (6144, 12288):
            # scattered: the T word still goes to the box of the cores; every core of the grid holds the tensor
            go(m, "MCAST", (0, 0), [(x, y) for y in range(4) for x in range(8)], ln, [(0, 0, 7, 3)], n, "mcast to an 8x4 box (32 cores)")
            go(m, "UNICAST", (0, 0), [(x, y) for y in range(4) for x in range(8)] + [(0, 4)][:0], ln, None, n, "32-core box by unicasts")
    for n in (0, 1):
        for p in (64, 128, 256, 512, 1024):
            go(m, "GATHER", (4, 2), [(x, y) for y in range(4) for x in range(8)], p, None, n, "gather 31 pieces, 8x4 box")
    for n in (0, 1):
        go(m, "BARRIER", (5, 2), [(x, y) for y in range(5) for x in range(10)], 0, None, n, "barrier 50 cores (10x5)")
        go(m, "BARRIER", root, grid, 0, None, n, "barrier 110 cores")
        go(m, "PINGPONG", (0, 0), [(1, 0)], 0, None, n, "semaphore round trip, neighbours")
        go(m, "PINGPONG", (0, 0), [(10, 9)], 0, None, n, "semaphore round trip, corners")
