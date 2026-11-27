"""MEASUREMENT ONLY: multicast microbenchmark (mcast_kernel.cpp). Senders multicast n pieces into a rectangle.
usage: mcast_bench.py --src "x,y;x,y" --rect x0,y0,x1,y1 [--size B] [--n N] [--posted] [--link G] [--depth D]
[--noc 0|1] [--uni] [--risc 0|1] [--rect2 x0,y0,x1,y1 (the second sender's rectangle)]
Logical coordinates. Prints per sender: unique bytes / span (GB/s at 1.35 GHz), and the delivered rate (x dests)."""
import csv, sys, torch, ttnn

H = "ttnn/cpp/ttnn/operations/experimental/moe_block/flat_routed_expert/zz_noc_bench"
opt = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d  # noqa: E731
srcs = [tuple(map(int, s.split(","))) for s in opt("--src", "1,4").split(";")]
rects = [tuple(map(int, opt("--rect", "2,0,5,9").split(",")))]
if "--rect2" in sys.argv:
    rects.append(tuple(map(int, opt("--rect2", "").split(","))))
size, n, noc = int(opt("--size", 8704)), int(opt("--n", 2000)), int(opt("--noc", 0))
posted, link, depth, uni = "--posted" in sys.argv, int(opt("--link", 0)), int(opt("--depth", 0)), "--uni" in sys.argv
risc = int(opt("--risc", 1 - noc))
slots = max(1, (256 * 1024) // size)
dev = ttnn.open_device(device_id=0)
try:
    cores = set(srcs)
    for x0, y0, x1, y1 in rects:
        cores |= {(x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)}
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*c), ttnn.CoreCoord(*c)) for c in cores])
    cb = lambda i, b: ttnn.CBDescriptor(  # noqa: E731
        total_size=b,
        core_ranges=crs,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=b)],
    )
    cbs = [cb(0, size), cb(1, slots * size), cb(2, 64)]  # (the hogs' CB 0 below: other cores)
    rt = ttnn.RuntimeArgs()
    for i, (sx, sy) in enumerate(srcs):
        x0, y0, x1, y1 = rects[min(i, len(rects) - 1)]
        a = dev.worker_core_from_logical_core(ttnn.CoreCoord(x0, y0))
        b = dev.worker_core_from_logical_core(ttnn.CoreCoord(x1, y1))
        if noc == 1:  # (NOC1: the start corner is the NOC0 end)
            a, b = b, a
        corners = (a.x << 24) | (a.y << 16) | (b.x << 8) | b.y
        ndst = (x1 - x0 + 1) * (y1 - y0 + 1)
        flags = (1 if posted else 0) | (2 if link else 0)
        rt[sx][sy] = [n, size, slots, flags, depth, max(link, 1), corners, ndst, 1 if uni else 0]
    c_ = ttnn.DataMovementConfigDescriptor()
    c_.processor = ttnn.DataMovementProcessor.RISCV_1 if risc == 1 else ttnn.DataMovementProcessor.RISCV_0
    c_.noc = ttnn.NOC.NOC_1 if noc == 1 else ttnn.NOC.NOC_0
    k = ttnn.KernelDescriptor(
        kernel_source=f"{H}/mcast_kernel.cpp",
        core_ranges=ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*s), ttnn.CoreCoord(*s)) for s in srcs]),
        compile_time_args=[],
        runtime_args=rt,
        config=c_,
    )
    t = ttnn.from_torch(torch.zeros(32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    ks, ins = [k], [t, t]
    hogs = int(
        opt("--hogs", 0)
    )  # (weight-like DRAM readers a bank on NOC0, nonstop for --hog-us, x_read_kernel role 3)
    if hogs:
        HP = 16384
        hog = ttnn.from_torch(
            torch.zeros(8 * 64, HP // 2),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        g = dev.compute_with_storage_grid_size()
        used = set(cores)
        hc = []
        for b, oc in enumerate(dev.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0)):
            cand = sorted(
                ((x, y) for x in range(g.x) for y in range(g.y) if (x, y) not in used),
                key=lambda q: abs(q[0] - oc.x) + abs(q[1] - oc.y),
            )[:hogs]
            for q in cand:
                used.add(q)
                hc.append((b, q))
        assert len(hc) == hogs * 8, f"only {len(hc)} of {hogs * 8} DRAM readers placed (free cores)"
        hcrs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*q), ttnn.CoreCoord(*q)) for _, q in hc])
        dev_xy = {}
        for _, q in hc:
            v = dev.worker_core_from_logical_core(ttnn.CoreCoord(*q))
            dev_xy[q] = (v.x, v.y)
        hcb = ttnn.CBDescriptor(
            total_size=2 * 8192,
            core_ranges=hcrs,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=2 * 8192)],
        )
        hidx = ttnn.from_torch(
            torch.zeros(1, 32, dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        ct = (
            ttnn.TensorAccessorArgs(hog).get_compile_time_args()
            + ttnn.TensorAccessorArgs(hidx).get_compile_time_args()
            + ttnn.TensorAccessorArgs(hog).get_compile_time_args()
            + [HP]
        )
        hrt = ttnn.RuntimeArgs()
        for b, (x, y) in hc:
            hrt[x][y] = [3, hog.buffer_address(), int(opt("--hog-us", 1500)) * 1350, b, 64 * HP // 8192, 8192, 2]
        hcfg = ttnn.DataMovementConfigDescriptor()
        hcfg.processor = ttnn.DataMovementProcessor.RISCV_1
        hcfg.noc = ttnn.NOC.NOC_0
        ks.append(
            ttnn.KernelDescriptor(
                kernel_source=f"{H}/x_read_kernel.cpp",
                core_ranges=hcrs,
                compile_time_args=ct,
                runtime_args=hrt,
                config=hcfg,
            )
        )
        cbs.append(hcb)
        ins = [t, t, hog, hidx]
    for _ in range(2):
        ttnn.generic_op(ins, ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs))
    ttnn.synchronize_device(dev)
finally:
    ttnn.close_device(dev)
rows = list(csv.reader(open("generated/profiler/.logs/profile_log_device.csv")))
hdr = [h.strip() for h in rows[1]]
ix = {h: i for i, h in enumerate(hdr)}
z = {}
for r in rows[2:]:
    if r[ix["zone name"]].strip() == "MC":
        z.setdefault((r[ix["core_x"]].strip(), r[ix["core_y"]].strip()), []).append(
            (r[ix["type"]].strip(), int(r[ix["time[cycles since reset]"]]))
        )
wb = {}
for r in rows[2:]:
    if r[ix["zone name"]].strip() == "WBYTES":
        wb[(r[ix["core_x"]].strip(), r[ix["core_y"]].strip())] = int(r[ix["data"]]) * 1024
hog_gbs = sum(wb.values()) / (int(opt("--hog-us", 1500)) * 1e-6) / 1e9 if wb else 0
if wb and "--per-bank" in sys.argv:
    hus = int(opt("--hog-us", 1500)) * 1e-6
    byb = {}
    for b, (x, y) in hc:
        q = dev_xy[(x, y)]
        byb.setdefault(b, []).append((x, y, wb.get((str(q[0]), str(q[1])), 0) / hus / 1e9))
    for b in sorted(byb):
        print(
            f"bank {b}: "
            + " ".join(f"({x},{y}) {g:.0f}" for x, y, g in byb[b])
            + f" = {sum(g for *_, g in byb[b]):.0f}"
        )
out = []
for c, ev in sorted(z.items()):
    st = [t for ty, t in ev if ty == "ZONE_START"][-1]
    en = [t for ty, t in ev if ty == "ZONE_END"][-1]
    out.append((en - st) / 1.35e3)
x0, y0, x1, y1 = rects[0]
ndst = 1 if uni else (x1 - x0 + 1) * (y1 - y0 + 1)
gbs = [n * size / (u * 1e-6) / 1e9 for u in out]
print(
    f"srcs {len(srcs)} rect {rects} dests {ndst} size {size} n {n} noc {noc} {'posted' if posted else 'acked'} "
    f"link {link} depth {depth}{' UNICAST' if uni else ''} hogs {opt('--hogs', 0)}: span {max(out):.0f} us, "
    f"{', '.join(f'{g:.1f}' for g in gbs)} GB/s a sender ({sum(gbs):.1f} total, {min(gbs) / size * n * 0 + min(gbs) / 1.35:.1f} B/cycle slowest)"
    + (f"; hogs {hog_gbs:.0f} GB/s over {opt('--hog-us', 1500)} us" if wb else "")
)
