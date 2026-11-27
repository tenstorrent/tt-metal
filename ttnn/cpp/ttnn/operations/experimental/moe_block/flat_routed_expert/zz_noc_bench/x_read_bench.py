"""MEASUREMENT ONLY: the x relays' DRAM reads (x_read_kernel.cpp) with optional DRAM hogs.
usage: x_read_bench.py [--readers helpers|all] [--noc 0|1] [--fast 0|1] [--hogs 0|1|2] [--hog-noc 0|1] [--rows R]
[--contig]. Prints the x readers' span (slowest), their total GB/s, and the hogs' GB/s (each, all)."""
import csv, sys, torch, ttnn

H = "ttnn/cpp/ttnn/operations/experimental/moe_block/flat_routed_expert/zz_noc_bench"
opt = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d  # noqa: E731
readers, noc, fast = opt("--readers", "helpers"), int(opt("--noc", 1)), int(opt("--fast", 0))
hogs, hog_noc, rows = int(opt("--hogs", 0)), int(opt("--hog-noc", 0)), int(opt("--rows", 5120))
HID, NSB, MT, BATCH, HOG_PAGE, HOG_PAGES, HOG_INFLIGHT = 6144, 6, 4, 2, 16384, 64, 8
dev = ttnn.open_device(device_id=0)
try:
    prim, helpers = [ttnn.CoreCoord(1, 4), ttnn.CoreCoord(7, 3)], [ttnn.CoreCoord(1, 5), ttnn.CoreCoord(7, 4)]
    xr = helpers if readers == "helpers" else helpers + prim
    # hogs: each bank's optimal worker (for the hogs' NoC), and its right neighbour for a second
    opt_cores = dev.get_optimal_dram_bank_to_logical_worker_assignment(
        ttnn.NOC.NOC_0 if hog_noc == 0 else ttnn.NOC.NOC_1
    )
    hog_cores, gs = [], dev.compute_with_storage_grid_size()
    taken = {(c.x, c.y) for c in xr}
    used = set(taken)
    for b, c in enumerate(opt_cores):
        cands = [(c.x, c.y)] + [(c.x + dx, c.y + dy) for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (2, 0), (-2, 0))]
        got = 0
        for xy in cands:
            if got == hogs:
                break
            if 0 <= xy[0] < gs.x and 0 <= xy[1] < gs.y and xy not in used:
                used.add(xy)
                hog_cores.append((b, ttnn.CoreCoord(*xy)))
                got += 1
    assert all((c.x, c.y) not in taken for _, c in hog_cores), "a hog on an x reader"
    cores = [c for c in xr] + [c for _, c in hog_cores]
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
    g = torch.Generator().manual_seed(0)
    perm = (
        torch.arange(rows, dtype=torch.int32)
        if "--contig" in sys.argv
        else torch.randperm(rows, generator=g).to(torch.int32)
    )
    x = ttnn.from_torch(
        torch.randn(rows, HID, generator=g),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=dev,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    idx = ttnn.from_torch(
        perm.reshape(1, rows),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=dev,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    hog = ttnn.from_torch(
        torch.zeros(8 * HOG_PAGES, HOG_PAGE // 2),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=dev,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    cb = lambda i, b: ttnn.CBDescriptor(
        total_size=b,
        core_ranges=crs,
        format_descriptors=[  # noqa: E731
            ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=b)
        ],
    )
    cbs = [cb(0, max(BATCH * 32 * 2048, HOG_INFLIGHT * HOG_PAGE)), cb(1, rows * 4), cb(2, 4096)]
    rt = ttnn.RuntimeArgs()
    for i, c in enumerate(xr):
        rt[c.x][c.y] = [0, x.buffer_address(), rows, i, len(xr), NSB, MT, BATCH, fast, idx.buffer_address()]
    # the hogs read for ~ the x readers' time: x's bytes a reader at ~ the observed rate, generous
    hog_reads = int(opt("--hog-reads", 2000))
    for b, c in hog_cores:
        rt[c.x][c.y] = [1, hog.buffer_address(), b, HOG_PAGES, HOG_PAGE, hog_reads, HOG_INFLIGHT]
    ct = (
        ttnn.TensorAccessorArgs(x).get_compile_time_args()
        + ttnn.TensorAccessorArgs(idx).get_compile_time_args()
        + ttnn.TensorAccessorArgs(hog).get_compile_time_args()
        + [HID * 2]
    )

    def cfg(n):
        c_ = ttnn.DataMovementConfigDescriptor()
        c_.processor = ttnn.DataMovementProcessor.RISCV_0
        c_.noc = ttnn.NOC.NOC_1 if n == 1 else ttnn.NOC.NOC_0
        return c_

    ks = [
        ttnn.KernelDescriptor(
            kernel_source=f"{H}/x_read_kernel.cpp",
            core_ranges=ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in xr]),
            compile_time_args=ct,
            runtime_args=rt,
            config=cfg(noc),
        )
    ]
    if hog_cores:
        rt2 = ttnn.RuntimeArgs()
        for b, c in hog_cores:
            rt2[c.x][c.y] = rt[c.x][c.y]
        rt1 = ttnn.RuntimeArgs()
        for c in xr:
            rt1[c.x][c.y] = rt[c.x][c.y]
        ks[0] = ttnn.KernelDescriptor(
            kernel_source=f"{H}/x_read_kernel.cpp",
            core_ranges=ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in xr]),
            compile_time_args=ct,
            runtime_args=rt1,
            config=cfg(noc),
        )
        ks.append(
            ttnn.KernelDescriptor(
                kernel_source=f"{H}/x_read_kernel.cpp",
                core_ranges=ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for _, c in hog_cores]),
                compile_time_args=ct,
                runtime_args=rt2,
                config=cfg(hog_noc),
            )
        )
    for _ in range(2):
        ttnn.generic_op([x, idx, hog], ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs))
    ttnn.synchronize_device(dev)
finally:
    ttnn.close_device(dev)
rows_ = list(csv.reader(open("generated/profiler/.logs/profile_log_device.csv")))
hdr = [h.strip() for h in rows_[1]]
ix = {h: i for i, h in enumerate(hdr)}
z, mism = {}, []
for r in rows_[2:]:
    n = r[ix["zone name"]].strip()
    if n in ("XR", "HOG"):
        z.setdefault((n, r[ix["core_x"]], r[ix["core_y"]]), []).append(
            (r[ix["type"]].strip(), int(r[ix["time[cycles since reset]"]]))
        )
    if n == "XR-MISMATCH":
        mism.append(int(r[ix["data"]]))


def last_span(ev):
    st = [t for ty, t in ev if ty == "ZONE_START"]
    en = [t for ty, t in ev if ty == "ZONE_END"]
    return st[-1], en[-1]


xs = [last_span(v) for k, v in z.items() if k[0] == "XR"]
hs = [last_span(v) for k, v in z.items() if k[0] == "HOG"]
xspan = max(e for _, e in xs) - min(s for s, _ in xs)
xbytes = rows * NSB * 2048
line = (
    f"readers {readers}({len(xr)}) noc {noc} fast {fast} rows {rows}{' contig' if '--contig' in sys.argv else ''} hogs {hogs}/bank noc {hog_noc}: "
    f"x span {xspan / 1350:.1f} us, x {xbytes / (xspan / 1.35e9) / 1e9:.1f} GB/s ({xbytes / len(xr) / (max(e - s for s, e in xs) / 1.35e9) / 1e9:.1f} a reader)"
)
if hs:
    each = [hog_reads * HOG_PAGE / ((e - s) / 1.35e9) / 1e9 for s, e in hs]
    hspan = max(e for _, e in hs) - min(s for s, _ in hs)
    overlap = min(max(e for _, e in hs), max(e for _, e in xs)) - max(min(s for s, _ in hs), min(s for s, _ in xs))
    line += (
        f"; hogs {len(hs)}: {min(each):.1f}-{max(each):.1f} GB/s each, {len(hs) * hog_reads * HOG_PAGE / (hspan / 1.35e9) / 1e9:.0f} GB/s all"
        f" (span {hspan / 1350:.0f} us, overlap with x {overlap / 1350:.0f} us)"
    )
if any(mism):
    line += f"; FAST ADDRESS MISMATCH {mism}"
print(line)
