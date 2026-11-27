"""MEASUREMENT ONLY: steady-state DRAM read rate of a mix of x reads (the x relays' gather pattern) and weight-like
reads (x_read_kernel.cpp roles 2 / 3), every reader reading nonstop for --us microseconds.
usage: dram_mix_bench.py [--xr N] [--x-noc 0|1] [--x-batch B] [--wpb N] [--w-bytes B] [--w-depth D] [--w-noc 0|1]
[--us T]. x readers: the 2 helpers, then the 2 primaries, then free cores; weight readers: N a bank, the free cores
nearest the bank's optimal core. Prints the x / weight / total GB/s and the x share."""
import csv, sys, torch, ttnn

H = "ttnn/cpp/ttnn/operations/experimental/moe_block/flat_routed_expert/zz_noc_bench"
opt = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d  # noqa: E731
nxr, x_noc, x_batch = int(opt("--xr", 2)), int(opt("--x-noc", 1)), int(opt("--x-batch", 2))
wpb, w_bytes, w_depth, w_noc = (
    int(opt("--wpb", 12)),
    int(opt("--w-bytes", 8192)),
    int(opt("--w-depth", 2)),
    int(opt("--w-noc", 0)),
)
us = int(opt("--us", 400))
ROWS, HID, NSB, MT, HOG_PAGE, HOG_PAGES = 5120, 6144, 6, 4, 16384, 256
cycles = us * 1350
dev = ttnn.open_device(device_id=0)
try:
    gs = dev.compute_with_storage_grid_size()
    fixed = [(1, 5), (7, 4), (1, 4), (7, 3)]
    opt_cores = dev.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0)
    used = set(fixed[: min(nxr, 4)])
    w_cores = []
    for b, c in enumerate(opt_cores):
        cands = sorted(
            ((x, y) for x in range(gs.x) for y in range(gs.y) if (x, y) not in used),
            key=lambda xy: (abs(xy[0] - c.x) + abs(xy[1] - c.y), abs(xy[1] - c.y)),
        )
        for xy in cands[:wpb]:
            used.add(xy)
            w_cores.append((b, xy))
    # round robin over banks gave each bank its nearest first: rebalance by taking cores bank by bank is fine at <=12
    x_cores = fixed[: min(nxr, 4)]
    free = [(x, y) for y in range(gs.y) for x in range(gs.x) if (x, y) not in used]
    x_cores += free[: max(0, nxr - 4)]
    assert len(x_cores) == nxr, "not enough free cores"
    g = torch.Generator().manual_seed(0)
    perm = torch.randperm(ROWS, generator=g).to(torch.int32)
    mk = lambda t, dt: ttnn.from_torch(  # noqa: E731
        t, dtype=dt, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    x = mk(torch.randn(ROWS, HID, generator=g), ttnn.bfloat16)
    idx = mk(perm.reshape(1, ROWS), ttnn.uint32)
    hog = mk(torch.zeros(8 * HOG_PAGES, HOG_PAGE // 2), ttnn.bfloat16)
    allc = x_cores + [c for _, c in w_cores]
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*c), ttnn.CoreCoord(*c)) for c in allc])
    cb = lambda i, b: ttnn.CBDescriptor(  # noqa: E731
        total_size=b,
        core_ranges=crs,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=b)],
    )
    cbs = [cb(0, max(x_batch * 32 * 2048, w_depth * w_bytes)), cb(1, ROWS * 4), cb(2, 4096)]
    ct = (
        ttnn.TensorAccessorArgs(x).get_compile_time_args()
        + ttnn.TensorAccessorArgs(idx).get_compile_time_args()
        + ttnn.TensorAccessorArgs(hog).get_compile_time_args()
        + [HID * 2]
    )
    rtx, rtw = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for i, (cx, cy) in enumerate(x_cores):
        rtx[cx][cy] = [2, x.buffer_address(), cycles, ROWS, i, nxr, NSB, MT, x_batch, idx.buffer_address()]
    for b, (cx, cy) in w_cores:
        rtw[cx][cy] = [3, hog.buffer_address(), cycles, b, HOG_PAGES * HOG_PAGE // w_bytes, w_bytes, w_depth]

    def kd(cores, rt, n):
        c_ = ttnn.DataMovementConfigDescriptor()
        c_.processor = ttnn.DataMovementProcessor.RISCV_0 if n == 1 else ttnn.DataMovementProcessor.RISCV_1
        c_.noc = ttnn.NOC.NOC_1 if n == 1 else ttnn.NOC.NOC_0
        return ttnn.KernelDescriptor(
            kernel_source=f"{H}/x_read_kernel.cpp",
            core_ranges=ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*c), ttnn.CoreCoord(*c)) for c in cores]),
            compile_time_args=ct,
            runtime_args=rt,
            config=c_,
        )

    ks = []
    if x_cores:
        ks.append(kd(x_cores, rtx, x_noc))
    if w_cores:
        ks.append(kd([c for _, c in w_cores], rtw, w_noc))
    for _ in range(2):
        ttnn.generic_op([x, idx, hog], ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs))
    ttnn.synchronize_device(dev)
finally:
    ttnn.close_device(dev)
rows_ = list(csv.reader(open("generated/profiler/.logs/profile_log_device.csv")))
hdr = [h.strip() for h in rows_[1]]
ix = {h: i for i, h in enumerate(hdr)}
last = {}
for r in rows_[2:]:
    n = r[ix["zone name"]].strip()
    if n in ("XBYTES", "WBYTES"):
        last[(n, r[ix["core_x"]].strip(), r[ix["core_y"]].strip())] = int(r[ix["data"]])
xb = sum(v for k, v in last.items() if k[0] == "XBYTES") * 1024
wb = sum(v for k, v in last.items() if k[0] == "WBYTES") * 1024
t = us * 1e-6
xg, wg = xb / t / 1e9, wb / t / 1e9
print(
    f"xr {nxr} noc{x_noc} batch {x_batch} | w {wpb}/bank {w_bytes} B depth {w_depth} noc{w_noc} | "
    f"x {xg:.1f} GB/s, w {wg:.1f}, total {xg + wg:.1f} ({(xg + wg) / 512 * 100:.1f}% of 512), x share {xg / max(xg + wg, 1e-9) * 100:.1f}%"
    f" [{len(last)} readers reported]"
)
