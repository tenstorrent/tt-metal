"""NoC microbenchmark: senders write n packets of `size` bytes into receivers' L1 (generic_op, one program).
usage: noc_bench.py SENDERS RECEIVERS SIZE N [--mode 0|1] [--unit U] [--risc 0|1]
Senders: logical cores (0..)x(0) row 0 onward; receivers: from row 9 up. Prints cycles per write (slowest sender)."""
import csv, sys, ttnn

S = "ttnn/cpp/ttnn/operations/experimental/moe_block/flat_routed_expert/zz_noc_bench"
ns, nr, size, n = map(int, sys.argv[1:5])
opt = lambda k, d: int(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d  # noqa: E731
mode, unit, risc = opt("--mode", 0), opt("--unit", 32), opt("--risc", 0)
dev = ttnn.open_device(device_id=0)
try:
    g = dev.compute_with_storage_grid_size()
    senders = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(ns)]
    receivers = [ttnn.CoreCoord(g.x - 1 - (i % g.x), g.y - 1 - i // g.x) for i in range(nr)]
    if "--vrecv" in sys.argv:  # (receivers in the last column, bottom up)
        receivers = [ttnn.CoreCoord(g.x - 1, g.y - 1 - i) for i in range(nr)]
    if "--flip" in sys.argv:  # (mirrored: senders bottom-right, receivers top-left)
        senders, receivers = (
            [ttnn.CoreCoord(g.x - 1 - c.x, g.y - 1 - c.y) for c in senders],
            [ttnn.CoreCoord(g.x - 1 - c.x, g.y - 1 - c.y) for c in receivers],
        )
    allc = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in senders + receivers])
    sset = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in senders])
    slots = max(1, min(64, (256 * 1024) // size))
    fmt = lambda i, b: ttnn.CBDescriptor(
        total_size=b,
        core_ranges=allc,
        format_descriptors=[  # noqa: E731
            ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=b)
        ],
    )
    cbs = [fmt(0, max(size, 64)), fmt(1, slots * size), fmt(2, 64)]
    rxy = [dev.worker_core_from_logical_core(c) for c in receivers]
    rt = ttnn.RuntimeArgs()
    pairs = "--pairs" in sys.argv  # (sender i writes only receiver i: disjoint pairs, receivers == senders)
    for i, c in enumerate(senders):
        mine = [rxy[i]] if pairs else rxy
        rt[c.x][c.y] = [n, size, len(mine), slots, mode, unit] + [v.x | v.y << 16 for v in mine]
    noc = opt("--noc", 1 - risc)  # (explicit: RISC and NoC independently; default BRISC NOC0? no - see print)
    cfg = ttnn.DataMovementConfigDescriptor()
    cfg.processor = ttnn.DataMovementProcessor.RISCV_1 if risc == 1 else ttnn.DataMovementProcessor.RISCV_0
    cfg.noc = ttnn.NOC.NOC_1 if noc == 1 else ttnn.NOC.NOC_0
    k = ttnn.KernelDescriptor(
        kernel_source=f"{S}/noc_writer.cpp", core_ranges=sset, compile_time_args=[], runtime_args=rt, config=cfg
    )
    t = ttnn.from_torch(__import__("torch").zeros(32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    for _ in range(2):
        ttnn.generic_op([t, t], ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=cbs))
    ttnn.synchronize_device(dev)

finally:
    ttnn.close_device(dev)
rows = list(csv.reader(open("generated/profiler/.logs/profile_log_device.csv")))
hdr = [h.strip() for h in rows[1]]
ix = {h: i for i, h in enumerate(hdr)}
z = {}
for r in rows[2:]:
    if r[ix["zone name"]].strip() == "NOC-W":
        z.setdefault((r[ix["core_x"]], r[ix["core_y"]]), []).append(
            (r[ix["type"]].strip(), int(r[ix["time[cycles since reset]"]]))
        )
spans = []
for c, ev in z.items():
    st = [t for ty, t in ev if ty == "ZONE_START"]
    en = [t for ty, t in ev if ty == "ZONE_END"]
    spans.append(en[-1] - st[-1])
m = max(spans)
noc = opt("--noc", 1 - risc)
print(
    f"senders {ns} receivers {nr} size {size} n {n} mode {mode} unit {unit} risc {'NCRISC' if risc else 'BRISC'} noc {noc}: "
    f"{m / n:.1f} cycles a write (slowest sender), {size * n / m:.1f} B/cycle a sender, {size * n * ns / m:.1f} B/cycle total"
)
