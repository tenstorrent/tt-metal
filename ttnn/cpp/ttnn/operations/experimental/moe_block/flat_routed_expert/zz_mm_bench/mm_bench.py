"""MEASUREMENT ONLY: one-core matmul block, bfp8 in0 x bfp4 in1, LoFi, fp32 DEST - mode 0 matmul_block_k, 1 custom_mm,
2 matmul_block a K step. usage: mm_bench.py rt,ct,k [--reps R]. Prints the PCC against torch and the steady-state
cycles a tile matmul per TRISC (zone MM-B (4R blocks) - MM-A (R blocks))."""
import csv, sys, torch, ttnn

H = "ttnn/cpp/ttnn/operations/experimental/moe_block/flat_routed_expert/zz_mm_bench"
R = "tests/ttnn/unit_tests/operations/experimental/moe_block/flat_routed_expert/kernels/mm_shape_bench_reader.cpp"
rt, ct, k = map(int, sys.argv[1].split(","))
reps = int(sys.argv[sys.argv.index("--reps") + 1]) if "--reps" in sys.argv else 50
torch.manual_seed(0)
A, B = torch.randn(rt * 32, k * 32), torch.randn(k * 32, ct * 32)
for mode in (
    [int(m) for m in sys.argv[sys.argv.index("--modes") + 1].split(",")] if "--modes" in sys.argv else (0, 1, 2, 3)
):
    dev = ttnn.open_device(device_id=0)
    try:
        core = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
        a = ttnn.from_torch(A, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
        b = ttnn.from_torch(B, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=dev)
        ref = ttnn.to_torch(a).float() @ ttnn.to_torch(b).float()
        o = ttnn.from_torch(torch.zeros(rt * 32, ct * 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        cbs = [
            ttnn.CBDescriptor(
                total_size=n * pg,
                core_ranges=core,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=dt, page_size=pg)],
            )
            for i, dt, pg, n in (
                (0, ttnn.bfloat8_b, 1088, rt * k),
                (1, ttnn.bfloat4_b, 576, k * ct),
                (16, ttnn.bfloat16, 2048, rt * ct),
            )
        ]
        rd = ttnn.RuntimeArgs()
        rd[0][0] = [a.buffer_address(), b.buffer_address()]
        wd = ttnn.RuntimeArgs()
        wd[0][0] = [o.buffer_address()]
        cc = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=True, dst_full_sync_en=False
        )
        ks = [
            ttnn.KernelDescriptor(
                kernel_source=R,
                core_ranges=core,
                compile_time_args=[rt * k, k * ct]
                + ttnn.TensorAccessorArgs(a).get_compile_time_args()
                + ttnn.TensorAccessorArgs(b).get_compile_time_args(),
                runtime_args=rd,
                config=ttnn.ReaderConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=f"{H}/mm_writer.cpp",
                core_ranges=core,
                compile_time_args=[rt * ct] + ttnn.TensorAccessorArgs(o).get_compile_time_args(),
                runtime_args=wd,
                config=ttnn.WriterConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=f"{H}/mm_compute.cpp",
                core_ranges=core,
                compile_time_args=[rt, ct, k, reps, mode],
                runtime_args=[],
                config=cc,
            ),
        ]
        ttnn.generic_op([a, b, o], ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs))
        got = ttnn.to_torch(o).float()
    finally:
        ttnn.close_device(dev)
    pcc = torch.corrcoef(torch.stack([got.flatten(), ref.flatten()]))[0, 1].item()
    rows = list(csv.reader(open("generated/profiler/.logs/profile_log_device.csv")))
    hdr = [h.strip() for h in rows[1]]
    ix = {h: i for i, h in enumerate(hdr)}
    z = {}
    for r in rows[2:]:
        n = r[ix["zone name"]].strip()
        if n in ("MM-A", "MM-B"):
            z.setdefault((r[ix["RISC processor type"]].strip(), n), {})[r[ix["type"]].strip()] = int(
                r[ix["time[cycles since reset]"]]
            )
    tiles = 3 * reps * rt * ct * k
    out = []
    for t in ("TRISC_0", "TRISC_1", "TRISC_2"):
        a_, b_ = z[(t, "MM-A")], z[(t, "MM-B")]
        out.append(f"{t} {((b_['ZONE_END'] - b_['ZONE_START']) - (a_['ZONE_END'] - a_['ZONE_START'])) / tiles:.2f}")
    name = ["matmul_block_k", "custom_mm", "matmul_block/k", "mm_block_k row_mop"][mode]
    print(f"rt {rt} ct {ct} k {k}: {name:15s} pcc {pcc:.5f}  steady cycles a tile: " + "  ".join(out), flush=True)
