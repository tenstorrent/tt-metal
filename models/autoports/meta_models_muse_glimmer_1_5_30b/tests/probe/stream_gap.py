"""Where the weight stream loses rate against the 24-reader probe: per-stream finish times, without streams 24 / 25,
other placements and VCs. Reader only (the compute kernel frees the ring), 2 cached bfp8 layers cycled."""
import sys, torch, ttnn
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt import layout as L
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.placement import place, banks_of, side
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.device import open_mesh, close_mesh
from models.autoports.meta_models_muse_glimmer_1_5_30b.tests.probe.stream import KD, CACHE, crs

LAYERS, TB, RING = 52, 1088, 112 * 9792
CC = ttnn.CoreCoord


def run(mesh, w, label, at, streams, vc=lambda s: s & 3, window=4):
    cores = [at[s] for s in streams]
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, ttnn.ShardSpec(crs(cores), [1, 16], ttnn.ShardOrientation.ROW_MAJOR))
    order = [(int(c.x), int(c.y)) for c in ttnn.corerange_to_cores(crs(cores), None, True)]
    res = ttnn.from_torch(torch.zeros(len(cores), 16, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=mc, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
    lens = {t: [L.stream_len(t, s) for s in range(26)] for t in "AM"}
    rw, rc = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(); nbytes = {}
    for s in streams:
        c = at[s]; bk = [b for b, _ in banks_of(s)]; ent = []
        for l in range(LAYERS):
            for t in "AM":
                _, row = L.place(lens[t], s, torch.tensor([0]))
                ent += [w[l % len(w)][t].buffer_address() + int(row[0]) * TB, lens[t][s] // 24, 24 * TB]
        nbytes[s] = LAYERS * sum(lens[t][s] for t in "AM") * TB
        rw[c[0]][c[1]] = [res.buffer_address(), vc(s), window, len(bk)] + (bk + [0] * 4)[:4] + [2 * LAYERS] + ent
        rc[c[0]][c[1]] = [res.buffer_address(), int(s < 24)]
    fd = lambda i, d, p, h=32: ttnn.CBFormatDescriptor(buffer_index=i, data_format=d, page_size=p)
    cb = lambda size, *f: ttnn.CBDescriptor(total_size=size, core_ranges=crs(cores), format_descriptors=list(f))
    cbs = [cb(208 * 64, fd(0, ttnn.uint8, 64)), cb(31 * 64, fd(4, ttnn.uint8, 64)),
           cb(RING, fd(1, ttnn.uint8, 64), fd(2, ttnn.bfloat8_b, TB), fd(3, ttnn.bfloat8_b, TB))]
    FP = ttnn.KernelDescriptor.SourceType.FILE_PATH
    ks = [ttnn.KernelDescriptor(kernel_source=KD + "stream_w.cpp", source_type=FP, core_ranges=crs(cores), compile_time_args=[], runtime_args=rw,
                                config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.RISCV_0_default)),
          ttnn.KernelDescriptor(kernel_source=KD + "stream_c.cpp", source_type=FP, core_ranges=crs(cores), compile_time_args=[LAYERS, 0, 408, 408], runtime_args=rc,
                                config=ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=True, dst_full_sync_en=True))]
    ttnn.generic_op([res, res], ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs)); ttnn.synchronize_device(mesh)
    tot = sum(nbytes.values()); rate = []; ends = None
    for c, t in enumerate(ttnn.get_device_tensors(res)):
        d = ttnn.to_torch(t).to(torch.int64).reshape(len(cores), 16) & 0xFFFFFFFF
        t0 = int(d[:, 0].min()); e = {s: (int(d[order.index(at[s]), 1]) - t0) / 1350 for s in streams}
        rate.append(tot / max(e.values()) / 1e3)
        if c == 0: ends = e
    print(f"GAP {label:34s} GB/s " + " ".join(f"{r:5.0f}" for r in rate) + "  chip 0 finish (ms): " + " ".join(f"{s}:{ends[s]/1e3:.1f}" for s in streams), flush=True)
    ttnn.deallocate(res)


if __name__ == "__main__":
    mesh = open_mesh()
    try:
        ck = L.Checkpoint()
        w = [{t: L.upload(mesh, lambda: L.layer_tensors(ck, l)[t], "bfp8", f"{CACHE}/l{l:02d}.{t}") for t in "AM"} for l in range(2)]
        P = place()["streams"]; al = list(range(26))
        run(mesh, w, "as built", P, al)
        run(mesh, w, "streams 0-23 only", P, al[:24])
        run(mesh, w, "streams 0-23, window 2", P, al[:24], window=2)
        run(mesh, w, "vc = region", P, al, vc=lambda s: (s // 8) & 3)
        run(mesh, w, "vc = bank + region", P, al, vc=lambda s: (s + s // 8) & 3)
        run(mesh, w, "vc 0", P, al, vc=lambda s: 0)
        near = {}  # the 24-reader probe's idea: each bank's 3 readers in the bank's own row, columns 0-2 after the DRAM column
        rows = {0: 9, 1: 0, 2: 7, 3: 3, 4: 9, 5: 1, 6: 6, 7: 4}
        for s in range(24): near[s] = ((0 if s % 8 < 4 else 7) + s // 8, rows[s % 8])
        near[24], near[25] = (0, 5), (7, 5)
        run(mesh, w, "bank rows, 0-23 only", near, al[:24])
        run(mesh, w, "bank rows, all 26", near, al)
    finally:
        close_mesh(mesh)
