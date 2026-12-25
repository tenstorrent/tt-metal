"""Link rate by packet size, hops and workers per link (one worker for both directions of a link, or one each)."""
import sys, torch, ttnn
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt import device as D
SRC = open("models/autoports/meta_models_muse_glimmer_1_5_30b/tt/kernels/prefill/probe_link.cpp").read()
CC = ttnn.CoreCoord


def run(mesh, split, nbytes, ranges, grp, npkt=256):
    lanes = [((x, 0), h, ds) for x, (h, ds) in enumerate([(h, ds) for h in (0, 1) for ds in ([(0,), (1,)] if split else [(0, 1)])])]
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(CC(*l[0]), CC(*l[0])) for l in lanes])
    words = (1024 + 12 * nbytes) // 4
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, ttnn.ShardSpec(crs, [1, words], ttnn.ShardOrientation.ROW_MAJOR))
    t = ttnn.from_torch(torch.zeros(4, 1, len(lanes), words, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=mc, mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0))
    mpd = ttnn.MeshProgramDescriptor()
    for c in range(4):
        rt = ttnn.RuntimeArgs()
        for (l, h, ds) in lanes:
            v = mesh.worker_core_from_logical_core(CC(*l)); r = [ranges[d] if h == 0 else ranges[1 - d] for d in ds]
            rt[l[0]][l[1]] = [t.buffer_address(), v.x, v.y, sum(r) * (npkt // grp), *r]
        k = ttnn.KernelDescriptor(kernel_source=SRC, source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE, core_ranges=crs, compile_time_args=[len(lanes[0][2]), npkt, nbytes, grp], runtime_args=rt, config=ttnn.WriterConfigDescriptor())
        prog = ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[])
        node = lambda i: mesh.get_fabric_node_id(ttnn.MeshCoordinate(0, i % 4))
        for (l, h, ds) in lanes:
            for d in ds:
                prog.kernels[0].runtime_args[l[0]][l[1]].extend(ttnn.setup_fabric_connection(mesh, node(c), node(c + (1 if d == 0 else 3)), h, prog, CC(*l)))
        m = ttnn.MeshCoordinate(0, c); mpd[ttnn.MeshCoordinateRange(m, m)] = prog
    ttnn.generic_op([t, t], mpd); ttnn.synchronize_device(mesh)
    cyc = max(int(ttnn.to_torch(x).to(torch.int64).reshape(len(lanes), words)[:, 16].max()) for x in ttnn.get_device_tensors(t))
    ttnn.deallocate(t)
    us = cyc / 1350; per = npkt * nbytes / us / 1e3
    print(f"LINK split {int(split)} bytes {nbytes:5d} ranges {ranges} grp {grp:2d}: {us:7.1f} us; injected per worker-dir {per:5.1f} GB/s; busiest link direction {per * (3 if ranges == (2, 1) else 2 * ranges[0]) / 2:5.1f} GB/s", flush=True)


if __name__ == "__main__":
    D.MAX_PACKET = int(sys.argv[1]); D.FABRIC["router_config"] = D.fabric_router_config()
    mesh = D.open_mesh()
    try:
        for split in (False, True):
            for nb in [b for b in (4096, 8192, 14336) if b <= D.MAX_PACKET]:
                for ranges in ((1, 1), (2, 1), (2, 2)):
                    run(mesh, split, nb, ranges, 8)
        run(mesh, True, D.MAX_PACKET, (1, 1), 1)
        run(mesh, True, 2048, (1, 1), 8)
    finally:
        D.close_mesh(mesh)
