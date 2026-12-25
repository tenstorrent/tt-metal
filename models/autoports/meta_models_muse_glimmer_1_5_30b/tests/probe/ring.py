"""Ring exchange latency: every chip's partial to the 3 others, 2 lane cores (one per link), by packet size and count."""
import os, sys
import torch, ttnn
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.device import open_mesh, close_mesh

SRC = open(os.path.join(os.path.dirname(__file__), "../../tt/kernels/probe/ring_x.cpp")).read()
ITERS = 200


def run(mesh, lanes, npkt, nbytes):
    slot = npkt * nbytes
    words = (1024 + 4 * slot) // 4
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*l), ttnn.CoreCoord(*l)) for l in lanes])
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                           ttnn.ShardSpec(crs, [1, words], ttnn.ShardOrientation.ROW_MAJOR))
    init = torch.zeros(4, 1, len(lanes), words, dtype=torch.int32)
    for c in range(4):  # chip c's own slot holds a pattern of (chip, lane, word)
        for l in range(len(lanes)):
            o = 256 + c * slot // 4
            init[c, 0, l, o:o + slot // 4] = torch.arange(slot // 4, dtype=torch.int32) + (c + 1) * 10_000_000 + l * 1_000_000
    t = ttnn.from_torch(init, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=mc,
                        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0))
    mpd = ttnn.MeshProgramDescriptor()
    for c in range(4):
        rt = ttnn.RuntimeArgs()
        for h, l in enumerate(lanes):
            v = mesh.worker_core_from_logical_core(ttnn.CoreCoord(*l))
            up, dn = (2, 1) if h == 0 else (1, 2)
            rt[l[0]][l[1]] = [t.buffer_address(), slot, c, up, dn, v.x, v.y, npkt, nbytes, ITERS]
        k = ttnn.KernelDescriptor(kernel_source=SRC, source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                                  core_ranges=crs, compile_time_args=[], runtime_args=rt, config=ttnn.WriterConfigDescriptor())
        prog = ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[])
        node = lambda i: mesh.get_fabric_node_id(ttnn.MeshCoordinate(0, i % 4))
        for h, l in enumerate(lanes):
            for peer in (c + 1, c + 3):
                fab = ttnn.setup_fabric_connection(mesh, node(c), node(peer), h, prog, ttnn.CoreCoord(*l))
                prog.kernels[0].runtime_args[l[0]][l[1]].extend(fab)
        m = ttnn.MeshCoordinate(0, c)
        mpd[ttnn.MeshCoordinateRange(m, m)] = prog
    ttnn.generic_op([t, t], mpd)
    ttnn.synchronize_device(mesh)
    out = torch.stack([ttnn.to_torch(x).to(torch.int64).reshape(len(lanes), words) for x in ttnn.get_device_tensors(t)])
    bad = 0
    want = init[:, 0].sum(0)  # every chip should end up with all four slots
    for c in range(4):
        bad += int((out[c, :, 256:] != want[:, 256:].to(torch.int64)).sum())
    us = out[:, :, 32].float() / ITERS / 1350
    ttnn.deallocate(t)
    return us.max().item(), us.min().item(), bad


if __name__ == "__main__":
    mesh = open_mesh()
    try:
        for lanes in ([(0, 0), (1, 0)], [(5, 0), (6, 0)], [(5, 9), (6, 9)]):
            for npkt, nb in ((1, 64), (1, 3328), (1, 6656), (2, 6656), (13, 512), (13, 1024), (13, 4096), (13, 8192), (26, 8192)):
                if lanes[0] != (0, 0) and (npkt, nb) not in ((1, 64), (1, 6656), (13, 4096)):
                    continue
                hi, lo, bad = run(mesh, lanes, npkt, nb)
                print(f"RING lanes={lanes} pkts={npkt:3d} bytes={nb:5d} per_lane={npkt*nb/1024:6.1f}KB us={lo:6.2f}..{hi:6.2f} bad={bad}", flush=True)
    finally:
        close_mesh(mesh)
