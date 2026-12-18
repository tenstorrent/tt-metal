"""Probe: multicast bandwidth from one core outside the worker rectangle to rectangles of various shapes."""
import torch

import ttnn
from models.autoports.google_gemma_4_12b_it.tt.fused.smm import crs

K = "models/autoports/google_gemma_4_12b_it/tt/kernels/probe/mcast_probe.cpp"


def run(mesh, src, rects, nbytes, chunk, noc, iters=8):
    v = lambda c: mesh.worker_core_from_logical_core(ttnn.CoreCoord(*c))
    all_cores = crs([src])
    for (x0, y0), (x1, y1) in rects:
        all_cores = all_cores.merge(ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1))}))
    out = ttnn.from_torch(
        torch.zeros(1, 32, dtype=torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )
    rt = ttnn.RuntimeArgs()
    args = [len(rects)]
    for (x0, y0), (x1, y1) in rects:
        a, b = v((x0, y0)), v((x1, y1))
        args += [a.x, a.y, b.x, b.y, (x1 - x0 + 1) * (y1 - y0 + 1)]
    rt[src[0]][src[1]] = args + [out.buffer_address()]
    cbs = [
        ttnn.CBDescriptor(
            total_size=nbytes,
            core_ranges=all_cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=2048)],
        ),
        ttnn.CBDescriptor(
            total_size=128,
            core_ranges=crs([src]),
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=1, data_format=ttnn.uint32, page_size=128)],
        ),
    ]
    kern = ttnn.KernelDescriptor(
        kernel_source=K,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs([src]),
        compile_time_args=[0, nbytes, chunk, iters, 1] + ttnn.TensorAccessorArgs(out).get_compile_time_args(),
        runtime_args=rt,
        config=ttnn.DataMovementConfigDescriptor(
            processor=ttnn.DataMovementProcessor.RISCV_0,
            noc=ttnn.NOC.RISCV_0_default if noc == 0 else ttnn.NOC.RISCV_1_default,
        ),
    )
    prog = ttnn.ProgramDescriptor(kernels=[kern], cbs=cbs, semaphores=[])
    ttnn.generic_op([out, out], prog)
    ttnn.synchronize_device(mesh)
    cyc = ttnn.to_torch(ttnn.get_device_tensors(out)[0]).to(torch.int64)[0, :iters] & 0xFFFFFFFF
    us = cyc[1:].float().median().item() / 1350.0
    ncores = sum((x1 - x0 + 1) * (y1 - y0 + 1) for (x0, y0), (x1, y1) in rects)
    print(
        f"src={src} rects={rects} ({ncores} cores) {nbytes//1024}KB chunk={chunk} noc={noc}: {us:.2f} us "
        f"-> {nbytes/us/1e3:.1f} GB/s per dest",
        flush=True,
    )
    ttnn.deallocate(out)


def main():
    ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 2))
    try:
        full = [((0, 0), (9, 9))]
        lr = [((0, 0), (2, 9)), ((7, 0), (9, 9))]
        for noc in (0, 1):
            for chunk in (2048, 8192, 16384):
                run(mesh, (10, 6), full, 245760, chunk, noc)
        for noc in (0, 1):
            run(mesh, (10, 6), lr, 245760, 8192, noc)
            run(mesh, (10, 6), [((0, 0), (2, 9))], 245760, 8192, noc)
            run(mesh, (10, 6), [((0, 0), (9, 0))], 245760, 8192, noc)
            run(mesh, (10, 6), [((0, 0), (0, 9))], 245760, 8192, noc)
            run(mesh, (10, 6), [((5, 5), (5, 5))], 245760, 8192, noc)
            run(mesh, (5, 5), [((0, 0), (4, 4))], 245760, 8192, noc)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
