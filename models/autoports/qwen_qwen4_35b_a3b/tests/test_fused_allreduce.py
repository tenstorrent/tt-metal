# SPDX-License-Identifier: Apache-2.0
"""All-reduce microtest over the two chips of the p300 (in-kernel fabric), with per-core timestamps."""
import os
import sys
import time

import torch

import ttnn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from tt.fused.common import CBAlloc, core, crs, ts_read, ts_tensor  # noqa: E402

from models.demos.deepseek_v3_b1.unified_kernel_descriptor import (  # noqa: E402
    PerCoreRuntimeArgsDescriptor,
    UnifiedCompileTimeCoreDescriptor,
    UnifiedKernelDescriptor,
)

KSRC = "models/autoports/qwen_qwen4_35b_a3b/kernels/test_allreduce.cpp"


def sharded(t, dt, md):
    x = ttnn.from_torch(
        t.reshape(-1, t.shape[-1]),
        dtype=dt,
        layout=ttnn.TILE_LAYOUT,
        mesh_mapper=ttnn.ShardTensorToMesh(md, dim=0),
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    return ttnn.to_device(x, md, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def main():
    nlink = int(os.environ.get("NLINK", "2"))
    nrep = int(os.environ.get("NREP", "20"))
    compact = int(os.environ.get("COMPACT", "1"))
    B = int(os.environ.get("B", "1"))
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    md = ttnn.open_mesh_device(ttnn.MeshShape(1, 2))
    try:
        torch.manual_seed(0)
        x = torch.randn(2, 32, 2048)
        t_in = sharded(x, ttnn.bfloat16, md)
        t_out = sharded(torch.zeros(2, 32, 2048), ttnn.bfloat16, md)
        t_ts = ts_tensor(md)
        hc = [core(j) for j in range(64)]
        snd = core(108)
        cores = crs(hc + [snd])
        cb = CBAlloc(cores)
        cb.add("p", "bf16", 1)
        cb.add("g", "bf16", 64)
        cb.add("r", "bf16", 1)
        cb.add("o", "bf16", 1)
        cb.add("ts", "bf16", 2)
        if int(os.environ.get("CBBUF", "1")):
            cb.add("gr", "bf16", 64 * 3)  # G rows 0..31 | R0 32..63 | R1 64..95 (4 KB rows = 2 tiles each)
        named = cb.named_args() + [
            ("sem_g", 0),
            ("sem_r", 1),
            ("sem_rr", 2),
            ("nlink", nlink),
            ("compact", compact),
            ("cbbuf", int(os.environ.get("CBBUF", "1"))),
            ("gsem", int(os.environ.get("GSEM", "1"))),
            ("dstar", int(os.environ.get("DSTAR", "0"))),
        ]
        # gather (rows 0..31) + receive (rows 32..63) buffer: L1 tensor on the AR core, same address on both chips
        l1_cfg = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(crs([snd]), [96, 2048], ttnn.ShardOrientation.ROW_MAJOR),
        )
        t_gr = ttnn.from_torch(
            torch.zeros(64, 2048, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=md,
            memory_config=l1_cfg,
            mesh_mapper=ttnn.ReplicateTensorToMesh(md),
        )
        sn = md.worker_core_from_logical_core(snd)
        table = []
        for j in range(64):
            c = md.worker_core_from_logical_core(core(j))
            table += [c.x, c.y]
        common = [
            t_in.buffer_address(),
            t_out.buffer_address(),
            t_ts.buffer_address(),
            sn.x,
            sn.y,
            int(os.environ.get("SPIN", "0")),
            t_gr.buffer_address(),
            B,
        ] + table
        m0 = md.worker_core_from_logical_core(ttnn.CoreCoord(0, 0))
        m1 = md.worker_core_from_logical_core(ttnn.CoreCoord(10, 5))
        common += [m0.x, m0.y, m1.x, m1.y, 66]
        assert len(common) == 141
        gsems = [ttnn.create_global_semaphore(md, crs([snd]), 0) for _ in range(2)]
        mpds = []
        for par in range(2):
            common_p = common + [ttnn.get_global_semaphore_address(gsems[par]), 32 + 32 * par]
            mpd = ttnn.MeshProgramDescriptor()
            for col in range(2):
                coord = ttnn.MeshCoordinate(0, col)
                other = ttnn.MeshCoordinate(0, 1 - col)
                rt = [(core(j), [j, j]) for j in range(64)] + [(snd, [0, 108])]
                ukd = UnifiedKernelDescriptor(
                    kernel_source=KSRC,
                    core_ranges=cores,
                    ncrisc_named_compile_time_args=named,
                    brisc_named_compile_time_args=named,
                    trisc_named_compile_time_args=named,
                    ncrisc_common_runtime_args=common_p,
                    brisc_common_runtime_args=common_p,
                    trisc_common_runtime_args=[],
                    trisc_compute_config=ttnn.ComputeConfigDescriptor(
                        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True
                    ),
                    unified_compile_time_core_descriptors=[
                        UnifiedCompileTimeCoreDescriptor("is_hc", crs(hc), 1, 0),
                        UnifiedCompileTimeCoreDescriptor("is_snd", crs([snd]), 1, 0),
                    ],
                    per_core_runtime_args_descriptor=PerCoreRuntimeArgsDescriptor(ncrisc_args=rt, brisc_args=rt),
                    noc_mode=ttnn.NOC_MODE.DM_DYNAMIC_NOC,
                )
                kr = ukd.get_kernel_descriptors()
                sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0) for i in range(3)]
                prog = ttnn.ProgramDescriptor(kernels=kr.kernels, cbs=cb.descs, semaphores=sems)
                g = kr.get_group_by_arg("is_snd", 1)
                src = md.get_fabric_node_id(coord)
                dst = md.get_fabric_node_id(other)
                for kidx, link in ((g.ncrisc_kernel_index, 0), (g.brisc_kernel_index, 1)):
                    if link >= nlink:
                        continue
                    args = prog.kernels[kidx].runtime_args[snd.x][snd.y]
                    args.extend([int(dst.mesh_id), int(dst.chip_id)])
                    args.extend(ttnn.setup_fabric_connection(md, src, dst, link, prog, snd))
                mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog
            mpds.append(mpd)
        io = [t_in, t_out, t_ts, t_gr]
        t0 = time.time()
        ttnn.generic_op(io, mpds[0])
        ttnn.synchronize_device(md)
        print(f"first run {time.time()-t0:.2f} s")
        out = ttnn.to_torch(t_out, mesh_composer=ttnn.ConcatMeshToTensor(md, dim=0)).float().view(2, 32, 2048)
        gold = x[0].bfloat16().float() + x[1].bfloat16().float()
        rows = B if compact else 32
        for c in range(2):
            print(f"chip{c}: maxabs {(out[c,:rows]-gold[:rows]).abs().max():.4f}")
        t0 = time.time()
        for i in range(nrep):
            ttnn.generic_op(io, mpds[(i + 1) % 2])
        ttnn.synchronize_device(md)
        print(f"avg wall {(time.time()-t0)/nrep*1e6:.1f} us (untraced)")
        ts = ts_read(t_ts, md)
        for c in range(2):
            t0 = ts[c, :64, :, 0].min()
            rel = lambda v: (v - t0)
            print(
                f"chip{c} (ticks from first HC start): sender start {rel(ts[c,108,0,0])}, gathered {rel(ts[c,108,0,1])}, "
                f"link0 done {rel(ts[c,108,0,2])}, link1 done {rel(ts[c,108,1,2])}, all recv {rel(ts[c,108,1,3])}; HC: local ready max {rel(ts[c,:64,0,1].max())}, "
                f"remote recv min/max {rel(ts[c,:64,0,2].min())}/{rel(ts[c,:64,0,2].max())}, out ready max {rel(ts[c,:64,1,2].max())}"
            )
    finally:
        ttnn.close_mesh_device(md)


if __name__ == "__main__":
    main()
