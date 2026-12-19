"""Bound for a sequence-parallel prefill layout: row-parallel matmul (o-proj, down-proj) + all-reduce as the model runs
it (minimal_matmul + ttnn.all_reduce) vs the fused matmul + reduce-scatter (ttnn.experimental.matmul_reduce_scatter_prefill,
partials summed in fp32 on the hop) over rows, alone and followed by an all-gather of the rows (same result layout).
Traced timing per variant; outputs compared with the reference path.

Usage: python tests/probe_mmrs.py   env: MR_M (rows, "4096,1024,256"), MR_REPS (traced replays, 20)
"""
import os
import sys
import time

import torch

import ttnn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))))
from models.autoports.google_gemma_4_12b_it.tests.test_prefill import open_mesh  # noqa: E402

H = 3840
SHAPES = {"o": 2048, "down": 7680}  # K per chip (TP=2 row-parallel)


def ck():
    return ttnn.init_device_compute_kernel_config(
        ttnn.device.Arch.BLACKHOLE,
        math_fidelity=ttnn.MathFidelity.HiFi2,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
        math_approx_mode=False,
    )


def timed(mesh, fn, reps):
    out = fn()  # compile
    ttnn.deallocate(out)
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    out = fn()
    ttnn.end_trace_capture(mesh, tid, cq_id=0)
    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
    t = time.perf_counter()
    for _ in range(reps):
        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(mesh)
    dt = (time.perf_counter() - t) / reps
    ttnn.release_trace(mesh, tid)
    return dt, out


def host(t, mesh):
    return ttnn.to_torch(t, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0)).float()


def main():
    Ms = [int(x) for x in os.environ.get("MR_M", "4096,1024,256").split(",")]
    reps = int(os.environ.get("MR_REPS", "20"))
    mesh = open_mesh()
    try:
        cfg = ck()
        for name, K in SHAPES.items():
            torch.manual_seed(0)
            w = torch.randn(2, K, H) * 0.02
            wt = ttnn.from_torch(
                w.unsqueeze(1),
                dtype=ttnn.bfloat8_b,
                layout=ttnn.TILE_LAYOUT,
                device=mesh,
                mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
            )
            wt = ttnn.reshape(wt, (K, H))
            for M in Ms:
                a = torch.randn(2, M, K)
                at = ttnn.from_torch(
                    a.unsqueeze(1),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    device=mesh,
                    mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
                )
                at = ttnn.reshape(at, (1, 1, M, K))

                def ref():
                    p = ttnn.experimental.minimal_matmul(at, wt, compute_kernel_config=cfg, dtype=ttnn.bfloat16)
                    o = ttnn.all_reduce(p, cluster_axis=1, topology=ttnn.Topology.Linear)
                    ttnn.deallocate(p)
                    return o

                def rs():
                    return ttnn.experimental.matmul_reduce_scatter_prefill(
                        at,
                        wt,
                        cluster_axis=1,
                        scatter_dim=-2,
                        topology=ttnn.Topology.Linear,
                        compute_kernel_config=ttnn.ComputeConfigDescriptor(
                            math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True, math_approx_mode=False
                        ),
                    )

                def rs_ag():
                    r = rs()
                    o = ttnn.all_gather(r, dim=2, cluster_axis=1, topology=ttnn.Topology.Linear)
                    ttnn.deallocate(r)
                    return o

                def mm():
                    return ttnn.experimental.minimal_matmul(at, wt, compute_kernel_config=cfg, dtype=ttnn.bfloat16)

                res = {}
                for vn, fn in (("mm only", mm), ("mm+all_reduce", ref), ("mm_rs", rs), ("mm_rs+all_gather", rs_ag)):
                    try:
                        dt, out = timed(mesh, fn, reps)
                        res[vn] = (dt, host(out, mesh))
                        ttnn.deallocate(out)
                        print(f"{name} M={M}: {vn:18s} {dt*1e3:7.3f} ms", flush=True)
                    except Exception as e:  # noqa
                        msg = " | ".join(x for x in str(e).splitlines() if x.strip() and "backtrace" not in x)[:600]
                        print(f"{name} M={M}: {vn:18s} FAILED {msg}", flush=True)
                gold = (a.double() @ w.double()).sum(0).float()  # fp32 sum of both chips' partials
                for vn in ("mm+all_reduce", "mm_rs+all_gather"):
                    if vn in res:
                        o = res[vn][1].reshape(2, M, H)[0]
                        err = (o - gold).abs().max().item()
                        rel = ((o - gold).norm() / gold.norm()).item()
                        print(f"   {vn}: max |err| {err:.4f}  rel {rel:.2e}", flush=True)
                ttnn.deallocate(at)
            ttnn.deallocate(wt)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
