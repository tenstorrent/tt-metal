"""Probe: time of each sampler op (traced)."""
import time

import torch

import ttnn
from models.autoports.google_gemma_4_12b_it.tt.fused import lm_head as lm


def timed(mesh, fn, n=10):
    fn()
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    for _ in range(n):
        fn()
    ttnn.end_trace_capture(mesh, tid, cq_id=0)
    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
    t = time.perf_counter()
    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
    dt = (time.perf_counter() - t) / n
    ttnn.release_trace(mesh, tid)
    return dt * 1e6


ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 2), trace_region_size=64 << 20)
try:
    for W, dt in (
        (131072, ttnn.float32),
        (65536, ttnn.float32),
        (65536, ttnn.bfloat16),
        (2048, ttnn.float32),
        (1536, ttnn.float32),
        (4096, ttnn.float32),
    ):
        x = ttnn.from_torch(
            torch.randn(1, 1, 32, W),
            dtype=dt,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        try:
            print(
                f"topk W={W} {dt}: {timed(mesh, lambda: ttnn.topk(x, k=64, dim=-1, largest=True, sorted=True)):.1f} us",
                flush=True,
            )
        except Exception as e:
            print(f"topk W={W} {dt}: fail {str(e)[:200]}", flush=True)
    S = lm.Sampler(mesh)
    lg = ttnn.from_torch(
        torch.randn(1, 1, 32, 262144),
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=3),
    )
    vals = ttnn.from_torch(
        torch.randn(1, 1, 32, 64),
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )
    print(
        f"all_gather [32,64] fp32: {timed(mesh, lambda: ttnn.all_gather(vals, dim=3, cluster_axis=1, topology=ttnn.Topology.Linear)):.1f} us",
        flush=True,
    )
    gv, gi = S.candidates(lg)

    def rest():
        mx = ttnn.max(gv, dim=-1, keepdim=True)
        rel = ttnn.subtract(gv, mx)
        relb = ttnn.typecast(rel, ttnn.bfloat16)
        gi_rm = ttnn.to_layout(gi, ttnn.ROW_MAJOR_LAYOUT)
        ttnn.manual_seed(seeds=S.seeds, user_ids=S.uids)
        return ttnn.sampling(relb, gi_rm, k=S.k, p=S.p, temp=S.t)

    print(f"candidates: {timed(mesh, lambda: S.candidates(lg)):.1f} us", flush=True)
    print(f"rest: {timed(mesh, rest):.1f} us", flush=True)
finally:
    ttnn.close_mesh_device(mesh)
    ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
