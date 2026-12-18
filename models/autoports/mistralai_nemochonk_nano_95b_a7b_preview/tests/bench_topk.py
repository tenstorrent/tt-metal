"""Device job: per-chip top-32 of the sampler logits (bf16 [1,1,32,65536] per chip) -- stock ttnn.topk (279 us in the
traced sampler step, prof_sampler) against a two-stage block top-k built from ttnn ops:

  view the row as G blocks [1,G,32,65536/G] (same tile order: a free reshape), top-32 per block (G tile rows run in
  parallel), view the G x 32 candidates as [1,1,32,32G] (same tile order again), global index = local + block * width,
  top-32 of the candidates, gather their global indices.
Exact: the top-32 of a row lie in the union of its blocks' top-32 (values; the index among equal values may differ,
which the sampler's tie-break already handles).

  python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tests.bench_topk
"""
from __future__ import annotations

import sys
import time

import torch

import ttnn

from ..tt.common import close_mesh, open_mesh

ROWS, W, K, N = 32, 65536, 32, 200
FAIL = []


def check(cond, msg):
    print(("ok   " if cond else "FAIL ") + msg, flush=True)
    if not cond:
        FAIL.append(msg)


def timed(mesh, fn, n=N):
    fn()
    ttnn.synchronize_device(mesh)
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    fn()
    ttnn.end_trace_capture(mesh, tid, cq_id=0)
    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
    t0 = time.perf_counter()
    for _ in range(n):
        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(mesh)
    us = (time.perf_counter() - t0) / n * 1e6
    ttnn.release_trace(mesh, tid)
    return us


class BlockTopK:
    def __init__(self, mesh, G):
        self.G, self.bw = G, W // G
        off = (torch.arange(G * K) // K * self.bw).to(torch.int32).reshape(1, 1, 1, G * K).expand(1, 1, ROWS, G * K)
        self.off = ttnn.from_torch(off.contiguous(), dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=mesh,
                                   memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                   mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))

    def __call__(self, x):
        xb = ttnn.reshape(x, (1, self.G, ROWS, self.bw))
        v1, i1 = ttnn.topk(xb, k=K, dim=-1, stable=False)
        v1 = ttnn.reshape(v1, (1, 1, ROWS, self.G * K))
        i32 = ttnn.typecast(i1, ttnn.int32)
        ttnn.deallocate(i1)
        gi = ttnn.add(ttnn.reshape(i32, (1, 1, ROWS, self.G * K)), self.off)
        ttnn.deallocate(i32)
        v2, i2 = ttnn.topk(v1, k=K, dim=-1, stable=False)
        ttnn.deallocate(v1)
        idx = ttnn.gather(gi, -1, index=i2)  # index: topk's uint16 positions in the candidate row
        ttnn.deallocate(gi)
        return v2, idx


def main():
    mesh = open_mesh()
    try:
        g = torch.Generator().manual_seed(7)
        cases = {"randn": torch.randn(ROWS, 4 * W, generator=g) * 2.0}
        peaked = torch.randn(ROWS, 4 * W, generator=g)
        peaked[:, torch.randint(0, 4 * W, (200,), generator=g)] += 12.0  # a few dominant tokens, some per block
        cases["peaked"] = peaked
        clustered = torch.randn(ROWS, 4 * W, generator=g)
        clustered[:, 1000:1100] += 10.0  # the whole top-32 inside one block of one chip
        cases["clustered"] = clustered
        x = ttnn.empty((1, 1, ROWS, W), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                       memory_config=ttnn.DRAM_MEMORY_CONFIG)
        comp = ttnn.ConcatMeshToTensor(mesh, dim=3)
        impls = {"stock": lambda t: ttnn.topk(t, k=K, dim=-1, stable=False)}
        for G in (16, 32, 64, 128):
            impls[f"block{G}"] = BlockTopK(mesh, G)
        for cname, host in cases.items():
            hb = host.to(torch.bfloat16)
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(hb.reshape(1, 1, ROWS, 4 * W), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=3)), x)
            shards = hb.float().reshape(ROWS, 4, W)
            want = torch.topk(shards, K, dim=-1).values  # [ROWS, 4, K] per chip
            for name, fn in impls.items():
                try:
                    v, i = fn(x)
                    vv = ttnn.to_torch(v, mesh_composer=comp).reshape(ROWS, 4, K).float()
                    ii = ttnn.to_torch(i, mesh_composer=comp).reshape(ROWS, 4, K).to(torch.int64)
                    ttnn.deallocate(v)
                    ttnn.deallocate(i)
                    vals_ok = torch.equal(vv.sort(-1, descending=True).values, want)
                    idx_ok = torch.equal(torch.gather(shards, -1, ii), vv)
                    distinct = all(len(set(ii[r, c].tolist())) == K for r in range(ROWS) for c in range(4))
                    check(vals_ok and idx_ok and distinct, f"{cname} {name}: top-{K} values, indices point at them, "
                          f"distinct (vals {vals_ok} idx {idx_ok} distinct {distinct})")
                except Exception as e:  # noqa: BLE001
                    check(False, f"{cname} {name}: raised {type(e).__name__}: {str(e)[:300]}")
        for name, fn in impls.items():
            def run(fn=fn):
                v, i = fn(x)
                ttnn.deallocate(v)
                ttnn.deallocate(i)

            try:
                print(f"TIME {name:10s} {timed(mesh, run):8.1f} us per traced replay", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"TIME {name:10s} failed: {type(e).__name__}: {str(e)[:300]}", flush=True)
        print(f"TIME reshape-only {timed(mesh, lambda: ttnn.reshape(x, (1, 64, ROWS, W // 64))):8.1f} us", flush=True)
    finally:
        close_mesh(mesh)
    print(f"RESULT {'PASS' if not FAIL else 'FAIL'} ({len(FAIL)} failures)")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
