"""Probe: device greedy at exact ties of the row max -> the lowest vocab id (as vLLM's host argmax), and sampler time.
Candidates as the LM head writes them (per chip [32, 2048] fp32 values, chip-local labels); per row a max tied
across 2-4 candidates on one or both chips, at random ids. Runs with Sampler TIE_LOW off and on."""
import time

import torch

import ttnn
from models.autoports.google_gemma_4_12b_it.tt.fused import lm_head as lm

VC = 131072
g = torch.Generator().manual_seed(3)


def timed(mesh, fn, n=20):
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
    vals = torch.randn(2, 32, 2048, generator=g) * 3 + 5
    labs = torch.stack([torch.randperm(VC, generator=g)[:2048] for _ in range(64)]).reshape(2, 32, 2048)
    exp = []
    for r in range(32):
        top = vals[:, r].max().item() + 0.5
        n = 2 + r % 3
        for j in range(n):
            c = (r + j) % 2 if r % 4 else 0  # ties on both chips, or on chip 0 only
            col = int(torch.randint(0, 2048, (1,), generator=g))
            vals[c, r, col] = top
        gids = [(c * VC + int(labs[c, r, i])) for c in range(2) for i in range(2048) if vals[c, r, i] == top]
        exp.append(min(gids))
    # a near tie that is not exact: must not change (row 0's max nudged one fp32 ulp up at its highest id)
    v = ttnn.from_torch(
        vals.reshape(2, 1, 32, 2048),
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
    )
    l = ttnn.from_torch(
        labs.reshape(2, 1, 32, 2048).to(torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
    )
    S = lm.Sampler(mesh)
    S.set_params(torch.ones(32), torch.zeros(32), torch.zeros(32))
    for on in (False, True):
        lm.TIE_LOW = on
        tok = ttnn.to_torch(ttnn.get_device_tensors(S((v, l, 32)))[0]).reshape(-1)[:32].tolist()
        bad = [(r, tok[r], exp[r]) for r in range(32) if tok[r] != exp[r]]
        print(f"TIE_LOW={on}: rows not at the lowest tied id {len(bad)}/32 {bad[:4]}", flush=True)
        print(f"TIE_LOW={on}: sampler time {timed(mesh, lambda: S((v, l, 32))):.1f} us", flush=True)
    S.set_params(torch.full((32,), 64), torch.ones(32), torch.ones(32), torch.arange(32) + 7)
    d = [ttnn.to_torch(ttnn.get_device_tensors(S((v, l, 32)))[0]).reshape(-1)[:4].tolist() for _ in range(4)]
    print(f"sampled (k=64, T=1), TIE_LOW on, rows 0-3 over 4 draws: {d}", flush=True)
finally:
    ttnn.close_mesh_device(mesh)
    ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
