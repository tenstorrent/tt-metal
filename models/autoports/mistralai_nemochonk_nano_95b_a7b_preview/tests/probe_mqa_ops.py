"""Probe: speed of in-tree ops usable for the MQA/DSA stage (topk_large_indices, indexer_score_dsa, sparse_sdpa)."""
import sys, time, torch, ttnn

def time_trace(mesh, fn, reps=20, iters=5):
    fn(); ttnn.synchronize_device(mesh)
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    try:
        for _ in range(reps): fn()
    finally:
        ttnn.end_trace_capture(mesh, tid, cq_id=0)
    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False); ttnn.synchronize_device(mesh)
    t = time.perf_counter()
    for _ in range(iters): ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(mesh)
    dt = time.perf_counter() - t
    ttnn.release_trace(mesh, tid)
    return dt / (reps * iters) * 1e6

def rep(mesh, t, dtype, layout):
    x = ttnn.from_torch(t, dtype=dtype, layout=layout, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
    return ttnn.to_device(x, mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)

def p_topk(mesh, rows, T, k=2048):
    x = rep(mesh, torch.randn(1, 1, rows, T), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
    out = ttnn.experimental.topk_large_indices(x, k=k)
    got = ttnn.to_torch(ttnn.get_device_tensors(out)[0]).view(rows, k).long()
    ref = torch.topk(ttnn.to_torch(ttnn.get_device_tensors(x)[0]).float().view(rows, T), k, dim=-1).indices
    agree = sum(len(set(got[r].tolist()) & set(ref[r].tolist())) for r in range(min(rows, 4))) / (min(rows, 4) * k)
    us = time_trace(mesh, lambda: ttnn.experimental.topk_large_indices(x, k=k), reps=5 if T * rows > 4e7 else 20)
    print(f"RES topk rows={rows} T={T} us={us:.1f} set_agree={agree:.4f}", flush=True)

def p_idx(mesh, Sq, T, kdt):
    q = rep(mesh, torch.randn(1, 4, Sq, 128), ttnn.bfloat16, ttnn.TILE_LAYOUT)
    k = rep(mesh, torch.randn(1, 1, T, 128), kdt, ttnn.TILE_LAYOUT)
    w = rep(mesh, torch.randn(1, 1, Sq, 4), ttnn.bfloat16, ttnn.TILE_LAYOUT)
    st = T - Sq
    f = lambda: ttnn.experimental.indexer_score_dsa(q, k, w, chunk_start_idx=st)
    out = f()
    sc = ttnn.to_torch(ttnn.get_device_tensors(out)[0]).float()
    qq = ttnn.to_torch(ttnn.get_device_tensors(q)[0]).float(); kk = ttnn.to_torch(ttnn.get_device_tensors(k)[0]).float()
    ww = ttnn.to_torch(ttnn.get_device_tensors(w)[0]).float()
    ref = torch.einsum("hsd,td->hst", qq[0], kk[0, 0]).relu()
    ref = torch.einsum("hst,sh->st", ref, ww[0, 0])
    last = sc.view(Sq, -1)[-1, :T]; rl = ref[-1]
    err = ((last - rl).abs().max() / rl.abs().max()).item()
    us = time_trace(mesh, f, reps=5 if Sq * T > 1e8 else 20)
    print(f"RES idxscore Sq={Sq} T={T} kdt={kdt} us={us:.1f} relerr_lastrow={err:.4f} out={list(out.shape)}", flush=True)

def p_ssdpa(mesh, H, S, T, topk=2048):
    q = rep(mesh, torch.randn(1, H, S, 512), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
    kv = rep(mesh, torch.randn(1, 1, T, 512), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
    idx = torch.stack([torch.randperm(T)[:topk] for _ in range(S)]).view(1, 1, S, topk).to(torch.int32)
    it = ttnn.from_torch(idx, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
    it = ttnn.to_device(it, mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    f = lambda: ttnn.transformer.sparse_sdpa(q, kv, it, 256, kv_format=ttnn.transformer.SparseKVFormat.BF16, scale=1 / 16)
    out = f()
    us = time_trace(mesh, f, reps=3, iters=3)
    print(f"RES sparse_sdpa H={H} S={S} T={T} us={us:.1f} out={list(out.shape)}", flush=True)

def main():
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4))
    which = sys.argv[1:] or ["topk", "idx", "ssdpa"]
    try:
        if "topk" in which:
            for rows, T in [(1, 4096), (1, 32768), (16, 32768), (1, 262144), (1, 1048576), (16, 4096), (128, 32768)]:
                try: p_topk(mesh, rows, T)
                except Exception as e: print("ERR topk", rows, T, str(e)[:300], flush=True)
        if "idx" in which:
            for Sq, T, kdt in [(32, 4096, ttnn.bfloat8_b), (32, 32768, ttnn.bfloat8_b), (32, 32768, ttnn.bfloat16),
                               (4096, 4096, ttnn.bfloat8_b), (128, 32768, ttnn.bfloat8_b)]:
                try: p_idx(mesh, Sq, T, kdt)
                except Exception as e: print("ERR idx", Sq, T, str(e)[:300], flush=True)
        if "ssdpa" in which:
            for H, S, T in [(32, 128, 4096), (32, 4096, 8192)]:
                try: p_ssdpa(mesh, H, S, T)
                except Exception as e: print("ERR ssdpa", H, S, T, str(e)[:300], flush=True)
    finally:
        ttnn.close_mesh_device(mesh)

main()
