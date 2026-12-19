"""Probe ttnn ops the prefill path uses: matmul variants (bf16 x bfp8), chunked paged SDPA (sliding hd256 GQA, global
hd512), paged_fill_cache, rotary_embedding_hf, all_reduce. Correctness vs torch and timings."""
import sys
import time

import torch

import ttnn

R = {}


def pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return torch.corrcoef(torch.stack([a, b]))[0, 1].item()


def tm(f, mesh, it=5):
    f()
    ttnn.synchronize_device(mesh)
    t = time.perf_counter()
    for _ in range(it):
        f()
    ttnn.synchronize_device(mesh)
    return (time.perf_counter() - t) / it


def rep(mesh, x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT):
    return ttnn.from_torch(x, dtype=dtype, layout=layout, device=mesh, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))


def back(t, mesh):
    return ttnn.to_torch(t, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0))


def ck(fid, acc=True, pk=False):
    return ttnn.init_device_compute_kernel_config(
        ttnn.device.Arch.BLACKHOLE, math_fidelity=fid, math_approx_mode=False, fp32_dest_acc_en=acc, packer_l1_acc=pk
    )


def probe_mm(mesh):
    for M, K, N in [(4096, 3840, 4096), (4096, 3840, 15360), (4096, 7680, 3840)]:
        x = torch.randn(1, 1, M, K)
        w = torch.randn(1, 1, K, N) * 0.02
        xt = rep(mesh, x)
        wt = rep(mesh, w, ttnn.bfloat8_b)
        ref = (x @ w)[0, 0]
        flops_tiles = (M // 32) * (K // 32) * (N // 32)
        for fid in (ttnn.MathFidelity.LoFi, ttnn.MathFidelity.HiFi2):
            for name, f in [
                ("matmul", lambda: ttnn.matmul(xt, wt, compute_kernel_config=ck(fid), dtype=ttnn.bfloat16)),
                (
                    "minimal",
                    lambda: ttnn.experimental.minimal_matmul(
                        xt, wt, compute_kernel_config=ck(fid), dtype=ttnn.bfloat16
                    ),
                ),
            ]:
                try:
                    o = f()
                    p = pcc(back(o, mesh)[0, 0], ref)
                    t = tm(f, mesh)
                    cyc = 16 if fid == ttnn.MathFidelity.LoFi else 32
                    floor = flops_tiles * cyc / (110 * 1.35e9)
                    print(
                        f"MM {M}x{K}x{N} {name} {fid}: {t*1e3:.2f} ms floor {floor*1e3:.2f} util {floor/t:.2f} pcc {p:.5f}",
                        flush=True,
                    )
                except Exception as e:
                    print(f"MM {M}x{K}x{N} {name} {fid}: FAIL {str(e)[:300]}", flush=True)


def ref_attn(q, K, V, qpos0, window=None):
    # q [nh,S,hd] at positions qpos0.., K/V [nkv, T, hd] at positions 0..T-1
    nh, S, hd = q.shape
    nkv = K.shape[0]
    g = nh // nkv
    Kx = K.repeat_interleave(g, 0)
    Vx = V.repeat_interleave(g, 0)
    s = q @ Kx.transpose(-1, -2)
    qp = torch.arange(qpos0, qpos0 + S)[:, None]
    kp = torch.arange(K.shape[1])[None]
    ok = kp <= qp
    if window:
        ok &= kp > qp - window
    s = s.masked_fill(~ok, float("-inf"))
    return torch.softmax(s, -1) @ Vx


def probe_sdpa(mesh, kind, start, S, qc, kc, nblocks=600, approx=False, acc=True, fid=None):
    torch.manual_seed(0)
    if kind == "sliding":
        nh, nkv, hd, bs, win = 8, 4, 256, 64, 1024
    else:
        nh, nkv, hd, bs, win = 8, 1, 512, 256, None
    T = start + S
    nb = (T + bs - 1) // bs
    perm = torch.randperm(nblocks - 1)[:nb] + 1  # never block 0
    # K,V normalized like the model (rms-normed rows)
    Kf = torch.nn.functional.normalize(torch.randn(nkv, T, hd), dim=-1) * hd**0.5
    Vf = torch.nn.functional.normalize(torch.randn(nkv, T, hd), dim=-1) * hd**0.5
    q = torch.nn.functional.normalize(torch.randn(nh, S, hd), dim=-1) * hd**0.5 * 0.05
    cache_k = torch.zeros(nblocks, nkv, bs, hd)
    cache_v = torch.zeros(nblocks, nkv, bs, hd)
    for j in range(nb):
        seg = slice(j * bs, min(T, (j + 1) * bs))
        n = seg.stop - seg.start
        cache_k[perm[j], :, :n] = Kf[:, seg]
        cache_v[perm[j], :, :n] = Vf[:, seg]
    pt = torch.zeros(1, 4096 if kind == "sliding" else 1024, dtype=torch.int32)
    pt[0, :nb] = perm.int()
    if kind == "sliding":
        # vLLM style: blocks fully outside the window of `start` are the null block 0
        skipped = max(0, start - win + 1) // bs
        pt[0, :skipped] = 0
    ttk = rep(mesh, cache_k, ttnn.bfloat8_b)
    ttv = rep(mesh, cache_v, ttnn.bfloat8_b)
    ttpt = rep(mesh, pt, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
    ttq = rep(mesh, q[None])
    import os

    g = os.environ.get("GB_GRID")  # "XxY" sub-grid, e.g. 8x8
    grid = ttnn.CoreCoord(*map(int, g.split("x"))) if g else mesh.compute_with_storage_grid_size()
    pc = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=grid,
        q_chunk_size=qc,
        k_chunk_size=kc,
        exp_approx_mode=approx,
    )

    def f():
        return ttnn.transformer.chunked_scaled_dot_product_attention(
            ttq,
            ttk,
            ttv,
            ttpt,
            start,
            scale=1.0,
            program_config=pc,
            compute_kernel_config=ck(fid or ttnn.MathFidelity.HiFi2, acc),
            sliding_window_size=win,
        )

    try:
        o = back(f(), mesh)[0]
        # GB_NOREF=1: timing only (the fp32 reference of a long prefix does not fit host RAM)
        p = pcc(o, ref_attn(q, Kf, Vf, start, win)) if os.environ.get("GB_NOREF") != "1" else float("nan")
        t = tm(f, mesh, 3)
        print(
            f"SDPA {kind} start={start} S={S} qc={qc} kc={kc}: {t*1e3:.2f} ms pcc {p:.5f} nan {o.isnan().any().item()}",
            flush=True,
        )
    except Exception as e:
        print(f"SDPA {kind} start={start} S={S} qc={qc} kc={kc}: FAIL {str(e)[:400]}", flush=True)


def probe_fill(mesh):
    nb, bs, hd, nkv = 64, 64, 256, 4
    S = 256
    cache = rep(mesh, torch.zeros(nb, nkv, bs, hd), ttnn.bfloat8_b)
    x = torch.randn(1, nkv, S, hd)
    pt = torch.tensor([[7, 3, 9, 11, 0, 0, 0, 0]], dtype=torch.int32)
    ttnn.experimental.paged_fill_cache(
        cache, rep(mesh, x, ttnn.bfloat8_b), rep(mesh, pt, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
    )
    c = back(cache, mesh)[:nb]
    got = torch.cat([c[b] for b in [7, 3, 9, 11]], 1)
    print("FILL pcc", pcc(got, x[0]), flush=True)


def probe_rope(mesh):
    S, hd, nh = 256, 256, 8
    x = torch.randn(1, nh, S, hd)
    pos = torch.arange(1000, 1000 + S).float()
    inv = 1.0 / (10000 ** (torch.arange(0, hd, 2).float() / hd))
    f = torch.outer(pos, inv)
    emb = torch.cat([f, f], -1)
    cos, sin = emb.cos(), emb.sin()
    h = hd // 2
    rot = torch.cat([-x[..., h:], x[..., :h]], -1)
    ref = x * cos + rot * sin
    o = ttnn.experimental.rotary_embedding_hf(rep(mesh, x), rep(mesh, cos[None, None]), rep(mesh, sin[None, None]))
    print("ROPE_HF pcc", pcc(back(o, mesh)[:1], ref), flush=True)


def probe_ar_links(mesh):
    """all_reduce time by num_links (None = op default) at the prefill payloads, traced (no dispatch)."""
    for S in (256, 4096):
        x = torch.randn(2, 1, S, 3840)
        xt = ttnn.from_torch(
            x,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
        )
        for nl in (None, 1, 2, 3, 4):
            try:
                f = lambda: ttnn.all_reduce(xt, cluster_axis=1, topology=ttnn.Topology.Linear, num_links=nl)
                o = back(f(), mesh)
                ok = min(pcc(o[0], x.sum(0)), pcc(o[1], x.sum(0)))
                ttnn.synchronize_device(mesh)
                it = 20
                tid = ttnn.begin_trace_capture(mesh, cq_id=0)
                for _ in range(it):
                    y = f()
                    ttnn.deallocate(y)
                ttnn.end_trace_capture(mesh, tid, cq_id=0)
                ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
                t = time.perf_counter()
                ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
                dt = (time.perf_counter() - t) / it
                ttnn.release_trace(mesh, tid)
                mb = S * 3840 * 2 / 1e6
                print(f"AR S={S} ({mb:.1f} MB) num_links={nl}: pcc {ok:.5f} traced {dt*1e6:.1f} us", flush=True)
            except Exception as e:
                print(f"AR S={S} num_links={nl}: FAIL {str(e)[:200]}", flush=True)


def probe_ar(mesh):
    for S in (128, 1024, 4096):
        x = torch.randn(2, 1, S, 3840)
        xt = ttnn.from_torch(
            x,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
        )
        try:
            f = lambda: ttnn.all_reduce(xt, cluster_axis=1, topology=ttnn.Topology.Linear)
            o = back(f(), mesh)
            print(
                f"AR S={S}: pcc {pcc(o[0], x.sum(0)):.5f} {pcc(o[1], x.sum(0)):.5f} t {tm(f, mesh)*1e3:.2f} ms",
                flush=True,
            )
        except Exception as e:
            print(f"AR S={S}: FAIL {str(e)[:300]}", flush=True)


def main():
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 2), l1_small_size=24576, trace_region_size=128 << 20)
    try:
        print("grid", mesh.compute_with_storage_grid_size(), flush=True)
        what = sys.argv[1:] or ["mm", "sdpa", "fill", "rope", "ar"]
        if "fill" in what:
            probe_fill(mesh)
        if "rope" in what:
            probe_rope(mesh)
        if "ar" in what:
            probe_ar(mesh)
        if "arl" in what:
            probe_ar_links(mesh)
        if "sdpa" in what:
            for qc, kc in [(128, 128), (256, 256), (64, 128)]:
                probe_sdpa(mesh, "sliding", 0, 2048, qc, kc)
            probe_sdpa(mesh, "sliding", 2048, 2048, 256, 256)
            probe_sdpa(mesh, "sliding", 16384, 2048, 256, 256, nblocks=400)
            for qc, kc in [(64, 64), (128, 128), (128, 256), (256, 256)]:
                probe_sdpa(mesh, "global", 0, 2048, qc, kc, nblocks=64)
            probe_sdpa(mesh, "global", 2048, 2048, 128, 128, nblocks=64)
        if "mm" in what:
            probe_mm(mesh)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__" and (
    len(sys.argv) < 2 or sys.argv[1] not in ("window", "sdpa2", "sdpa3", "sdpa4", "split", "mmsweep", "gbound")
):
    main()


def probe_window(mesh, start=0, T=4096, nkv=4, nh=8, hd=256, bs=64, win=1024, qc=128, kc=128):
    """All scores equal (K=0); V is nonzero only at key J -> query p sees ~1000/n if J in its window."""
    Js = [5, 1500, 2900]
    V = torch.zeros(nkv, T, hd)
    for J in Js:
        V[:, J] = 1000.0
    K = torch.zeros(nkv, T, hd)
    nb = T // bs
    cache_k = K.reshape(nkv, nb, bs, hd).permute(1, 0, 2, 3).contiguous()
    cache_v = V.reshape(nkv, nb, bs, hd).permute(1, 0, 2, 3).contiguous()
    pt = torch.arange(nb, dtype=torch.int32)[None]
    S = T - start
    q = torch.zeros(1, nh, S, hd)
    o = ttnn.transformer.chunked_scaled_dot_product_attention(
        rep(mesh, q),
        rep(mesh, cache_k, ttnn.bfloat8_b),
        rep(mesh, cache_v, ttnn.bfloat8_b),
        rep(mesh, pt, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT),
        start,
        scale=1.0,
        program_config=ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=mesh.compute_with_storage_grid_size(),
            q_chunk_size=qc,
            k_chunk_size=kc,
            exp_approx_mode=False,
        ),
        compute_kernel_config=ck(ttnn.MathFidelity.HiFi2, True),
        sliding_window_size=win,
    )
    o = back(o, mesh)[0, 0, :, 0]  # head 0, dim 0
    for J in Js:
        for p in [J, J + 1, J + win - 2, J + win - 1, J + win, J + win + 1]:
            if start <= p < T:
                n = min(p + 1, win)
                print(
                    f"WIN start={start} J={J} p={p} (p-J={p-J}): out {o[p-start].item():.4f}  expect-in {1000/n:.4f}",
                    flush=True,
                )


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "window":
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 2), l1_small_size=24576)
    try:
        probe_window(mesh, 0)
        probe_window(mesh, 1024)
        probe_window(mesh, 2048, qc=256, kc=256)
    finally:
        ttnn.close_mesh_device(mesh)


def probe_flash(mesh, S=4096, nh=8, nkv=4, hd=256, win=1024, qc=128, kc=128):
    q = torch.randn(1, nh, S, hd) * 0.1
    k = torch.randn(1, nkv, S, hd)
    v = torch.randn(1, nkv, S, hd)
    tq, tk, tv = rep(mesh, q), rep(mesh, k, ttnn.bfloat8_b), rep(mesh, v, ttnn.bfloat8_b)
    pc = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=mesh.compute_with_storage_grid_size(),
        q_chunk_size=qc,
        k_chunk_size=kc,
        exp_approx_mode=False,
    )
    f = lambda: ttnn.transformer.scaled_dot_product_attention(
        tq,
        tk,
        tv,
        is_causal=True,
        scale=1.0,
        program_config=pc,
        compute_kernel_config=ck(ttnn.MathFidelity.HiFi2, True),
        sliding_window_size=win,
    )
    try:
        print(f"FLASH S={S} hd={hd} win={win} qc={qc} kc={kc}: {tm(f, mesh, 3)*1e3:.2f} ms", flush=True)
    except Exception as e:
        print(f"FLASH S={S} hd={hd} win={win} qc={qc} kc={kc}: FAIL {str(e)[:200]}", flush=True)


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "sdpa2":
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 2), l1_small_size=24576)
    try:
        for qc, kc in [(128, 128), (256, 128), (128, 256), (256, 256), (64, 256), (256, 512), (512, 256)]:
            probe_sdpa(mesh, "sliding", 0, 4096, qc, kc, nblocks=200)
            probe_sdpa(mesh, "sliding", 1024, 4096, qc, kc, nblocks=200)
        for qc, kc in [(128, 128), (64, 256), (128, 64), (256, 128), (64, 512)]:
            probe_sdpa(mesh, "global", 0, 4096, qc, kc, nblocks=40)
            probe_sdpa(mesh, "global", 28672, 4096, qc, kc, nblocks=140)
        for qc, kc in [(128, 128), (256, 256), (128, 256)]:
            probe_flash(mesh, qc=qc, kc=kc)
            probe_flash(mesh, hd=512, nkv=1, win=None, qc=qc, kc=kc)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "sdpa3":
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 2), l1_small_size=24576)
    try:
        for approx, acc, fid in [
            (False, True, None),
            (True, True, None),
            (False, False, None),
            (True, False, None),
            (False, True, ttnn.MathFidelity.LoFi),
        ]:
            probe_sdpa(mesh, "sliding", 1024, 4096, 128, 256, nblocks=200, approx=approx, acc=acc, fid=fid)
            probe_sdpa(mesh, "global", 28672, 4096, 128, 128, nblocks=140, approx=approx, acc=acc, fid=fid)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "sdpa4":
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 2), l1_small_size=24576)
    try:
        for qc, kc in [(256, 128), (512, 128), (256, 256), (512, 64), (1024, 64), (512, 256)]:
            for approx in (False, True):
                print("CFG global", qc, kc, "approx", approx, flush=True)
                probe_sdpa(mesh, "global", 28672, 4096, qc, kc, nblocks=140, approx=approx, acc=False)
        for qc, kc in [(256, 256), (512, 256), (256, 512), (512, 128)]:
            for approx in (False, True):
                print("CFG sliding", qc, kc, "approx", approx, flush=True)
                probe_sdpa(mesh, "sliding", 1024, 4096, qc, kc, nblocks=200, approx=approx, acc=False)
    finally:
        ttnn.close_mesh_device(mesh)


def probe_global_split(mesh, a=28672, S=4096, qc=128, kc=128, acc=True):
    """Prefix part of a global layer as plain non-causal flash SDPA (GQA K/V chains) with stats."""
    torch.manual_seed(0)
    q = torch.nn.functional.normalize(torch.randn(1, 8, S, 512), dim=-1) * 512**0.5 * 0.05
    K = torch.nn.functional.normalize(torch.randn(1, 1, a, 512), dim=-1) * 512**0.5
    V = torch.nn.functional.normalize(torch.randn(1, 1, a, 512), dim=-1) * 512**0.5
    tq, tk, tv = rep(mesh, q), rep(mesh, K, ttnn.bfloat8_b), rep(mesh, V, ttnn.bfloat8_b)
    pc = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=mesh.compute_with_storage_grid_size(),
        q_chunk_size=qc,
        k_chunk_size=kc,
        exp_approx_mode=False,
    )
    f = lambda: ttnn.transformer.scaled_dot_product_attention_with_stats(
        tq,
        tk,
        tv,
        is_causal=False,
        scale=1.0,
        program_config=pc,
        compute_kernel_config=ck(ttnn.MathFidelity.HiFi2, acc),
    )
    try:
        o, st = f()
        ref = torch.softmax(q[0] @ K[0].transpose(-1, -2), -1) @ V[0]
        p = pcc(back(o, mesh)[0], ref)
        sth = back(st, mesh)[0]
        s = q[0] @ K[0].transpose(-1, -2)
        lse = torch.logsumexp(s, -1)
        lse_tt = sth[..., 0] + torch.log(sth[..., 32])
        print(
            f"SPLIT a={a} S={S} qc={qc} kc={kc} acc={acc}: {tm(f, mesh, 3)*1e3:.2f} ms pcc {p:.5f} "
            f"lse maxerr {(lse_tt - lse).abs().max().item():.4f}",
            flush=True,
        )
    except Exception as e:
        print(f"SPLIT a={a} S={S} qc={qc} kc={kc}: FAIL {str(e)[:300]}", flush=True)


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "split":
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 2), l1_small_size=24576)
    try:
        for qc, kc in [(128, 128), (64, 256), (128, 256), (256, 128)]:
            probe_global_split(mesh, 28672, 4096, qc, kc)
        probe_global_split(mesh, 8192, 4096, 128, 128)
        # gather cost: slice runs of blocks from a paged cache and concat
        cache = ttnn.zeros((600, 1, 256, 512), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=mesh)

        def gather(runs):
            parts = [
                ttnn.reshape(ttnn.slice(cache, (b, 0, 0, 0), (b + n, 1, 256, 512)), (1, 1, n * 256, 512))
                for b, n in runs
            ]
            return ttnn.concat(parts, dim=2) if len(parts) > 1 else parts[0]

        for runs in ([(10, 112)], [(10, 56), (300, 56)], [(10 + 4 * i, 3) for i in range(37)]):
            print(
                f"GATHER runs={len(runs)} blocks={sum(n for _, n in runs)}: {tm(lambda: gather(runs), mesh, 3)*1e3:.2f} ms",
                flush=True,
            )
    finally:
        ttnn.close_mesh_device(mesh)


def probe_mm_sweep(mesh):
    grid = mesh.compute_with_storage_grid_size()
    for M, K, N in [(4096, 3840, 7680), (4096, 7680, 3840), (4096, 3840, 4096), (4096, 2048, 3840)]:
        x = rep(mesh, torch.randn(1, 1, M, K))
        w = rep(mesh, torch.randn(1, 1, K, N) * 0.02, ttnn.bfloat8_b)
        tiles = (M // 32) * (K // 32) * (N // 32)
        floor = tiles * 32 / (110 * 1.35e9)
        for acc in (True, False):
            cfgs = [
                None,
                (8, 8, 8, 2, 2),
                (16, 8, 8, 2, 2),
                (8, 8, 16, 2, 2),
                (16, 4, 16, 2, 2),
                (8, 16, 8, 2, 2),
                (12, 8, 12, 2, 2),
                (16, 8, 16, 2, 2),
            ]
            if not acc:
                cfgs += [(8, 8, 8, 2, 4), (16, 8, 16, 4, 2), (16, 8, 8, 4, 2), (8, 8, 16, 2, 4)]
            for c in cfgs:
                cfg = (
                    None
                    if c is None
                    else ttnn.MinimalMatmulConfig(
                        M_block_size=c[0],
                        K_block_size=c[1],
                        N_block_size=c[2],
                        subblock_h=c[3],
                        subblock_w=c[4],
                        compute_with_storage_grid_size=grid,
                    )
                )
                f = lambda: ttnn.experimental.minimal_matmul(
                    x, w, config=cfg, compute_kernel_config=ck(ttnn.MathFidelity.HiFi2, acc, True), dtype=ttnn.bfloat16
                )
                try:
                    t = tm(f, mesh, 5)
                    print(f"MMS {M}x{K}x{N} acc={acc} cfg={c}: {t*1e3:.3f} ms util {floor/t:.2f}", flush=True)
                except Exception as e:
                    print(f"MMS {M}x{K}x{N} acc={acc} cfg={c}: FAIL {str(e)[:120]}", flush=True)


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "mmsweep":
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 2), l1_small_size=24576)
    try:
        probe_mm_sweep(mesh)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "gbound":
    # Is the global-layer chunked SDPA bound by its K/V reads? Halving the q chunk doubles the reads at equal math;
    # the non-causal split probe (K/V chains, read once per kv group) shows the no-re-read time.
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 2), l1_small_size=24576)
    try:
        import os

        if os.environ.get("GB_QUICK") == "1":  # chains on/off comparison (TTNN_GEMMA4_CHUNKED_KV_CHAINS per process)
            cfgs = [
                (28672, 4096, 128, 128),
                (28672, 4096, 64, 128),
                (0, 4096, 128, 128),
                (4096, 4096, 128, 128),
                (1280, 256, 128, 128),
            ]
            if os.environ.get("GB_CFGS"):  # start:S:qc:kc,...
                cfgs = [tuple(map(int, c.split(":"))) for c in os.environ["GB_CFGS"].split(",")]
            for start, S, qc, kc in cfgs:
                kind = os.environ.get("GB_KIND", "global")  # sliding: 64-row blocks, window 1024
                nbl = max(200 if kind == "sliding" else 140, (start + S) // (64 if kind == "sliding" else 256) + 4)
                probe_sdpa(mesh, kind, start, S, qc, kc, nblocks=nbl, acc=True)
        else:
            for qc, kc in [(128, 128), (64, 128), (32, 128), (128, 64), (64, 256)]:
                probe_sdpa(mesh, "global", 28672, 4096, qc, kc, nblocks=140, acc=True)
            probe_global_split(mesh, 28672, 4096, 128, 128)
            probe_global_split(mesh, 28672, 4096, 64, 128)
    finally:
        ttnn.close_mesh_device(mesh)
