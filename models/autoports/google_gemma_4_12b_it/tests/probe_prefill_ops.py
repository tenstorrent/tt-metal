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


def probe_sdpa(mesh, kind, start, S, qc, kc, nblocks=600):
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
    pc = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=mesh.compute_with_storage_grid_size(),
        q_chunk_size=qc,
        k_chunk_size=kc,
        exp_approx_mode=False,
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
            compute_kernel_config=ck(ttnn.MathFidelity.HiFi2, True),
            sliding_window_size=win,
        )

    try:
        o = back(f(), mesh)[0]
        ref = ref_attn(q, Kf, Vf, start, win)
        t = tm(f, mesh, 3)
        print(
            f"SDPA {kind} start={start} S={S} qc={qc} kc={kc}: {t*1e3:.2f} ms pcc {pcc(o, ref):.5f} nan {o.isnan().any().item()}",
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
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 2), l1_small_size=24576, trace_region_size=32 << 20)
    try:
        print("grid", mesh.compute_with_storage_grid_size(), flush=True)
        what = sys.argv[1:] or ["mm", "sdpa", "fill", "rope", "ar"]
        if "fill" in what:
            probe_fill(mesh)
        if "rope" in what:
            probe_rope(mesh)
        if "ar" in what:
            probe_ar(mesh)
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


if __name__ == "__main__":
    main()
