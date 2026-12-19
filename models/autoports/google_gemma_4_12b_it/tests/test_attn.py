"""Fused decode attention (P2) vs torch fp32 (on the dequantized bfp8 cache) and vs the stock ops it replaces
(paged SDPA decode + to_memory_config + nlp_concat_heads_decode); batch invariance (a user's rows are bit-identical
whatever the batch); traced timing of both.

Usage: python tests/test_attn.py   env: AT_B ("1,4,16"), AT_KIND ("sliding,global"), AT_MAXPOS (per kind, default
       "5000,40000"), AT_TIME (traced iterations, 0 = skip), AT_SPLITS / AT_CHUNK (override the kind's defaults), AT_KSCALE (key std, default 0.3),
       AT_NW (max workers), AT_VW (0: V read by the reader too), AT_RB (reads per barrier), AT_TH (q-row tile height), AT_FID (math fidelity, default HiFi4), AT_UNIFORM=1 (all users near maxpos), AT_UPD (default 0; 1: P2 also writes the step's new K/V rows; checked
       bitwise against paged_update_cache), AT_PROF=1 (2 eager calls per case, read by the device profiler: run under python -m tracy)
"""
import os
import time

import torch

import ttnn
from models.autoports.google_gemma_4_12b_it.tt import decode as dec
from models.autoports.google_gemma_4_12b_it.tt.fused import attn as p2
from models.autoports.google_gemma_4_12b_it.tt.fused import pre_attn as p1
from models.autoports.google_gemma_4_12b_it.tt.model_config import WORKER_L1_SIZE, Gemma4Config


def pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return torch.corrcoef(torch.stack([a, b]))[0, 1].item()


def positions(B, maxpos, win, seed):
    if os.environ.get("AT_UNIFORM"):  # all users near maxpos (the benchmark shape)
        return [maxpos - 1 - 37 * u for u in range(B)]
    g = torch.Generator().manual_seed(seed)
    special = [maxpos - 1, 0, 31, 32, 1023, 1024, 1055, 1056, 2047, 777, 4095, 100, 2500, maxpos // 2, 64, 3000]
    p = [min(x, maxpos - 1) for x in special]
    while len(p) < B:
        p.append(int(torch.randint(0, maxpos, (1,), generator=g)))
    return p[:B]


def reference(q, kd, vd, pt, pos, block, win, hpg):
    """q [B, 8, hd] fp32; kd/vd [N, nkv, block, hd] (dequantized); -> [B, 8, hd] fp32."""
    B = q.shape[0]
    out = torch.zeros_like(q)
    for u in range(B):
        p = max(pos[u], 0)
        lo = max(0, p + 1 - win) if win else 0
        idx = torch.arange(lo, p + 1)
        phys = pt[u, idx // block]
        for h in range(q.shape[1]):
            g = h // hpg
            K = kd[phys, g, idx % block]
            V = vd[phys, g, idx % block]
            s = q[u, h] @ K.T
            out[u, h] = torch.softmax(s, -1) @ V
    return out


def run_kind(mesh, cfg, kind, batches, maxpos, iters):
    glob = kind == "global"
    hd = cfg.g_head_dim if glob else cfg.s_head_dim
    nkv = 1 if glob else cfg.s_kv_heads // cfg.tp
    block = 256 if glob else 64
    win = 0 if glob else cfg.window
    hpg = 8 // nkv
    Bmax = max(batches)
    nblk = (maxpos + block - 1) // block
    N = Bmax * nblk + 3
    torch.manual_seed(7)
    k = (torch.randn(N, nkv, block, hd) * float(os.environ.get("AT_KSCALE", "0.3"))).bfloat16()  # scores ~N(0, 5-7)
    v = torch.randn(N, nkv, block, hd).bfloat16()
    rep = ttnn.ReplicateTensorToMesh(mesh)
    k_d = ttnn.from_torch(k, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep)
    v_d = ttnn.from_torch(v, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep)
    comp = ttnn.ConcatMeshToTensor(mesh, dim=0)
    kd = ttnn.to_torch(k_d, mesh_composer=comp)[:N].float()
    vd = ttnn.to_torch(v_d, mesh_composer=comp)[:N].float()
    perm = torch.randperm(N)[: Bmax * nblk].reshape(Bmax, nblk).to(torch.int32)
    qall = torch.randn(Bmax, 8, hd).bfloat16()
    upd = os.environ.get("AT_UPD", "0") == "1"
    knew = (torch.randn(Bmax, nkv, hd) * float(os.environ.get("AT_KSCALE", "0.3"))).bfloat16()
    vnew = torch.randn(Bmax, nkv, hd).bfloat16()
    posall = positions(Bmax, maxpos, win, 11)
    rows0 = {}
    for B in batches:
        pt = perm[:B]
        pos = posall[:B]
        q = qall[:B]
        pt_d = ttnn.from_torch(pt, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, mesh_mapper=rep)
        pos_d = ttnn.from_torch(
            torch.tensor(pos, dtype=torch.int32),
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            mesh_mapper=rep,
        )
        grid, ucores = p1.user_cores(mesh, B, 0)
        mem = ttnn.create_sharded_memory_config(
            (32, hd), grid, ttnn.ShardStrategy.HEIGHT, use_height_and_width_as_shard_shape=True
        )
        q_d = ttnn.from_torch(
            q.reshape(1, B, 8, hd),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=mem,
            mesh_mapper=rep,
        )
        kn_d = vn_d = None
        if upd:

            def shard(x):
                return ttnn.from_torch(
                    x[:B].reshape(1, B, nkv, hd),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    device=mesh,
                    memory_config=mem,
                    mesh_mapper=rep,
                )

            kn_d, vn_d = shard(knew), shard(vnew)
            # stock update on copies (the fused program updates k_d / v_d in place)
            k_s, v_s = ttnn.clone(k_d), ttnn.clone(v_d)
            ttnn.experimental.paged_update_cache(k_s, kn_d, update_idxs_tensor=pos_d, page_table=pt_d)
            ttnn.experimental.paged_update_cache(v_s, vn_d, update_idxs_tensor=pos_d, page_table=pt_d)
        else:
            k_s, v_s = k_d, v_d
        out = dec.concat_out_tensor(mesh, B, 8, hd)
        splits = int(os.environ["AT_SPLITS"]) if os.environ.get("AT_SPLITS") else None
        chunk = int(os.environ["AT_CHUNK"]) if os.environ.get("AT_CHUNK") else None
        prog = p2.build_program(
            mesh,
            kind,
            B,
            cfg,
            q_d,
            k_d,
            v_d,
            pt_d,
            pos_d,
            out,
            ucores,
            splits=splits,
            chunk=chunk,
            nw=int(os.environ.get("AT_NW", p2.NW)),
            v_on_writer=os.environ.get("AT_VW", "1") == "1",
            rb=int(os.environ["AT_RB"]) if os.environ.get("AT_RB") else None,
            th=int(os.environ.get("AT_TH", "16")),
            fidelity=getattr(ttnn.MathFidelity, os.environ.get("AT_FID", "HiFi4")),
            k_new=kn_d,
            v_new=vn_d,
        )
        io = [q_d, k_d, v_d, pt_d, pos_d, out] + ([kn_d, vn_d] if upd else [])
        t0 = time.time()
        ttnn.generic_op(io, prog)
        ttnn.synchronize_device(mesh)
        t_first = time.time() - t0
        got = ttnn.to_torch(out, mesh_composer=comp)
        got0 = got[0, 0, :B].reshape(B, 8, hd).float()
        got1 = got[1, 0, :B].reshape(B, 8, hd).float()
        if upd:
            kf, ks = (ttnn.to_torch(t, mesh_composer=comp)[:N] for t in (k_d, k_s))
            vf, vs = (ttnn.to_torch(t, mesh_composer=comp)[:N] for t in (v_d, v_s))
            nk, nv = (kf != ks).sum().item(), (vf != vs).sum().item()
            print(
                f"{kind} B={B}: cache after P2 update vs paged_update_cache: K {nk} / V {nv} values differ", flush=True
            )
            assert nk == 0 and nv == 0, "P2 cache update differs from paged_update_cache"
            kd, vd = kf.float(), vf.float()
        ref = reference(q.float(), kd, vd, pt.long(), pos, block, win, hpg)

        # stock ops on the same inputs
        out_s = dec.concat_out_tensor(mesh, B, 8, hd)

        def stock():
            g = mesh.compute_with_storage_grid_size()
            y = ttnn.transformer.paged_scaled_dot_product_attention_decode(
                q_d,
                k_s,
                v_s,
                pt_d,
                cur_pos_tensor=pos_d,
                scale=1.0,
                sliding_window_size=None if glob else win,
                program_config=ttnn.SDPAProgramConfig(
                    compute_with_storage_grid_size=(g.x, g.y),
                    q_chunk_size=32,
                    k_chunk_size=dec.KCHUNK[glob],
                    exp_approx_mode=False,
                    max_cores_per_head_batch=dec.sdpa_cores_per_head(glob),
                ),
                compute_kernel_config=dec.sdpa_ck(),
                memory_config=ttnn.L1_MEMORY_CONFIG,
            )
            ys = ttnn.to_memory_config(y, q_d.memory_config())
            ttnn.deallocate(y)
            full = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))})
            ttnn.experimental.nlp_concat_heads_decode(ys, num_heads=8, output_tensor=out_s, sub_core_grids=full)
            ttnn.deallocate(ys)

        stock()
        st = ttnn.to_torch(out_s, mesh_composer=comp)[0, 0, :B].reshape(B, 8, hd).float()
        e_f = (got0 - ref).abs().max().item()
        e_s = (st - ref).abs().max().item()
        per_user = [(got0[u] - ref[u]).abs().max().item() for u in range(B)]
        worst = max(range(B), key=lambda u: per_user[u])
        print(
            f"{kind} B={B}: plan={p2.plan(B, nkv, splits or p2.SPLITS[kind])} first call {t_first*1e3:.0f} ms | "
            f"fused pcc {pcc(got0, ref):.6f} max|err| {e_f:.4f} (worst user {worst} pos {pos[worst]}: "
            f"{per_user[worst]:.4f}) | stock pcc {pcc(st, ref):.6f} max|err| {e_s:.4f} | "
            f"chips equal {torch.equal(got0, got1)}",
            flush=True,
        )
        # the same bf16 score/partial arithmetic as the stock kernel: no worse than it
        assert pcc(got0, ref) >= pcc(st, ref) - 2e-4, "fused attention less accurate than stock"
        assert e_f <= 1.25 * e_s + 0.01, (e_f, e_s)
        rows0[B] = got0[0]
        if os.environ.get("AT_PROF"):  # eager calls for the device profiler (zones in the kernels)
            for _ in range(2):
                ttnn.generic_op(io, prog)
                ttnn.synchronize_device(mesh)
                ttnn.ReadDeviceProfiler(mesh)
            print(f"PROF {kind} B={B}", flush=True)
        if iters:
            for name, fn in (("fused", lambda: ttnn.generic_op(io, prog)), ("stock", stock)):
                fn()
                ttnn.synchronize_device(mesh)
                tid = ttnn.begin_trace_capture(mesh, cq_id=0)
                for _ in range(iters):
                    fn()
                ttnn.end_trace_capture(mesh, tid, cq_id=0)
                ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
                t0 = time.time()
                ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
                dt = (time.time() - t0) / iters
                ttnn.release_trace(mesh, tid)
                print(f"  {kind} B={B} {name}: {dt*1e6:.1f} us/call (traced, {iters} calls)", flush=True)
        for t in (pt_d, pos_d, q_d, out, out_s):
            ttnn.deallocate(t)
        if upd:
            for t in (kn_d, vn_d, k_s, v_s):
                ttnn.deallocate(t)
    if len(rows0) > 1:
        r = list(rows0.values())
        same = all(torch.equal(r[0], x) for x in r[1:])
        print(f"{kind}: user 0 bit-identical across batches {list(rows0)}: {same}", flush=True)
        assert same, "batch variance"
    ttnn.deallocate(k_d)
    ttnn.deallocate(v_d)


def main():
    batches = [int(b) for b in os.environ.get("AT_B", "1,4,16").split(",")]
    kinds = os.environ.get("AT_KIND", "sliding,global").split(",")
    mp = [int(x) for x in os.environ.get("AT_MAXPOS", "5000,40000").split(",")]
    iters = int(os.environ.get("AT_TIME", "0"))
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 2), trace_region_size=64 << 20, worker_l1_size=WORKER_L1_SIZE)
    try:
        cfg = Gemma4Config()
        for kind in kinds:
            run_kind(mesh, cfg, kind, batches, mp[0] if kind == "sliding" else mp[-1], iters)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
