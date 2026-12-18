"""Interim MQA mixer (tt/fused/mqa_block.py: pre program + ttnn LayerNorms + MQA stage + wo program) on real block
weights vs an fp64 reference of one decode step, with a filled cache (synthetic history; positions t < 2048, so the
indexer selects every position and the check is the projections, append, attention and wo).

At TP < 4 the MQA stage covers heads 4c..4c+3 of the present chips only; the reference does the same.
    python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.tests.test_mqa_block --batch 1
"""
from __future__ import annotations

import argparse
import time

import torch
import ttnn

from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt import ckpt
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused import mesh as fmesh
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.hub import D, HubPlan, ResidualState
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.moe_ffn import rect_of
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.mqa_block import MQA_ROWS, MqaMixer, MqaMixerFused, mqa_const
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.resident import Landings
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.streamer import (
    GAIN_TOL, dram_bank_cores, gain, round_srcb)
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.tests.test_dense_ffn import rmsnorm
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.tests.test_moe_ffn import read_z
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.tests.test_streamer import (
    bfp8_roundtrip, pcc, summarize_trace)
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa import cache as C
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa import golden as G
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa.prefill import prepare_mqa_weights


def bf(x):
    return x.float().bfloat16().double()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--block", type=int, default=3)
    ap.add_argument("--t", type=int, default=300, help="cached positions of user 0 (user u: t + 37 u); < 2047")
    ap.add_argument("--inactive", type=int, default=1, help="inactive row (pos -1) when B > it; -1 none")
    ap.add_argument("--fused", type=int, default=0, help="1: MqaMixerFused (one program, MQA role)")
    a = ap.parse_args()
    B = a.batch
    blk = ckpt.blocks()[a.block]
    assert blk.mixer == "mqa", blk
    W = G.load_weights(blk)
    mp = ckpt.sub(blk, "mixer")
    gamma = ckpt.vec(mp + "attention_norm.weight")
    rl = ckpt.vec(mp + "attention_connection.reader.read_logit")
    torch.manual_seed(0)
    emb = ckpt.raw("tok_embeddings.weight")
    X = emb[torch.randint(0, emb.shape[0], (B, 3))].float() * 30 + 0.05 * torch.randn(B, 3, D)
    ts = [a.t + 37 * u for u in range(B)]
    active = [not (0 <= a.inactive < B and u == a.inactive) for u in range(B)]
    mesh = fmesh.open_mesh()
    try:
        TP = int(mesh.shape[1])
        nh = 4 * TP
        BS = C.block_size_for(TP)
        need = [(t + 1 + BS - 1) // BS for t in ts]
        nb = sum(need) + 4
        cache = C.allocate(mesh, nb)
        perm = torch.randperm(nb, generator=torch.Generator().manual_seed(1)).tolist()
        pts, o = [], 0
        for n in need:
            pts.append(perm[o:o + n])
            o += n
        npt = (max(need) + 15) // 16 * 16
        ptm = torch.zeros(B, npt, dtype=torch.int32)
        hist = []
        for u, t in enumerate(ts):
            ptm[u, :len(pts[u])] = torch.tensor(pts[u])
            h = G.synthetic_h(W, t, seed=10 + u)
            P = G.projections(W, h)
            kv = torch.cat([P["K"], P["V"]], 1)
            pt_dev = C.page_table_tensor(mesh, pts[u])
            C.fill_kv(mesh, cache, ttnn.from_torch(kv.contiguous(), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                                                   device=mesh, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)),
                      pt_dev, 0, t)
            tp = (t + 31) // 32 * 32
            ki = torch.zeros(1, 1, tp, 128)
            ki[0, 0, :t] = P["kI"]
            C.fill_idx(mesh, cache, ttnn.from_torch(ki, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=mesh,
                                                    mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)), pt_dev, 0, t)
            hist.append((bf(P["K"]), bf(P["V"])))
        pw = prepare_mqa_weights(mesh, blk)
        # layout: streamers next to the banks, a hub rectangle, CCL + relay
        grid = mesh.compute_with_storage_grid_size()
        placement = dram_bank_cores(mesh, 4)
        taken = {(c.x, c.y) for _, c in placement}
        if a.fused:  # the MQA role's rows
            taken |= {(x, y) for y in MQA_ROWS for x in range(grid.x)}
        free = {(x, y) for y in range(grid.y) for x in range(grid.x)} - taken
        H = 3 if B <= 8 else 12
        hub = [ttnn.CoreCoord(x, y) for x, y in rect_of(free, H, grid)]
        rest = sorted(free - {(c.x, c.y) for c in hub}, key=lambda p: (p[1], p[0]))
        ccl, relay = ttnn.CoreCoord(*rest[0]), ttnn.CoreCoord(*rest[1])
        state = ResidualState(HubPlan(mesh, B, hub))
        land = Landings(mesh, B)

        def rm(shape, dtype, shard=False, data=None):
            z = data if data is not None else torch.zeros(shape, dtype=torch.int32 if dtype == ttnn.int32 else
                                                          torch.bfloat16)
            return ttnn.from_torch(z, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                                   memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                   mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=1) if shard
                                   else ttnn.ReplicateTensorToMesh(mesh))
        pos32 = torch.full((1, 32), -1, dtype=torch.int32)
        for u in range(B):
            pos32[0, u] = ts[u] if active[u] else -1
        io = dict(q=rm((B, 1024 * TP), ttnn.bfloat16, True), qi=rm((B, 512), ttnn.bfloat16),
                  wi=rm((B, 32), ttnn.bfloat16), kvnew=rm((B, 512), ttnn.bfloat16), kinew=rm((B, 128), ttnn.bfloat16),
                  pos=rm((1, 32), ttnn.int32, data=pos32), pt=rm((B, npt), ttnn.int32, data=ptm),
                  out=rm((B, 1024 * TP), ttnn.bfloat16, True), const=mqa_const(mesh))
        # before the build: the interim mixer captures its P2 trace at build time (one run appends the row)
        kv_before = [ttnn.to_torch(x).clone() for x in ttnn.get_device_tensors(cache.kv)]
        t0 = time.time()
        Mx = MqaMixerFused if a.fused else MqaMixer
        args_ = (W, io) if a.fused else (W, pw, io)
        mx = Mx(mesh, state, land, cache, *args_, max_ctx=npt * BS, gamma=gamma, read_logits=rl.tolist(),
                      placement=placement, ccl_core=ccl, relay_core=relay, parity=0, head="first")
        print(f"RES build {time.time() - t0:.1f}s; streamed MB/chip {mx.floor_bytes / 1e6:.2f}", flush=True)
        state.write_x(X)
        Xin = state.read_x(0).double()
        mx.run()
        ttnn.synchronize_device(mesh)
        changed = sum(int((p != q).any(1).sum()) for p, q in
                      zip(kv_before, [ttnn.to_torch(x) for x in ttnn.get_device_tensors(cache.kv)]))
        print(f"RES appended cache rows {changed} (active users {sum(active)})", flush=True)
        if changed != sum(active):  # where: (block, row) -> (user, position) through the page tables
            after = [ttnn.to_torch(x) for x in ttnn.get_device_tensors(cache.kv)]
            owner = {blkid: (u, j) for u in range(B) for j, blkid in enumerate(pts[u])}
            p0, q0 = kv_before[0], after[0]
            print(f"DIAG kv cache shape {tuple(p0.shape)}", flush=True)
            rows = (p0 != q0).reshape(-1, p0.shape[-1]).any(1).nonzero().flatten().tolist()
            per_blk = p0.numel() // p0.shape[-1] // p0.shape[0]
            desc = []
            for r in rows[:40]:
                blkid, rr = divmod(r, per_blk)
                u, j = owner.get(blkid, (-1, -1))
                pos = j * BS + rr if u >= 0 else -1
                d = float((p0.reshape(-1, p0.shape[-1])[r].float() - q0.reshape(-1, q0.shape[-1])[r].float()).abs().max())
                desc.append(f"b{blkid}r{rr}:u{u}p{pos}(d{d:.2g})")
            print("DIAG changed rows (chip0) " + " ".join(desc), flush=True)

        # ---- reference (device model: bfp8 streamer weights, 1+6-rounded h, bf16 stage inputs)
        a_ = torch.einsum("s,bsd->bd", torch.sigmoid(rl).double(), Xin)
        h = round_srcb(rmsnorm(a_, gamma.double()).float()).double()
        q8 = lambda t: bfp8_roundtrip(t.contiguous()).double()  # noqa: E731
        Wq, Wk, Wv, Wo = q8(W["wq"]), q8(W["wk"]), q8(W["wv"]), q8(W["wo"])
        ok_all = changed == sum(active)
        # the appended rows: K|V (kv cache) and the indexer key kI = LN(h W_k^T) (indexer cache, bfp8) at row t
        for u in range(B):
            if not active[u]:
                continue
            t = ts[u]
            P_new = G.projections({k: v.double() for k, v in W.items()}, h[u][None])
            pt_dev = C.page_table_tensor(mesh, pts[u])
            kv_row = ttnn.to_torch(ttnn.get_device_tensors(C.gather_kv(mesh, cache, pt_dev, 1, t))[0]).double()
            kv_row = kv_row.reshape(-1)[:512]
            kv_ref = torch.cat([P_new["K"][0], P_new["V"][0]])
            s0 = t // 32 * 32
            ki = ttnn.to_torch(ttnn.get_device_tensors(C.gather_idx(mesh, cache, pt_dev, 32, s0))[0]).double()
            ki_row = ki.reshape(32, -1)[t - s0]
            ki_ref = P_new["kI"][0]
            e_kv = float((kv_row - kv_ref).norm() / kv_ref.norm())
            e_ki = float((ki_row - ki_ref).norm() / ki_ref.norm())
            ok_rows = e_kv < 1e-2 and e_ki < 3e-2
            ok_all &= ok_rows
            print(f"RES u{u} appended row t={t}: K|V rel err {e_kv:.2e}, indexer key rel err {e_ki:.2e} "
                  f"{'PASS' if ok_rows else 'FAIL'}", flush=True)
        def dev_rows(t):  # [B, n] per chip -> list
            return [ttnn.to_torch(x).double() for x in ttnn.get_device_tensors(t)]
        if not a.fused:
            hd, qd, kvd, od = dev_rows(mx.h_rm), dev_rows(io["q"]), dev_rows(io["kvnew"]), dev_rows(io["out"])
        o_model = {}
        y_q = torch.zeros(B, D, dtype=torch.float64)
        y_f = torch.zeros(B, D, dtype=torch.float64)
        for u in range(B):
            if not active[u]:
                continue
            for model, Wq_, Wk_, Wv_, Wo_, hh, y in (("dev", Wq, Wk, Wv, Wo, h[u], y_q),
                                                    ("fp32", W["wq"].double(), W["wk"].double(), W["wv"].double(),
                                                     W["wo"].double(), rmsnorm(a_, gamma.double())[u], y_f)):
                Q = (hh @ Wq_.T).view(16, 256)
                Kn, Vn = hh @ Wk_.T, hh @ Wv_.T
                if model == "dev":
                    Q, Kn, Vn = bf(Q), bf(Kn), bf(Vn)
                K = torch.cat([hist[u][0], Kn[None]]).double()
                V = torch.cat([hist[u][1], Vn[None]]).double()
                s = torch.softmax(Q[:nh] @ K.T / 16.0, dim=-1)
                o = (s @ V).reshape(-1)  # [nh * 256]
                if model == "dev":
                    o_model[u] = (Q, Kn, Vn, o)
                    o = round_srcb(o.float()).double()  # one rounding, as the MQA stage (fp32 DST -> 1+6 bits)
                y[u] = o @ Wo_[:, :nh * 256].T
        for u in range(B):
            if not active[u] or a.fused:
                continue
            Q, Kn, Vn, o = o_model[u]
            for chip in range(TP):
                qc, oc = Q[4 * chip:4 * chip + 4].reshape(-1), o[1024 * chip:1024 * chip + 1024]
                print(f"DIAG u{u} chip{chip}: h rel {float((hd[chip][u] - h[u]).norm() / h[u].norm()):.2e} | "
                      f"q pcc {pcc(qd[chip][u], qc):.6f} gain {gain(qd[chip][u][None], qc[None]):.5f} | "
                      f"kv pcc {pcc(kvd[chip][u], torch.cat([Kn, Vn])):.6f} "
                      f"gain {gain(kvd[chip][u][None], torch.cat([Kn, Vn])[None]):.5f} | "
                      f"o pcc {pcc(od[chip][u], oc):.6f} gain {gain(od[chip][u][None], oc[None]):.5f} "
                      f"rel {float((od[chip][u] - oc).norm() / oc.norm()):.2e}", flush=True)
        # P3 alone: wo applied to the device's attention output (1+6-rounded as the relay does)
        y_do = torch.zeros(B, D, dtype=torch.float64)
        for u in range(B):
            if active[u] and not a.fused:
                od_all = torch.cat([od[c][u] for c in range(TP)])
                y_do[u] = round_srcb(od_all.float()).double() @ Wo[:, :nh * 256].T
                hg = [gain(od_all[256 * k:256 * k + 256][None], o_model[u][3][256 * k:256 * k + 256][None])
                      for k in range(nh)]
                print(f"DIAG u{u} o gain per head " + " ".join(f"{g:.4f}" for g in hg), flush=True)
        for chip in range(TP):
            zd = read_z(state, 0, chip).double()
            act_ = torch.tensor(active)
            if not a.fused:
                print(f"DIAG chip{chip} P3 alone: y vs wo(device o) pcc {pcc(zd[act_], y_do[act_]):.6f} "
                      f"gain {gain(zd[act_], y_do[act_]):.5f}", flush=True)
            act = torch.tensor(active)
            g_q, g_f = gain(zd[act], y_q[act]), gain(zd[act], y_f[act])
            ok = pcc(zd[act], y_q[act]) > 0.999 and abs(g_q - 1) <= GAIN_TOL
            ok_all &= ok
            print(f"RES chip{chip} y pcc(dev model)={pcc(zd[act], y_q[act]):.6f} pcc(fp32)={pcc(zd[act], y_f[act]):.6f} "
                  f"rel err {float((zd[act] - y_q[act]).norm() / y_q[act].norm()):.3e} gain(dev) {g_q:.5f} "
                  f"gain(fp32) {g_f:.5f} {'PASS' if ok else 'FAIL'}", flush=True)
        print(f"RES mqa_block {'PASS' if ok_all else 'FAIL'}", flush=True)
        summarize_trace(mx.prog if a.fused else mx.p1, None)
        # timing (the pieces back to back, synced)
        for _ in range(2):
            mx.run()
        ttnn.synchronize_device(mesh)
        n = 10
        t0 = time.perf_counter()
        for _ in range(n):
            mx.run()
        ttnn.synchronize_device(mesh)
        us = (time.perf_counter() - t0) / n * 1e6
        print(f"RES TIME B={B} t={a.t} us/mixer (eager, incl. dispatch)={us:.1f}; streamed floor "
              f"{mx.floor_bytes / 512e3:.1f} us", flush=True)
    finally:
        fmesh.close_mesh(mesh)


if __name__ == "__main__":
    from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.tests.test_streamer import exit_on_fail

    exit_on_fail(main)
