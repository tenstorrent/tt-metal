"""Embedding, LM head and sampler against the fp32 goldens.
Embedding: rows of ids -> layer 0 input (golden layer0.in). LM head: golden layer47.out rows -> logits (golden
logits). Sampler: greedy token = argmax of the golden logits (unless near-tied); sampled tokens are in the top 64.
env: LM_B (default 4), LM_TH (16)
"""
import os
import time

import torch
from safetensors import safe_open

import ttnn
from models.autoports.google_gemma_4_12b_it.tt.fused import lm_head as lm
from models.autoports.google_gemma_4_12b_it.tt.model_config import Gemma4Config

GOLD = "/home/ttuser/bringup-gemma4-12b-p300/goldens"


def pcc(a, b):
    return torch.corrcoef(torch.stack([a.flatten().double(), b.flatten().double()]))[0, 1].item()


def timed(mesh, fn, n=20):
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    for _ in range(n):
        fn()
    ttnn.end_trace_capture(mesh, tid, cq_id=0)
    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
    t = time.perf_counter()
    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
    dt = (time.perf_counter() - t) / n
    ttnn.release_trace(mesh, tid)
    return dt


def main():
    B = int(os.environ.get("LM_B", "4"))
    th = int(os.environ.get("LM_TH", "16"))
    cfg = Gemma4Config()
    f = safe_open(f"{GOLD}/gpqa.safetensors", "pt")
    ids = f.get_tensor("ids")
    n = ids.shape[0]
    pos = torch.tensor([n - 1 - 37 * b for b in range(B)])
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 2), trace_region_size=64 << 20)
    rep = ttnn.ReplicateTensorToMesh(mesh)
    try:
        t0 = time.time()
        table = lm.load_embedding(mesh)
        LW = lm.LMHeadWeights(mesh, cfg)
        print(f"weights {time.time()-t0:.0f}s", flush=True)
        mk = lambda dt: ttnn.from_torch(
            torch.zeros(th, 3840),
            dtype=dt,
            layout=ttnn.TILE_LAYOUT,
            tile=ttnn.Tile([th, 32]),
            device=mesh,
            mesh_mapper=rep,
        )
        xf, xb = mk(ttnn.float32), mk(ttnn.bfloat16)
        idt = ttnn.from_torch(
            ids[pos].to(torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, mesh_mapper=rep
        )
        # ---- embedding
        pe = lm.build_embed_program(mesh, table, idt, xf, xb, B, th)
        ttnn.generic_op([idt, table, xf, xb], pe)
        e_dev = ttnn.to_torch(ttnn.get_device_tensors(xf)[0]).float().reshape(th, 3840)
        e_ref = f.get_tensor("layer0.in")[pos].float()
        print(
            f"embed: pcc {pcc(e_dev[:B], e_ref):.6f} max|d| {(e_dev[:B]-e_ref).abs().max():.3e} "
            f"pad rows zero {bool((e_dev[B:]==0).all())}",
            flush=True,
        )
        eb = ttnn.to_torch(ttnn.get_device_tensors(xb)[0]).float().reshape(th, 3840)
        print(f"embed bf16 == fp32 copy: {bool((eb == e_dev).all())}", flush=True)
        print(f"  embed time {timed(mesh, lambda: ttnn.generic_op([idt, table, xf, xb], pe))*1e6:.1f} us", flush=True)
        # ---- LM head on the golden final hidden rows
        h = f.get_tensor("layer47.out")[pos].float()
        xpad = torch.zeros(th, 3840)
        xpad[:B] = h
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(
                xpad, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, tile=ttnn.Tile([th, 32]), mesh_mapper=rep
            ),
            xb,
        )
        logits = lm.logits_tensor(mesh, cfg)
        cand = lm.candidate_tensors(mesh, B)
        pl = lm.build_lm_program(mesh, LW, xb, logits, cand, th, cfg)
        io = [xb, LW.w, logits, cand[0], cand[1]]
        ttnn.generic_op(io, pl)
        lg = ttnn.to_torch(logits, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=3)).float().reshape(32, -1)[:B]
        ref = f.get_tensor("logits")[pos].float()
        for b in range(B):
            top_ref = ref[b].topk(64).indices
            top_dev = lg[b].topk(64).indices
            ov = len(set(top_ref.tolist()) & set(top_dev.tolist()))
            pr = torch.log_softmax(ref[b], -1)
            pd = torch.log_softmax(lg[b], -1)
            kl = (pr.exp() * (pr - pd)).sum().item()
            print(
                f"  row {b}: pcc {pcc(lg[b], ref[b]):.6f} max|d| {(lg[b]-ref[b]).abs().max():.3f} top1 "
                f"{int(top_ref[0])}/{int(top_dev[0])} top64 overlap {ov} KL {kl:.2e}",
                flush=True,
            )
        print(f"  lm head time {timed(mesh, lambda: ttnn.generic_op(io, pl))*1e6:.1f} us", flush=True)
        cvals = ttnn.to_torch(ttnn.get_device_tensors(cand[0])[0]).float().reshape(32, 2048)
        clab = ttnn.to_torch(ttnn.get_device_tensors(cand[1])[0]).reshape(32, 2048).long()
        for b in range(B):
            exp = set(lg[b, : cfg.vocab // 2].topk(64).indices.tolist())
            got = set(clab[b][cvals[b].topk(64).indices].tolist())
            okv = torch.allclose(cvals[b][cvals[b] > -1e30], lg[b, clab[b][cvals[b] > -1e30]])
            print(f"  cand row {b}: chip0 top64 exact {exp == got} values match {okv}", flush=True)
        # ---- sampler
        S = lm.Sampler(mesh, cfg)
        S.set_params(torch.ones(32), torch.zeros(32), torch.zeros(32), None)
        tok = S(cand)
        tk = ttnn.to_torch(ttnn.get_device_tensors(tok)[0]).reshape(-1)[:B]
        print(
            f"greedy: dev {tk.tolist()} ref argmax {ref.argmax(-1).tolist()} dev-logits argmax "
            f"{lg.argmax(-1).tolist()}",
            flush=True,
        )
        S.set_params(torch.full((32,), 64), torch.ones(32), torch.ones(32), torch.arange(32) + 7)
        draws = []
        for _ in range(8):
            tok = S(cand)
            draws.append(ttnn.to_torch(ttnn.get_device_tensors(tok)[0]).reshape(-1)[:B].clone())
        d = torch.stack(draws)
        ok = all(int(d[i, b]) in set(ref[b].topk(64).indices.tolist()) for i in range(8) for b in range(B))
        print(f"sampled (k=64,T=1) rows: {d.T.tolist()} all in ref top64 {ok}", flush=True)
        S.set_params(torch.full((32,), 64), torch.ones(32), torch.full((32,), 3.0), torch.arange(32) + 11)
        d = torch.stack([ttnn.to_torch(ttnn.get_device_tensors(S(cand))[0]).reshape(-1)[:B].clone() for _ in range(8)])
        print(f"sampled (k=64,T=3) rows: {d.T.tolist()}", flush=True)
        print(f"  sampler time {timed(mesh, lambda: S(cand))*1e6:.1f} us", flush=True)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


if __name__ == "__main__":
    main()
