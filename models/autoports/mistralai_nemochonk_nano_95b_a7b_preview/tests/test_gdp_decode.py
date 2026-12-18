"""GDP decode stage on device vs the fp64 reference, teacher-forced over many consecutive steps.

Inputs: block-`--block` projections of real text (h from the embedding for block 0, or golden block inputs with
--hfile [T, 3072]), one text offset per user. The device state evolves on its own; the reference runs the exact
recurrence in fp64 on the same per-step projections. Prints p error per step bucket and state error at checkpoints.

  python tests/test_gdp_decode.py --block 0 --batch 1 --steps 300
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
import ttnn  # noqa: E402

from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt import ckpt  # noqa: E402
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.gdp import decode as gd  # noqa: E402


def text_ids(n):
    from mistral_common.tokens.tokenizers.tekken import Tekkenizer

    tok = Tekkenizer.from_file(os.path.join(ckpt.CKPT, "tekken.json"))
    rows = [json.loads(l) for l in open("/home/ttuser/bringup-nemochonk-claude/evaldata/swebench_verified.jsonl")][:8]
    text = "\n\n".join(r["problem_statement"] + "\n" + r["patch"] for r in rows)
    return tok.encode(text, bos=True, eos=False)[:n]


def block0_inputs(block, ids):
    P = ckpt.sub(block, "mixer")
    emb = ckpt.raw("tok_embeddings.weight")[torch.tensor(ids)].float()
    r = ckpt.vec(P + "attention_connection.reader.read_logit")
    a = emb * torch.sigmoid(r).sum()
    h = a * torch.rsqrt(a.pow(2).mean(-1, keepdim=True) + 1e-5) * ckpt.vec(P + "attention_norm.weight")
    return h.bfloat16().float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", type=int, default=0)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--check-every", type=int, default=50)
    ap.add_argument("--hfile", default=None)
    ap.add_argument("--time-iters", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(0)
    B, T = a.batch, a.steps
    block = ckpt.blocks()[a.block]
    assert block.mixer == "gdp"
    t0 = time.time()
    w = gd.GdpWeights(block)
    shape = tuple(int(v) for v in os.environ.get("NEMOCHONK_MESH", "1x4").split("x"))
    NC = shape[0] * shape[1]  # chips (= head groups) under test: 4 on the QB2, 2 on a card lane (heads 0..11)
    Wd = [gd.projection_weight(w, c).bfloat16().double() for c in range(NC)]  # [3072, 4640]
    if a.hfile:
        hs = torch.load(a.hfile).float().bfloat16().float()
        H_in = [hs[(u * 37) % max(1, hs.shape[0] - T) :][:T] for u in range(B)]
    else:
        ids = text_ids(T + 37 * B + 8)
        H_in = [block0_inputs(block, ids[u * 37 : u * 37 + T]) for u in range(B)]
    # projections per user: [T, 4, 4640] bf16 values
    proj = [torch.stack([(H_in[u].double() @ Wd[c]).bfloat16().float() for c in range(NC)], 1) for u in range(B)]
    print(f"[gdp] host prep {time.time() - t0:.1f}s", flush=True)

    mesh = ttnn.open_mesh_device(ttnn.MeshShape(*shape))
    try:
        slots = 2 * B + 1
        slot_of = [slots - 1 - 2 * u for u in range(B)]  # distinct, scattered
        dev = gd.GdpDecode(mesh, w, slots)
        stab = gd.slot_table(mesh, slot_of)
        # reference state per user: S [24, 64, 128], conv [24, 3, 704]
        S_ref = [torch.zeros(24, 64, 128, dtype=torch.float64) for _ in range(B)]
        C_ref = [torch.zeros(24, 3, gd.CH, dtype=torch.float64) for _ in range(B)]
        p_err, o_scale = [], []
        s_err = {}
        for t in range(T):
            host = torch.zeros(NC, 1, 32, gd.PROJ_W)
            for u in range(B):
                host[:, 0, u] = proj[u][t]
            pt = ttnn.from_torch(host, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                 mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0))
            pt = ttnn.to_device(pt, mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            out = dev(pt, stab, B)
            pd = ttnn.to_torch(out, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0)).float()  # [4,1,32,384]
            ttnn.deallocate(pt)
            errs = []
            for u in range(B):
                for c in range(NC):
                    for h in range(gd.H_LOCAL):
                        H = c * gd.H_LOCAL + h
                        p, C_ref[u][H], S_ref[u][H], o = gd.reference_step(
                            proj[u][t, c], C_ref[u][H], S_ref[u][H], w, c, h)
                        pdev = pd[c, 0, u, h * 64 : (h + 1) * 64].double()
                        errs.append(((pdev - p).norm() / p.norm().clamp_min(1e-30)).item())
            p_err.append(errs)
            if (t + 1) % a.check_every == 0 or t == T - 1:
                se = []
                for u in range(B):
                    Sd, Cd = dev.get_state(slot_of[u])
                    nh = NC * gd.H_LOCAL
                    se.append(((Sd[:nh].double() - S_ref[u][:nh]).flatten(1).norm(dim=1)
                               / S_ref[u][:nh].flatten(1).norm(dim=1).clamp_min(1e-30)))
                    cref = torch.zeros(3, 16896, dtype=torch.float64)
                    for H in range(nh):
                        cref[:, gd.local_channels(H)] = C_ref[u][H]
                    assert torch.equal(Cd.double(), cref.bfloat16().double()), "conv state mismatch"
                se = torch.stack(se)
                s_err[t + 1] = (se.max().item(), se.median().item())
                pe = torch.tensor(p_err[-a.check_every:])
                print(f"[gdp] step {t + 1}: p relerr max {pe.max():.3e} median {pe.median():.3e} | "
                      f"S relerr (per head) max {se.max():.3e} median {se.median():.3e}", flush=True)
        pe = torch.tensor(p_err)
        print("[gdp] RESULT p relerr by step bucket (max / median over users x heads):")
        for lo, hi in ((0, 16), (16, 64), (64, 128), (128, 256), (256, 512), (512, 1024)):
            if lo < T:
                b = pe[lo:min(hi, T)]
                print(f"  steps {lo:4d}-{min(hi, T) - 1:4d}: max {b.max():.3e} median {b.median():.3e}")
        print("[gdp] RESULT S relerr checkpoints:", {k: f"{v[0]:.2e}/{v[1]:.2e}" for k, v in s_err.items()})
        if a.time_iters:
            host = torch.zeros(NC, 1, 32, gd.PROJ_W)
            for u in range(B):
                host[:, 0, u] = proj[u][0]
            pt = ttnn.to_device(ttnn.from_torch(host, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                                mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0)), mesh)
            desc = dev.program(pt, stab, B)
            io = dev.io(pt, stab)
            for _ in range(3):
                ttnn.generic_op(io, desc)
            ttnn.synchronize_device(mesh)
            t1 = time.time()
            for _ in range(a.time_iters):
                ttnn.generic_op(io, desc)
            ttnn.synchronize_device(mesh)
            print(f"[gdp] RESULT host-timed {1e6 * (time.time() - t1) / a.time_iters:.1f} us/launch (batch {B})")
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
