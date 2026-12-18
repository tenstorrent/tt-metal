"""One decode layer (P1 -> cache update -> SDPA -> concat heads -> P4) against the fp32 goldens.

For each user b the KV cache holds the golden K/V of positions < p_b of a golden text; the layer runs one decode
step at p_b with the golden layer input and is compared with the golden layer output (and K/V at p_b).
Usage: python tests/test_decode_layer.py [layers...]   env: DL_B (batch, default 4), DL_TEXT (default gpqa),
       DL_TH (tile height, default 16), DL_UPD_CHECK=1 (also run the step with the other KV-update path, the stock
       paged_update_cache or P2's fused one, on a copy of the cache, and require identical caches)
"""
import os
import sys
import time

import torch
from safetensors import safe_open

import ttnn
from models.autoports.google_gemma_4_12b_it.tt import decode as dm
from models.autoports.google_gemma_4_12b_it.tt import weights
from models.autoports.google_gemma_4_12b_it.tt.fused import post_attn as p4
from models.autoports.google_gemma_4_12b_it.tt.fused import pre_attn as p1
from models.autoports.google_gemma_4_12b_it.tt.fused.smm import crs
from models.autoports.google_gemma_4_12b_it.tt.kv_cache import GLOBAL_BLOCK, SLIDING_BLOCK
from models.autoports.google_gemma_4_12b_it.tt.model_config import Gemma4Config

GOLD = "/home/ttuser/bringup-gemma4-12b-p300/goldens"


def pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return torch.corrcoef(torch.stack([a, b]))[0, 1].item()


def main():
    layers = [int(a) for a in sys.argv[1:]] or [0, 5]
    B = int(os.environ.get("DL_B", "4"))
    th = int(os.environ.get("DL_TH", "16"))
    text = os.environ.get("DL_TEXT", "gpqa")
    cfg = Gemma4Config()
    f = safe_open(f"{GOLD}/{text}.safetensors", "pt")
    n = f.get_slice("ids").get_shape()[0]
    # positions spread over the text, the last one past the sliding window if the text is long enough
    pos = torch.tensor([n - 1 - 37 * b for b in range(B)])
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 2), trace_region_size=64 << 20)
    try:
        ready = ttnn.create_global_semaphore(mesh, crs([p4.F_CORE]), 0)
        bk = dm.make_bucket(mesh, cfg, B, th)
        ropes = {}
        for kind in ("sliding", "global"):
            cos, sin = weights.rope_tables(cfg, kind, n + 64)
            ropes[kind] = p1.rope_table(mesh, cos, sin)
        rep = ttnn.ReplicateTensorToMesh(mesh)
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(pos.to(torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep),
            bk.pos,
        )
        p1.rope_prep(mesh, ropes, bk.pos, bk.rope, B, th)
        for layer in layers:
            t0 = time.time()
            L = dm.DecodeLayer(mesh, cfg, layer)
            glob = cfg.is_global(layer)
            blk = GLOBAL_BLOCK if glob else SLIDING_BLOCK
            nkv, hd = (1, 512) if glob else (4, 256)
            nb = (n + blk - 1) // blk
            # cache: user b owns blocks 1 + b*nb .. (block 0 = null)
            N = 1 + B * nb
            mk = lambda: ttnn.zeros(
                (N, nkv, blk, hd),
                dtype=ttnn.bfloat8_b,
                layout=ttnn.TILE_LAYOUT,
                device=mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            kc, vc = mk(), mk()
            table = torch.stack([1 + b * nb + torch.arange(nb) for b in range(B)]).to(torch.int32)
            pt = ttnn.from_torch(
                table,
                dtype=ttnn.int32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=rep,
            )
            gk = f.get_tensor(f"layer{layer}.k")  # [nkv_total, n, hd]
            gv = f.get_tensor(f"layer{layer}.v")
            for b in range(B):
                p = int(pos[b])
                S = (p + 31) // 32 * 32
                for cache, g in ((kc, gk), (vc, gv)):
                    x = torch.zeros(gk.shape[0], S, hd)
                    x[:, :p] = g[:, :p]
                    mapper = rep if glob else ttnn.ShardTensorToMesh(mesh, dim=1)
                    xt = ttnn.from_torch(
                        x[None],
                        dtype=ttnn.bfloat16,
                        layout=ttnn.TILE_LAYOUT,
                        device=mesh,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                        mesh_mapper=mapper,
                    )
                    ptb = ttnn.from_torch(
                        table[b : b + 1],
                        dtype=ttnn.int32,
                        layout=ttnn.ROW_MAJOR_LAYOUT,
                        device=mesh,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                        mesh_mapper=rep,
                    )
                    ttnn.experimental.paged_fill_cache(cache, ttnn.typecast(xt, ttnn.bfloat8_b), ptb, batch_idx=0)
                    ttnn.deallocate(xt)
            xin = f.get_tensor(f"layer{layer}.in")[pos]  # [B, 3840]
            xout = f.get_tensor(f"layer{layer}.out")[pos]
            xpad = torch.zeros(th, 3840)
            xpad[:B] = xin
            for dst, dt in ((bk.xf[0], ttnn.float32), (bk.xb[0], ttnn.bfloat16)):
                ttnn.copy_host_to_device_tensor(
                    ttnn.from_torch(xpad, dtype=dt, layout=ttnn.TILE_LAYOUT, tile=ttnn.Tile([th, 32]), mesh_mapper=rep),
                    dst,
                )
            print(f"layer {layer}: setup {time.time()-t0:.0f}s", flush=True)
            upd_check = os.environ.get("DL_UPD_CHECK") == "1"
            if upd_check:
                dm.P2_KVUPD_MAXB = 64  # the fused path at every batch size
            if upd_check:
                kc2, vc2 = ttnn.clone(kc), ttnn.clone(vc)
            L.forward(bk, ready, 0, kc, vc, pt)
            ttnn.synchronize_device(mesh)
            if upd_check:
                mode = dm.P2_KVUPD
                dm.P2_KVUPD = not mode
                L.progs.clear()
                L.p2.clear()
                L.forward(bk, ready, 0, kc2, vc2, pt)
                ttnn.synchronize_device(mesh)
                dm.P2_KVUPD = mode
                L.progs.clear()
                L.p2.clear()
                for nm, a_, b_ in (("K", kc, kc2), ("V", vc, vc2)):
                    for c, (ta_, tb_) in enumerate(zip(ttnn.get_device_tensors(a_), ttnn.get_device_tensors(b_))):
                        x1, x2 = ttnn.to_torch(ta_).float(), ttnn.to_torch(tb_).float()
                        nd = (x1 != x2).sum().item()
                        print(
                            f"    upd check {nm} chip {c}: {nd} values differ (fused={mode} vs {not mode})", flush=True
                        )
                        assert nd == 0, "fused KV-cache update differs from paged_update_cache"
                for t in (kc2, vc2):
                    ttnn.deallocate(t)
            outs = [ttnn.to_torch(t).float().reshape(th, 3840)[:B] for t in ttnn.get_device_tensors(bk.xf[1])]
            same = (outs[0] - outs[1]).abs().max().item()
            o = outs[0]
            d_dev, d_ref = o - xin, xout - xin
            print(
                f"  out: pcc {pcc(o, xout):.6f} rel {((o-xout).norm()/xout.norm()).item():.3e} | update pcc "
                f"{pcc(d_dev, d_ref):.5f} rel {((d_dev-d_ref).norm()/d_ref.norm()).item():.3e} | chips {same:.2e}",
                flush=True,
            )
            for b in range(B):
                print(f"    user {b} pos {int(pos[b])}: update pcc {pcc(d_dev[b], d_ref[b]):.5f}", flush=True)
            # K/V written at p_b (chip 0 heads)
            kk = ttnn.to_torch(ttnn.get_device_tensors(kc)[0]).float()
            vv = ttnn.to_torch(ttnn.get_device_tensors(vc)[0]).float()
            for b in range(min(B, 2)):
                p = int(pos[b])
                blk_id, off = int(table[b, p // blk]), p % blk
                kd, vd = kk[blk_id, :, off], vv[blk_id, :, off]
                print(f"    user {b}: k pcc {pcc(kd, gk[:nkv, p]):.5f} v pcc {pcc(vd, gv[:nkv, p]):.5f}", flush=True)
            # timing of the layer (traced)
            tid = ttnn.begin_trace_capture(mesh, cq_id=0)
            for _ in range(20):
                L.forward(bk, ready, 0, kc, vc, pt)
            ttnn.end_trace_capture(mesh, tid, cq_id=0)
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
            t1 = time.perf_counter()
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
            print(f"  layer time {(time.perf_counter()-t1)/20*1e6:.1f} us (B={B} th={th})", flush=True)
            ttnn.release_trace(mesh, tid)
            for t in (kc, vc, pt):
                ttnn.deallocate(t)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


if __name__ == "__main__":
    main()
