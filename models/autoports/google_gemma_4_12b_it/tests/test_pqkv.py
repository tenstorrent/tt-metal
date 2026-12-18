"""Prefill q/k/v head post-processing (tt/fused/pqkv.py) vs fp32 torch and vs the stock chain it replaces
(nlp_create_qkv_heads + rms_norm x3 + rotary_embedding_hf x2); traced timing of both.

Usage: python tests/test_pqkv.py    env: PQ_S ("256,4096"), PQ_KIND ("sliding,global"), PQ_TIME (traced iterations,
       default 20; 0 = skip), PQ_POS0 (first position, default 1000)
"""
import os
import time

import torch

import ttnn
from models.autoports.google_gemma_4_12b_it.tt import weights as W
from models.autoports.google_gemma_4_12b_it.tt.fused import pqkv as pq
from models.autoports.google_gemma_4_12b_it.tt.model_config import WORKER_L1_SIZE, Gemma4Config


def pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return torch.corrcoef(torch.stack([a, b]))[0, 1].item()


def traced(mesh, fn, iters):
    fn()
    ttnn.synchronize_device(mesh)
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    for _ in range(iters):
        fn()
    ttnn.end_trace_capture(mesh, tid, cq_id=0)
    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
    t = time.perf_counter()
    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
    dt = (time.perf_counter() - t) / iters
    ttnn.release_trace(mesh, tid)
    return dt


def rope(x, cos, sin):
    h = x.shape[-1] // 2
    rot = torch.cat([-x[..., h:], x[..., :h]], -1)
    return x * cos + rot * sin


def main():
    cfg = Gemma4Config()
    eps = cfg.eps
    sizes = [int(s) for s in os.environ.get("PQ_S", "256,4096").split(",")]
    kinds = os.environ.get("PQ_KIND", "sliding,global").split(",")
    iters = int(os.environ.get("PQ_TIME", "20"))
    pos0 = int(os.environ.get("PQ_POS0", "1000"))
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 2), trace_region_size=64 << 20, worker_l1_size=WORKER_L1_SIZE)
    rep = ttnn.ReplicateTensorToMesh(mesh)
    comp = ttnn.ConcatMeshToTensor(mesh, dim=0)
    ck = ttnn.init_device_compute_kernel_config(
        mesh.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
    )
    dev = lambda t, layout=ttnn.TILE_LAYOUT: ttnn.from_torch(
        t, dtype=ttnn.bfloat16, layout=layout, device=mesh, mesh_mapper=rep
    )
    back = lambda t: ttnn.to_torch(t, mesh_composer=comp)
    fails = []
    try:
        P = pq.PQkv(mesh, eps)
        torch.manual_seed(5)
        for kind in kinds:
            glob = kind == "global"
            hd = cfg.g_head_dim if glob else cfg.s_head_dim
            nq, nkv = 8, (1 if glob else 4)
            wq = (1.0 + 0.3 * torch.randn(hd)).bfloat16()
            wk = (1.0 + 0.3 * torch.randn(hd)).bfloat16()
            wq_t, wk_t = dev(pq.weight_tiles(wq)), dev(pq.weight_tiles(wk))
            wq_rm = dev(wq.reshape(1, 1, -1, 32), ttnn.ROW_MAJOR_LAYOUT)
            wk_rm = dev(wk.reshape(1, 1, -1, 32), ttnn.ROW_MAJOR_LAYOUT)
            for S in sizes:
                cos, sin = W.rope_tables(cfg, kind, pos0 + S)
                cos, sin = cos[pos0:].bfloat16(), sin[pos0:].bfloat16()
                cos_d, sin_d = dev(cos[None, None]), dev(sin[None, None])
                qkv = (torch.randn(1, 1, S, (nq + 2 * nkv) * hd) * 2.0).bfloat16()
                qkv_d = dev(qkv)
                alloc = lambda nh: ttnn.allocate_tensor_on_device(
                    ttnn.Shape([1, nh, S, hd]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
                )
                q_o, k_o, v_o = alloc(nq), alloc(nkv), alloc(nkv)
                fused = lambda: P(qkv_d, nq, nkv, hd, wq_t, wk_t, cos_d, sin_d, q_o, k_o, v_o)
                fused()

                def stock():
                    q, k, v = ttnn.experimental.nlp_create_qkv_heads(
                        qkv_d,
                        num_heads=nq,
                        num_kv_heads=nkv,
                        transpose_k_heads=False,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    )
                    q2 = ttnn.rms_norm(q, epsilon=eps, weight=wq_rm, compute_kernel_config=ck)
                    k2 = ttnn.rms_norm(k, epsilon=eps, weight=wk_rm, compute_kernel_config=ck)
                    v2 = ttnn.rms_norm(v, epsilon=eps, compute_kernel_config=ck)
                    for t in (q, k, v):
                        ttnn.deallocate(t)
                    q3 = ttnn.experimental.rotary_embedding_hf(q2, cos_d, sin_d, compute_kernel_config=ck)
                    k3 = ttnn.experimental.rotary_embedding_hf(k2, cos_d, sin_d, compute_kernel_config=ck)
                    ttnn.deallocate(q2)
                    ttnn.deallocate(k2)
                    return q3, k3, v2

                s_out = [back(t) for t in stock()]
                f_out = [back(t) for t in (q_o, k_o, v_o)]
                x = qkv[0, 0].float().reshape(S, nq + 2 * nkv, hd).transpose(0, 1)  # [slots, S, hd]

                def rms(t):
                    return t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + eps)

                cf, sf = cos.float(), sin.float()
                ref = [
                    rope(rms(x[:nq]) * wq.float(), cf, sf),
                    rope(rms(x[nq : nq + nkv]) * wk.float(), cf, sf),
                    rms(x[nq + nkv :]),
                ]
                for name, f, s, r in zip("qkv", f_out, s_out, ref):
                    f0, f1, s0 = f[0].float(), f[1].float(), s[0].float()
                    ef, es = (f0 - r).abs().mean().item(), (s0 - r).abs().mean().item()
                    print(
                        f"{kind} S={S} {name}: fused pcc {pcc(f0, r):.7f} mean {ef:.5f} max {(f0 - r).abs().max():.4f}"
                        f" | stock pcc {pcc(s0, r):.7f} mean {es:.5f} max {(s0 - r).abs().max():.4f} | "
                        f"chips equal {torch.equal(f0, f1)}",
                        flush=True,
                    )
                    if not torch.equal(f0, f1) or pcc(f0, r) < pcc(s0, r) - 1e-6 or ef > es * 1.05 + 1e-6:
                        fails.append((kind, S, name, ef, es))
                if iters:

                    def stock_free():
                        for t in stock():
                            ttnn.deallocate(t)

                    tf = traced(mesh, fused, iters)
                    ts = traced(mesh, stock_free, iters)
                    print(f"  {kind} S={S}: fused {tf*1e6:.1f} us | stock {ts*1e6:.1f} us (traced)", flush=True)
                for t in (q_o, k_o, v_o, qkv_d, cos_d, sin_d):
                    ttnn.deallocate(t)
        print("FAILS" if fails else "PASS", fails, flush=True)
        assert not fails, "fused less accurate than stock (or chips differ)"
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
