# tt/pf_qkv.py (fused q/k/v epilogue) against an fp32 host reference and against today's ttnn sequence in tt/prefill.py
# (nlp_create_qkv_heads [+ k/v concat], rms_norm x3, rotary_embedding_hf x2, bf16 casts), sliding and full layer
# shapes; times both; checks that rows of an M-row pass equal a pass of those rows alone (resume bit-exactness).
import os
import time

import torch

import ttnn
from models.autoports.google_gemma_4_12b_it.tt.pf_qkv import PrefillQKV
from models.autoports.google_gemma_4_12b_it.tt.prefill import Gemma4Prefill
from models.autoports.google_gemma_4_12b_it.tt.weights import Gemma4Config

MS = [int(x) for x in os.environ.get("MS", "128,4096").split(",")]
REPS = int(os.environ.get("REPS", "5"))
D = ttnn.DRAM_MEMORY_CONFIG
dev = ttnn.open_device(device_id=0)
cfg = Gemma4Config.from_snapshot()
op = PrefillQKV(dev, cfg.eps)
ncfg = ttnn.init_device_compute_kernel_config(
    dev.arch(),
    math_fidelity=ttnn.MathFidelity.HiFi4,
    math_approx_mode=False,
    fp32_dest_acc_en=True,
    packer_l1_acc=False,
)
tt = lambda t, dt=ttnn.bfloat16: ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=D)


def host_ref(q, k, v, gq, gk, cos, sin, nq, nkv, hd, eps):
    def norm(x, g):  # x [M, h, hd]
        y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
        return y * g if g is not None else y

    def rope(x):  # x [M, h, hd]; cos/sin [M, hd]
        x1, x2 = x[..., : hd // 2], x[..., hd // 2 :]
        return x * cos[:, None] + torch.cat([-x2, x1], -1) * sin[:, None]

    M = q.shape[0]
    qh = rope(norm(q.view(M, nq, hd), gq)).permute(1, 0, 2)
    kh = rope(norm(k.view(M, nkv, hd), gk)).permute(1, 0, 2)
    vh = norm(v.view(M, nkv, hd), None).permute(1, 0, 2)
    return qh, kh, vh


def ttnn_seq(q, k, v, gq_rm, gk_rm, cos, sin, nq, nkv, full):
    """tt/prefill.py layer(): heads, norms, rope, casts (bf16 q/k/v)."""
    if full:
        qh, kh, vh = ttnn.experimental.nlp_create_qkv_heads(
            q, k, num_heads=nq, num_kv_heads=nkv, transpose_k_heads=False, kv_tied=True, memory_config=D
        )
    else:
        kvc = ttnn.concat([k, v], dim=-1, memory_config=D)
        qh, kh, vh = ttnn.experimental.nlp_create_qkv_heads(
            q, kvc, num_heads=nq, num_kv_heads=nkv, transpose_k_heads=False, memory_config=D
        )
        kvc.deallocate()
    norm = lambda x, w: ttnn.rms_norm(x, epsilon=cfg.eps, weight=w, memory_config=D, compute_kernel_config=ncfg)
    qn, kn, vn = norm(qh, gq_rm), norm(kh, gk_rm), norm(vh, None)
    qr = ttnn.experimental.rotary_embedding_hf(qn, cos, sin, memory_config=D)
    kr = ttnn.experimental.rotary_embedding_hf(kn, cos, sin, memory_config=D)
    outs = [qr, kr, vn]
    outs = [ttnn.typecast(o, ttnn.bfloat16) if o.dtype != ttnn.bfloat16 else o for o in outs]
    for t in (qh, kh, vh, qn, kn):
        t.deallocate()
    return outs


def timeit(fn):
    outs = fn()
    ttnn.synchronize_device(dev)
    for o in outs:
        o.deallocate()
    ts = []
    for _ in range(REPS):
        t0 = time.perf_counter()
        outs = fn()
        ttnn.synchronize_device(dev)
        ts.append(time.perf_counter() - t0)
        for o in outs:
            o.deallocate()
    return sorted(ts)[len(ts) // 2]


g = torch.Generator().manual_seed(7)
for full in (False, True):
    nq, nkv, hd = cfg.n_heads, cfg.kv_heads(5 if full else 0), cfg.head_dim(5 if full else 0)
    Mmax = max(MS)
    pos = torch.arange(1000, 1000 + Mmax)
    # projection outputs at realistic scale (bf16), norm weights around 1
    Q = (torch.randn(Mmax, nq * hd, generator=g) * 2.0).bfloat16().float()
    Kp = (torch.randn(Mmax, nkv * hd, generator=g) * 2.0).bfloat16().float()
    Vp = Kp if full else (torch.randn(Mmax, nkv * hd, generator=g) * 2.0).bfloat16().float()
    GQ = (1.0 + 0.3 * torch.randn(hd, generator=g)).bfloat16().float()
    GK = (1.0 + 0.3 * torch.randn(hd, generator=g)).bfloat16().float()
    rope = Gemma4Prefill._rope_host(type("C", (), {"cfg": cfg})(), pos)[full]  # (cos, sin) [1,1,M,hd] fp32
    gq_t, gk_t = op.gamma_tile(GQ), op.gamma_tile(GK)
    vec = lambda w: ttnn.from_torch(
        w.reshape(1, 1, -1, 32), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=D
    )
    gq_rm, gk_rm = vec(GQ), vec(GK)
    res = {}
    for M in MS:
        q_t, k_t = tt(Q[None, None, :M]), tt(Kp[None, None, :M])
        v_t = k_t if full else tt(Vp[None, None, :M])
        cos32, sin32 = tt(rope[0][:, :, :M], ttnn.float32), tt(rope[1][:, :, :M], ttnn.float32)
        cos16, sin16 = tt(rope[0][:, :, :M]), tt(rope[1][:, :, :M])
        fused = lambda: op(q_t, k_t, v_t, gq_t, gk_t, cos32, sin32, nq, nkv, hd)
        seq = lambda: ttnn_seq(q_t, k_t, v_t, gq_rm, gk_rm, cos16, sin16, nq, nkv, full)
        f_out = [ttnn.to_torch(o).float() for o in fused()]
        s_out = [ttnn.to_torch(o).float() for o in seq()]
        ref = host_ref(Q[:M], Kp[:M], Vp[:M], GQ, GK, rope[0][0, 0, :M], rope[1][0, 0, :M], nq, nkv, hd, cfg.eps)
        res[M] = f_out
        line = f"{'full' if full else 'sliding'} M={M}:"
        for name, f, s, r in zip("qkv", f_out, s_out, ref):
            r = r[None]
            ef = float((f - r).abs().max() / r.abs().max())
            es = float((s - r).abs().max() / r.abs().max())
            line += f" {name} rel max err fused {ef:.2e} ttnn {es:.2e};"
        tf, ts = timeit(fused), timeit(seq)
        line += f" time fused {tf * 1e3:.3f} ms, ttnn sequence {ts * 1e3:.3f} ms"
        print(line, flush=True)
        for t in {id(x): x for x in (q_t, k_t, v_t, cos32, sin32, cos16, sin16)}.values():
            t.deallocate()
    ms = sorted(res)
    for m in ms[:-1]:
        d = max(float((a[:, :, :m] - b).abs().max()) for a, b in zip(res[ms[-1]], res[m]))
        print(f"   {'full' if full else 'sliding'}: rows 0..{m} of M{ms[-1]} vs M{m} alone: max|d| {d}", flush=True)
ttnn.close_device(dev)
