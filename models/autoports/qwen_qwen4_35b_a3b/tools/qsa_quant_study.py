"""Which step of the QSA q path (and attention core) moves the attention output vs fp32: substitution study.

Each variant replaces one fp32 step by its device format (one at a time, and all together):
  xbf16   mixed x rounded to bf16 before the projections (device: x in bf16 tiles)
  wq8     q/gate projection weight in bfp8 (device format)
  wq16    q/gate projection weight in bf16 (option)
  nw16    (1 + q_norm.weight) in bf16 (device norm-weight tiles are bf16)
  normtf  q norm with FPU tf32 operands (squares, row sum matmul, scale by rsqrt, scale by weight)
  ropetf  RoPE as a matmul with tf32 operands (q and the cos/sin rotation tiles)
  qktf    q (and K, already bf16) as tf32 operands of the QK matmul
  pbf16   softmax probabilities rounded to bf16 before the PV matmul
Metrics per variant: q max |err| / max |q|, q rms rel err, attention output (gated) PCC, at CTX tokens with the
model's real layer weights and a synthetic context (test_fused_qsa_layer.make_context), dense attention over the
full context (the error mechanism does not depend on the selection; selection is fixed).
CPU only. Env: LI (3), CTX (4096), B (8 users)."""
import os
import sys

import torch

import ttnn

M = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, M)
sys.path.insert(0, os.path.join(M, "reference"))
sys.path.insert(0, os.path.join(M, "tests"))
import test_fused_qsa_layer as T  # noqa: E402
from qwen4_ref import rope_cos_sin  # noqa: E402
from tt.weights import WeightLoader  # noqa: E402

EPS = 1e-6


def q8(w):
    t = ttnn.from_torch(w.T.contiguous(), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    return ttnn.to_torch(t).float().T.contiguous()


def tf(x):  # FPU operand: fp32 truncated to tf32 (10 mantissa bits)
    return (x.contiguous().view(torch.int32) & ~0x1FFF).view(torch.float32)


def bf(x):
    return x.bfloat16().float()


def qpath(x, W, wq, pos, v):
    """x [1, 2048] -> q [8, 256] normed / roped (scaled by 1/16 as on device), gate [8, 256] for one chip half wq."""
    X = bf(x) if "xbf16" in v else x
    qg = (X @ wq.T).view(8, 512)
    qr, gate = qg[:, :256], qg[:, 256:]
    w1 = 1 + W.qn
    if "nw16" in v:
        w1 = bf(w1)
    if "normtf" in v:
        ss = (tf(qr) * tf(qr)) @ torch.ones(256, 1)  # FPU squares, row-sum matmul
        ss = tf(ss)  # matmul operand
        r = torch.rsqrt(ss / 256 + EPS)  # SFPU fp32
        qn = tf(tf(qr) * tf(r)) * tf(w1)
    else:
        qn = qr * torch.rsqrt(qr.pow(2).mean(-1, keepdim=True) + EPS) * w1
    cos, sin = rope_cos_sin(torch.tensor([pos]), 64, 1e7)  # [1, 32]
    c, s = cos[0, :32], sin[0, :32]
    a, b = qn[:, :32], qn[:, 32:64]
    if "ropetf" in v:
        A, Bb, C, S = tf(a), tf(b), tf(c), tf(s)
        ra, rb = A * C - Bb * S, Bb * C + A * S
    else:
        ra, rb = a * c - b * s, b * c + a * s
    q = torch.cat([ra, rb, qn[:, 64:]], 1) / 16.0
    return q, gate


def attn(q, gate, K, V, v):
    Q = tf(q) if "qktf" in v else q
    s = Q @ K.T
    p = torch.softmax(s, -1)
    if "pbf16" in v:
        m = s.max(-1, keepdim=True).values
        e = bf(torch.exp(s - m))
        o = (e @ V) / e.sum(-1, keepdim=True)
    else:
        o = p @ V
    return (o * torch.sigmoid(gate)).reshape(-1)


def main():
    li = int(os.environ.get("LI", "3"))
    CTX = int(os.environ.get("CTX", "4096"))
    B = int(os.environ.get("B", "8"))
    torch.manual_seed(0)
    L = WeightLoader(None)
    W = T.QW(L, li)
    K, V, R, C = T.make_context(W, CTX)
    h = torch.randn(B, 8192) * torch.linspace(0.2, 3.0, 8192)
    xa, _ = T.hc_mix(L, li, h)
    wq8, wq16 = q8(W.wq), bf(W.wq)
    variants = ["fp32", "xbf16", "wq8", "wq16", "nw16", "normtf", "ropetf", "qktf", "pbf16", "device", "device_wq16"]
    dev_set = {"xbf16", "wq8", "nw16", "normtf", "ropetf", "qktf", "pbf16"}
    res = {}
    for c in range(2):
        wqc = {k: w[4096 * c : 4096 * c + 4096] for k, w in (("32", W.wq), ("8", wq8), ("16", wq16))}
        Kc, Vc = K[c].float(), V[c].float()
        for u in range(B):
            pos = CTX - 1 - u * 7
            Ku, Vu = Kc[:pos], Vc[:pos]
            q0, g0 = qpath(xa[u : u + 1], W, wqc["32"], pos, set())
            o0 = attn(q0, g0, Ku, Vu, set())
            for name in variants:
                vs = dev_set if name.startswith("device") else {name}
                w = wqc["16"] if name in ("wq16", "device_wq16") else wqc["8"] if ("wq8" in vs) else wqc["32"]
                if name == "device_wq16":
                    vs = dev_set - {"wq8"}
                q, g = qpath(xa[u : u + 1], W, w, pos, vs)
                o = attn(q, g, Ku, Vu, vs)
                r = res.setdefault(name, [[], [], []])
                r[0].append(((q - q0).abs().max() / q0.abs().max()).item())
                r[1].append(((q - q0).pow(2).mean().sqrt() / q0.pow(2).mean().sqrt()).item())
                r[2].append(T.pcc(o, o0))
    print(f"layer {li}, ctx {CTX}, {B} users x 2 chips (dense attention); vs fp32:")
    print(f"{'variant':>12} | {'q max err/max|q|':>16} | {'q rms rel':>9} | {'attn out pcc (min / mean)':>26}")
    for name in variants:
        a, b, p = res[name]
        print(f"{name:>12} | {max(a):16.2e} | {sum(b)/len(b):9.2e} | {min(p):.7f} / {sum(p)/len(p):.7f}")


if __name__ == "__main__":
    main()
