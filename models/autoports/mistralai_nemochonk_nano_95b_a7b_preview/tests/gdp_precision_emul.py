"""CPU emulation: how far does the GDP recurrence drift when its matmul operands are tf32 (FPU) instead of fp32?

Block-0 inputs from real text (h = RMSNorm(read(embedding)) needs no other layer), or a saved golden input
(`--h path.pt`, [T, 3072]). Runs the exact fp32 recurrence (float64 as the truth) next to device-arithmetic
emulations and prints the error of the state S and the readout o over the steps.

Variants (what the device kernel can do):
  fp32      : fp32 everywhere (what an SFPU-only kernel computes, up to SFPU rounding)
  tf32t     : matmul operands truncated to tf32 (19 bit), products accumulated in fp32
  tf32r     : same, round-to-nearest
  split3    : 3xTF32: S = S_hi + S_lo, k = k_hi + k_lo; S k ~ S_hi k_hi + S_lo k_hi + S_hi k_lo (truncation)
  bf16state : fp32 math, state rounded to bf16 after each token (for scale)
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tt import ckpt  # noqa: E402

H, K, V, U = 24, 128, 64, 3


def tf32(x, mode="t"):
    x = x.float().contiguous()
    i = x.view(torch.int32)
    if mode == "r":
        i = i + 0x1000 + ((i >> 13) & 1) - 1
    return (i & ~0x1FFF).view(torch.float32)


def block_inputs(block_idx, ids=None, h=None):
    b = ckpt.blocks()[block_idx]
    P = ckpt.sub(b, "mixer")
    A = P + "attention."
    if h is None:
        emb = ckpt.raw("tok_embeddings.weight")[torch.tensor(ids)].float()
        r = ckpt.vec(P + "attention_connection.reader.read_logit")
        a = emb * torch.sigmoid(r).sum()
        h = a * torch.rsqrt(a.pow(2).mean(-1, keepdim=True) + 1e-5) * ckpt.vec(P + "attention_norm.weight")
        h = h.bfloat16().float()
    h = h.double()
    lin = lambda n: ckpt.linear(A + n).double()  # noqa: E731
    qkv = h @ torch.cat([lin("wq"), lin("wk"), lin("wv")]).T
    qkv = qkv.bfloat16().double()  # projections are bf16 outputs on device
    dlog = (h @ lin("w_decay").T).bfloat16().double()
    blog = (h @ lin("w_beta").T).bfloat16().double()
    cw = torch.cat([ckpt.vec(A + f"{n}_conv1d.weight") for n in "qkv"]).double()
    T = h.shape[0]
    hist = torch.cat([torch.zeros(3, qkv.shape[1], dtype=torch.float64), qkv])
    c = sum(hist[i : i + T] * cw[:, i] for i in range(4))
    c = F.silu(c)
    q = c[:, : H * K].view(T, H, K)
    k = c[:, H * K : H * K + H * U * K].view(T, H, U, K)
    v = c[:, H * K + H * U * K :].view(T, H, U, V)
    qh = q / torch.sqrt(q.pow(2).sum(-1, keepdim=True) + 1e-6) * K**-0.5
    kh = k / torch.sqrt(k.pow(2).sum(-1, keepdim=True) + 1e-6)
    sp = dlog + ckpt.vec(A + "decay.dt_bias").double()
    sp = torch.where(sp <= 20, torch.log1p(torch.exp(sp)), sp)
    gdec = torch.exp(-torch.exp(ckpt.vec(A + "decay.A_log").double()) * sp)
    beta = torch.sigmoid(blog).view(T, H, U)
    return qh, kh, v, gdec, beta


def run(variant, qh, kh, v, gdec, beta, S0=None):
    T = qh.shape[0]
    dt = torch.float64 if variant == "f64" else torch.float32
    qh, kh, v, gdec, beta = (x.to(dt) for x in (qh, kh, v, gdec, beta))
    S = torch.zeros(H, V, K, dtype=dt) if S0 is None else S0.to(dt).clone()
    Ss, os_ = [], []

    def mv(S, x):  # S [H,V,K] @ x [H,K] -> [H,V]
        if variant in ("f64", "fp32", "bf16state"):
            return torch.einsum("hvk,hk->hv", S, x)
        if variant in ("tf32t", "tf32r"):
            m = variant[-1]
            return torch.einsum("hvk,hk->hv", tf32(S, m).double(), tf32(x, m).double()).float()
        if variant == "split3":
            Sh, xh = tf32(S), tf32(x)
            Sl, xl = tf32(S - Sh), tf32(x - xh)
            e = lambda a, b: torch.einsum("hvk,hk->hv", a.double(), b.double())  # noqa: E731
            return (e(Sh, xh) + e(Sl, xh) + e(Sh, xl)).float()

    def outer(du, x):  # [H,V] x [H,K]
        if variant in ("tf32t", "tf32r"):
            m = variant[-1]
            return (tf32(du, m).double().unsqueeze(-1) * tf32(x, m).double().unsqueeze(1)).float()
        if variant == "split3":
            dh, xh = tf32(du), tf32(x)
            dl, xl = tf32(du - dh), tf32(x - xh)
            o = dh.double().unsqueeze(-1) * xh.double().unsqueeze(1)
            o = o + dl.double().unsqueeze(-1) * xh.double().unsqueeze(1) + dh.double().unsqueeze(-1) * xl.double().unsqueeze(1)
            return o.float()
        return du.unsqueeze(-1) * x.unsqueeze(1)

    if variant == "wy_tf32":
        return run_wy(qh, kh, v, gdec, beta, S)
    for t in range(T):
        S = S * gdec[t].view(H, 1, 1)
        for j in range(U):
            pred = mv(S, kh[t, :, j])
            du = beta[t, :, j].unsqueeze(-1) * (v[t, :, j] - pred)
            S = S + outer(du, kh[t, :, j])
        o = mv(S, qh[t])
        if variant == "bf16state":
            S = S.bfloat16().float()
        Ss.append(S.double())
        os_.append(o.double())
    return torch.stack(Ss), torch.stack(os_)


def run_wy(qh, kh, v, gdec, beta, S):
    """The device kernel's algebra: all 3 Householder updates and the readout from one pass over S (WY form).
    Every FPU operand truncated to tf32, fp32 accumulation; SFPU math fp32.
      K4 = [k0;k1;k2;q] (rows), R = K4 S^T (pred_j and S q), G = K4 K3^T,
      b = (beta0, beta1, beta2, -1), NA = -diag(b) strict_lower(G), Winv = I + NA(I + NA(I + NA)),
      U4 = (Winv diag(b)) Vr - (Winv diag(b*g)) R  -> rows 0-2 u_j, row 3 o;  S_new = g S + K3^T U."""
    T = qh.shape[0]
    t32 = lambda x: tf32(x).double()  # noqa: E731
    mm = lambda a, b: (t32(a) @ t32(b)).float()  # noqa: E731
    St = S.float().transpose(1, 2).contiguous()  # [H, K, V] = S^T
    I4 = torch.eye(4)
    L = torch.tril(torch.ones(4, 4), -1)
    Ss, os_ = [], []
    for t in range(T):
        K4 = torch.cat([kh[t].float(), qh[t].float().unsqueeze(1)], 1)  # [H, 4, K]
        K3 = K4.clone(); K3[:, 3] = 0
        Vr = torch.cat([v[t].float(), torch.zeros(H, 1, V)], 1)  # [H, 4, V]
        g = gdec[t].float().view(H, 1, 1)
        b = torch.cat([beta[t].float(), -torch.ones(H, 1)], 1)  # [H, 4]
        R = mm(K4, St)  # [H, 4, V]
        G = mm(K4, K3.transpose(1, 2))  # [H, 4, 4]
        NA = -(t32(t32(G) * L) * t32(b).unsqueeze(-1)).float()
        X = I4 + mm(NA, I4)
        X = I4 + mm(NA, X)
        Winv = I4 + mm(NA, X)
        M1 = (t32(Winv) * t32(b).unsqueeze(1)).float()
        M2 = -(t32(Winv) * t32(b * g.view(H, 1)).unsqueeze(1)).float()
        U4 = (mm(M1, Vr).double() + mm(M2, R).double()).float()
        St = (St * g + mm(K3.transpose(1, 2), U4).float())
        Ss.append(St.transpose(1, 2).double())
        os_.append(U4[:, 3].double())
    return torch.stack(Ss), torch.stack(os_)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", type=int, default=0)
    ap.add_argument("--steps", type=int, default=512)
    ap.add_argument("--h", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--variants", default="fp32,tf32t,tf32r,split3,wy_tf32,bf16state")
    a = ap.parse_args()
    torch.set_num_threads(8)
    h = None
    ids = None
    if a.h:
        h = torch.load(a.h).float()[: a.steps]
    else:
        from mistral_common.tokens.tokenizers.tekken import Tekkenizer

        tok = Tekkenizer.from_file(os.path.join(ckpt.CKPT, "tekken.json"))
        rows = [json.loads(l) for l in open("/home/ttuser/bringup-nemochonk-claude/evaldata/swebench_verified.jsonl")][:3]
        text = "\n\n".join(r["problem_statement"] + "\n" + r["patch"] for r in rows)
        ids = tok.encode(text, bos=True, eos=False)[: a.steps]
    qh, kh, v, gdec, beta = block_inputs(a.block, ids=ids, h=h)
    T = qh.shape[0]
    S64, o64 = run("f64", qh, kh, v, gdec, beta)
    res = {}
    print(f"block {a.block} T {T}; decay range {gdec.min():.3g}..{gdec.max():.3g}; beta range {beta.min():.3g}..{beta.max():.3g}")
    marks = [t for t in (0, 15, 63, 127, 255, 383, 511, 767, 1023) if t < T]
    for var in a.variants.split(","):
        S, o = run(var, qh, kh, v, gdec, beta)
        # relative errors per step: ||S - S64|| / ||S64|| per head (max over heads), o: max abs err / rms per head
        se = ((S - S64).flatten(2).norm(dim=-1) / S64.flatten(2).norm(dim=-1).clamp_min(1e-30)).amax(-1)
        oe = ((o - o64).norm(dim=-1) / o64.norm(dim=-1).clamp_min(1e-30)).amax(-1)
        res[var] = dict(S=se.tolist(), o=oe.tolist())
        print(f"{var:9s} S relerr(max head) " + " ".join(f"t{t}:{se[t]:.2e}" for t in marks))
        print(f"{'':9s} o relerr(max head) " + " ".join(f"t{t}:{oe[t]:.2e}" for t in marks))
    if a.out:
        json.dump(res, open(a.out, "w"))


if __name__ == "__main__":
    main()
