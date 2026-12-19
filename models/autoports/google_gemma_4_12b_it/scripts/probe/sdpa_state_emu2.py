"""Emulate the legacy chunked SDPA kernel's online-softmax numerics (stock: max/rescale stats bf16, running output bf16,
running row sum fp32 re-entering the FPU as tf32 every K chunk) on the exact data of sdpa_chain_probe, and compare with
the device outputs it saved (h3.pt stock, h3stq64.pt fp32 state)."""
import sys
import time

import torch

torch.set_num_threads(8)
OUT = "/home/ttuser/bringup-gemma4-12b-p150/work/prefill/w3out/chains"
HD, BS, KC, NQ = 512, 128, 128, 16
CASE = sys.argv[1] if len(sys.argv) > 1 else "512@32768"
rows, c0 = (int(v) for v in CASE.split("@"))
HEADS = [int(h) for h in (sys.argv[2] if len(sys.argv) > 2 else "0,5").split(",")]
NR = int(sys.argv[3]) if len(sys.argv) > 3 else 64
nb = -(-34816 // BS) + 8
g = torch.Generator().manual_seed(1234)
perm = torch.randperm(nb, generator=g)
Kt = torch.randn(nb, 1, BS, HD, generator=g)
Vt = torch.randn(nb, 1, BS, HD, generator=g)
need = -(-(c0 + rows) // BS)
K = Kt[perm[:need]].reshape(-1, HD)[: c0 + rows].double()
V = Vt[perm[:need]].reshape(-1, HD)[: c0 + rows].double()
qt = 0.05 * torch.randn(1, NQ, rows, HD, generator=torch.Generator().manual_seed(rows * 7919 + c0))
rr = torch.arange(rows - NR, rows)
Q = qt[0, HEADS][:, rr].double()  # [H, n, D]
qpos = c0 + rr


def bf16(x, mode="rne"):
    if mode == "rne":
        return x.float().to(torch.bfloat16).double()
    i = x.float().contiguous().view(torch.int32) & ~0xFFFF
    return i.view(torch.float32).double()


def tf32(x, mode="rne"):
    if mode == "none":
        return x.float().double()
    f = x.float().contiguous()
    i = f.view(torch.int32)
    if mode == "rne":
        lsb = (i >> 13) & 1
        i = (i + 0xFFF + lsb) & ~0x1FFF
    else:
        i = i & ~0x1FFF
    return i.view(torch.float32).double()


def fp32(x):
    return x.float().double()


def run(cfg):
    tm, pm = cfg["tf32"], cfg["pack"]
    T = lambda x: tf32(x, tm)
    H, n, D = Q.shape
    qb, Kb, Vb = bf16(Q), bf16(K), bf16(V)
    last = int(qpos.max())
    m = l = O = None
    for j0 in range(0, last + 1, KC):
        Kj, Vj = Kb[j0 : j0 + KC], Vb[j0 : j0 + KC]
        S = fp32(qb @ Kj.T)
        kp = torch.arange(j0, j0 + Kj.shape[0])
        S = S.masked_fill(kp[None, None, :] > qpos[None, :, None], -1e30)
        St = T(S) if cfg["score_tf32"] else S
        mc = St.amax(-1, keepdim=True)
        if m is not None:
            mc = torch.maximum(m, mc)
        mc = mc if cfg["m32"] else bf16(mc, pm)
        P = fp32(torch.exp(fp32(St - mc)))
        # per-column partials of the row sum (4 tiles of 32 keys)
        cs = fp32(P.reshape(H, n, -1, 32).sum(2))
        PV = (T(P) if cfg["p_tf32"] else P) @ Vj
        PV = fp32(PV) if cfg["o32"] else bf16(PV, pm)
        if m is None:
            l, O = cs, PV
        else:
            d = fp32(torch.exp(fp32(m - mc)))
            d = d if cfg["m32"] else bf16(d, pm)
            if cfg["l32"]:
                l = fp32(cs + fp32(l * d))
            else:
                l = fp32(T(cs) + T(fp32(T(l) * d)))
            if cfg["o32"]:
                O = fp32(PV + fp32(O * d))
            else:
                O = bf16(PV + fp32(O * d), pm)
        m = mc
    ls = fp32((l if cfg["l32"] else T(l)).sum(-1, keepdim=True))
    rc = fp32(1.0 / ls)
    return bf16(O * (rc if (cfg["l32"] and not cfg.get("rc_tf32")) else T(rc)), "rne")


def gold():
    S = Q @ K.T
    S = S.masked_fill(torch.arange(K.shape[0])[None, None, :] > qpos[None, :, None], float("-inf"))
    return torch.softmax(S, -1) @ V


def gain(o, r):
    o, r = o.flatten(), r.flatten()
    return float(o @ r / (r @ r)), float((o - r).norm() / r.norm())


t0 = time.time()
G = gold()
dev = {t: torch.load(f"{OUT}/{t}.pt")[CASE][0, HEADS][:, rr].double() for t in ("h3", "h3stq64")}
print(CASE, "heads", HEADS, "rows", NR, f"gold {time.time()-t0:.0f}s")
for t, o in dev.items():
    print(f"device {t:8s} gain {gain(o, G)[0]:.5f} relL2 {gain(o, G)[1]:.2e}")
base = dict(tf32="rne", pack="rne", score_tf32=True, p_tf32=True, m32=False, l32=False, o32=False)
ONLY = sys.argv[4].split("|") if len(sys.argv) > 4 else None
variants = {
    "stock rne": {},
    "stock tf32-trunc": dict(tf32="trunc"),
    "stock pack-trunc": dict(pack="trunc"),
    "stock both-trunc": dict(tf32="trunc", pack="trunc"),
    "l fp32": dict(l32=True),
    "m+l fp32": dict(l32=True, m32=True),
    "O fp32": dict(o32=True),
    "m+l+O fp32": dict(l32=True, m32=True, o32=True),
    "l fp32 (tf32-trunc)": dict(tf32="trunc", l32=True),
    "m+l fp32 (tf32-trunc)": dict(tf32="trunc", l32=True, m32=True),
    "O fp32 (tf32-trunc)": dict(tf32="trunc", o32=True),
    "m+l+O fp32 (tf32-trunc)": dict(tf32="trunc", l32=True, m32=True, o32=True),
    "l fp32, recip tf32 (tf32-trunc)": dict(tf32="trunc", l32=True, rc_tf32=True),
}
if ONLY:
    variants = {k: v for k, v in variants.items() if k in ONLY}
for name, v in variants.items():
    cfg = dict(base, **v)
    o = run(cfg)
    g_, e_ = gain(o, G)
    eh = o - G
    ed = dev["h3"] - G
    corr = float((eh.flatten() @ ed.flatten()) / (eh.norm() * ed.norm()))
    md = float((o - dev["h3"]).abs().max())
    print(
        f"{name:26s} gain {g_:.5f} relL2 {e_:.2e} | err corr vs device stock {corr:+.3f} | max|emu-dev| {md:.4f}",
        flush=True,
    )
