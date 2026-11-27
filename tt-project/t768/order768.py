#!/usr/bin/env python
"""t768 step 1: CPU go/no-go for token orders under Sol.

Reads one of task 764's post-RoPE Q/K dumps (qk_sol_tau1.0_step*_layer*.pt: q, k as [ring shard, head, rows, 128])
and, for raster order and for reorders of the video tokens inside each shard, computes the Sol block mask with the
rule of sol_prepass.py (tau = mean + beta*sigma on pooled 64-token blocks; band +-1, sink columns, block 0 per
shard, dense prefix queries) and its cost in attention-output error against dense attention on sampled Q tokens.

No V was dumped, so the output error uses K as the value stand-in: out = sum_i p_i k_i. Skipped blocks enter as the
kernel has them, one pooled column of weight len * exp(q . kbar * scale).

Appends one JSON line per order to --out. Usage:
  order768.py <qk.pt> --out rows.jsonl [--sem-from <qk of layer 0, same step>]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

BLOCK, PIECE = 64, 4
VAR_EPS, LOG2E = 1.0e-6, 1.4426950408889634
W, HH = 42, 24  # latent width, height at 1344x768
FR = W * HH
CUBES = {"c444": (4, 4, 4), "c248": (2, 4, 8), "c188": (1, 8, 8), "c842": (8, 4, 2)}  # (frames, rows, cols)
TAUS = torch.arange(0.0, 3.01, 0.125)


def hilbert_key(X, bits):
    """Skilling's axes-to-transpose Hilbert index of integer points X [n, dims]."""
    X = X.astype(np.int64).copy()
    n = X.shape[1]
    M = 1 << (bits - 1)
    Q = M
    while Q > 1:
        P = Q - 1
        for i in range(n):
            hi = (X[:, i] & Q) != 0
            X[hi, 0] ^= P
            t = (X[:, 0] ^ X[:, i]) & P
            t[hi] = 0
            X[:, 0] ^= t
            X[:, i] ^= t
        Q >>= 1
    for i in range(1, n):
        X[:, i] ^= X[:, i - 1]
    t = np.zeros(len(X), dtype=np.int64)
    Q = M
    while Q > 1:
        t[(X[:, n - 1] & Q) != 0] ^= Q - 1
        Q >>= 1
    X ^= t[:, None]
    key = np.zeros(len(X), dtype=np.int64)
    for b in range(bits - 1, -1, -1):
        for i in range(n):
            key = (key << 1) | ((X[:, i] >> b) & 1)
    return key


def _hilbert_selftest():
    pts = np.stack(np.meshgrid(*[np.arange(8)] * 3, indexing="ij"), -1).reshape(-1, 3)
    o = pts[np.argsort(hilbert_key(pts, 3))]
    assert (np.abs(np.diff(o, axis=0)).sum(1) == 1).all(), "hilbert order is not a walk"


def sem_order(X):
    """Balanced bisection along the top principal direction down to 64-token leaves; returns the leaf order."""
    out = []
    gen = torch.Generator().manual_seed(0)

    def rec(idx):
        n = len(idx)
        if n <= BLOCK:
            out.append(idx)
            return
        Xc = X[idx]
        Xc = Xc - Xc.mean(0)
        v = torch.randn(Xc.shape[1], generator=gen)
        for _ in range(4):
            v = Xc.T @ (Xc @ v)
            v = v / v.norm()
        o = torch.argsort(Xc @ v)
        h = max(BLOCK, (n // 2 // BLOCK) * BLOCK)
        rec(idx[o[:h]])
        rec(idx[o[h:]])

    rec(torch.arange(X.shape[0]))
    return torch.cat(out).numpy()


def load(path):
    d = torch.load(path, weights_only=False)
    q, k = d["q"].float(), d["k"].float()
    rows = int(d["rows"])
    P = -(-rows // BLOCK) * BLOCK
    if P > rows:
        pad = (0, 0, 0, P - rows)
        q, k = torch.nn.functional.pad(q, pad), torch.nn.functional.pad(k, pad)
    return d, q, k


def structure(kept, S, nb, full, qv):
    """kept [S,H,nb,B] bool (already limited to full K blocks and real Q blocks)."""
    H = kept.shape[1]
    tot = kept.sum().item()
    starts = kept.clone()
    starts[..., 1:] &= ~kept[..., :-1]
    npc = -(-nb // PIECE)
    padn = npc * PIECE - nb
    kp = torch.nn.functional.pad(kept.view(S, H, nb, S, nb), (0, padn)).view(S, H, nb, S, npc, PIECE)
    cnt = kp.sum(-1)  # [S,H,nb,S,npc]
    pv = torch.nn.functional.pad(full.view(S, nb), (0, padn)).view(S, npc, PIECE).any(-1)  # [S,npc]
    nq, npv = qv.sum().item(), pv.sum().item()
    used = cnt > 0
    pairs_used = used.sum().item()
    used_shard = used.any(2)  # [S,H,S,npc]
    return {
        "run": tot / max(1, starts.sum().item()),
        "pair_skip": 1.0 - pairs_used / (H * nq * npv),
        "unused_head": 1.0 - used_shard[:, :, pv].float().mean().item(),
        "unused_all": 1.0 - used_shard.any(1)[:, pv].float().mean().item(),
        "kept_per_used": tot / max(1, pairs_used),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("qk")
    ap.add_argument("--sem-from")
    ap.add_argument("--out", required=True)
    ap.add_argument("--nq", type=int, default=64, help="sampled Q tokens per shard")
    ap.add_argument("--orders", default="raster,c444,c248,c188,c842,hilbert,sem,sem0")
    a = ap.parse_args()
    torch.set_num_threads(4)
    _hilbert_selftest()
    t0 = time.time()
    d, q, k = load(a.qk)
    S, H, P, D = q.shape
    rows, n_log, sink, scale = int(d["rows"]), int(d["logical_n"]), int(d["sink_tokens"]), float(d["scale"])
    nb = P // BLOCK
    B = S * nb
    name = Path(a.qk).stem
    print(f"[t768] {name} S={S} H={H} rows={rows} nb={nb} logical_n={n_log} sink={sink} load {time.time()-t0:.0f}s")

    g = torch.arange(S)[:, None] * rows + torch.arange(P)[None, :]
    tv = (torch.arange(P)[None, :] < rows) & (g < n_log)  # [S,P] real tokens
    lens = tv.view(S, nb, BLOCK).sum(-1).reshape(-1).float()  # [B]
    full, kvalid = lens == BLOCK, lens > 0
    qv = kvalid.view(S, nb)
    first = torch.arange(S)[:, None] * rows + torch.arange(nb)[None, :] * BLOCK  # first token of each block
    const = (torch.arange(B).view(S, nb)[:, :, None] - torch.arange(B)[None, None, :]).abs() <= 1  # band
    const = const | (first < sink)[:, :, None]  # dense prefix queries
    const = const | (first.reshape(-1) < sink)[None, None, :]  # sink columns
    force = torch.zeros(B, dtype=torch.bool)
    force[torch.arange(S) * nb] = True
    const = (const | force[None, None, :]) & full[None, None, :]  # [S,nb,B]

    # Layout check: K of a video-only shard is most alike at lags of one latent row (42) and one frame (1008).
    kn = torch.nn.functional.normalize(k[1, 0, :rows], dim=-1)
    lag = {dl: (kn[:-dl] * kn[dl:]).sum(-1).mean().item() for dl in (1, 24, 41, 42, 43, 1007, 1008, 1009)}
    v1 = torch.arange(rows - 1) + rows - sink
    l1 = (kn[:-1] * kn[1:]).sum(-1)
    xmin = int(torch.stack([l1[(v1 % W) == x].mean() for x in range(W)]).argmin())
    print("[t768] layout: cos by lag", {dl: round(v, 3) for dl, v in lag.items()}, "weakest lag-1 at x =", xmin)

    span = [(min(max(sink - s * rows, 0), rows), min(max(n_log - s * rows, 0), rows)) for s in range(S)]

    def perm_for(order, feat):
        perms = []
        for s, (a_, b_) in enumerate(span):
            p = np.arange(P)
            if order != "raster" and b_ > a_:
                r = np.arange(a_, b_)
                v = s * rows + r - sink
                f, y, x = v // FR, (v % FR) // W, v % W
                if order == "hilbert":
                    o = np.argsort(hilbert_key(np.stack([f - f.min(), y, x], 1), 6), kind="stable")
                elif order.startswith("sem"):
                    o = sem_order(feat[s, :, a_:b_].permute(1, 0, 2).reshape(b_ - a_, -1))
                else:
                    cf, cy, cx = CUBES[order]
                    o = np.lexsort((x, y, f, x // cx, y // cy, f // cf))
                o = r[o]
                fill = (-a_) % BLOCK  # keep 64-token groups on the block grid behind a ragged prefix
                if fill:
                    o = np.concatenate([o[-fill:], o[:-fill]])
                p[a_:b_] = o
            perms.append(torch.from_numpy(p))
        return torch.stack(perms)  # [S,P] new position -> old row

    orders = [o for o in a.orders.split(",") if o != "sem0" or (a.sem_from and Path(a.sem_from) != Path(a.qk))]
    k0 = load(a.sem_from)[2] if "sem0" in orders else None

    rng = np.random.default_rng(0)
    qs_s = np.repeat(np.arange(S), a.nq)
    qs_r = np.concatenate([rng.choice(np.arange(a_, b_), a.nq, replace=False) for a_, b_ in span])
    qs = q[qs_s, :, qs_r]  # [nq,H,D]
    nq = len(qs_s)

    per = {}
    for order in orders:
        perm = perm_for(order, k0 if order == "sem0" else k)
        inv = torch.empty_like(perm)
        inv.scatter_(1, perm, torch.arange(P)[None, :].expand(S, P))
        wt = tv.float()[:, None, :, None]

        def pool(x):
            xo = torch.stack([x[s].index_select(1, perm[s]) for s in range(S)]) * wt
            return xo.view(S, H, nb, BLOCK, D).sum(3) / lens.view(S, 1, nb, 1).clamp(min=1)

        qb = pool(q)  # [S,H,nb,D]
        kc = pool(k).permute(1, 0, 2, 3).reshape(H, B, D)
        l2 = scale * LOG2E
        nv = kvalid.sum()
        mean = kc.sum(1, keepdim=True) / nv
        var = ((kc * kc).sum(1, keepdim=True) / nv - mean * mean).clamp(min=0)
        A = (qb * mean[None]).sum(-1, keepdim=True) * l2
        sig = torch.sqrt((qb * qb * var[None]).sum(-1, keepdim=True) * l2 * l2 + VAR_EPS)
        z = ((qb @ kc[None].transpose(2, 3)) * l2 - A) / sig  # kept iff z > tau, or a constant keeps it
        lim = full[None, None, None, :] & qv[:, None, :, None]
        denom = H * qv.sum().item() * full.sum().item()
        dens = [(((z > t) | const[:, None]) & lim).sum().item() / denom for t in TAUS]
        qblk = inv[qs_s, qs_r] // BLOCK
        per[order] = dict(
            pf=(perm + torch.arange(S)[:, None] * P).reshape(-1),
            kc=kc,
            z=z,
            zq=z[qs_s, :, qblk],  # [nq,H,B]
            cq=const[qs_s, qblk],  # [nq,B]
            dens=dens,
            err2=torch.zeros(len(TAUS)),
            ref2=0.0,
            lost=torch.zeros(len(TAUS)),
        )
        if order == "raster":
            mp = Path(a.qk).with_name(name.replace("qk_", "mask_") + ".npz")
            if mp.exists():
                saved = torch.from_numpy(np.load(mp)["mask"])
                mine = ((z > float(d["tau"])) | const[:, None]) & full[None, None, None, :]
                print(
                    f"[t768] raster check against {mp.name}: agree {(mine == saved).float().mean():.4f}"
                    f" kept mine {mine.float().mean():.4f} saved {saved.float().mean():.4f}"
                )
        print(f"[t768] mask {order} {time.time()-t0:.0f}s")

    tvf = tv.view(-1)
    for h in range(H):
        Kh = k[:, h].reshape(S * P, D)
        l = (qs[:, h] @ Kh.T) * scale
        l.masked_fill_(~tvf[None, :], float("-inf"))
        m = l.max(1, keepdim=True).values
        e = torch.exp(l - m)  # [nq,S*P], old order
        for order in orders:
            o = per[order]
            eo = e[:, o["pf"]].view(nq, B, BLOCK)
            U = torch.bmm(eo.permute(1, 0, 2), Kh[o["pf"]].view(B, BLOCK, D)).permute(1, 0, 2).contiguous()
            E = eo.sum(-1)  # [nq,B]
            kb = o["kc"][h]
            w = lens[None] * torch.exp(qs[:, h] @ kb.T * scale - m)  # pooled column weights
            keep = (((o["zq"][:, h][:, None, :] > TAUS[None, :, None]) | o["cq"][:, None, :]) & full).float()
            rest = (1 - keep) * w[:, None, :]  # [nq,T,B]
            out = (torch.bmm(keep, U) + rest @ kb) / ((keep * E[:, None, :]).sum(-1) + rest.sum(-1))[..., None]
            Z = E.sum(1, keepdim=True)
            dense = U.sum(1) / Z
            o["err2"] += ((out - dense[:, None, :]) ** 2).sum((0, 2))
            o["ref2"] += (dense**2).sum().item()
            o["lost"] += (((1 - keep) * E[:, None, :]).sum(-1) / Z).sum(0)
        print(f"[t768] head {h} {time.time()-t0:.0f}s", flush=True)

    taus = TAUS.numpy()
    i1 = int(np.argmin(np.abs(taus - 1.0)))
    err = {o: np.sqrt((per[o]["err2"] / per[o]["ref2"]).numpy()) for o in orders}
    target = err["raster"][i1]
    parts = name.split("_")
    with open(a.out, "a") as fh:
        for order in orders:
            o = per[order]
            e_mono = np.maximum.accumulate(err[order])
            tau_eq = float(np.interp(np.log(target), np.log(e_mono + 1e-12), taus))
            lost = (o["lost"] / (nq * H)).numpy()
            lim = full[None, None, None, :] & qv[:, None, :, None]
            row = dict(dump=name, clip=Path(a.qk).parent.name, step=parts[-2], layer=parts[-1], order=order)
            for tag, t in (("tau1", 1.0), ("eq", tau_eq)):
                kept = ((o["z"] > t) | const[:, None]) & lim
                row[f"dens_{tag}"] = kept.sum().item() / (H * qv.sum().item() * full.sum().item())
                row[f"err_{tag}"] = float(np.interp(t, taus, err[order]))
                row[f"lost_{tag}"] = float(np.interp(t, taus, lost))
                row.update({f"{kk}_{tag}": vv for kk, vv in structure(kept, S, nb, full, qv).items()})
            row.update(tau_eq=tau_eq, taus=taus.tolist(), dens=o["dens"], err=err[order].tolist(), lost=lost.tolist())
            fh.write(json.dumps(row) + "\n")
            print(
                f"[t768] {order:8s} tau1: dens {row['dens_tau1']:.4f} err {row['err_tau1']:.4f} lost {row['lost_tau1']:.4f}"
                f" run {row['run_tau1']:.2f} pairskip {row['pair_skip_tau1']:.3f} unused {row['unused_head_tau1']:.3f}"
                f" | eq: tau {tau_eq:.2f} dens {row['dens_eq']:.4f} pairskip {row['pair_skip_eq']:.3f}"
                f" unused {row['unused_head_eq']:.3f}/{row['unused_all_eq']:.3f} kpu {row['kept_per_used_eq']:.2f}"
            )
    print(f"[t768] done {name} {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
