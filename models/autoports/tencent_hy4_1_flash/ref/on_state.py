# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""fp32 continued from a stored state: positions P .. P + T - 1 by hy_ref's layers, with every row before P (latents, rotated keys, pooled group
keys, windows) taken from a file, usually what the boards hold after a prefill (tests/test_long.py). The sparse layers choose their groups
themselves, from the keys of all rows. This reaches lengths where fp32 from position 0 does not fit on the host.

  python -m models.autoports.tencent_hy4_1_flash.ref.on_state OUT.npz DIR[:P,P,...] ...     every stored fork as a, h and e (below), in one pass over the weights
  python -m models.autoports.tencent_hy4_1_flash.ref.on_state --check TEXT P T [layers]     proof without boards: hy_ref over P + T tokens of a golden, and the
        continuation from its own rows, against each other and the golden's logits; once more with the stored rows one token late

Variants. a: rotary angles exact, as the boards have them. h: angles in fp32 as HF computes them (0.04 rad off near 1M), the stored keys turned
to match: the original's own arithmetic. e: like h, and every stored row carries once more an error of the size found at this fork (boards - a,
rows drawn at random, in the frame of their own rotation): what the errors of the old rows may add, an estimate.

The state's directory: meta.json {"forks": [{P, first, n}]} (rows first .. first + n - 1 behind P are scored), lat_LL.npy [groups, 4, 576] bf16 bits,
key_LL.npy [groups, 128] fp32, fork_P.npz: ids of P - 2 .. P + T - 1; ring [30, 512, 640] fp32 of P - 512 .. P - 1; the boards' own rows from P on: lat
[12, T, 576], key [12, T / 4, 128], win [30, T, 640]. A ring's last 128 values are 64 rotated keys and the rest of their rounding (tt/decode/program.py hi_lo)."""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from models.autoports.tencent_hy4_1_flash.ref.hy_ref import HyRef, Seq, apply_rope, rms, rope_tables

N, R = 512, 64  # a row: latent values, rotated ones


def exact(pos, dim, theta):
    a = (pos.double()[:, None] * theta ** (-torch.arange(0, dim, 2, dtype=torch.float64) / dim)).repeat_interleave(2, -1)
    return a.cos().float(), a.sin().float()


def between(pos, dim, theta):
    """cos, sin of (HF's angle - the exact one)"""
    p = pos.double()[:, None]
    inv = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
    d = ((pos[:, None].float() * inv).double() - p * theta ** (-torch.arange(0, dim, 2, dtype=torch.float64) / dim)).repeat_interleave(2, -1)
    return d.cos().float(), d.sin().float()


def turn(x, pos, theta, f, back=False):
    """the last R values by f's angle at pos (the shape in front of them)"""
    c, s = f(pos.flatten(), R, theta)
    c, s = c.view(*pos.shape, R), s.view(*pos.shape, R)
    return torch.cat((x[..., :-R], apply_rope(x[..., -R:], c, -s if back else s)), -1)


def bf16(a):
    return torch.from_numpy(np.array(a)).view(torch.bfloat16).float() if a.dtype == np.uint16 else torch.from_numpy(np.array(a, np.float32))


class Stored:
    """rows before P"""

    def __init__(self, path, P, cfg):
        self.path, self.P = path, P
        self.dsa, self.swa = ([l for l in range(cfg.L) if cfg.dsa[l] == k] for k in (True, False))
        with np.load(f"{path}/fork_{P}.npz") as z:
            self.f = {k: z[k] for k in z.files}

    def lat(self, l, g):
        return bf16(np.load(f"{self.path}/lat_{l:02d}.npy", mmap_mode="r")[g])

    def keys(self, l):
        return bf16(np.load(f"{self.path}/key_{l:02d}.npy", mmap_mode="r")[: self.P // 4])

    @staticmethod
    def _row(x):
        x = torch.from_numpy(x)
        return torch.cat((x[:, :N], x[:, N : N + R] + x[:, N + R :]), -1)

    def ring(self, l):
        return self._row(self.f["ring"][self.swa.index(l)])

    def own(self, l):
        """the boards' rows from P on, and keys"""
        if l in self.dsa:
            i = self.dsa.index(l)
            return torch.from_numpy(self.f["lat"][i]), torch.from_numpy(self.f["key"][i])
        return self._row(self.f["win"][self.swa.index(l)]), None


class Cont(Seq):
    def __init__(self, ids, P, state, kind="h", like=None):
        """ids: P - 2 .. P + T - 1. like: the a sequence whose errors an e sequence takes; it must come before it"""
        super().__init__(ids[2:])
        assert P % 4 == 0 and P >= 2048 and self.T % 4 == 0
        self.ext, self.P, self.state, self.kind, self.like = torch.as_tensor(np.asarray(ids)).long(), P, state, kind, like
        self.pos = self.pos + P
        self.err, self.groups, self.far = {}, {}, {}


class OnState(HyRef):
    def engram(self, l, sq, cap):
        if not isinstance(sq, Cont):
            return super().engram(l, sq, cap)
        t = Seq(sq.ext)
        t.x = torch.cat((torch.zeros(2, *sq.x.shape[1:]), sq.x))
        return super().engram(l, t, lambda *_: None)[2:]

    def attention(self, l, sq, h, cap):
        if not isinstance(sq, Cont):
            return super().attention(l, sq, h, cap)
        c, p, T, P = self.c, f"model.layers.{l}.self_attn.", sq.T, sq.P
        dsa, theta = c.dsa[l], c.theta_dsa if c.dsa[l] else c.theta_swa
        cos, sin = (exact if sq.kind == "a" else rope_tables)(sq.pos, R, theta)
        qr = rms(F.linear(h, self.w(p + "q_a_proj.weight")), self.w(p + "q_a_layernorm.weight"), c.eps)
        kva = F.linear(h, self.w(p + "kv_a_proj_with_mqa.weight"))
        new = torch.cat((rms(kva[:, :N], self.w(p + "kv_a_layernorm.weight"), c.eps), apply_rope(kva[:, N:], cos, sin)), -1)
        sink, scale = self.w(p + "learnable_sink_param"), (c.nope + R) ** -0.5
        H = sink.shape[0]
        # k and v are linear in the latent, so their matrices go to the query and to the sums: the same numbers, 100 times less work
        wkv = self.w(p + "kv_b_proj.weight").view(H, c.nope + c.vdim, N)
        q = F.linear(qr, self.w(p + "q_b_proj.weight")).view(T, H, c.nope + R)
        q = torch.cat((torch.einsum("thn,hnk->thk", q[..., : c.nope], wkv[:, : c.nope]), apply_rope(q[..., c.nope :], cos[:, None], sin[:, None])), -1)
        elat, ekey = sq.like.err[l] if sq.kind == "e" else (None, None)

        def stored(x, pos, e, salt):
            """the boards' rows (exact angles) at pos as this variant wants them"""
            if e is not None:
                pick = torch.randint(len(e), (P + 4,), generator=torch.Generator().manual_seed(100 * l + salt))
                x = x + turn(e[pick[pos]], pos, theta, exact)
            return x if sq.kind == "a" else turn(x, pos, theta, between)

        if dsa:
            iq, ik, iw = self.index_groups(l, Seq(sq.ids), h, qr, cos, sin, lambda *_: None)
            sel = self._choose(iq, torch.cat((stored(sq.state.keys(l), torch.arange(P // 4) * 4, ekey, 1), ik)), iw, sq.pos // 4)
            sq.groups[l] = sel.int()
        else:
            ik, rows = None, torch.cat((stored(sq.state.ring(l), torch.arange(P - c.window, P), elat, 0), new))
        out = torch.empty(T, H, c.vdim)
        for s in range(0, T, 32):
            e = min(T, s + 32)
            pos = sq.pos[s:e]
            if dsa:
                g = torch.cat((sel[s:e], pos[:, None] // 4), 1)
                tok = (g[..., None] * 4 + torch.arange(4)).flatten(1)
                mask, x = tok <= pos[:, None], torch.zeros(e - s, tok.shape[1], N + R)
                u, inv = torch.unique(g[g < P // 4], return_inverse=True)
                x[tok < P] = stored(sq.state.lat(l, u.numpy()), u[:, None] * 4 + torch.arange(4), elat, 0)[inv].flatten(0, 1)
                fresh = (tok >= P) & mask
                x[fresh] = new[tok[fresh] - P]
            else:
                tok = pos[:, None] - torch.arange(c.window)
                x, mask = rows[tok - P + c.window], torch.ones_like(tok, dtype=torch.bool)
            y = torch.bmm(q[s:e], x.transpose(1, 2)).mul_(scale)
            y.masked_fill_(~mask[:, None], float("-inf"))
            m = torch.maximum(y.amax(-1, keepdim=True), sink[None, :, None])
            y = y.sub_(m).exp_()
            d = y.sum(-1, keepdim=True) + (sink[None, :, None] - m).exp()
            out[s:e] = torch.einsum("bhk,hvk->bhv", torch.bmm(y.div_(d), x[..., :N]), wkv[:, c.nope :])
        if sq.kind == "a":
            self._errors(l, sq, new, ik, theta)
        gate = torch.sigmoid(F.linear(h, self.w(p + "linear_gate.weight")))
        return F.linear(out.flatten(1) * gate, self.w(p + "o_proj.weight"))

    def _choose(self, iq, keys, iw, own):
        c, n, out = self.c, self.c.i_topk // self.c.kpool - 1, []
        for s in range(0, len(iq), 32):
            G = int(own[s : s + 32].max()) + 1
            y = F.relu(torch.matmul(iq[s : s + 32].reshape(-1, c.i_dim), keys[:G].T).view(-1, c.i_heads, G))
            y = torch.matmul(iw[s : s + 32, None], y)[:, 0]
            y.masked_fill_(torch.arange(G)[None] >= own[s : s + 32, None], float("-inf"))
            out.append(y.topk(n, -1)[1].sort(-1)[0])
        return torch.cat(out)

    def _errors(self, l, sq, new, ik, theta):
        """boards - fp32 on their state, at the rows from P on, turned back by their angles"""
        dev, dk = sq.state.own(l)
        rel = lambda a, b: ((a - b).pow(2).sum(-1) / b.pow(2).sum(-1).clamp_min(1e-30)).sqrt().numpy()
        sq.far[l] = [rel(dev[:, :N], new[:, :N]), rel(dev[:, N:], new[:, N:])] + ([rel(dk, ik)] if ik is not None else [])
        sq.err[l] = turn(dev - new, sq.pos, theta, exact, True), turn(dk - ik, sq.pos[::4], theta, exact, True) if ik is not None else None


def interval(d, block=64):
    """95% of the mean, over blocks of neighbours"""
    m = np.array([b.mean() for b in np.array_split(d, max(2, len(d) // block))])
    return 1.96 * m.std(ddof=1) / np.sqrt(len(m))


def kl_top(ref, x):
    """KL(ref || x) and top-1 agreement per row, in fp64"""
    k, t = [], []
    for a, b in zip(torch.from_numpy(np.array(ref)).split(64), torch.from_numpy(np.array(x)).split(64)):
        p, q = (v.double().log_softmax(-1) for v in (a, b))
        k.append((p.exp() * (p - q)).sum(-1)), t.append(p.argmax(-1) == q.argmax(-1))
    return torch.cat(k).numpy(), torch.cat(t).double().numpy()


def check(text, P, T, layers=None):
    from models.autoports.tencent_hy4_1_flash.ref.goldens import Golden

    g, got, r = Golden(text), {}, OnState(log=lambda s: print(s, flush=True))
    ids = np.asarray(g.tokens[: P + T])

    class Mem:
        """the full pass's own rows of the layer, HF's angles turned back to the exact ones"""

        def __init__(self, late):
            self.late = late

        def rows(self, l, theta):
            x = torch.cat((got[l, "latent"], got[l, "k_rot"]), -1)[:P]
            return turn(x, torch.arange(P), theta, between, True).roll(self.late, 0)

        def lat(self, l, u):
            return self.rows(l, r.c.theta_dsa).view(P // 4, 4, -1)[u]

        def keys(self, l):
            return turn(got[l, "index_group_keys"][: P // 4], torch.arange(P // 4) * 4, r.c.theta_dsa, between, True)

        def ring(self, l):
            return self.rows(l, r.c.theta_swa)[-512:]

    def keep(l, name, x):
        if name in ("latent", "k_rot", "index_group_keys"):
            got[l, name] = x.clone()

    hid = r.run([Seq(ids, keep, range(42)), Cont(ids[P - 2 :], P, Mem(0)), Cont(ids[P - 2 :], P, Mem(1))], layers, on_layer_done=lambda l, _: got.clear())
    with torch.no_grad():
        z = [r.logits(h[-T:]).numpy() for h in hid]
    at = np.asarray(g.logit_positions())
    row = np.flatnonzero((at >= P) & (at < P + T))
    say = lambda what, k, t: print(f"RES {what}: KL mean {k.mean():.2e}, max {k.max():.2e}, top-1 {100 * t.mean():.2f} over {len(k)} positions", flush=True)
    good, bad = kl_top(z[0], z[1]), kl_top(z[0], z[2])
    say("the full pass || continued from its rows", *good)
    if layers is None and len(row):
        say("the golden || the full pass", *kl_top(g.logits()[row], z[0][at[row] - P]))
        say("the golden || continued", *kl_top(g.logits()[row], z[1][at[row] - P]))
    say("planted fault, stored rows one token late: the full pass || continued", *bad)
    ok = good[0].mean() < 1e-4 and bad[0].mean() > 1e-3
    print("RES", "PASS" if ok else "FAIL", "(mean KL below 1e-4, with the fault above 1e-3)")
    sys.exit(not ok)


def main(out, dirs):
    t0, seqs, tags, r = time.time(), [], [], OnState(log=lambda s: print(s, flush=True))
    for d in dirs:
        d, _, only = d.partition(":")
        for f in json.load(open(f"{d}/meta.json"))["forks"]:
            if only and str(f["P"]) not in only.split(","):
                continue
            st = Stored(d, f["P"], r.c)
            a = Cont(st.f["ids"], f["P"], st, "a")
            seqs += [a, Cont(st.f["ids"], f["P"], st, "h"), Cont(st.f["ids"], f["P"], st, "e", a)]
            tags += [(d, f, k) for k in "ahe"]
    print(f"{len(seqs)} sequences, {sum(s.T for s in seqs)} tokens", flush=True)
    hid, res = r.run(seqs, on_layer_done=lambda l, _: [s.err.clear() for s in seqs]), {}
    with torch.no_grad():
        for (d, f, kind), h, s in zip(tags, hid, seqs):
            k = f"{os.path.basename(d.rstrip('/'))}/{f['P']}/{kind}"
            np.save(f"{d}/fp32_{f['P']}_{kind}.npy", r.logits(h[f["first"] : f["first"] + f["n"]]).numpy())
            res[k + "/groups"] = np.stack([s.groups[l].numpy() for l in sorted(s.groups)])
            for j, name in enumerate(("lat", "rot", "key")):
                v = {l: x[j] for l, x in s.far.items() if len(x) > j}
                if v:
                    res[f"{k}/far_{name}"], res[f"{k}/far_{name}_layers"] = np.stack(list(v.values())), np.array(list(v))
    np.savez(out, **res)
    print(f"RES done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 6)))
    if sys.argv[1] == "--check":
        check(sys.argv[2], *(int(v) for v in sys.argv[3:]))
    else:
        main(sys.argv[1], sys.argv[2:])
