"""Items of the resident decode program against the fp32 goldens, all 4 chips, one user.

  python tests/test_dec.py 2 mlp|attn [token] [chain]    one item from golden inputs, then `chain` items of the same table for time
  python tests/test_dec.py 0 mlp                         layer 0's dense MLP
  python tests/test_dec.py 1 eng ; 0 start ; 42 head     engram layer, embedding, LM head with sampling"""
import os, sys, time
import numpy as np, ttnn
from models.autoports.tencent_hy4_1_flash.ref.goldens import Golden
from models.autoports.tencent_hy4_1_flash.ref.hy_ref import Checkpoint
from models.autoports.tencent_hy4_1_flash.tests.dequant import matrix
from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh
from models.autoports.tencent_hy4_1_flash.tt.decode import program as D
from models.autoports.tencent_hy4_1_flash.tt.decode.program import M

ok = True


def rep(name, a, b, lim):
    global ok
    a, b = np.asarray(a, np.float64).reshape(4, -1), np.asarray(b, np.float64).reshape(1, -1)
    e = np.linalg.norm(a - b, axis=1) / np.linalg.norm(b)
    good = bool(np.isfinite(a).all() and (e < lim).all())
    ok &= good
    print(f"RES {name:30s} rel err per chip {' '.join(f'{v:.1e}' for v in e)}  limit {lim:.0e} {'ok' if good else 'BAD'}")


def stuck(d, mem):
    global ok
    k = d.stuck(mem)
    if k:
        ok = False
        print(f"RES STUCK {len(k)} waits; first 12: {k[:12]}")


def hc_ref(s, start):
    """[4, 3072] streams -> pre, post weights and the next input"""
    fn, base, scale, n = start
    m = fn.reshape(8, 12288) @ (s.reshape(-1) / np.sqrt((s.astype(np.float64) ** 2).mean() + 1e-5))
    sg = lambda z: 1 / (1 + np.exp(-z))
    pre, post = sg(m[:4] * scale[0] + base[:4]) + 1e-6, 2 * sg(m[4:] * scale[1] + base[4:]) + 1e-6
    x = (pre[:, None] * s).sum(0)
    return post, x / np.sqrt((x**2).mean() + 1e-5) * n


def latents_out(g, ck, l, tok):
    """[heads, 512]: attention over the latents, softmax(q.k / 16 with sink) . latents; and q_plain . K^T [heads, 512]"""
    w = lambda n: ck.raw(f"model.layers.{l}.self_attn." + n).float().numpy().astype(np.float64)
    a = max(0, tok - 511)
    q, lat, kr = g.stage(l, "q")[tok].numpy(), g.stage(l, "latent")[a : tok + 1].numpy(), g.stage(l, "k_rot")[a : tok + 1].numpy()
    kv = w("kv_b_proj.weight").reshape(len(q), 448, 512)[:, :192]
    qv = np.einsum("hk,hkl->hl", q[:, :192], kv)
    s = (qv @ lat.T + q[:, 192:] @ kr.T) / 16
    p = np.exp(s)
    return p @ lat / (p.sum(1, keepdims=True) + np.exp(w("learnable_sink_param").reshape(-1, 1))), qv


def gumbel(n, s0, s1):
    """the noise of sample_best (bnd.hpp) for vocabulary entries 0..n-1"""

    def h(a):
        a = (a + np.uint32(0x7ED55D16)) + (a << np.uint32(12))
        a = (a ^ np.uint32(0xC761C23C)) ^ (a >> np.uint32(19))
        a = (a + np.uint32(0x165667B1)) + (a << np.uint32(5))
        a = (a + np.uint32(0xD3A2646C)) ^ (a << np.uint32(9))
        a = (a + np.uint32(0xFD7046C5)) + (a << np.uint32(3))
        return (a ^ np.uint32(0xB55A4F09)) ^ (a >> np.uint32(16))

    i = np.arange(n, dtype=np.uint32)
    u = (h(h(i + np.uint32(s0)) ^ np.uint32(s1)) >> np.uint32(1)).astype(np.float64) * 2.0**-31 + 2.0**-32
    return -np.log(-np.log1p(-u))


def head(tok):
    """logits of the golden final hidden state, greedy and sampled tokens"""
    global ok
    g, ck = Golden("reason"), Checkpoint()
    x, want = g.final_hidden()[tok].numpy(), g.logits()[tok]
    with mesh("FABRIC_1D_RING") as m:
        d = D.Decode(m, ck, [(D.HEAD, 42)], bail=30_000_000)
        r = d.r
        d.put(D.GRID, M.X, D.bf16(x))
        res = []
        seeds = [(1.0, 0, 0, 0)] + [(1 / 0.9, 1, 7 * i, 12345 + i) for i in range(1, 6)]
        for inv, noise, s0, s1 in seeds:
            d.put(D.GRID, M.S_X, np.array([1], np.uint32))
            d.put(r.W, M.HDR + 4 * M.H_INVT, np.array([np.float32(inv).view(np.uint32), noise, s0, s1], np.uint32))
            d.upload()
            d.run(1)
            got = d.read()
            stuck(d, got)
            res.append(int(got[0, d.ix[r.root], M.TOK // 4]))
            same = (got[:, d.ix[r.root], M.TOK // 4] == res[-1]).all()
            ok &= bool(same)
        lg = np.concatenate([got[c, d.ix[w], M.OHD // 4 :][:960].copy().view(np.float32).reshape(-1, 32) for c in range(4) for w in r.W])
    # tiles of 32 values are written one after the other: already in vocabulary order
    lg = lg.reshape(4, -1)[:, :30208].reshape(-1)
    rep("logits", np.repeat(lg[None], 4, 0), want, 1e-2)
    p = lambda z: np.exp(z - z.max()) / np.exp(z - z.max()).sum()
    a, b = p(want.astype(np.float64)), p(lg.astype(np.float64))
    print(f"RES KL {(a * np.log(np.maximum(a, 1e-30) / np.maximum(b, 1e-30))).sum():.2e}")
    for (inv, noise, s0, s1), t in zip(seeds, res):
        z = lg.astype(np.float64) * inv + (gumbel(len(lg), s0, s1) if noise else 0)
        o = np.argsort(-z)[:2]
        good = t == o[0] or (t == o[1] and z[o[0]] - z[o[1]] < 1e-4)
        ok &= bool(good)
        print(f"RES token {t} host computes {o[0]} (margin {z[o[0]] - z[o[1]]:.3f}) noise {noise} {'ok' if good else 'BAD'}")
    print("RES", "PASS" if ok else "FAIL")
    sys.exit(not ok)


def attn_inputs(g, hc, l, p):
    """[positions, 4, 3072] streams, post weights and attention inputs of layer l (no engram layer in front), from the golden residuals"""
    s = g.resid_in(l)[p].numpy()
    fn, base, scale, n = hc.start(l, True)
    m = (s.reshape(len(s), -1) @ fn.reshape(8, 12288).T) / np.sqrt((s.astype(np.float64) ** 2).mean((1, 2)) + 1e-5)[:, None]
    sg = lambda z: 1 / (1 + np.exp(-z))
    pre, post = sg(m[:, :4] * scale[0] + base[:4]) + 1e-6, 2 * sg(m[:, 4:] * scale[1] + base[4:]) + 1e-6
    x = np.einsum("pi,pih->ph", pre, s)
    x = x / np.sqrt((x**2).mean(1, keepdims=True) + 1e-5) * n
    return s, post.astype(np.float32), x.astype(np.float32)  # Decode.put copies bits


def turn(k, first, theta=1e4, step=1):
    """[n, 64] rotated by the angles of positions first, first + step, .."""
    a = (first + step * np.arange(len(k)))[:, None] * theta ** (-np.arange(0, 64, 2) / 64)
    e, o = k[:, ::2], k[:, 1::2]
    return np.stack([e * np.cos(a) - o * np.sin(a), o * np.cos(a) + e * np.sin(a)], -1).reshape(len(k), 64)


def sparse_keys(ck, l, x):
    """a sparse layer's latents, rotated keys, token keys and pooled keys of positions 0.. from its inputs"""
    w = lambda n: ck.raw(f"model.layers.{l}.self_attn." + n).float().numpy()
    c = "compressed_indexer."
    rms = lambda y, n: y / np.sqrt((y.astype(np.float64) ** 2).mean(-1, keepdims=True) + 1e-5) * w(n)
    x = x.astype(np.float32)
    y = x @ w("kv_a_proj_with_mqa.weight").T
    tk = rms(x @ w(c + "token_key_projection.weight").T, c + "token_key_norm.weight")
    t = tk[: len(tk) // 4 * 4].reshape(-1, 4, 128)
    e = t @ w(c + "key_gate_projection.weight").T + w(c + "intra_group_ape")
    e = np.exp(e - e.max(1, keepdims=True))
    k = rms((t @ w(c + "key_value_projection.weight").T * e / e.sum(1, keepdims=True)).sum(1), c + "key_norm.weight")
    return rms(y[:, :512], "kv_a_layernorm.weight"), turn(y[:, 512:].astype(np.float64), 0, 1e7), tk, np.concatenate([k[:, :64], turn(k[:, 64:], 0, 1e7, 4)], 1)


def keys(ck, l, x, first):
    """latents [positions, 512] and rotated keys [positions, 64] of an SWA layer from its inputs"""
    w = lambda n: ck.raw(f"model.layers.{l}.self_attn." + n).float().numpy()
    y = x.astype(np.float32) @ w("kv_a_proj_with_mqa.weight").T
    lat, k = y[:, :512], y[:, 512:].astype(np.float64)
    inv = np.arange(first, first + len(x))[:, None] * 1e4 ** (-np.arange(0, 64, 2) / 64)
    e, o = k[:, ::2], k[:, 1::2]
    rot = np.stack([e * np.cos(inv) - o * np.sin(inv), o * np.cos(inv) + e * np.sin(inv)], -1).reshape(len(x), 64)
    return lat / np.sqrt((lat.astype(np.float64) ** 2).mean(1, keepdims=True) + 1e-5) * w("kv_a_layernorm.weight"), rot


def streams(d, got):
    """[chip, 4, 3072]"""
    v = np.zeros((4, 4, 3072), np.float32)
    for k, c in enumerate(d.r.own):
        for j in range(2):
            x = got[:, d.ix[c]].copy().view(np.float32)[:, (M.V + j * 4096) // 4 :][:, :1024]
            v[:, :, 64 * k + 32 * j :][:, :, :32] = x.reshape(4, 2, 2, 16, 16).transpose(0, 1, 3, 2, 4).reshape(4, 32, 32)[:, :4]
    return v


def layers(a, b, tok, reps, prefix=False):
    """whole layers a..b chained from the golden input of a, against the golden input of layer b + 1; `reps` passes for the time"""
    global ok
    g, ck = Golden("reason"), Checkpoint()
    hc = D.Hc(ck)
    s, post, x = (v[0] for v in attn_inputs(g, hc, a, slice(tok, tok + 1)))
    s1 = g.resid_in(b + 1)[tok].numpy()
    items = D.half_layers(range(a, b + 1))
    assert all(k in (D.SWA, D.MOE, D.DSA) for k, _ in items)
    first = max(0, tok - 1023)
    past = {l: keys(ck, l, attn_inputs(g, hc, l, slice(first, tok + 1))[2], first) for k, l in items if k == D.SWA}
    sparse = {l: sparse_keys(ck, l, attn_inputs(g, hc, l, slice(0, tok + 1))[2]) for k, l in items if k == D.DSA}
    if 5 in sparse:
        e = [np.linalg.norm(v[: tok // 4] - g.stage(5, n)[: len(v)][: tok // 4].numpy()) / np.linalg.norm(v[: tok // 4]) for v, n in zip(sparse[5], ("latent", "k_rot", "index_token_keys", "index_group_keys"))]
        print("RES host latents and keys of layer 5 against the golden stage:", " ".join(f"{v:.1e}" for v in e))
        ok &= max(e) < 1e-4
    if a == 2:
        e = [np.linalg.norm(v - g.stage(2, n)[first : tok + 1].numpy()) / np.linalg.norm(v) for v, n in zip(past[2], ("latent", "k_rot"))]
        print(f"RES host latents and keys of layer 2 against the golden stage: {e[0]:.1e} {e[1]:.1e}")
        ok &= max(e) < 1e-4
    with mesh("FABRIC_1D_RING") as m:
        d = D.Decode(m, ck, items, bail=30_000_000)
        r = d.r
        for k, c in enumerate(r.own):
            for j in range(2):
                d.put([c], M.V + j * 4096, D.tile(s[:, 64 * k + 32 * j : 64 * k + 32 * j + 32]))
        d.put(D.GRID, M.X, D.bf16(x))
        d.put(D.GRID, M.S_X, np.array([1], np.uint32))
        d.put(D.GRID, M.HDR, np.array([tok], np.uint32))
        inv = [t ** (-np.arange(0, 64, 2) / 64) * tok for t in (1e4, 1e7)]
        d.put(D.GRID, M.ROPE, np.concatenate([f(v).repeat(2) for v in inv for f in (np.cos, np.sin)]).astype(np.float32))
        for i in range(4):
            d.put([r.root], M.T + 4 * D.word_of(96 + i), post[i : i + 1])
        if sparse:
            d.write_table(0, 0, np.random.default_rng(0).permutation(np.arange(1, d.pool_blocks))[: tok // 256 + 1])
        for l, (lat, kr, tk, key) in sparse.items():
            d.fill_pool(l, 0, lat[:-1], kr[:-1], key[: tok // 4], tk[tok // 4 * 4 : tok])
        for l, (lat, kr) in past.items():
            d.fill_ring(l, 0, first, lat[:-1], kr[:-1])
        if prefix:  # where does a chain go wrong: 1, 2, .. items from the same start
            for n in range(1, len(items) + 1):
                d.upload()
                d.run(n)
                got = d.read()
                stuck(d, got)
                l = items[n - 1][1]
                want = g.resid_in(l + 1)[tok].numpy() if n % 2 == 0 else g.stage(l, "resid_mid")[tok].numpy() if l == 2 else None
                v = streams(d, got)
                if want is None:
                    print(f"RES after {n} items: no reference, norm {np.linalg.norm(v[0]):.3e} (layer input {np.linalg.norm(g.resid_in(l)[tok].numpy()):.3e})")
                else:
                    rep(f"streams after {n} items", v, want, 0.1)
        d.upload()
        d.run()
        got = d.read()
        stuck(d, got)
        ring = ttnn.to_torch(ttnn.get_device_tensors(d.ring)[0]).numpy().reshape(max(len(past), 1), 32, -1).astype(np.int64).astype(np.uint32)
        d.upload()
        n = reps * len(items)
        d.run(n)
        tm = d.read()
        stuck(d, tm)
    f = lambda c, off, n, dt=np.float32: got[:, d.ix[c]].copy().view(dt)[:, off // np.dtype(dt).itemsize :][:, :n]
    for i, (l, (lat, kr)) in enumerate(past.items()):  # the row each layer wrote for this token, from its page
        page = ring[i, tok % 1024 // 32].copy().view(np.uint16).reshape(20, 2, 2, 16, 16).transpose(1, 3, 0, 2, 4).reshape(32, 640)
        row = (page[tok % 32].astype(np.uint32) << 16).view(np.float32)
        rep(f"layer {l}: latent written", np.repeat(row[None, :512], 4, 0), lat[-1], 0.1)
    v = np.zeros((4, 4, 3072), np.float32)
    for k, c in enumerate(r.own):
        for j in range(2):
            v[:, :, 64 * k + 32 * j :][:, :, :32] = f(c, M.V + j * 4096, 1024).reshape(4, 2, 2, 16, 16).transpose(0, 1, 3, 2, 4).reshape(4, 32, 32)[:, :4]
    rep(f"streams after layer {b}", v, s1, 0.1)
    xs = got[:, :, M.X // 4 : M.X // 4 + 1536]
    same = bool((xs == xs[:1, :1]).all())
    ok &= same
    print("RES next input identical on all cores and chips:", same)
    S = lambda cs, who, it, k: tm[:, [d.ix[c] for c in cs], (M.STAMPS + who * 256 + (it % 4) * 64) // 4 + k].astype(np.int64)
    t = (S([r.root], 0, n - 1, 7)[:, 0] - S(r.W, 2, n - 4, 0).min(1)) / 1350
    print(f"RES the last two layers of {reps} passes: {np.round(t / 2, 2)} us per layer (attention + MoE)")
    for it in (n - 4, n - 2):
        z = S(r.W, 2, it, 0).min(1)
        us = lambda cs, who, k: np.round((S(cs, who, it, k).max(1) - z) / 1350, 2).tolist()
        print(f"RES attention of layer {items[it % len(items)][1]}, us after its input: window read {us(r.k, 0, 0)}, gate done {us(r.W, 2, 3)}, o here {us(r.W, 2, 4)}, item {np.round((S(r.W, 2, it + 1, 0).min(1) - z) / 1350, 2).tolist()}")
    print("RES last attention item")
    times(d, tm, n - 1, D.SWA)
    print("RES last MoE item")
    times(d, tm, n, D.MOE)
    print("RES", "PASS" if ok else "FAIL")
    sys.exit(not ok)


def sparse_inputs(d, g, l, tok, slot=3):
    """a sparse layer's pool before token `tok`, blocks at random places; returns the attention over the latents [32, 512], fp64,
    with the groups the fp32 reference chose, and the row and (last token of a group) key that must be appended"""
    st = lambda n: g.stage(l, n)
    lat, kr, key, own = st("latent")[: tok + 1].numpy(), st("k_rot")[: tok + 1].numpy(), st("index_group_keys")[: tok // 4 + 1].numpy(), tok // 4
    d.write_table(slot, 0, np.random.default_rng(l).permutation(np.arange(1, d.pool_blocks))[: tok // 256 + 1])
    d.fill_pool(l, slot, lat[:-1], kr[:-1], key[:own], st("index_token_keys")[own * 4 : tok].numpy())
    sel = st("index_selected")[tok].numpy()
    groups = np.r_[np.arange(own) if own <= 511 else np.sort(sel[sel >= 0]), own]
    t = (groups[:, None] * 4 + np.arange(4)).reshape(-1)
    t = t[t <= tok]
    w = lambda n: d.hc.w(f"model.layers.{l}.self_attn." + n).astype(np.float64)
    q = st("q")[tok].numpy().astype(np.float64)
    qv = np.einsum("hk,hkl->hl", q[:, :192], w("kv_b_proj.weight").reshape(32, 448, 512)[:, :192])
    p = np.exp((qv @ lat[t].T + q[:, 192:] @ kr[t].T) / 16)
    return p @ lat[t] / (p.sum(1, keepdims=True) + np.exp(w("learnable_sink_param").reshape(-1, 1))), (lat[-1], kr[-1]), key[own], groups


def sparse_check(d, g, l, tok, got, ol, row, key, groups, pool, st, slot=3):
    global ok
    r, S = d.r, D.S
    own, c = tok // 4, tok // 4 % 4
    f = lambda c, off, n, dt=np.float32: got[:, d.ix[c]].copy().view(dt)[:, off // np.dtype(dt).itemsize :][:, :n]
    h = lambda c, off, n: (f(c, off, n, np.uint16).astype(np.uint32) << 16).view(np.float32)
    four = lambda a: np.repeat(np.asarray(a).reshape(1, -1), 4, 0)
    parts = lambda off, n, fn=h: np.stack([fn(x, off, n) for x in r.W], 1).reshape(4, 8, 4, n)
    rep("q (normed)", h(r.W[0], M.Q, 1024), st("q_a_norm"), 1e-2)
    q = st("q")
    rep("q plain", four(parts(M.QP, 192)[:, :, 0]), q[:, :192], 1e-2)
    rep("q rope", four(parts(M.OQR, 64)[:, :, 3]), q[:, 192:], 1e-2)
    # the groups each chip attended to
    inv, ids = {int(b): i for i, b in enumerate(d.table[slot, : tok // 256 + 1])}, []
    for i in range(4):
        n = got[i, d.ix[r.d[0]], (S.DBLK + S.HDR2) // 4]
        x = got[i, d.ix[r.d[0]], (S.DBLK + S.LST) // 4 :][:n]
        ids += [(inv.get(int(v) >> 4, -9999) * 16 + (int(v) & 15)) * 4 + i for v in x]
    swapped = len(set(groups.tolist()) - set(ids))
    print(f"RES groups attended to: {len(ids)}, of the reference's {len(groups)} missing: {swapped}")
    ok &= len(ids) == len(groups) and len(set(ids)) == len(ids) and swapped <= 6
    o = np.stack([h(r.W[4 * b], M.OL, 512) for b in range(8)], 1)
    i = [i for i in range(512) if i % 32 < 30]  # two of 32 hold marks again
    rep("attention over the latents", four(o[..., i]), ol[:, i], 1e-2)
    e = np.linalg.norm(o.reshape(32, 512)[:, i] - ol[:, i], axis=1) / np.linalg.norm(ol[:, i], axis=1)
    print(f"RES   per head: median {np.median(e):.1e} max {e.max():.1e}")
    rep("gated heads", four(parts(M.AO, 64)), st("attn_heads") * st("attn_gate"), 1e-2)
    rep("o_proj", four(np.stack([f(x, M.OOP, 3072) for x in r.W]).astype(np.float64).sum((0, 1))), st("o_proj"), 1e-2)
    b, j = int(d.table[slot, tok // 256]), own // 4 % 16
    page = pool[0][c].reshape(d.pool_blocks, 16, -1)[b, j].copy().view(np.uint16).reshape(36, 4, 16)[:, tok % 4].reshape(-1)
    v = (page.astype(np.uint32) << 16).view(np.float32)
    rep("latent written", four(v[:512]), row[0], 1e-2)
    rep("k_rot written", four(v[512:]), row[1], 1e-2)
    same = [int((pool[0][i] != d.pool_h[0][i]).any(-1).sum()) for i in range(4)] == [int(i == c) for i in range(4)]
    n = [int((pool[1][i] != d.pool_h[1][i]).any(-1).sum()) for i in range(4)]
    same &= n == [int(i == c and tok % 4 == 3) for i in range(4)]
    print("RES only the token's own pages changed:", same)
    ok &= same
    if tok % 4 == 3:
        a = pool[1][c][b].copy().view(np.uint8).reshape(4, 544)
        m, ex = a[:, 32:].reshape(4, 2, 16, 16)[:, :, j], a[:, :32].reshape(4, 2, 16)[:, :, j]
        rep("pooled key written", four(np.where(m >> 7, -1.0, 1.0) * (m & 127) * np.exp2(ex.astype(np.float64) - 133)[..., None]), key, 2e-2)
    else:
        a = pool[2][c].reshape(16, 4, 64)[slot, tok % 4].copy().view(np.uint16)
        rep("token key kept", four((a.astype(np.uint32) << 16).view(np.float32)), g.stage(l, "index_token_keys")[tok].numpy(), 2e-2)


def main(l, what, tok, chain):
    global ok
    g, ck = Golden(os.environ.get("DEC_TEXT", "reason")), Checkpoint()
    st = lambda n: g.stage(l, n)[tok].numpy()
    hc = D.Hc(ck)
    kind = {"attn": D.DSA if l in D.L.DSA else D.SWA, "mlp": D.DENSE if l == 0 else D.MOE, "eng": D.ENG, "start": D.START}[what]
    if what == "mlp":
        s, x, post = st("resid_mid"), st("ffn_in"), st("ffn_hc_post_w")
        s1, nxt = g.resid_in(l + 1)[tok].numpy(), hc.start(l + 1, True)
    elif what in ("eng", "start"):
        s, x, post = g.resid_in(l)[tok].numpy(), st("attn_in"), st("attn_hc_post_w")
        s1, nxt = s + (st("engram_add") if what == "eng" else 0), hc.start(l, True)
    else:
        s, x, post = g.resid_in(l)[tok].numpy(), st("attn_in"), st("attn_hc_post_w")
        if l in (1, 11, 21, 31):
            s = s + st("engram_add")
        s1, nxt = st("resid_mid"), hc.start(l, False)
    with mesh("FABRIC_1D_RING") as m:
        t0 = time.time()
        d = D.Decode(m, ck, [(kind, l)], bail=30_000_000)
        r = d.r
        for k, c in enumerate(r.own):
            for j in range(2):
                d.put([c], M.V + j * 4096, D.tile(s[:, 64 * k + 32 * j : 64 * k + 32 * j + 32]))
        d.put(D.GRID, M.X, D.bf16(x))
        d.put(D.GRID, M.S_X, np.array([int(kind != D.START)], np.uint32))
        d.put([r.root], M.TOK, np.array([int(g.tokens[tok])], np.uint32))
        if kind == D.ENG:
            d.put([r.root], M.EVR, np.array([1000], np.uint32))
            d.put([r.root], M.EVR + 64, D.bf16(st("engram_vec")))
        for i in range(4):
            d.put([r.root], M.T + 4 * D.word_of(96 + i), post[i : i + 1])
        if kind == D.SWA:
            ol, qv = latents_out(g, ck, l, tok)
            d.put(D.GRID, M.HDR, np.array([tok], np.uint32))
            a = max(0, tok - 1023)
            lat, kr = (g.stage(l, n)[a : tok + 1].numpy() for n in ("latent", "k_rot"))
            fill = lambda: d.fill_ring(l, 0, a, lat[:-1], kr[:-1])
            fill()
            inv = 1e4 ** (-np.arange(0, 64, 2) / 64) * tok
            d.put(D.GRID, M.ROPE, np.concatenate([np.cos(inv).repeat(2), np.sin(inv).repeat(2)]).astype(np.float32))
        if kind == D.DSA:
            sparse = sparse_inputs(d, g, l, tok)
            d.put(D.GRID, M.HDR, np.array([tok, 0, 3], np.uint32))
            a = [tok * t ** (-np.arange(0, 64, 2) / 64) for t in (1e4, 1e7)]
            d.put(D.GRID, M.ROPE, np.concatenate([f(x).repeat(2) for x in a for f in (np.cos, np.sin)]).astype(np.float32))
        d.upload()
        print(f"RES set up in {time.time() - t0:.1f} s")
        d.run(1)
        got = d.read()
        stuck(d, got)
        if kind == D.SWA:
            ring = np.stack([ttnn.to_torch(x).numpy().reshape(32, -1).astype(np.int64).astype(np.uint32) for x in ttnn.get_device_tensors(d.ring)])
        if kind == D.DSA:
            pool = [np.stack([ttnn.to_torch(x).numpy()[0, 0].astype(np.int64).astype(np.uint32) for x in ttnn.get_device_tensors(t)]) for t in d.pool[:3]]
        d.upload()
        d.run(chain)
        tm = d.read()
        stuck(d, tm)
    f = lambda c, off, n, dt=np.float32: got[:, d.ix[c]].copy().view(dt)[:, off // np.dtype(dt).itemsize :][:, :n]
    h = lambda c, off, n: (f(c, off, n, np.uint16).astype(np.uint32) << 16).view(np.float32)
    parts = lambda cs, off, n: np.stack([f(c, off, n) for c in cs], 1).astype(np.float64)  # [chip, core, n]
    if kind == D.MOE:
        w0 = r.W[0]
        qm = lambda n, shape: matrix(l, n, shape).astype(np.float64)
        rep("latent (moe_in)", h(w0, M.MX, 1536), st("moe_in"), 2e-2)
        rep("  on the bfp8 weights", h(w0, M.MX, 1536), qm("pre", (1536, 3072)) @ x, 4e-3)
        ids = f(w0, M.ID, 16, np.uint16)
        want = dict(zip(st("top_ids").tolist(), st("top_w").tolist()))
        same = [set(i.tolist()) == set(want) for i in ids]
        print("RES experts chosen as the reference:", same)
        if all(same):
            rep("routing weights", f(w0, M.ID + 32, 16), [want[i] for i in ids[0].tolist()], 5e-3)
        ex = parts(r.W, M.OEX, 1536).sum((0, 1))
        rep("moe_sum (bfp4 experts)", np.repeat(ex[None], 4, 0), st("moe_sum"), 0.2)
        rep("moe_sum as used", np.repeat(h(w0, M.MS, 384).reshape(1, -1), 4, 0), ex, 5e-3)
        sd = parts(r.W, M.OSD, 768).reshape(4, 8, 4, 768).sum((0, 1)).reshape(-1)
        rep("shared expert", np.repeat(sd[None], 4, 0), st("shared_out"), 3e-2)
        q = {}
        for n, shape in (("shared_gu", (3072, 3072)), ("shared_down", (3072, 1536))):
            q[n] = qm(n, shape) @ (x if n == "shared_gu" else q["y"])
            if n == "shared_gu":
                gate, up = q[n][:1536], q[n][1536:]
                q["y"] = gate / (1 + np.exp(-gate)) * up
        rep("  on the bfp8 weights", np.repeat(sd[None], 4, 0), q["shared_down"], 4e-3)
        up = parts(r.W, M.OPO, 96).sum(0).reshape(-1)
        rep("moe_up", np.repeat(up[None], 4, 0), st("moe_up"), 0.2)
    if kind == D.SWA:
        pair = lambda a: a.reshape(64, 2, -1)  # chips x cores -> heads x parts
        core = lambda off, n, fn=f: np.stack([fn(c, off, n) for c in r.W], 1).reshape(128, -1)
        rep("q (normed)", h(r.W[0], M.Q, 1024), st("q_a_norm"), 1e-2)
        kva = parts(r.W, M.OKV, 576).sum(1)
        rep("  kv_a, rope part", kva[:, 512:], st("k_rot_pre"), 1e-2)
        four = lambda a: np.repeat(np.asarray(a).reshape(1, -1), 4, 0)
        q = st("q")
        rep("q plain", four(core(M.QP, 192, h)[::2]), q[:, :192], 1e-2)
        rep("q rope", four((core(M.OQR, 64, h) + core(M.OQR + 128, 64, h))[1::2]), q[:, 192:], 1e-2)
        rep("q . K^T", four(core(M.OQV, 256, h)), qv, 1e-2)
        row = h(r.lat, M.LTOK, 640)
        rep("latent of the token", row[:, :512], lat[-1], 1e-2)
        rep("k_rot of the token", row[:, 512:576] + row[:, 576:640], kr[-1], 1e-2)
        o = core(M.OL, 512, h)
        print("RES both W cores of a head got the same latents:", bool((o[::2] == o[1::2])[:, [i for i in range(512) if i % 32 < 30]].all()))
        x = o[::2].copy()
        x[:, 30::32], x[:, 31::32] = ol[:, 30::32], ol[:, 31::32]  # these two of 32 hold the marks again
        rep("attention over the latents", four(x), ol, 1e-2)
        e = np.linalg.norm(x - ol, axis=1) / np.linalg.norm(ol, axis=1)
        print(f"RES   per head: median {np.median(e):.1e} max {e.max():.1e}")
        want = d.ring_h[0].copy()
        page = np.stack([D.ring_pages(np.where(np.arange(1024)[:, None] == tok % 1024, row_u16, want)) for row_u16 in f(r.lat, M.LTOK, 640, np.uint16)])
        same = bool((page == ring).all())
        ok &= same
        print("RES ring in DRAM = before + the new row, bit for bit:", same)
        rep("gated heads", four(core(M.AO, 128, h)), st("attn_heads") * st("attn_gate"), 1e-2)
        rep("o_proj", four(parts(r.W, M.OOP, 3072).sum((0, 1))), st("o_proj"), 1e-2)
    if kind == D.DSA:
        sparse_check(d, g, l, tok, got, *sparse, pool, st)
    if kind == D.ENG:
        e = parts(r.W, M.OEG, 480).reshape(4, 5, 3072).sum(0)  # without the biases
        w = lambda n: ck.raw(f"model.layers.{l}.engram_layer." + n).float().numpy().astype(np.float64)
        for i, n in enumerate([f"key_projs.{i}" for i in range(4)] + ["value_proj"]):
            rep(n, np.repeat(e[i][None], 4, 0), w(n + ".weight") @ st("engram_vec"), 2e-2)
    if kind == D.DENSE:
        rep("mlp out", np.repeat(parts(r.W, M.OOP, 3072).sum((0, 1))[None], 4, 0), st("mlp_out") if "mlp_out" in g.stage_names(0) else st("ffn_out"), 2e-2)
    v = np.zeros((4, 4, 3072), np.float32)
    for k, c in enumerate(r.own):
        for j in range(2):
            v[:, :, 64 * k + 32 * j :][:, :, :32] = f(c, M.V + j * 4096, 1024).reshape(4, 2, 2, 16, 16).transpose(0, 1, 3, 2, 4).reshape(4, 32, 32)[:, :4]
    lim = 0.05 if kind == D.MOE else 1e-2
    rep("streams after", v, s1, lim)
    xs = got[:, :, M.X // 4 : M.X // 4 + 1536]
    same = (xs == xs[:1, :1]).all()
    ok_x = bool(same)
    print("RES next input identical on all cores and chips:", ok_x)
    _, want = hc_ref(s1, nxt)
    rep("next input", h(r.W[0], M.X, 3072), want, 2 * lim)
    times(d, tm, chain, kind)
    print("RES", "PASS" if ok and ok_x else "FAIL")
    sys.exit(not (ok and ok_x))


def times(d, tm, chain, kind):
    r = d.r
    S = lambda cs, who, it, k: tm[:, [d.ix[c] for c in cs], (M.STAMPS + who * 256 + (it % 4) * 64) // 4 + k].astype(np.int64)
    it = chain - 1
    z = S(r.W, 2, it, 0).min(1)
    if chain > 1:
        z1 = S(r.W, 2, it - 1, 0).min(1)
        print(f"RES time per item (chained): {np.round((z - z1) / 1350, 2)} us")
    rows = {
        D.MOE: [("W: gate|up of shared sent", r.W, 2, 1), ("W io: latent, router sent", r.W, 1, 0), ("lane: latent, scores out", r.lanes, 1, 0), ("root: latent sent", [r.root], 0, 0), ("topk: scores here", [r.topk], 0, 0),
                ("topk: chosen", [r.topk], 0, 1), ("topk: weights sent", [r.topk], 0, 2), ("root: ids sent", [r.root], 0, 1), ("reader: ids here", r.W, 0, 0), ("W: shared expert done", r.W, 2, 2),
                ("W: first expert starts", r.W, 2, 3), ("W: experts done", r.W, 2, 4), ("owner: experts' sums here", r.own[:24], 0, 1), ("lane: sum out", r.lanes, 1, 1), ("root: sum sent", [r.root], 0, 2),
                ("W: sum here", r.W, 2, 5), ("W: up done", r.W, 2, 6)],
        D.SWA: [("root: q sent", [r.root], 0, 0), ("W: q here", r.W, 2, 2), ("lat: kv_a here", [r.lat], 0, 0), ("lat: token row sent", [r.lat], 0, 1), ("K: window read", r.k, 0, 0), ("K: token in window", r.k, 0, 1),
                ("W: scores' input done", r.W, 2, 1), ("W io: scores' input sent", r.W, 1, 1), ("K: q tile here", r.k, 0, 4), ("K: scores issued", r.k, 0, 11), ("K: o packed", r.k, 0, 8), ("K: o sent", r.k, 0, 3),
                ("W: gate done", r.W, 2, 3), ("W: latents here", r.W, 2, 4), ("W: o_proj done", r.W, 2, 5)],
        D.DSA: [("root: q sent", [r.root], 0, 0), ("W: q here", r.W, 2, 2), ("W io: index query sent", r.W, 1, 0), ("W: latent query done", r.W, 2, 1), ("W io: latent query sent", r.W, 1, 1), ("W: gate done", r.W, 2, 3),
                ("W: sums here", r.W, 2, 4), ("W: o_proj done", r.W, 2, 5)],
    }.get(kind, [])
    rows += [("owner: sums here", r.own, 0, 3), ("owner: chip sum sent", r.own, 0, 4), ("owner: chips' sums here", r.own, 0, 5), ("owner: products done", r.own, 0, 6), ("root: all arrived", [r.root], 0, 3),
             ("root: summed", [r.root], 0, 4), ("root: scalars", [r.root], 0, 5), ("root: scalars sent", [r.root], 0, 6), ("owner: input sent", r.own, 0, 8), ("root: input sent", [r.root], 0, 7)]
    print("RES us after the item's input reached the first W core, last core of each chip (chip 0: first, median, last)")
    for n, cs, who, k in rows:
        v = (S(cs, who, it, k) - z[:, None]) / 1350
        print(f"RES   {n:28s} {np.round(v.max(1), 2)}   ({v[0].min():.2f}, {np.median(v[0]):.2f}, {v[0].max():.2f})")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[1] == "head":
        head(int(a[2]) if len(a) > 2 else 1000)
    if a[1] == "layers":  # 2-4 layers [token] [passes]
        layers(*map(int, a[0].split("-")), int(a[2]) if len(a) > 2 else 1000, int(a[3]) if len(a) > 3 else 3, "prefix" in a)
    main(int(a[0]), a[1], int(a[2]) if len(a) > 2 else 1000, int(a[3]) if len(a) > 3 else 8)
