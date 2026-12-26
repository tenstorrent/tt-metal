"""Items of the 16-user decode program against the fp32 goldens, all 4 chips.

  python tests/test_dec16.py 5 attn 5 mixed4k  the text of 4096 tokens: from position 2048 on a sparse layer has to select
  python tests/test_dec16.py 2 mlp|attn [chain]    0 mlp    1 eng    0 start    42 head    2 layers 4 [passes]
Per item: (a) 16 users at 16 positions of a golden text; (b) user 0 of (a) again in row 7 between 15 other users; (c) the same user
alone in row 0, the unused rows full of NaN. The user's results must be the same bit for bit. Then `chain` items for time."""
import os, sys, time
import numpy as np, torch, ttnn
from models.autoports.tencent_hy4_1_flash.ref.goldens import Golden
from models.autoports.tencent_hy4_1_flash.ref.hy_ref import Checkpoint
from models.autoports.tencent_hy4_1_flash.tests.test_dec import attn_inputs, gumbel, hc_ref, keys, latents_out
from models.autoports.tencent_hy4_1_flash.tests.test_spec_item import format_share
from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh
from models.autoports.tencent_hy4_1_flash.tt.decode import program as one
from models.autoports.tencent_hy4_1_flash.tt.decode16 import program as D
from models.autoports.tencent_hy4_1_flash.tt.decode16.program import M, U, faces, unfaces

ok = True


def check(name, good, text="", of=None):
    """of: how many things were compared; a comparison of nothing fails"""
    global ok
    if of is not None and not of:
        good, text = False, "nothing compared " + text
    ok &= bool(good)
    print(f"RES {name}: {'ok' if good else 'BAD'} {text}")


def rep(name, a, b, lim):
    """[..., 16 users, n] against [16, n]: the largest relative error of a user, per chip if there is a chip axis"""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    a = a.reshape(-1, *b.shape)
    e = np.linalg.norm(a - b, axis=2) / np.linalg.norm(b, axis=1)
    good = bool(np.isfinite(a).all() and (e < lim).all())
    check(name, good, f"worst user per chip {' '.join(f'{v:.1e}' for v in e.max(1))}, median {np.median(e):.1e}, limit {lim:.0e}")


class Read:
    """views of the L1 image read back"""

    def __init__(self, d):
        self.d, self.mem = d, d.read()
        k = d.stuck(self.mem)
        if k:
            by = {}
            for ch, role, who, sem, want, had in k:
                by.setdefault((role.rstrip("0123456789"), who, sem), []).append((ch, role, want, had))
            check("waits", False, f"{len(k)} gave up")
            for key, v in sorted(by.items(), key=lambda i: -len(i[1])):
                print(f"RES STUCK {' '.join(key)}: {len(v)} cores, (chip, core, wanted, had) {v[:4]}")

    def raw(self, core, off, n, dt=np.uint32):
        return self.mem[:, self.d.ix[core]].copy().view(dt)[:, off // np.dtype(dt).itemsize :][:, :n]

    def f32(self, core, off, cols):
        return unfaces(self.raw(core, off, 16 * cols, np.float32), cols)

    def b16(self, core, off, cols):
        return unfaces((self.raw(core, off, 16 * cols, np.uint16).astype(np.uint32) << 16).view(np.float32), cols)

    def parts(self, cores, off, cols):
        return np.stack([self.f32(c, off, cols) for c in cores], 1).astype(np.float64)  # [chip, core, user, cols]

    def x(self):
        return self.b16(self.d.r.W[0], M.X, 3072)

    def v(self):
        """[chip, user, stream, 3072]"""
        out = np.zeros((4, 16, 4, 3072), np.float32)
        for o, c in enumerate(self.d.r.own):
            for j in range(3):
                t = self.raw(c, M.V + 2 * j * 4096, 2048, np.float32).reshape(4, 2, 2, 2, 16, 16).transpose(0, 1, 2, 4, 3, 5).reshape(4, 16, 4, 32)
                out[..., 96 * o + 32 * j :][..., :32] = t
        return out


def put_state(d, s, x, post, pos):
    """streams [16, 4, 3072], layer input [16, 3072], the weights with which the item's output is added back [16, 4]"""
    r = d.r
    for o, c in enumerate(r.own):
        for j in range(3):
            t = np.ascontiguousarray(s[..., 96 * o + 32 * j :][..., :32], np.float32).reshape(2, 32, 32)
            t = np.concatenate([faces(a) for a in t])
            d.put([c], M.V + 2 * j * 4096, t)
            d.put([c], M.VR + 2 * j * 4096, t.view(np.uint32) + np.uint32(0x1000))
    d.put(D.GRID, M.X, faces(D.bf16(x)))
    for u, c in enumerate(r.user):
        for i in range(4):
            d.put([c], M.UT + 4 * one.word_of(96 + i), post[u, i : i + 1].astype(np.float32))
    d.put(D.GRID, M.HDR + 4 * M.H_POS, np.asarray(pos, np.int32))


def rope(pos):
    """[4, 16, 64]: cos, sin at 1e4, at 1e7"""
    return np.stack([np.stack([f(p * th ** (-np.arange(0, 64, 2) / 64)).repeat(2) for p in pos]) for th in (1e4, 1e7) for f in (np.cos, np.sin)])


class Sparse:
    """a sparse layer's latents, keys and page tables of 16 users in the one-user program's layout (d_map.h). Blocks at random places, a slot
    of its own for every user; all that no user owns holds large numbers"""

    def __init__(self, g, l, toks):
        st = lambda n: g.stage(l, n).numpy()
        self.l, self.toks = l, toks
        self.lat, self.kr, self.gk, self.tk = st("latent"), st("k_rot"), st("index_group_keys"), st("index_token_keys")
        self.sel, self.q = st("index_selected")[toks], st("q")[toks].astype(np.float64)
        self.iq, self.hw = (st(n)[toks].astype(np.float64) for n in ("index_q", "index_head_w"))
        self.rows = np.concatenate([D.bf16(self.lat), D.bf16(self.kr)], 1)

    def fill(self, d, t, act):
        rng, S, P = np.random.default_rng(int(t[0])), D.S, d.pool_blocks
        self.slot, free = rng.permutation(16), rng.permutation(np.arange(1, P))
        lat, key, tk = self.h = [np.full((4, x.shape[2], x.shape[3]), 0x43164316, np.uint32) for x in d.pool[:3]]
        for u in np.flatnonzero(act):
            n, own, nb = int(t[u]), int(t[u]) // 4, int(t[u]) // 256 + 1
            b, free = free[:nb], free[nb:]
            d.table[self.slot[u], :nb] = b
            a = np.full((nb * 256, 576), 0x4316, np.uint16)
            a[:n] = self.rows[:n]
            k = np.full((nb * 64, 128), 150.0, np.float32)
            k[:own] = self.gk[:own]
            a, k = a.reshape(nb, 16, 4, 4, 36, 16), k.reshape(nb, 16, 4, 128)  # block, group in block, chip, token, piece
            for c in range(4):
                lat[c].reshape(P, 16, -1)[b] = np.ascontiguousarray(a[:, :, c].transpose(0, 1, 3, 2, 4)).reshape(nb, 16, -1).view(np.uint32)
                key[c][b] = np.ascontiguousarray(one.key_pages(k[:, :, c])).view(np.uint32)
            if n % 4:
                tk[:, self.slot[u]].reshape(4, 4, 64)[:, : n % 4] = np.ascontiguousarray(D.bf16(self.tk[4 * own : n])).view(np.uint32)
        d._to_all(d.table, d.pool[3])
        for a, x in zip(self.h, d.pool):
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.from_numpy(a.view(np.int32))[:, None], dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ShardTensorToMesh(d.m, dim=0)), x)

    def after(self, d, t, act):
        """the pool: every active user's new row and key, nothing else changed"""
        got = [np.stack([ttnn.to_torch(x).numpy()[0, 0].astype(np.int64).astype(np.uint32) for x in ttnn.get_device_tensors(p)]) for p in d.pool[:3]]
        f = lambda a: (a.astype(np.uint32) << 16).view(np.float32)
        users, rows, tks, want, gks, gwant = np.flatnonzero(act), [], [], [], [], []
        for u in users:
            n = int(t[u])
            own, c, j = n // 4, n // 4 % 4, n // 16 % 16
            b = int(d.table[self.slot[u], n // 256])
            a, w = (x[c].reshape(d.pool_blocks, 16, -1)[b, j].view(np.uint16).reshape(36, 4, 16) for x in (got[0], self.h[0]))
            rows.append(f(a[:, n % 4].reshape(-1)))
            w[:, n % 4] = a[:, n % 4]
            a, w = (x[c, self.slot[u]].view(np.uint16).reshape(4, 128) for x in (got[2], self.h[2]))
            tks.append(f(a[n % 4]))
            w[n % 4] = a[n % 4]
            want.append(self.tk[n])
            if n % 4 == 3:
                a, w = (x[c, b].view(np.uint8).reshape(4, 544) for x in (got[1], self.h[1]))
                m, ex = a[:, 32:].reshape(4, 2, 16, 16)[:, :, j], a[:, :32].reshape(4, 2, 16)[:, :, j]
                gks.append((np.where(m >> 7, -1.0, 1.0) * (m & 127) * np.exp2(ex.astype(np.float64) - 133)[..., None]).reshape(-1))
                gwant.append(self.gk[own])
                w[:, 32:].reshape(4, 2, 16, 16)[:, :, j] = m
                w[:, :32].reshape(4, 2, 16)[:, :, j] = ex
        rows = np.stack(rows)
        rep("latents written", rows[:, :512], self.lat[t[users]], 1e-2)
        rep("rotated keys written", rows[:, 512:], self.kr[t[users]], 1e-2)
        rep("token keys written", np.stack(tks), np.stack(want), 2e-2)
        if gks:
            rep(f"pooled keys written ({len(gks)} users)", np.stack(gks), np.stack(gwant), 2e-2)
        bad = [int((a != b).sum()) for a, b in zip(got, self.h)]
        check("pool in DRAM: the new rows and keys and nothing else", not any(bad), f"{bad} words differ")

    def chosen(self, tab, core, n, raw):
        """the groups the user of this core attended to at position n, from the core's lists on the four chips and the user's page table; and how they differ from the reference's:
        [(group, its score in the reference - the last chosen one's)]"""
        out, inv = [], {int(b): k for k, b in enumerate(tab[: n // 256 + 1])}
        for c, (h, G) in enumerate(zip(*(raw(core, M.VUK + at, k) for at, k in ((D.V.HDR2, 1), (D.V.LST, 512))))):
            out += [(inv[int(y) >> 4] * 16 + (int(y) & 15)) * 4 + c for y in G[: h[0]]]
        own, i, off = n // 4, int(np.flatnonzero(self.toks == n)[0]), []
        assert len(set(out)) == len(out) and own in out
        if own > 511:
            s = (np.maximum(self.iq[i].reshape(16, 128) @ self.gk[:own].T.astype(np.float64), 0) * self.hw[i].reshape(-1, 1)).sum(0)
            cut = np.sort(s)[-511]
            off = [(g, float(s[g] - cut)) for g in sorted(set(out) ^ {int(x) for x in self.sel[i] if x >= 0} ^ {own})]
        return np.array(sorted(out)), off

    def o(self, d, t, parts=False, own_q=None, own_groups=None, own_row=None):
        """[16, 32 heads, 512]: attention over the latents with the groups the fp32 reference chose, fp64. own_q [32, 576]: the device's query,
        then also over the latents as the pool holds them (bf16); own_groups, own_row [576]: over the groups the device chose and the new
        token's row as it wrote it"""
        w = lambda n: d.hc.w(f"model.layers.{self.l}.self_attn." + n).astype(np.float64)
        kv, sink, out = w("kv_b_proj.weight").reshape(32, 448, 512)[:, :192], np.exp(w("learnable_sink_param").reshape(-1, 1)), []
        for n in t:
            i, own = int(np.flatnonzero(self.toks == n)[0]), int(n) // 4
            gr = np.r_[np.arange(own) if own <= 511 else self.sel[i][self.sel[i] >= 0], own] if own_groups is None else own_groups
            p = (gr[:, None] * 4 + np.arange(4)).reshape(-1)
            p = p[p <= n]
            q = self.q[i]
            qv = np.einsum("hk,hkl->hl", q[:, :192], kv)
            if own_q is not None:
                a = (self.rows[p].astype(np.uint32) << 16).view(np.float32).astype(np.float64)
                if own_row is not None:
                    assert p[-1] == n
                    a[-1] = own_row
                z = np.exp(own_q.astype(np.float64) @ a.T / 16)
                return z @ a[:, :512], z.sum(1)
            z = np.exp((qv @ self.lat[p].T + q[:, 192:] @ self.kr[p].T) / 16)
            if parts:  # of the only user: query on the latents, rotary query, sums, their divisor without the sink
                return qv, q[:, 192:], z @ self.lat[p], z.sum(1)
            out.append(z @ self.lat[p] / (z.sum(1, keepdims=True) + sink))
        return np.stack(out)


def main(l, what, chain, big=None, text="reason"):
    g, ck = Golden(text), Checkpoint()
    kind = {"attn": D.DSA if l in D.L.DSA else D.SWA, "mlp": D.DENSE if l == 0 else D.MOE, "eng": D.ENG, "start": D.START}[what]
    toks = np.random.default_rng(16).permutation(len(g.tokens) - 600)[:31] + 600
    A, B = toks[:16], np.r_[toks[16:23], toks[0], toks[23:31]]
    sets = [("16 users", A, 0, np.ones(16, bool)), ("row 7 of 16", B, 7, np.ones(16, bool)), ("alone", A, 0, np.arange(16) == 0)]
    st = lambda n, t: g.stage(l, n).numpy()[t]
    resid, hc = g.resid_in(l).numpy(), D.Hc(ck)
    nxt = hc.start(l + 1, True) if what == "mlp" else hc.start(l, what != "attn")

    def golden(t):
        if what == "mlp":
            return st("resid_mid", t), st("ffn_in", t), st("ffn_hc_post_w", t), g.resid_in(l + 1).numpy()[t]
        s = resid[t]
        if what == "eng":
            return s, st("attn_in", t), st("attn_hc_post_w", t), s + st("engram_add", t)
        if what == "attn":
            s = s + st("engram_add", t) if l in D.L.ENGRAM else s
            return s, st("attn_in", t), st("attn_hc_post_w", t), st("resid_mid", t)
        return s, st("attn_in", t), st("attn_hc_post_w", t), s

    def setup(d, t, act):
        s, x, post, _ = [np.array(a) for a in golden(t)]
        for a in (s, x):
            a[~act] = np.nan
        put_state(d, s, x, post, np.where(act, t, -1))
        d.put(D.GRID, M.S_X, np.array([int(kind != D.START)], np.uint32))
        if kind == D.START:
            d.reload(g.tokens[t], np.where(act, t, -1), 5)
        if kind == D.ENG:
            v = D.bf16(st("engram_vec", t))
            v[~act] = 0x7FC0
            d.put([d.r.hub], M.EVR, np.array([1000], np.uint32))
            d.put([d.r.hub], M.EVR + 64, faces(v))  # as the host's loop writes them for 16 users
        if kind == D.DSA:
            d.put(D.GRID, M.ROPE, np.concatenate([faces(a) for a in rope(t).astype(np.float32)]))
            sp.fill(d, t, act)
            d.put(D.GRID, M.HDR + 4 * M.H_SLOT, sp.slot.astype(np.uint32))
            tables.append(np.stack([d.table[s] for s in sp.slot]))
        if kind == D.SWA:
            d.put(D.GRID, M.ROPE, np.concatenate([faces(a) for a in rope(t).astype(np.float32)]))
            # every user's ring in a slot of its own; the rest of it, and the rings of unused rows, hold large garbage
            sl = np.random.default_rng(int(t[0])).permutation(16)
            d.put(D.GRID, M.HDR + 4 * M.H_SLOT, sl.astype(np.uint32))
            d.ring_h = np.full((16, 1024, 640), 0x4316, np.uint16)
            for u in range(16):
                a = max(0, t[u] - 1023)
                if act[u]:
                    d.ring_h[sl[u], np.arange(a, t[u]) % 1024] = np.concatenate([D.bf16(lat[a : t[u]]), one.hi_lo(kr[a : t[u]])], 1)
            d.write_rings()
            d.slot_of = sl

    lat, kr = (g.stage(l, n).numpy() for n in ("latent", "k_rot")) if kind == D.SWA else (None, None)
    sp = Sparse(g, l, toks) if kind == D.DSA else None
    OL = {t: latents_out(g, ck, l, t) for t in toks} if kind == D.SWA else {}
    tables = []  # sparse items: every user's page table, per run
    with mesh("FABRIC_1D_RING") as m:
        t0 = time.time()
        d = D.Decode16(m, ck, [(kind, l)], bail=30_000_000, big=big, pool_blocks=1 + max(int((t // 256 + 1).sum()) for _, t, _, _ in sets))
        print(f"RES set up in {time.time() - t0:.1f} s")
        got = []
        for name, t, row, act in sets:
            setup(d, t, act)
            d.upload()
            d.run(1)
            got.append(Read(d))
            if kind == D.SWA:
                rings_after(d, got[-1], t, act)
            if kind == D.DSA and ok:
                sp.after(d, t, act)
            print(f"RES ran {name} at {time.time() - t0:.1f} s")
            if not ok:
                break
        if ok:
            setup(d, A, np.ones(16, bool))
            d.upload()
            d.run(chain)
            tm = Read(d)
    _, x, _, s1 = golden(A)
    if kind == D.DSA and os.environ.get("HY41_DUMP"):  # what the user cores held after the first two runs, for a look on the host
        np.savez(os.environ["HY41_DUMP"], t=[A, B], mem=np.stack([np.stack([r.raw(c, 0, M.UUN_END // 4) for c in d.r.user], 1) for r in got[:2]]), table=tables)
    compare(d, got[0], g, ck, l, kind, A, x, s1, nxt, st, OL, sp)
    if kind == D.MOE:
        for (name, t, _, _), r in list(zip(sets, got))[:2]:
            router(d, r, t, g, ck, l, name)
    if kind == D.DSA:
        for (name, t, _, _), r, tab in list(zip(sets, got, tables))[:2]:
            own_inputs(d, r, t, sp, tab, name)
    bits = lambda r, row: (r.v()[:, row].view(np.uint32), r.x()[:, row].view(np.uint32))
    ref = bits(got[0], 0)
    for (name, _, row, _), r in list(zip(sets, got))[1:]:
        b = bits(r, row)
        check(f"same user, {name}: streams and next input bit for bit", all((p == q).all() for p, q in zip(ref, b)), f"{sum(int((p != q).sum()) for p, q in zip(ref, b))} values differ", of=min(q.size for q in b))
    if len(got) == 3 and ok:
        times(d, tm, chain, kind)
    print("RES", "PASS" if ok else "FAIL")
    sys.exit(not ok)


def rings_after(d, r, t, act):
    """the rings in DRAM: the new row of every active user, nothing else changed; the row against the reference"""
    want = d.ring_h.copy()
    rows = np.stack([r.raw(c, M.KTOK, 640, np.uint16) for c in d.r.k], 1)
    check("token rows the same on all chips", (rows[:, act] == rows[:1, act]).all(), of=rows[:, act].size)
    for u in np.flatnonzero(act):
        want[d.slot_of[u], t[u] % 1024] = rows[0, u]
    want = np.concatenate([one.ring_pages(x) for x in want])
    bad = [int((ttnn.to_torch(x).numpy().reshape(512, -1).view(np.uint32) != want).sum()) for x in ttnn.get_device_tensors(d.ring)]
    check("rings in DRAM: the new rows and nothing else", not any(bad), f"{bad} words differ")


def own_inputs(d, r, t, sp, tab, name):
    """a sparse layer's sums and divisors against fp64 on what the device had: its query, the groups it chose and the new token's row as it wrote it. (The
    reference's groups and row are not what it attended over: past 2048 the two choose a few groups differently, near the cut.) What is left is the
    kernels' arithmetic. tab: every user's page table in this run"""
    tile = lambda a: a.reshape(-1, 2, 2, 16, 16).transpose(0, 1, 3, 2, 4).reshape(-1, 32, 32)
    f16 = lambda a: (a.astype(np.uint32) << 16).view(np.float32)
    num, den, mine, off = np.zeros((16, 32, 512)), np.zeros((16, 32)), [], []
    for u, core in enumerate(d.r.user):
        for c in range(4):
            num[u] += np.concatenate(list(tile(r.raw(core, M.UOS, 16 * 1024, np.float32)[c])), 1)
            den[u] += tile(r.raw(core, M.UOS + 16 * 4096, 1024, np.float32)[c])[0][:, 0]
        q = np.concatenate(list(tile(f16(r.raw(core, M.UQT, 18 * 1024, np.uint16)[0]))), 1)
        groups, x = sp.chosen(tab[u], core, int(t[u]), r.raw)
        off.append(x)
        mine.append(sp.o(d, t[u : u + 1], own_q=q, own_groups=groups, own_row=f16(r.raw(core, M.UTOK, 576, np.uint16)[0])))
    far = max((abs(g) for x in off for _, g in x), default=0)
    print(f"RES   {name}: groups chosen that the reference does not choose, per user: {[len(x) // 2 for x in off]}, the farthest {far:.3f} from the cut in the reference's scores")
    want, wd = np.stack([x[0] for x in mine]), np.stack([x[1] for x in mine])
    rep(f"divisors, from the device's query, groups and row, per head, {name}", den.reshape(-1, 1), wd.reshape(-1, 1), 1e-2)
    rep(f"sums, from the device's query, groups and row, per head, {name}", num.reshape(-1, 512), want.reshape(-1, 512), 1e-2)


def router(d, r, t, g, ck, l, name):
    """information: the scores (sigmoid + bias) of the experts from 192 on as the user cores had them against fp32 (the item's last multicast, the experts' sum, lies
    over the first 12 rows of 16 when the item is over; the choice is made long before), and every user whose 16 experts are not the reference's: the
    gap between its 16th and 17th score in fp32, and how far the device's scores of the experts that changed are off"""
    bias = ck.raw(f"model.layers.{l}.mlp.gate.e_score_correction_bias").float().numpy().astype(np.float64)
    ref = 1 / (1 + np.exp(-g.stage(l, "router_logits").numpy()[t].astype(np.float64))) + bias
    raw = np.stack([r.raw(c, M.SCORES, 8192, np.float32) for c in d.r.user], 1)  # [chip, core, 16 faces.. of 16 users]: user u's row in every face
    dev = np.stack([raw[0, u].reshape(32, 16, 16)[:, u].reshape(-1) for u in range(16)]).astype(np.float64)
    ids, want = np.stack([r.raw(c, M.TIDS, 16, np.uint16)[0] for c in d.r.user]), g.stage(l, "top_ids").numpy()[t]
    e, order = abs(dev - ref)[:, 192:], np.sort(ref, 1)[:, ::-1]
    near = e[abs(ref - order[:, 15:16])[:, 192:] < 0.02]  # those that can matter
    same = [set(a.tolist()) == set(b.tolist()) for a, b in zip(ids, want)]
    off = lambda u, i: f"{i} (fp32 {ref[u, i]:.6f}, " + (f"off {dev[u, i] - ref[u, i]:+.2e})" if i >= 192 else "not to be read any more)")
    print(f"RES   router, {name}: {sum(same)} of 16 users as fp32; scores off by: median {np.median(e):.2e}, max {e.max():.2e}, rms {np.sqrt((e**2).mean()):.3e}; within 0.02 of the 16th: median {np.median(near):.2e}, max {near.max():.2e}, "
          f"rms {np.sqrt((near**2).mean()):.3e}; gap of 16th and 17th: median {np.median(order[:, 15] - order[:, 16]):.2e}, least {(order[:, 15] - order[:, 16]).min():.2e}")
    for u in range(16):
        if not same[u]:
            a, b = sorted(set(want[u].tolist()) - set(ids[u].tolist())), sorted(set(ids[u].tolist()) - set(want[u].tolist()))
            print(f"RES     user {u} at {t[u]}: gap {order[u, 15] - order[u, 16]:.2e}; left out " + ", ".join(off(u, i) for i in a) + "; taken "
                  + ", ".join(off(u, i) for i in b))
    if os.environ.get("HY41_DUMP"):
        np.savez(f"{os.environ['HY41_DUMP']}_{name.split()[0]}.npz", t=t, dev=dev, ref=ref, ids=ids, want=want)


def compare(d, r, g, ck, l, kind, t, x, s1, nxt, st, OL, sp=None):
    W = d.r.W
    if kind == D.DSA:
        h = lambda off, n: np.stack([r.b16(c, off, n) for c in W], 1)  # [chip, core, user, n]
        flat = lambda a: a.transpose(2, 0, 1, 3).reshape(16, -1)
        q = st("q", t)
        rep("q (normed)", r.b16(W[0], M.Q, 1024), st("q_a_norm", t), 1e-2)
        rep("q plain", flat(h(M.QP, 192)[:, ::4]), q[:, :, :192].reshape(16, -1), 1e-2)
        rep("q rope", flat(h(M.OQR, 64)[:, 3::4]), q[:, :, 192:].reshape(16, -1), 1e-2)
        users = d.r.user
        row = lambda off, n, u, ty=np.uint16: r.raw(users[u], off, n, ty)[0]
        f16 = lambda a: (a.astype(np.uint32) << 16).view(np.float32)
        lat = np.stack([f16(row(M.UTOK, 576, u)) for u in range(16)])
        rep("token's latent", lat[:, :512], sp.lat[t], 1e-2)
        rep("token's rotary part", lat[:, 512:], sp.kr[t], 1e-2)
        ref = [sp.o(d, t[u : u + 1], parts=True) for u in range(16)]
        tile = lambda a: a.reshape(-1, 2, 2, 16, 16).transpose(0, 1, 3, 2, 4).reshape(-1, 32, 32)
        q18 = np.stack([np.concatenate(list(tile(f16(row(M.UQT, 18 * 1024, u)))), 1) for u in range(16)])
        rep("query on the latents, all chips", q18[:, :, :512].reshape(16, -1), np.stack([x[0] for x in ref]).reshape(16, -1), 1e-2)
        rep("rotary query, all chips", q18[:, :, 512:].reshape(16, -1), np.stack([x[1] for x in ref]).reshape(16, -1), 1e-2)
        own = t // 4
        for u in range(16):
            got = [r.raw(users[u], M.VUK + D.V.HDR2, 2)[c].tolist() for c in range(4)]
            if u in (0, 7):
                print(f"RES   user {u} at {t[u]}: groups, tokens by chip", got)
            check(f"user {u}: number of tokens", sum(x[1] for x in got) == (min(own[u], 511) * 4 + t[u] % 4 + 1), str(got)) if sum(x[1] for x in got) != min(own[u], 511) * 4 + t[u] % 4 + 1 else None
        num, den = np.zeros((16, 32, 512)), np.zeros((16, 32))
        for u in range(16):
            for c in range(4):
                num[u] += np.concatenate(list(tile(r.raw(users[u], M.UOS, 16 * 1024, np.float32)[c])), 1)
                den[u] += tile(r.raw(users[u], M.UOS + 16 * 4096, 1024, np.float32)[c])[0][:, 0]
        rep("sums over all chips, per head", num.reshape(-1, 512), np.stack([x[2] for x in ref]).reshape(-1, 512), 1e-2)
        # score / 16 is 6 on average and up to 19: rounding the inputs to bf16 alone moves the divisors by up to 1.1e-2 (o, their quotient, by
        # 3e-3), so the first check can fail by the formats alone. The kernel's own error is the second: against fp64 on the inputs it had
        e = np.linalg.norm(den - np.stack([x[3] for x in ref]), axis=1) / np.linalg.norm(np.stack([x[3] for x in ref]), axis=1)
        print(f"RES   divisors against the reference (inputs' rounding included): worst {e.max():.1e}, median {np.median(e):.1e}")
        rep("divisors", den, np.stack([x[3] for x in ref]), 1e-2)
        mine = [sp.o(d, t[u : u + 1], own_q=q18[u]) for u in range(16)]
        rep("divisors, from the device's query", den, np.stack([x[1] for x in mine]), 1e-2)
        rep("sums, from the device's query", num.reshape(16, -1), np.stack([x[0] for x in mine]).reshape(16, -1), 1e-2)
        rep("sums, from the device's query, per head", num.reshape(-1, 512), np.stack([x[0] for x in mine]).reshape(-1, 512), 1e-2)
        alone = np.array([format_share(ck, g, l, int(n))[0] for n in t])
        print(f"RES   the formats alone, fp64 otherwise, worst head at these positions: query on the latents {alone[:, 0].max():.1e}, sums {alone[:, 1].max():.1e} (row {alone[:, 1].argmax()}). Information, not a limit")
        ol = h(M.OL, 512)
        check("the four W cores of a head hold the same o", (ol == ol[:, ::4].repeat(4, 1)).all())
        rep("o over the latents", flat(ol[:, ::4]), sp.o(d, t).reshape(16, -1), 1e-2)
        rep("gated heads", flat(h(M.AO, 64)), (st("attn_heads", t) * st("attn_gate", t)).reshape(16, -1), 1e-2)
        rep("o_proj", r.parts(W, M.OOP, 3072).sum((0, 1)), st("o_proj", t), 1e-2)
    if kind == D.MOE:
        rep("latent (moe_in)", r.b16(W[0], M.MX, 1536), st("moe_in", t), 5e-3)
        ids = np.stack([r.raw(c, M.TIDS, 16, np.uint16) for c in d.r.user], 1)
        w = np.stack([r.raw(c, M.TIDS + 32, 16, np.float32) for c in d.r.user], 1)
        want, ww = st("top_ids", t), st("top_w", t)
        same = [set(ids[0, u].tolist()) == set(want[u].tolist()) for u in range(16)]
        check("ids the same on all chips", (ids == ids[:1]).all() and (w == w[:1]).all())
        check("experts chosen as the reference", sum(same) >= 15, f"{sum(same)} of 16 users; {len(np.unique(ids[0]))} distinct experts")
        dense = lambda i, v: np.stack([np.bincount(a, b, 512) for a, b in zip(i.astype(np.int64), v)])
        rep("routing weights", np.stack([dense(ids[0], w[0])[same]]), dense(want, ww)[same], 5e-3)
        big = d.big(l)
        part = r.parts(W, M.OEX, 1536)
        ex = part.sum((0, 1))
        grid = big / 1.5 * 2.0**-23
        check("experts' partial sums are multiples of the grid, far below its range", abs(part).max() < big / 12 and (part / grid == np.rint(part / grid)).all(), f"largest {abs(part).max():.3f} of {big / 3:.2f}; mean of sum - reference {(ex - st('moe_sum', t)).mean() / grid:.1f} grid steps, the reference's rms {np.sqrt((ex**2).mean()) / grid:.0f}")
        rep("moe_sum (bfp4 experts)", ex, st("moe_sum", t), 0.25)
        ms = np.concatenate([r.b16(W[0], M.MS, 384)[c] for c in range(4)], 1)
        rep("moe_sum as used", ms, ex, 5e-3)
        sd = r.parts(W, M.OSD, 768).reshape(4, 8, 4, 16, 768).sum((0, 1)).transpose(1, 0, 2).reshape(16, 3072)
        rep("shared expert", sd, st("shared_out", t), 1e-2)
        up = r.parts(W, M.OPO, 96).sum(0).transpose(1, 0, 2).reshape(16, 3072)
        rep("moe_up", up, st("moe_up", t), 0.25)
    if kind == D.SWA:
        rows = np.stack([(r.raw(c, M.KTOK, 640, np.uint16).astype(np.uint32) << 16).view(np.float32) for c in d.r.k], 1).astype(np.float64)
        rep("token's latent", rows[..., :512], st("latent", t), 1e-2)
        rep("token's rotated key", rows[..., 512:576] + rows[..., 576:], st("k_rot", t), 1e-2)
        ol = np.stack([r.b16(c, M.OL, 512) for c in W], 1)  # [chip, core, user, 512]
        check("both W cores of a head hold the same o", (ol[:, ::2] == ol[:, 1::2]).all())
        rep("o of the K cores", ol[:, ::2].transpose(2, 0, 1, 3).reshape(16, -1), np.stack([OL[i][0] for i in t]).reshape(16, -1), 1e-2)
        ao = np.stack([r.b16(c, M.AO, 128) for c in W], 1)  # [chip, core, user, 128]
        rep("gated heads", ao.transpose(2, 0, 1, 3).reshape(16, -1), (st("attn_heads", t) * st("attn_gate", t)).reshape(16, -1), 1e-2)
        # the query goes round without its 1 / rms, which the K cores multiply in
        fac = np.stack([r.raw(c, M.KTOK + M.KTOKEN, 1, np.float32)[:, 0] for c in d.r.k], 1)
        check("query's factors the same on all chips", (fac == fac[:1]).all())
        fac = fac[0].astype(np.float64)[:, None] * 16 * np.log(2)
        qv = np.stack([r.b16(c, M.OQV, 256) for c in W], 1).transpose(2, 0, 1, 3).reshape(16, -1)
        rep("q . K^T", qv * fac, np.stack([OL[i][1] for i in t]).reshape(16, -1), 1e-2)
        kva = r.parts(W, M.OKV, 576).sum(1)
        rep("kv_a, rope part", kva[..., 512:], st("k_rot_pre", t), 1e-2)
        qr = np.stack([r.b16(c, M.OQR, 64).astype(np.float64) + r.b16(c, M.OQR + 2048, 64) for c in W[1::2]], 1).transpose(2, 0, 1, 3).reshape(16, -1)
        rep("q rope", qr * fac, st("q", t)[:, :, 192:].reshape(16, -1), 1e-2)
        rep("o_proj", r.parts(W, M.OOP, 3072).sum((0, 1)), st("o_proj", t), 1e-2)
    if kind == D.DENSE:
        rep("mlp out", r.parts(W, M.OOP, 3072).sum((0, 1)), st("mlp_out" if "mlp_out" in g.stage_names(0) else "ffn_out", t), 2e-2)
    if kind == D.ENG:
        e = r.parts(W, M.OEG, 480).sum(0).transpose(1, 0, 2).reshape(16, 5, 3072)  # without the biases
        w = lambda n: ck.raw(f"model.layers.{l}.engram_layer." + n).float().numpy().astype(np.float64)
        for i, n in enumerate([f"key_projs.{i}" for i in range(4)] + ["value_proj"]):
            rep(n, e[:, i], st("engram_vec", t).astype(np.float64) @ w(n + ".weight").T, 2e-2)
    if kind == D.START:
        got = np.stack([r.raw(W[0], M.ROPE + 4096 * k, 1024, np.float32).reshape(4, 4, 16, 16).transpose(0, 2, 1, 3).reshape(4, 16, 64) for k in range(4)], 1)
        check("rotary values", abs(got - rope(t)).max() < 2e-6, f"max error {abs(got - rope(t)).max():.1e}")
    lim = 0.05 if kind == D.MOE else 5e-3
    rep("streams after", r.v().reshape(4, 16, -1), s1.reshape(16, -1), lim)
    xs = r.mem[:, :, M.X // 4 : (M.X + 96 * 1024) // 4]
    check("next input identical on all cores and chips", (xs == xs[:1, :1]).all())
    rep("next input", r.x(), np.stack([hc_ref(s, nxt)[1] for s in s1]), 2 * lim)


def times(d, r, chain, kind):
    """stages of item number chain - 1"""
    tm, c = r.mem, d.r
    S = lambda cs, who, it, k: tm[:, [d.ix[x] for x in cs], (M.STAMPS + who * 256 + (it % 4) * 64) // 4 + k].astype(np.int64)
    it = chain - 1
    if kind != D.START and chain > 1:
        z = S(c.W, 2, it, 0).min(1)
        n = min(3, chain - 1)
        z1 = S(c.W, 2, it - n, 0).min(1)
        print(f"RES time per item (chained, last {n}): {np.round((z - z1) / 1350 / n, 2)} us")
        if kind == D.MOE:
            u = int(r.raw(c.W[0], M.UNI + 128, 1)[0, 0])
            print(f"RES last item: {u} distinct experts; DRAM at 512 GB/s: {u * 1.944 + 13:.0f} us")
    else:
        z = S([c.hub], 0, it, 6).min(1)
    rows = {
        D.MOE: [("W: gate|up of shared sent", c.W, 2, 1), ("W io: latents sent", c.W, 1, 0), ("owner: latents summed, sent", c.own[:16], 0, 0), ("lane: latents out", c.lanes, 0, 0), ("hub: latents, scores here", [c.hub], 0, 8), ("hub: sent", [c.hub], 0, 0), ("user: scores here", c.user, 0, 0), ("user: chosen", c.user, 0, 1),
                ("hub: set sent", [c.hub], 0, 1), ("user: weights sent", c.user, 0, 2), ("hub: weights sent", [c.hub], 0, 5), ("reader: set here", c.W, 0, 0), ("reader: list ready", c.W, 0, 2), ("W: shared expert done", c.W, 2, 2), ("W: first expert starts", c.W, 2, 3),
                ("W: experts done", c.W, 2, 4), ("owner: experts' sums here", c.own[:24], 0, 1), ("lane: sums out", c.lanes, 0, 1), ("hub: sum sent", [c.hub], 0, 2), ("W: up done", c.W, 2, 6)],
        D.SWA: [("hub: q sent", [c.hub], 0, 0), ("W: scores' input done", c.W, 2, 1), ("owner: kv_a summed, sent", c.own[:18], 0, 0), ("user: kv_a here", c.user, 0, 0), ("user: token row sent", c.user, 0, 1), ("K: window read", c.k, 1, 0), ("K: token row here", c.k, 1, 1), ("W io: query sent", c.W, 1, 1), ("K: query here", c.k, 0, 0), ("K: first o packed", c.k, 0, 2), ("K: o sent", c.k, 0, 3), ("W: gate done", c.W, 2, 3), ("W: latents here", c.W, 2, 4), ("W: o_proj done", c.W, 2, 5)],
    }.get(kind, [])
    if kind == D.DSA:
        rows = [("hub: q sent", [c.hub], 0, 0), ("user: token's parts here", c.user, 0, 5), ("user: index query out", c.user, 0, 6), ("W: query on latents done", c.W, 2, 1), ("W io: query sent", c.W, 1, 1), ("user: own query here", c.user, 0, 7), ("user: all chips' query", c.user, 0, 8), ("W: gate done", c.W, 2, 3), ("user: list complete", c.user, 1, 0),
                ("user: latents read, A", c.user, 0, 9), ("user: latents read, B", c.user, 1, 1), ("user: parts sent", c.user, 0, 10), ("lane: all packets out", c.lanes, 0, 0), ("user: chips' parts here", c.user, 0, 11), ("user: o sent, A", c.user, 0, 12), ("user: o sent, B", c.user, 1, 3), ("W: o in place", c.W, 2, 4), ("W: o_proj done", c.W, 2, 5)]
    rows += [("owner: sums here", c.own, 0, 3), ("owner: chip sum sent", c.own, 0, 4), ("lane: output out", c.lanes, 0, 2), ("owner: chips' sums here", c.own, 0, 5), ("owner: products done", c.own, 0, 6), ("user: all arrived", c.user, 0, 3),
             ("user: scalars sent", c.user, 0, 4), ("hub: scalars here", [c.hub], 0, 3), ("owner: scalars here", c.own, 0, 7), ("owner: input sent", c.own, 0, 8), ("hub: input here", [c.hub], 0, 4), ("hub: input sent", [c.hub], 0, 7)]
    if kind == D.DSA:
        f = lambda cs, who, k: np.round((S(cs, who, it, k)[0] - z[0]) / 1350, 1)
        print("RES   chip 0, users: groups here", [int(r.raw(u, M.VUK + D.V.HDR2, 1)[0, 0]) for u in c.user])
        for n, who, k in (("query here (compute)", 2, 0), ("first batch read, A", 0, 13), ("first batch read, B", 1, 4), ("first batch starts", 2, 1), ("first batch done", 2, 2), ("last batch read, A", 0, 14), ("last batch read, B", 1, 5), ("last batch starts", 2, 3), ("last batch done", 2, 4), ("sums as bf16", 2, 5), ("division starts", 2, 6)):
            print(f"RES   {n:22s}", " ".join(f"{v:6.1f}" if 0 < v < 1000 else "     -" for v in f(c.user, who, k)))
        for n, k in (("W io: index query out", 0), ("W io: query sent", 1)):
            print(f"RES   {n:22s}", " ".join(f"{v:5.1f}" for v in f(c.W, 1, k)))
        print("RES   its NoC               ", " ".join(f"{1 - c.noc[w]:5d}" for w in c.W), "at", c.W[::4])
    print("RES us after the item's input reached the first W core, last core of each chip (chip 0: first, median, last)")
    for n, cs, who, k in rows:
        v = (S(cs, who, it, k) - z[:, None]) / 1350
        print(f"RES   {n:28s} {np.round(v.max(1), 2)}   ({v[0].min():.2f}, {np.median(v[0]):.2f}, {v[0].max():.2f})")


def head():
    """logits of golden final hidden states, greedy and sampled tokens, batch invariance of both"""
    g, ck = Golden("reason"), Checkpoint()
    toks = np.random.default_rng(16).permutation(len(g.tokens))[:16]
    x, want = g.final_hidden().numpy()[toks], g.logits()[toks]
    T = np.where(np.arange(16) % 4 == 0, 0, 0.6 + 0.05 * np.arange(16))
    sd = [(0x1234567 * (i + 1) << 20) + i for i in range(16)]
    order = np.r_[7, np.delete(np.arange(16), 7)]  # second run: other rows; third: user of row 7 alone in row 0
    with mesh("FABRIC_1D_RING") as m:
        d = D.Decode16(m, ck, [(D.HEAD, 42)], bail=30_000_000)
        out = []
        for perm, act in ((np.arange(16), np.ones(16, bool)), (order, np.ones(16, bool)), (order, np.arange(16) == 0)):
            y = np.array(x[perm])
            y[~act] = np.nan
            d.put(D.GRID, M.X, faces(D.bf16(y)))
            d.put(D.GRID, M.S_X, np.array([1], np.uint32))
            d.put(D.GRID, M.HDR + 4 * M.H_POS, np.where(act, 100, -1).astype(np.int32))
            d.put(D.GRID, M.HDR + 4 * M.H_NOISE, np.array([1], np.uint32))
            p = np.zeros((4, 16), np.uint32)
            t = T[perm]
            p[0], p[1] = np.where(t > 0, 1 / np.where(t > 0, t, 1), 1).astype(np.float32).view(np.uint32), (t > 0).astype(np.float32).view(np.uint32)
            for i, u in enumerate(perm):
                p[2, i], p[3, i] = sd[u] & 0xFFFFFFFF, sd[u] >> 32
            d.put(D.GRID, M.PARM, np.repeat(p[:, :, None], 16, 2))
            d.upload()
            d.run(1)
            r = Read(d)
            tk = r.raw(d.r.hub, M.TOK, 16)
            check("tokens the same on all chips", (tk == tk[:1]).all())
            out.append((tk[0].astype(np.int64), d.read_logits()))
    lg = out[0][1]
    rep("logits", lg, want, 1e-2)
    good, tot = 0, []
    for u in range(16):
        z = lg[u].astype(np.float64)
        if T[u] > 0:
            z = z * np.float32(1 / T[u]) + gumbel(len(z), sd[u] & 0xFFFFFFFF, sd[u] >> 32)
        o = np.argsort(-z)[:2]
        hit = out[0][0][u] == o[0] or (out[0][0][u] == o[1] and z[o[0]] - z[o[1]] < 1e-4)
        good += hit
        tot.append((int(out[0][0][u]), int(o[0]), round(z[o[0]] - z[o[1]], 3)))
    check("tokens as the host computes them", good == 16, f"{good} of 16: (device, host, margin) {tot}")
    check("other rows: the same tokens and logits", (out[1][0] == out[0][0][order]).all() and (out[1][1].view(np.uint32) == lg[order].view(np.uint32)).all())
    check("alone: the same token and logits", out[2][0][0] == out[0][0][7] and (out[2][1][0].view(np.uint32) == lg[7].view(np.uint32)).all())
    print("RES", "PASS" if ok else "FAIL")
    sys.exit(not ok)


def layers(a, b, reps):
    """whole layers a..b (sliding window + experts) from the golden streams, against the golden input of layer b + 1; the invariance of
    main() over the chain; the time per layer over `reps` passes"""
    g, ck = Golden("reason"), Checkpoint()
    hc = D.Hc(ck)
    items = D.half_layers(range(a, b + 1))
    assert all(k in (D.SWA, D.MOE) for k, _ in items)
    toks = np.random.default_rng(16).permutation(len(g.tokens) - 600)[:31] + 600
    A, B = toks[:16], np.r_[toks[16:23], toks[0], toks[23:31]]
    s, post, x = attn_inputs(g, hc, a, toks)
    at = {t: i for i, t in enumerate(toks)}
    past = {l: keys(ck, l, attn_inputs(g, hc, l, slice(0, toks.max() + 1))[2], 0) for k, l in items if k == D.SWA}
    past = {l: np.concatenate([D.bf16(v[0]), one.hi_lo(v[1])], 1) for l, v in past.items()}
    with mesh("FABRIC_1D_RING") as m:
        d = D.Decode16(m, ck, items, bail=30_000_000)

        def go(t, act, n):
            i = np.array([at[v] for v in t])
            ss, xx = np.array(s[i]), np.array(x[i])
            ss[~act] = np.nan
            xx[~act] = np.nan
            put_state(d, ss, xx, post[i], np.where(act, t, -1))
            d.put(D.GRID, M.S_X, np.array([1], np.uint32))
            d.put(D.GRID, M.ROPE, np.concatenate([faces(v) for v in rope(t).astype(np.float32)]))
            sl = np.random.default_rng(int(t[0])).permutation(16)
            d.put(D.GRID, M.HDR + 4 * M.H_SLOT, sl.astype(np.uint32))
            d.ring_h = np.full((len(past) * 16, 1024, 640), 0x4316, np.uint16)
            for j, v in enumerate(past.values()):
                for u in np.flatnonzero(act):
                    p = np.arange(max(0, t[u] - 1023), t[u])
                    d.ring_h[16 * j + sl[u], p % 1024] = v[p]
            d.write_rings()
            d.upload()
            d.run(n)
            return Read(d)

        full = np.ones(16, bool)
        got = go(A, full, len(items))
        others = [go(B, full, len(items)), go(A, np.arange(16) == 0, len(items))] if ok else []
        n = reps * len(items)
        tm = go(A, full, n) if ok else None
    rep(f"streams after layer {b}", got.v().reshape(4, 16, -1), g.resid_in(b + 1).numpy()[A].reshape(16, -1), 0.1)
    xs = got.mem[:, :, M.X // 4 : (M.X + 96 * 1024) // 4]
    check("next input identical on all cores and chips", (xs == xs[:1, :1]).all())
    bits = lambda r, row: (r.v()[:, row].view(np.uint32), r.x()[:, row].view(np.uint32))
    for name, row, r in zip(("row 7 of 16", "alone"), (7, 0), others):
        df = sum(int((p != q).sum()) for p, q in zip(bits(got, 0), bits(r, row)))
        check(f"same user, {name}: streams and next input bit for bit", df == 0, f"{df} values differ", of=got.v()[:, 0].size)
    if tm:
        S = lambda cs, who, it, k: tm.mem[:, [d.ix[c] for c in cs], (M.STAMPS + who * 256 + (it % 4) * 64) // 4 + k].astype(np.int64)
        t0 = S(d.r.W, 2, n - 4, 0).min(1)
        print(f"RES time per layer, last two of {n // 2}: {np.round((S([d.r.hub], 0, n - 1, 7)[:, 0] - t0) / 2700, 2)} us")
        for i in range(n - 4, n):
            t1 = S(d.r.W, 2, i, 0).min(1)
            end = S(d.r.W, 2, i + 1, 0).min(1) if i < n - 1 else S([d.r.hub], 0, i, 7)[:, 0]
            print(f"RES item {i} ({'experts' if i % 2 else 'attention'}): {np.round((end - t1) / 1350, 2)} us")
            if i % 2:
                print(f"RES   first expert after {np.round((S(d.r.W, 2, i, 3).min(1) - t1) / 1350, 2)}, last done {np.round((S(d.r.W, 2, i, 4).max(1) - t1) / 1350, 2)}, first W done {np.round((S(d.r.W, 2, i, 4).min(1) - t1) / 1350, 2)}")
        print("RES the last attention item")
        times(d, tm, n - 1, D.SWA)
        print("RES the last experts' item")
        times(d, tm, n, D.MOE)
    print("RES", "PASS" if ok else "FAIL")
    sys.exit(not ok)


if __name__ == "__main__":
    a = [v for v in sys.argv[1:] if v != "mixed4k"]
    if a[1] == "layers":
        layers(int(a[0]), int(a[2]), int(a[3]) if len(a) > 3 else 2)
    if a[1] == "head":
        head()
    main(int(a[0]), a[1], int(a[2]) if len(a) > 2 else 6, float(a[3]) if len(a) > 3 else None, "mixed4k" if "mixed4k" in sys.argv else "reason")
