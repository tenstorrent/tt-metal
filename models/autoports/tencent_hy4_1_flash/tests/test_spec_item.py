"""Items of the verify pass (tt/spec) against the fp32 goldens, all 4 chips, several items in one process.

  python tests/test_spec_item.py start0 dsa0 mlp0 eng1 mlp1 swa2 head

Per item: (a) 8 rows at 8 positions of a golden text, each in a slot of its own; (b) row 0 of (a) again in row 5 between 7 others; (c) the same
row alone in row 0, the unused rows full of NaN. The row's results must be the same bit for bit. (Rows of one slot: test_spec.py)
Sparse layers take the rows as they come in a pass, consecutive positions of one slot: (a) 8 rows from p - 5; (b) 8 rows from p, on what
(a) left in the pool, so that its last rows are written again; (c) p alone, the same. dsa5@2045: p, else a random one."""
import sys, time
import numpy as np, torch, ttnn
from models.autoports.tencent_hy4_1_flash.ref.goldens import Golden
from models.autoports.tencent_hy4_1_flash.ref.hy_ref import Checkpoint
from models.autoports.tencent_hy4_1_flash.tests.test_dec import attn_inputs, gumbel, hc_ref, keys, latents_out
from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh
from models.autoports.tencent_hy4_1_flash.tt.decode import program as one
from models.autoports.tencent_hy4_1_flash.tt.decode.arena import Arena
from models.autoports.tencent_hy4_1_flash.tt.spec import program as D
from models.autoports.tencent_hy4_1_flash.tt.weights.device import Weights
from models.autoports.tencent_hy4_1_flash.tt.decode.program import bf16
from models.autoports.tencent_hy4_1_flash.tt.spec.program import M, U, faces, unfaces

ok = True


def check(name, good, text=""):
    global ok
    ok &= bool(good)
    print(f"RES {name}: {'ok' if good else 'BAD'} {text}")


def rep(name, a, b, lim):
    """[..., 8 rows, n] against [8, n]: the largest relative error of a user, per chip if there is a chip axis"""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    a = a.reshape(-1, *b.shape)
    e = np.linalg.norm(a - b, axis=2) / np.linalg.norm(b, axis=1)
    good = bool(np.isfinite(a).all() and (e < lim).all())
    check(name, good, f"worst user per chip {' '.join(f'{v:.1e}' for v in e.max(1))}, median {np.median(e):.1e}, limit {lim:.1e}")


def rfaces(x):
    """[.., 8 rows, cols] -> row tiles, flat"""
    y = x.reshape(*x.shape[:-1], x.shape[-1] // 16, 16)
    return np.ascontiguousarray(np.moveaxis(y, -2, -3)).reshape(*x.shape[:-2], -1)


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
        return unfaces(self.raw(core, off, 8 * cols, np.float32), cols)

    def b16(self, core, off, cols):
        return unfaces((self.raw(core, off, 8 * cols, np.uint16).astype(np.uint32) << 16).view(np.float32), cols)

    def parts(self, cores, off, cols):
        return np.stack([self.f32(c, off, cols) for c in cores], 1).astype(np.float64)  # [chip, core, user, cols]

    def x(self):
        return self.b16(self.d.r.W[0], M.X, 3072)

    def v(self):
        """[chip, user, stream, 3072]"""
        out = np.zeros((4, 8, 4, 3072), np.float32)
        for o, c in enumerate(self.d.r.own):
            for j in range(3):
                t = self.raw(c, M.V + j * 4096, 1024, np.float32).reshape(4, 2, 2, 16, 16).transpose(0, 1, 3, 2, 4).reshape(4, 8, 4, 32)
                out[..., 96 * o + 32 * j :][..., :32] = t
        return out


def put_state(d, s, x, post, pos):
    """streams [8, 4, 3072], layer input [8, 3072], the weights with which the item's output is added back [8, 4]"""
    r = d.r
    for o, c in enumerate(r.own):
        for j in range(3):
            t = np.ascontiguousarray(s[..., 96 * o + 32 * j :][..., :32], np.float32).reshape(32, 32)
            t = faces(t)
            d.put([c], M.V + j * 4096, t)
            d.put([c], M.VR + j * 4096, t.view(np.uint32) + np.uint32(0x1000))
    d.put(D.GRID, M.X, rfaces(bf16(x)))
    for u, c in enumerate(r.user):
        for i in range(4):
            d.put([c], M.UT + 4 * one.word_of(96 + i), post[u, i : i + 1].astype(np.float32))
    d.put(D.GRID, M.HDR + 4 * M.H_POS, np.asarray(pos, np.int32))


def rope(pos):
    """[4, 8, 64]: cos, sin at 1e4, at 1e7"""
    return np.stack([np.stack([f(p * th ** (-np.arange(0, 64, 2) / 64)).repeat(2) for p in pos]) for th in (1e4, 1e7) for f in (np.cos, np.sin)])


class Sparse:
    """a sparse layer's latents, keys and page table of a slot in the one-user program's layout (d_map.h), up to the pass's first position. Blocks
    at random places; all that the slot does not own yet holds large numbers"""

    def __init__(self, g, l, toks):
        st = lambda n: g.stage(l, n).numpy()
        self.l, self.toks = l, toks
        self.lat, self.kr, self.gk, self.tk = st("latent"), st("k_rot"), st("index_group_keys"), st("index_token_keys")
        self.sel, self.q = st("index_selected")[toks], st("q")[toks].astype(np.float64)
        self.rows, self.dev = np.concatenate([bf16(self.lat), bf16(self.kr)], 1), {}

    def fill(self, d, t, act):
        rng, S, P = np.random.default_rng(int(t[0])), D.S, d.share.pool_blocks
        lat, key, tk = self.h = [np.full((4, x.shape[2], x.shape[3]), 0x43164316, np.uint32) for x in d.pool[:3]]
        assert (np.diff(t[act]) == 1).all()
        n, own, nb = int(t[0]), int(t[0]) // 4, int(self.toks[-1]) // 256 + 1  # what earlier passes left; blocks also for these ones
        self.slot = np.full(U, rng.integers(16))
        b = rng.permutation(np.arange(1, P))[:nb]
        d.share.table[self.slot[0], :nb] = b
        a = np.full((nb * 256, 576), 0x4316, np.uint16)
        a[:n] = self.rows[:n]
        k = np.full((nb * 64, 128), 150.0, np.float32)
        k[:own] = self.gk[:own]
        a, k = a.reshape(nb, 16, 4, 4, 36, 16), k.reshape(nb, 16, 4, 128)  # block, group in block, chip, token, piece
        for c in range(4):
            lat[c].reshape(P, 16, -1)[b] = np.ascontiguousarray(a[:, :, c].transpose(0, 1, 3, 2, 4)).reshape(nb, 16, -1).view(np.uint32)
            key[c][b] = np.ascontiguousarray(one.key_pages(k[:, :, c])).view(np.uint32)
        if n % 4:
            tk[:, self.slot[0]].reshape(4, 4, 64)[:, : n % 4] = np.ascontiguousarray(bf16(self.tk[4 * own : n])).view(np.uint32)
        d.share._to_all(d.share.table, d.pool[3])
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
            b = int(d.share.table[self.slot[u], n // 256])
            a, w = (x[c].reshape(d.share.pool_blocks, 16, -1)[b, j].view(np.uint16).reshape(36, 4, 16) for x in (got[0], self.h[0]))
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
        for u, x in zip(users, rows):
            self.dev.setdefault(int(t[u]), x)  # as the device wrote it first
        rows = np.stack(rows)
        rep("latents written", rows[:, :512], self.lat[t[users]], 1e-2)
        rep("rotated keys written", rows[:, 512:], self.kr[t[users]], 1e-2)
        rep("token keys written", np.stack(tks), np.stack(want), 2e-2)
        if gks:
            rep(f"pooled keys written ({len(gks)} users)", np.stack(gks), np.stack(gwant), 2e-2)
        bad = [int((a != b).sum()) for a, b in zip(got, self.h)]
        check("pool in DRAM: the new rows and keys and nothing else", not any(bad), f"{bad} words differ")

    def o(self, d, t, parts=False, own_q=None, own_rows=False):
        """[8, 32 heads, 512]: attention over the latents with the groups the fp32 reference chose, fp64. own_q [32, 576]: the device's
        query, then also over the latents as the pool holds them (bf16); own_rows: those of this pass as the device wrote them"""
        w = lambda n: d.hc.w(f"model.layers.{self.l}.self_attn." + n).astype(np.float64)
        kv, sink, out = w("kv_b_proj.weight").reshape(32, 448, 512)[:, :192], np.exp(w("learnable_sink_param").reshape(-1, 1)), []
        for n in t:
            i, own = int(np.flatnonzero(self.toks == n)[0]), int(n) // 4
            gr = np.r_[np.arange(own) if own <= 511 else self.sel[i][self.sel[i] >= 0], own]
            p = (gr[:, None] * 4 + np.arange(4)).reshape(-1)
            p = p[p <= n]
            q = self.q[i]
            qv = np.einsum("hk,hkl->hl", q[:, :192], kv)
            if own_q is not None:
                a = (self.rows[p].astype(np.uint32) << 16).view(np.float32).astype(np.float64)
                for k in np.flatnonzero(np.isin(p, list(self.dev))) if own_rows else ():
                    a[k] = self.dev[int(p[k])]
                z = np.exp(own_q.astype(np.float64) @ a.T / 16)
                return z @ a[:, :512], z.sum(1)
            z = np.exp((qv @ self.lat[p].T + q[:, 192:] @ self.kr[p].T) / 16)
            if parts:  # of the only user: query on the latents, rotary query, sums, their divisor without the sink
                return qv, q[:, 192:], z @ self.lat[p], z.sum(1)
            out.append(z @ self.lat[p] / (z.sum(1, keepdims=True) + sink))
        return np.stack(out)


def format_limits(ck, g, l, n):
    """What the formats alone do to a sparse layer's query on the latents and its sums, worst head: the reference's own numbers from the layer's input on, rounded to
    nearest as the devices hold them (input, queries, latents, keys bf16; q_a, q_b, kv_b bfp8), fp64 otherwise, against the same without rounding. The exponential
    makes of a query's 1e-2 up to 7e-2 of a head's sums, so 1e-2, taken over from other stages, was below what these formats can give. A head's rounding errors are
    random, so the limit is the largest over the 21 positions n - 40, n - 36, .. n + 40. -> (query, sums) at n, (query, sums) limits"""
    from models.autoports.tencent_hy4_1_flash.ref import hy_ref

    f16 = lambda x: (bf16(x).astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    same = lambda x: x
    w = lambda k: ck.raw(f"model.layers.{l}.self_attn." + k).float().numpy().astype(np.float64)
    c, st, err = hy_ref.load_cfg(), lambda k: g.stage(l, k).numpy(), lambda a, b: (np.linalg.norm(a - b, axis=1) / np.linalg.norm(b, axis=1)).max()

    def bfp8(x):
        y = x.reshape(len(x), -1, 16)
        q = 2.0 ** (np.floor(np.log2(np.abs(y).max(2, keepdims=True) + 1e-300)) - 6)
        return (np.clip(np.rint(y / q), -127, 127) * q).reshape(x.shape)

    qw, X, Lt, Kr, sel = w("q_a_layernorm.weight"), st("attn_in"), st("latent"), st("k_rot"), st("index_selected")
    ws = [w(k) for k in ("q_a_proj.weight", "q_b_proj.weight")] + [w("kv_b_proj.weight").reshape(32, 448, 512)[:, :192].reshape(-1, 512)]
    w8 = [bfp8(x) for x in ws]

    def head(n, t, f, ws):
        y = ws[0] @ f(X[n].astype(np.float64))
        q = f(ws[1] @ f(y * qw / np.sqrt((y * y).mean() + c.eps))).reshape(32, -1)
        r = hy_ref.apply_rope(torch.from_numpy(q[:, 192:]).float()[:, None], *hy_ref.rope_tables(torch.tensor([n]), c.rope, c.theta_dsa))[:, 0].numpy()
        v, lat = f(np.einsum("hk,hkl->hl", q[:, :192], ws[2].reshape(32, 192, 512))), f(Lt[t].astype(np.float64))
        return v, np.exp((v @ lat.T + f(r.astype(np.float64)) @ f(Kr[t].astype(np.float64)).T) / 16) @ lat

    out = {}
    for m in sorted({n, *(x for x in range(n - 40, n + 41, 4) if 0 < x < len(X))}):
        gr = np.r_[np.arange(m // 4) if m // 4 <= 511 else sel[m][sel[m] >= 0], m // 4]
        t = (gr[:, None] * 4 + np.arange(4)).reshape(-1)
        a, b = head(m, t[t <= m], f16, w8), head(m, t[t <= m], same, ws)
        out[m] = err(a[0], b[0]), err(a[1], b[1])
    return out[n], tuple(np.max(list(out.values()), 0))


def make(m, items, pool_blocks=2):
    """the pass on the state of a one-user program that runs the same items"""
    share = one.Decode(m, SHARED["ck"], items, weights=SHARED["w"], rings=16, arena=SHARED["arena"], pool_blocks=pool_blocks)
    d = D.Program(share, items, bail=30_000_000)
    d.share = share
    return d


def write_rings(d):
    x = np.concatenate([one.ring_pages(r) for r in d.ring_h])[None, None]
    h = ttnn.from_torch(torch.from_numpy(x.view(np.int32)), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(d.m))
    ttnn.copy_host_to_device_tensor(h, d.ring)


SHARED = {}


def rounded_o(ck, st, t, s0, s1):
    """layer 0: rounding o_proj's weights to bfp8, as every program holds them, alone moves its output by 1.1e-2 and the streams by up to 1.7e-2.
    The reference's o_proj and streams with these weights: what the kernels themselves add, beside the check against the reference as it is"""
    w = ck.raw("model.layers.0.self_attn.o_proj.weight").float().numpy().astype(np.float64).T
    x = w.reshape(len(w), -1, 16)
    q = 2.0 ** (np.floor(np.log2(np.abs(x).max(2, keepdims=True))) - 6)
    o = (st("attn_heads", t) * st("attn_gate", t)).reshape(len(t), -1).astype(np.float64) @ (np.clip(np.rint(x / q), -127, 127) * q).reshape(w.shape)
    n = ck.raw("model.layers.0.self_attn.post_proj_norm.weight").float().numpy().astype(np.float64)
    a = st("o_proj", t) * n
    u = ((s1 - s0).astype(np.float64) * a[:, None]).sum(2) / (a * a).sum(1)[:, None]  # what each stream takes of it
    return o, s0 + u[..., None] * (o * n)[:, None]


def item(m, g, l, what, at=None):
    global ok
    ok, ck = True, SHARED["ck"]
    kind = {"dsa": D.DSA, "swa": D.SWA, "mlp": D.DENSE if l == 0 else D.MOE, "eng": D.ENG, "start": D.START}[what]
    toks = np.random.default_rng(16).permutation(len(g.tokens) - 600)[:15] + 600
    A, B = toks[:8], np.r_[toks[8:13], toks[0], toks[13:15]]
    if what == "dsa":
        p = at or int(toks[0])
        toks = np.arange(p - 5, p + 8)
        A, B = toks[5:], toks[:8]
    sets = [("8 rows", A, 0, np.ones(8, bool)), ("row 5 of 8", B, 5, np.ones(8, bool)), ("alone", A, 0, np.arange(8) == 0)]
    if what == "dsa":
        sets = [("8 rows", B, 5, np.ones(8, bool)), ("row 0 of the next 8", A, 0, np.ones(8, bool)), ("alone", A, 0, np.arange(8) == 0)]
    st = lambda n, t: g.stage(l, n).numpy()[t]
    resid, hc = g.resid_in(l).numpy(), D.Hc(ck)
    nxt = hc.start(l + 1, True) if what == "mlp" else hc.start(l, what not in ("swa", "dsa"))

    def golden(t):
        if what == "mlp":
            return st("resid_mid", t), st("ffn_in", t), st("ffn_hc_post_w", t), g.resid_in(l + 1).numpy()[t]
        s = resid[t]
        if what == "eng":
            return s, st("attn_in", t), st("attn_hc_post_w", t), s + st("engram_add", t)
        if what in ("swa", "dsa"):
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
            v = bf16(st("engram_vec", t))
            v[~act] = 0x7FC0
            d.put([d.r.hub], M.EVR, np.array([1000], np.uint32))
            d.put([d.r.hub], M.EVR + 64, faces(np.concatenate([v, np.full_like(v, 0x7FC0)])))  # as the host's loop writes them for 16 users
        if kind == D.DSA:
            d.put(D.GRID, M.ROPE, rfaces(rope(t).astype(np.float32)))
            if t[0] == toks[0]:
                sp.fill(d, t, act)
            d.put(D.GRID, M.HDR + 4 * M.H_SLOT, sp.slot.astype(np.uint32))
        if kind == D.SWA:
            d.put(D.GRID, M.ROPE, rfaces(rope(t).astype(np.float32)))
            # every user's ring in a slot of its own; the rest of it, and the rings of unused rows, hold large garbage
            sl = np.random.default_rng(int(t[0])).permutation(16)[:U]
            d.put(D.GRID, M.HDR + 4 * M.H_SLOT, sl.astype(np.uint32))
            d.ring_h = np.full((16, 1024, 640), 0x4316, np.uint16)
            for u in range(U):
                a = max(0, t[u] - 1023)
                if act[u]:
                    d.ring_h[sl[u], np.arange(a, t[u]) % 1024] = np.concatenate([bf16(lat[a : t[u]]), one.hi_lo(kr[a : t[u]])], 1)
            write_rings(d)
            d.slot_of = sl

    lat, kr = (g.stage(l, n).numpy() for n in ("latent", "k_rot")) if kind == D.SWA else (None, None)
    sp = Sparse(g, l, toks) if kind == D.DSA else None
    OL = {t: latents_out(g, ck, l, t) for t in toks} if kind == D.SWA else {}
    t0 = time.time()
    d = make(m, [(kind, l)], 1 + max(int((t // 256 + 1).sum()) for _, t, _, _ in sets) if kind != D.DSA else 2 + int(toks[-1]) // 256 + 1)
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
        if not ok:
            break
    _, x, _, s1 = golden(sets[0][1])
    compare(d, got[0], g, ck, l, kind, sets[0][1], x, s1, nxt, st, OL, sp)
    bits = lambda r, row: (r.v()[:, row].view(np.uint32), r.x()[:, row].view(np.uint32))
    ref = bits(got[0], sets[0][2])
    for (name, _, row, _), r in list(zip(sets, got))[1:]:
        b = bits(r, row)
        check(f"same row, {name}: streams and next input bit for bit", all((p == q).all() for p, q in zip(ref, b)), f"{sum(int((p != q).sum()) for p, q in zip(ref, b))} values differ")
    print(f"RES == {what} {l}: {'PASS' if ok else 'FAIL'}, {time.time() - t0:.1f} s", flush=True)
    return ok


def rings_after(d, r, t, act):
    """the rings in DRAM: the new row of every active user, nothing else changed; the row against the reference"""
    want = d.ring_h.copy()
    rows = np.stack([r.raw(c, M.KTOKS + i * M.KTOKEN, 640, np.uint16) for i, c in enumerate(d.r.k)], 1)
    check("token rows the same on all chips", (rows[:, act] == rows[:1, act]).all())
    for u in np.flatnonzero(act):
        want[d.slot_of[u], t[u] % 1024] = rows[0, u]
    want = np.concatenate([one.ring_pages(x) for x in want])
    bad = [int((ttnn.to_torch(x).numpy().reshape(512, -1).view(np.uint32) != want).sum()) for x in ttnn.get_device_tensors(d.ring)]
    check("rings in DRAM: the new rows and nothing else", not any(bad), f"{bad} words differ")


def rel_worst(a, b):
    return (np.linalg.norm(a - b, axis=1) / np.linalg.norm(b, axis=1)).max()


def compare(d, r, g, ck, l, kind, t, x, s1, nxt, st, OL, sp=None):
    W = d.r.W
    if kind == D.DSA:
        h = lambda off, n: np.stack([r.b16(c, off, n) for c in W], 1)  # [chip, core, user, n]
        flat = lambda a: a.transpose(2, 0, 1, 3).reshape(U, -1)
        q = st("q", t)
        rep("q (normed)", r.b16(W[0], M.Q, 1024), st("q_a_norm", t), 1e-2)
        rep("q plain", flat(h(M.QP, 192)[:, ::4]), q[:, :, :192].reshape(U, -1), 1e-2)
        rep("q rope", flat(h(M.OQR, 64)[:, 3::4]), q[:, :, 192:].reshape(U, -1), 1e-2)
        # the last batch is still where the sparse kernels work: its last row's query on a K core, its sums on the lanes
        u = int(np.flatnonzero(t >= 0)[-1]) if (t >= 0).any() else 0
        S, k0, i4 = D.S, M.DBLK, u % 4
        qv, qr, num, den = sp.o(d, t[u : u + 1], parts=True)
        qat = lambda k: k0 + D.SB.fb(i4) + D.SB.FQV + (k if k < 8 else 8 if k == 16 else k + 1 if k < 16 else 17) * 2048
        tile = lambda a: a.reshape(2, 2, 16, 16).transpose(0, 2, 1, 3).reshape(32, 32)
        raw16 = lambda core, a, n: (r.raw(core, a, n, np.uint16).astype(np.uint32) << 16).view(np.float32)
        q18 = np.concatenate([tile(raw16(d.r.k[0], qat(k), 1024)[0]) for k in range(18)], 1)
        e = np.linalg.norm(q18[:, :512] - qv, axis=1) / np.linalg.norm(qv, axis=1)
        print(f"RES   last job: query on the latents by head: worst {e.max():.1e}, median {np.median(e):.1e}")
        here, (qlim, slim) = format_limits(ck, g, l, int(t[u]))
        print(f"RES   by the formats alone, worst head: query on the latents {here[0]:.1e} (positions around: up to {qlim:.1e}), sums {here[1]:.1e} (up to {slim:.1e})")
        rep("last job: query on the latents", q18[:, :512], qv, qlim)
        rep("last job: query on the latents, all heads", q18[:, :512].reshape(1, -1), qv.reshape(1, -1), 1e-2)
        rep("last job: rotary query", q18[:, 512:], qr, 1e-2)
        got = np.zeros((4, 4, 8, 512)), np.zeros((4, 4, 8))  # owner chip, chip of the part, head
        for o in range(4):
            for c in range(4):
                for w, core in enumerate(d.r.lanes):
                    a = M.LDSA + i4 * S.L_SIZE + (S.LX4O + c * S.X4 if c == o else S.LX4I + c * S.X4)
                    got[0][o, c, w * 4 : w * 4 + 4] = raw16(core, a, 2048)[o].reshape(4, 512)
                    got[1][o, c, w * 4 : w * 4 + 4] = r.raw(core, a + 4096, 64, np.float32)[o].reshape(4, 16)[:, 0]
        # the exponent (score / 16, up to 19) turns the inputs' rounding to bf16 into an error of a head's sums; the kernels' own error is that
        # against fp64 on the inputs they had, checked besides
        nd, dd = got[0].sum(1).reshape(32, 512), got[1].sum(1).reshape(1, 32)
        e = np.linalg.norm(nd - num, axis=1) / np.linalg.norm(num, axis=1)
        print(f"RES   last job: sums by head against the reference: worst {e.max():.1e}, median {np.median(e):.1e}")
        rep("last job: sums", nd, num, slim)
        rep("last job: divisors", dd, den[None], 1e-2)
        num, den = sp.o(d, t[u : u + 1], own_q=q18)
        rep("last job: sums by head, from the device's query", nd, num, 1e-2)
        rep("last job: divisors, from the device's query", dd, den[None], 1e-2)
        # what is left to the sums' own stages (exponentials, products, adding up): the tokens of this pass as the device wrote them, too
        num, den = sp.o(d, t[u : u + 1], own_q=q18, own_rows=True)
        rep("last job: sums by head, from the device's query and its rows of this pass", nd, num, 1e-2)
        print("RES   divisors, heads 0-3, by chip", got[1][0, :, :4].round(2).tolist(), "reference", den[:4].round(2).tolist())
        ol = h(M.OL, 512)
        check("the four W cores of a head hold the same o", (ol == ol[:, ::4].repeat(4, 1)).all())
        o1, oref = flat(ol[:, ::4]).reshape(U, 32, 512), sp.o(d, t)
        if rel_worst(o1.reshape(U, -1), oref.reshape(U, -1)) > 1e-2:
            sink = np.exp(d.hc.w(f"model.layers.{l}.self_attn.learnable_sink_param").reshape(-1))
            fit = lambda a, b: round(float((a @ b) / (b @ b)), 2)
            for i in (0, 1, 9):  # where does each piece of 16 values come from: the raw sums of (chip, piece), by correlation
                raw = got[0][i // 8, :, i % 8].reshape(4, 32, 16)
                raw5 = np.concatenate([raw, raw.sum(0)[None]])  # 4: all chips
                out = []
                for p in range(32):
                    x = o1[u, i, 16 * p :][:16]
                    c = (raw5 @ x) / (np.linalg.norm(raw5, axis=2) * np.linalg.norm(x) + 1e-30)
                    b = np.unravel_index(np.abs(c).argmax(), c.shape)
                    out.append((int(b[0]), int(b[1]), round(float(c[b]), 3), round(float((x @ raw5[b]) / (raw5[b] @ raw5[b])), 4)))
                print(f"RES   head {i} (1 / divisor {1 / (den[i] + sink[i]):.4f}): piece <- chip, piece, correlation, factor", out)
            for v in ():
                for i in (0, 1, 4, 9, 31):
                    print(f"RES   user {v} head {i}: device / reference by 16 values", [fit(o1[v, i, 16 * p :][:16], oref[v, i, 16 * p :][:16]) for p in range(32)])
            print("RES   divisor", den[:8].round(2).tolist(), "sink", sink[:8].round(2).tolist())
        rep("o over the latents", flat(ol[:, ::4]), sp.o(d, t).reshape(U, -1), 1e-2)
        rep("gated heads", flat(h(M.AO, 64)), (st("attn_heads", t) * st("attn_gate", t)).reshape(U, -1), 1e-2)
        rep("o_proj", r.parts(W, M.OOP, 3072).sum((0, 1)), st("o_proj", t), 1e-2)
        if l == 0:
            o2, s2 = rounded_o(ck, st, t, g.resid_in(0).numpy()[t], s1)
            rep("o_proj, reference with bfp8 weights", r.parts(W, M.OOP, 3072).sum((0, 1)), o2, 1e-2)
            rep("streams after, reference with bfp8 weights", r.v().reshape(4, U, -1), s2.reshape(U, -1), 1e-2)
    if kind == D.MOE:
        rep("latent (moe_in)", r.b16(W[0], M.MX, 1536), st("moe_in", t), 2e-2)
        ids = np.stack([r.raw(c, M.TIDS, 16, np.uint16) for c in d.r.user], 1)
        w = np.stack([r.raw(c, M.TIDS + 32, 16, np.float32) for c in d.r.user], 1)
        want, ww = st("top_ids", t), st("top_w", t)
        same = [set(ids[0, u].tolist()) == set(want[u].tolist()) for u in range(U)]
        check("ids the same on all chips", (ids == ids[:1]).all() and (w == w[:1]).all())
        check("experts chosen as the reference", sum(same) >= 7, f"{sum(same)} of 8 rows; {len(np.unique(ids[0]))} distinct experts")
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
        sd = r.parts(W, M.OSD, 768).reshape(4, 8, 4, U, 768).sum((0, 1)).transpose(1, 0, 2).reshape(U, 3072)
        rep("shared expert", sd, st("shared_out", t), 3e-2)
        up = r.parts(W, M.OPO, 96).sum(0).transpose(1, 0, 2).reshape(U, 3072)
        rep("moe_up", up, st("moe_up", t), 0.25)
    if kind == D.SWA:
        rows = np.stack([(r.raw(c, M.KTOKS + i * M.KTOKEN, 640, np.uint16).astype(np.uint32) << 16).view(np.float32) for i, c in enumerate(d.r.k)], 1).astype(np.float64)
        rep("token's latent", rows[..., :512], st("latent", t), 1e-2)
        rep("token's rotated key", rows[..., 512:576] + rows[..., 576:], st("k_rot", t), 1e-2)
        ol = np.stack([r.b16(c, M.OL, 512) for c in W], 1)  # [chip, core, user, 512]
        check("both W cores of a head hold the same o", (ol[:, ::2] == ol[:, 1::2]).all())
        rep("o of the K cores", ol[:, ::2].transpose(2, 0, 1, 3).reshape(U, -1), np.stack([OL[i][0] for i in t]).reshape(U, -1), 1e-2)
        ao = np.stack([r.b16(c, M.AO, 128) for c in W], 1)  # [chip, core, user, 128]
        rep("gated heads", ao.transpose(2, 0, 1, 3).reshape(U, -1), (st("attn_heads", t) * st("attn_gate", t)).reshape(U, -1), 1e-2)
        # the query goes round without its 1 / rms, which the K cores multiply in
        fac = np.stack([r.raw(c, M.KTOK + M.KTOKEN, 1, np.float32)[:, 0] for i, c in enumerate(d.r.k)], 1)
        check("query's factors the same on all chips", (fac == fac[:1]).all())
        fac = fac[0].astype(np.float64)[:, None] * 16 * np.log(2)
        qv = np.stack([r.b16(c, M.OQV, 256) for c in W], 1).transpose(2, 0, 1, 3).reshape(U, -1)
        rep("q . K^T", qv * fac, np.stack([OL[i][1] for i in t]).reshape(U, -1), 1e-2)
        kva = r.parts(W, M.OKV, 576).sum(1)
        rep("kv_a, rope part", kva[..., 512:], st("k_rot_pre", t), 1e-2)
        qr = np.stack([r.b16(c, M.OQR, 64).astype(np.float64) + r.b16(c, M.OQR + 2 * M.H16, 64) for c in W[1::2]], 1).transpose(2, 0, 1, 3).reshape(U, -1)
        rep("q rope", qr * fac, st("q", t)[:, :, 192:].reshape(U, -1), 1e-2)
        rep("o_proj", r.parts(W, M.OOP, 3072).sum((0, 1)), st("o_proj", t), 1e-2)
    if kind == D.DENSE:
        rep("mlp out", r.parts(W, M.OOP, 3072).sum((0, 1)), st("mlp_out" if "mlp_out" in g.stage_names(0) else "ffn_out", t), 2e-2)
    if kind == D.ENG:
        e = r.parts(W, M.OEG, 480).sum(0).transpose(1, 0, 2).reshape(U, 5, 3072)  # without the biases
        w = lambda n: ck.raw(f"model.layers.{l}.engram_layer." + n).float().numpy().astype(np.float64)
        for i, n in enumerate([f"key_projs.{i}" for i in range(4)] + ["value_proj"]):
            rep(n, e[:, i], st("engram_vec", t).astype(np.float64) @ w(n + ".weight").T, 2e-2)
    if kind == D.START:
        got = np.stack([r.f32(W[0], M.ROPE + 2048 * k, 64) for k in range(4)], 1)
        check("rotary values", abs(got - rope(t)).max() < 2e-6, f"max error {abs(got - rope(t)).max():.1e}")
    lim = 0.05 if kind == D.MOE else 1e-2
    rep("streams after", r.v().reshape(4, U, -1), s1.reshape(U, -1), lim)
    xs = r.mem[:, :, M.X // 4 : (M.X + 96 * 512) // 4]
    check("next input identical on all cores and chips", (xs == xs[:1, :1]).all())
    rep("next input", r.x(), np.stack([hc_ref(s, nxt)[1] for s in s1]), 2 * lim)


def head(m, g):
    """logits of golden final hidden states, greedy and sampled tokens, batch invariance of both"""
    global ok
    ok = True
    toks = np.random.default_rng(16).permutation(len(g.tokens))[:U]
    x, want = g.final_hidden().numpy()[toks], g.logits()[toks]
    T = np.where(np.arange(U) % 4 == 0, 0, 0.6 + 0.05 * np.arange(U))
    sd = [(0x1234567 * (i + 1) << 20) + i for i in range(U)]
    order = np.r_[7, np.arange(7)]  # second run: other rows; third: user of row 7 alone in row 0
    d = make(m, [(D.HEAD, 42)])
    out = []
    for perm, act in ((np.arange(U), np.ones(U, bool)), (order, np.ones(U, bool)), (order, np.arange(U) == 0)):
        y = np.array(x[perm])
        y[~act] = np.nan
        d.put(D.GRID, M.X, rfaces(bf16(y)))
        d.put(D.GRID, M.S_X, np.array([1], np.uint32))
        d.put(D.GRID, M.HDR + 4 * M.H_POS, np.where(act, 100, -1).astype(np.int32))
        d.put(D.GRID, M.HDR + 4 * M.H_NOISE, np.array([1], np.uint32))
        p = np.zeros((4, 16), np.uint32)
        t = T[perm]
        p[0, :U], p[1, :U] = np.where(t > 0, 1 / np.where(t > 0, t, 1), 1).astype(np.float32).view(np.uint32), (t > 0).astype(np.float32).view(np.uint32)
        for i, u in enumerate(perm):
            p[2, i], p[3, i] = sd[u] & 0xFFFFFFFF, sd[u] >> 32
        d.put(D.GRID, M.PARM, np.repeat(p[:, :, None], 16, 2))
        d.upload()
        d.run(1)
        r = Read(d)
        tk = r.raw(d.r.hub, M.TOK, U)
        check("tokens the same on all chips", (tk == tk[:1]).all())
        out.append((tk[0].astype(np.int64), d.read_logits()))
    lg = out[0][1]
    rep("logits", lg, want, 1e-2)
    good, tot = 0, []
    for u in range(U):
        z = lg[u].astype(np.float64)
        if T[u] > 0:
            z = z * np.float32(1 / T[u]) + gumbel(len(z), sd[u] & 0xFFFFFFFF, sd[u] >> 32)
        o = np.argsort(-z)[:2]
        hit = out[0][0][u] == o[0] or (out[0][0][u] == o[1] and z[o[0]] - z[o[1]] < 1e-4)
        good += hit
        tot.append((int(out[0][0][u]), int(o[0]), round(z[o[0]] - z[o[1]], 3)))
    check("tokens as the host computes them", good == U, f"{good} of 8: (device, host, margin) {tot}")
    check("other rows: the same tokens and logits", (out[1][0] == out[0][0][order]).all() and (out[1][1].view(np.uint32) == lg[order].view(np.uint32)).all())
    check("alone: the same token and logits", out[2][0][0] == out[0][0][7] and (out[2][1][0].view(np.uint32) == lg[7].view(np.uint32)).all())
    print(f"RES == head: {'PASS' if ok else 'FAIL'}", flush=True)
    return ok


if __name__ == "__main__":
    SHARED["ck"], texts = Checkpoint(), Golden("reason")
    with mesh("FABRIC_1D_RING") as m:
        SHARED["w"], SHARED["arena"] = Weights(m, SHARED["ck"]), Arena(m, one.M.PM_TOP + 4 * one.M.PM_GEN)
        res, long = [], Golden("mixed4k")
        for a in sys.argv[1:]:
            n, _, at = a.partition("@")
            res.append(head(m, texts) if a == "head" else item(m, long if int(at or 0) > 1900 else texts, int(n.lstrip("abcdefghijklmnopqrstuvwxyz")), n.rstrip("0123456789"), int(at) if at else None))
    print("RES", "PASS" if all(res) else "FAIL")
    sys.exit(not all(res))
