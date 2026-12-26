"""The drafter program against fp32 goldens (tests/draft_goldens.py). args: configurations, cases. A configuration is stages, then the number of
layers of stage B and h for "attention half of the last one only": A, B1h, B1, B5, AB5. The K, V cache holds fp32 values below the rows the
last verify committed, and random numbers from there on; rejected rows get another position's taps. A case NAME.GG is made of the groups
G, G of case NAME (c8.0: one group of 8 rows, d4.23: two of 4) and runs on the program of 8 rows."""
import os, sys
import numpy as np, torch, ttnn
from safetensors.torch import load_file
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt import decode as D
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt import draft as DR
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt import kv as KV
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt import layout as L
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.device import open_mesh, close_mesh

REF = os.path.expanduser("~/bringup-muse-opus56/work/ref/draft/")
BLOCKS, PT = 128, 128


def err(x, r):
    """mean and largest relative error of the rows"""
    e = ((x - r).norm(dim=-1) / r.norm(dim=-1).clamp_min(1e-9)).flatten()
    return f"{e.mean():.4f} / {e.max():.4f}"


def golden(case):
    name, _, groups = case.partition("."); g = load_file(f"{REF}tt_goldens/{name}.safetensors")
    return {k: t[[int(i) for i in groups]].contiguous() for k, t in g.items()} if groups else g


def rows_of(case):
    return 8 if "." in case else 16


class Rig:
    """the drafter's inputs without a target program. beside: another Rig, with which this one shares weights, cache and Shared"""

    def __init__(self, mesh, ck, head=True, dtypes=("bfp8",) * 3, rows=16, marks=True, beside=None):
        """dtypes: of the rest, the feed-forward and the head; a fourth entry: the fidelity of their products"""
        self.marks, self.shared = marks, None
        dtypes, self.fidelity = tuple(dtypes[:3]), (*dtypes, "HiFi2")[3]
        self.mesh, self.nr = mesh, rows
        cache = os.environ["MUSE_TT_CACHE"]
        self.dtypes = dtypes
        if beside:
            self.w, self.head, self.rows, self.kv, self.shared = beside.w, beside.head, beside.rows, beside.kv, beside.shared
        else:
            self.w = DR.load_weights(mesh, ck.get("norm.weight"), cache, dtypes[:2])
            self.head = L.upload(mesh, lambda: L.head_tensor(ck), dtypes[2], f"{cache}/head") if head else None
        rep = dict(device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh), layout=ttnn.ROW_MAJOR_LAYOUT)
        if not beside:
            self.rows = ttnn.from_torch(ck.get("embed_tokens.weight")[None, None].to(torch.bfloat16), dtype=ttnn.bfloat16, **rep)
            self.kv = [[self.kv_tensor() for _ in range(2)] for _ in range(5)]
        st = [D.place()["streams"][s] for s in range(26)]
        self.all = [(x, y) for x in range(D.GRID[0]) for y in range(D.GRID[1])]
        self.taps = D.l1_sharded(mesh, st, torch.zeros(1, 26, 5 * rows, 256), ttnn.bfloat16, ttnn.Tile((rows, 32)))
        z = lambda cores, n: D.l1_sharded(mesh, cores, torch.zeros(1, len(cores), 1, n, dtype=torch.int32), ttnn.uint32)
        self.pos, self.state, self.record, self.tokens = z(self.all, 48), z([D.HUBS[1]], 32), z([DR.WALK], 128), z([DR.WALK], 16)
        self.table = ttnn.from_torch(torch.zeros(1, 1, 64, rows * PT, dtype=torch.int32), dtype=ttnn.uint32, **rep)
        self.st = st

    def kv_tensor(self, data=None, into=None):
        """data [4 chips, blocks, 32, 32, 32]"""
        rows = BLOCKS // 8 * 32
        x = torch.zeros(4, 1, rows * 32, 256) if data is None else data.reshape(4, BLOCKS // 8, 8, 32, 32, 32).permute(0, 1, 3, 4, 2, 5).reshape(4, 1, rows * 32, 256)
        h = ttnn.from_torch(x, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=0))
        return ttnn.to_device(h, self.mesh, memory_config=L.dram_mem(rows)) if into is None else ttnn.copy_host_to_device_tensor(h, into)

    def draft(self, cfg, **kw):
        stages = "".join(c for c in cfg if c in "AB"); rest = cfg[len(stages):]
        kw.setdefault("shared", self.shared or DR.Shared(self.mesh, self.marks))
        return DR.Draft(self.mesh, self.w, **self.common(rest.endswith("H")), stages=stages, layers=int(rest[0]) if rest else 5, halves=1 if rest.endswith("h") else 3, **kw)

    def common(self, head=True):
        return dict(taps=self.taps, pos=self.pos, state=self.state, table=self.table, table_width=PT, kv=self.kv, record=self.record, tokens=self.tokens, embed_rows=self.rows,
                    head=self.head if head else None, dtypes=self.dtypes, fidelity=self.fidelity, rows=self.nr)

    def load(self, g, ctx, feats, complete, blocks_of=None, junk=1.0):
        """inputs of a case; complete: the cache also holds the rows the last verify committed (stage B alone). junk: size of the random
        keys in the rows that hold none. blocks_of: per group the
        physical blocks another load has filled; the cache stays as it is"""
        R = self.nr; n = R // len(g["groups"]); rng = np.random.default_rng(1); perm = rng.permutation(BLOCKS); self.where = []
        pos, npos, lead, tok, starts = [], [], [], [], [0] * 16; taps = []
        k = junk * torch.randn(5, 4, 2, BLOCKS * 128, 128); v = torch.randn(5, 4, 2, BLOCKS * 128, 128); table = np.zeros((R, PT * 64), np.int64)
        for i, (s, acc, first) in enumerate(g["groups"].tolist()):
            r = i * n; nb = (s + n) // 128 + 2; blocks = blocks_of[i] if blocks_of else perm[:nb]; perm = perm[nb:]; table[r : r + n, :nb] = blocks; starts[r] = first
            p = torch.arange(s if complete else s - acc); phys = torch.tensor(blocks)[p // 128] * 128 + p % 128; keep = p >= first
            for l in range(5):
                for c in range(4):
                    for x in range(2):
                        k[l, c, x, phys[keep]] = ctx[f"k{l}"][2 * c + x][p[keep]]; v[l, c, x, phys[keep]] = ctx[f"v{l}"][2 * c + x][p[keep]]
            vp = torch.arange(s - acc, s - acc + n); self.where.append((s, acc, blocks))
            pos += vp.tolist(); npos += list(range(s, s + n)); lead += [r] * n; tok += [int(g["ids"][i, 0])] + [201818] * (n - 1)
            taps.append(torch.where((vp < s)[:, None], feats[vp.clamp(max=len(feats) - 1)], feats[(vp * 7 + 3) % len(feats)]))
        pos, npos, tok = (x + [f] * (16 - R) for x, f in ((pos, -1), (npos, -1), (tok, 201818))); lead += list(range(R, 16))
        for l in range(0 if blocks_of else 5):
            for x in range(2):
                d = torch.stack([KV.pack(k[l, c, x].reshape(-1, 128, 128), v[l, c, x].reshape(-1, 128, 128)) for c in range(4)])
                self.kv_tensor(d, self.kv[l][x])
        t = torch.from_numpy(table).int().reshape(R, PT, 64)
        t = torch.stack([t[u].roll(4 * u, -1) for u in range(R)]).permute(2, 0, 1).reshape(1, 1, 64, -1).contiguous()
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(t, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh)), self.table)
        i32 = lambda x: torch.tensor(x, dtype=torch.int32)
        D.l1_sharded(self.mesh, self.all, torch.cat([i32(pos), torch.zeros(16, dtype=torch.int32), torch.full((16,), 77, dtype=torch.int32)]).expand(1, len(self.all), 1, 48), ttnn.uint32, into=self.pos)
        D.l1_sharded(self.mesh, [D.HUBS[1]], torch.cat([i32(npos), i32(lead)]).reshape(1, 1, 1, 32), ttnn.uint32, into=self.state)
        rec = torch.zeros(1, 1, 1, 128, dtype=torch.int32); rec[..., 32:48] = i32(npos); rec[..., 48:64] = i32(tok)
        self.rec = rec; self.load_record()
        T = torch.stack(taps).reshape(R, 5, 26, 256).permute(2, 1, 0, 3).reshape(1, 26, 5 * R, 256)
        D.l1_sharded(self.mesh, self.st, T, ttnn.bfloat16, ttnn.Tile((R, 32)), into=self.taps)
        self.starts, self.lead, self.n = starts, lead, n

    def load_record(self):
        """a launch puts its drafts where it found the mask tokens"""
        D.l1_sharded(self.mesh, [DR.WALK], self.rec, ttnn.uint32, into=self.record)

    def record_now(self):
        return ttnn.to_torch(ttnn.get_device_tensors(self.record)[0]).reshape(-1)[48 : 48 + self.nr].tolist()

    def stored(self, l, x):
        """per group: k, v [4 chips, accepted rows, 128] as the cache holds them now"""
        t = self.kv[l][x]; b = torch.stack([ttnn.to_torch(s) for s in ttnn.get_device_tensors(t)]).reshape(4, -1, 32, 32, 8, 32).permute(0, 1, 4, 2, 3, 5).reshape(4, -1, 32, 32, 32)
        k, v = zip(*[KV.unpack(b[c]) for c in range(4)]); k, v = (torch.stack(z).reshape(4, -1, 128) for z in (k, v)); out = []
        for s, acc, blocks in self.where:
            p = torch.arange(s - acc, s); q = torch.tensor(blocks)[p // 128] * 128 + p % 128; out.append((k[:, q], v[:, q]))
        return out


def attention(rig, dr, g, ctx, hidden):
    """every step of layer 0's attention half, from what the launch leaves in L1"""
    G, n, R = len(rig.where), rig.n, rig.nr; w = lambda name: g["layer0." + name].float(); flat = lambda t: t.reshape(R, -1)
    rms = lambda t: t / (t.square().mean(-1, keepdim=True) + 1e-5).sqrt()  # noqa: E731
    print(f"OUT   norm: {err(rms(hidden(dr.tiles(rig.st, 499, 8, False))), rms(flat(w('attn_norm'))))}")
    d = dr.tiles(rig.st, 508, 2, False)[0].reshape(26, R, 2, 2, 16).permute(1, 3, 2, 0, 4).reshape(R, 2, 2, 416); ref = w("attn_delta").reshape(R, 2, 2, 416)  # [row, side, tap, group]
    print("OUT   conv kernels [side][tap]:", [[err(d[:, s, t][r], ref[:, s, t][r]) for t, r in ((0, slice(None)), (1, [r for r in range(R) if r % n]))] for s in range(2)])
    print(f"OUT   conv 0 out: {err(dr.tiles(rig.st[3:4], 0, 208, False)[0, 0], flat(w('attn_conv_in')))}")
    q, k, v = (w(x).reshape(R, -1, 128) for x in "qkv")  # [row, head, 128]
    dq = dr.tiles([dr.sd[0]], 364, 32, False)[:, 0].reshape(4, R, 8, 128).transpose(0, 1).reshape(R, 32, 128); print(f"OUT   q: {err(dq, q / 128**0.5)}, heads {[round(float((dq[:, h] * 128**0.5 - q[:, h]).norm() / q[:, h].norm()), 3) for h in range(32)]}")
    P = DR.PREP
    raw = [dr.peek(P, u, 8192).to(torch.int64).to(torch.int32).contiguous().view(torch.bfloat16).float().reshape(4, 8, 4, 2, 2, 16, 16) for u in (240 + 128 // R, 240)]
    dk, dv = (t[:, :, :, 0, :, :R].permute(0, 1, 4, 2, 3, 5).reshape(4, 8, R, 128) for t in raw)  # the upper faces of 4 tiles of 32 rows
    rest = [max(float(t[:, :, :, 0, :, R:].abs().max()) if R < 16 else 0.0, float(t[:, :, :, 1].abs().max())) for t in raw]
    print(f"OUT   block k, v: largest value in the rows past {R}: {rest}"); assert rest == [0, 0], rest
    for name, x, ref in (("k", dk, k), ("v", dv, v)):
        print(f"OUT   block {name}: {err(x.permute(2, 0, 1, 3).reshape(R, 32, 128), ref.repeat_interleave(4, 1))}")
    slots, res = dr.tiles(P, 24, 125, False).reshape(4, 8, R, 25, 5, 32), []
    for c in range(4):
        for h in range(8):
            x = 2 * c + h // 4; Q = q[:, 8 * c + h] / 128**0.5
            for i in range(25):
                num, den, some = torch.zeros(R, 128), torch.zeros(R), False
                for u, (s, acc, _) in enumerate(rig.where):
                    rows = slice(u * n, u * n + n)
                    if i == 24:
                        K, V, m, some = k[rows, x], v[rows, x], torch.ones(n, n), True
                    else:
                        lo = max(rig.starts[u * n], s - 2047, 0); b = [j for j in range(lo // 128, (s - 1) // 128 + 1) if s > lo and (j + u * n * 24 // R) % 24 == i]
                        if not b: continue
                        t = torch.arange(b[0] * 128, min(b[0] * 128 + 128, s)); K, V = ctx["k0"][x][t].float(), ctx["v0"][x][t].float(); some = True
                        m = ((t[None] >= lo) & (t[None] >= (s + torch.arange(n))[:, None] - 2047)).float()
                    e = (Q[rows] @ K.T).exp() * m; num[rows] = e @ V; den[rows] = e.sum(-1)
                if some:
                    y = slots[c, h, :, i]; live = den > 0
                    res.append((c, h, i, float(((y[live, :4].flatten(1) - num[live]).norm(dim=-1) / num[live].norm(dim=-1)).max()), float(((y[live, 4, 0] - den[live]) / den[live]).abs().max())))
    for i in sorted({r[2] for r in res}):
        print(f"OUT   part {i}: worst sum {max(r[3] for r in res if r[2] == i):.3f}, weight {max(r[4] for r in res if r[2] == i):.3f}")
    a = dr.tiles(rig.st[:1], 208, 32, False)[:, 0].permute(1, 0, 2); print(f"OUT   attention: {err(a.reshape(R, 32, 128), w('attn_out').reshape(R, 32, 128))}")
    print(f"OUT   o: {err(hidden(dr.tiles(rig.st, 482, 8)), flat(w('attn_o')))}", flush=True)


def check(rig, dr, cfg, g, ctx):
    """prints the errors; returns (drafts equal to fp32's, drafts, largest mean relative error of the context's K, V and the last residual) as far as cfg has them"""
    equal, count, resid, R = 0, 0, 0.0, rig.nr
    same = lambda x: all(torch.equal(x[0], x[c]) for c in range(1, 4))
    hidden = lambda x: x[0].permute(1, 0, 2).reshape(R, -1)  # [cores, rows, 256] -> [rows, 6656]
    if cfg == "A":
        y = dr.tiles(rig.st, 482, 8); c = hidden(y); w = DR.checkpoint()["hidden_norm"]; c = c / (c.square().mean(-1, keepdim=True) + 1e-5).sqrt() * w
        i = [r for r in range(R) if r % rig.n < rig.where[r // rig.n][1]]; p = [rig.where[r // rig.n][0] - rig.where[r // rig.n][1] + r % rig.n for r in i]
        print(f"OUT   c: {err(c[i], ctx['ctx'][p])}, chips equal {same(y)}", flush=True)
    if "A" in cfg:
        for l in range(5):
            e = [[], []]
            for x in range(2):
                for (s, acc, _), start, kv in zip(rig.where, g["groups"][:, 2].tolist(), rig.stored(l, x)):
                    skip = min(max(start - (s - acc), 0), acc)  # rows before the request's start are not stored
                    for j, name in enumerate("kv"):
                        want = torch.stack([ctx[f"{name}{l}"][2 * c + x][s - acc : s] for c in range(4)])[:, skip:]; e[j].append(((kv[j][:, skip:] - want).norm(dim=-1) / want.norm(dim=-1)).flatten())
            if not sum(x.numel() for x in e[0]):  # every verified row lies before its request's start
                continue
            print(f"OUT   context layer {l}: k {torch.cat(e[0]).mean():.4f} / {torch.cat(e[0]).max():.4f}, v {torch.cat(e[1]).mean():.4f} / {torch.cat(e[1]).max():.4f}", flush=True)
            resid = max(resid, *(float(torch.cat(x).mean().nan_to_num(float("inf"))) for x in e))
    if "B" in cfg and not cfg.endswith("H"):
        l = dr.layers - 1; y = dr.tiles(rig.st, 464, 8); x = hidden(y); want = g[f"layer{l}." + ("resid_mid" if dr.halves == 1 else "output")].reshape(R, -1).float()
        print(f"OUT   residual after layer {l}{' attention' if dr.halves == 1 else ''}: {err(x, want)}, chips equal {same(y)}, rows {[round(float(v), 3) for v in (x - want).norm(dim=-1) / want.norm(dim=-1)]}", flush=True)
        resid = max(resid, float(((x - want).norm(dim=-1) / want.norm(dim=-1)).mean().nan_to_num(float("inf"))))
        if dr.halves == 1 and l == 0:
            attention(rig, dr, g, ctx, hidden)
    if cfg.endswith("H"):
        n, rec = rig.n, ttnn.to_torch(ttnn.get_device_tensors(dr.record)[0]).reshape(-1)[48 : 48 + R].tolist(); G = len(rig.where)
        got = torch.tensor(rec).reshape(G, n)[:, 1:]; want = g["draft"].reshape(G, n - 1); act = g["actual"].reshape(G, n - 1); acc = lambda d: [int((d[i] == act[i]).long().cumprod(0).sum()) for i in range(G)]
        print(f"OUT   drafts equal fp32's {int((got == want).sum())} of {want.numel()}, accepted {acc(got)} against {acc(want)}\nOUT     {got.tolist()}\nOUT     {want.tolist()}")
        equal, count = int((got == want).sum()), want.numel()
        x, y = hidden(dr.tiles(rig.st, 464, 8)), g["layer4.output"].reshape(-1, 6656).float(); resid = max(resid, float(((x - y).norm(dim=-1) / y.norm(dim=-1)).mean().nan_to_num(float("inf"))))
        own = [dr.owners[r] for r in range(R) if r % n]; ids = dr.peek(own, 33536 / (64 * R), 64).to(torch.int64); w = g["cand_ids"].reshape(-1, 16).long(); same = all(torch.equal(ids[0], ids[c]) for c in range(1, 4))
        print(f"OUT   candidates of fp32 found {sum(len(set(a.tolist()) & set(b.tolist())) for a, b in zip(ids[0], w)) / w.numel():.3f}, first {float((ids[0][:, 0] == w[:, 0]).float().mean()):.3f}, chips equal {same}")
        sc = dr.peek(own, 83968 / (64 * R), 2048)[0].to(torch.int64).to(torch.int32).contiguous().view(torch.float32)[:, 256:].reshape(G, n - 1, 16, 16); ws = g["scores_unscaled"].reshape(G, n - 1, 16, 16); I = ids[0].reshape(G, n - 1, 16); W = w.reshape(G, n - 1, 16); d = []
        for i in range(G):
            for j in range(n - 1):
                pi = [(a, b) for a in range(16) for b in range(16) if (I[i, j - 1, a] == W[i, j - 1, b] if j else a == b == 0)]; ci = [(a, b) for a in range(16) for b in range(16) if I[i, j, a] == W[i, j, b]]
                d += [float(sc[i, j, a, x] - ws[i, j, b, y]) for a, b in pi for x, y in ci]
        if os.environ.get("DRAFT_HEAD"):  # every logit and the selector's operands
            ck, dw = L.Checkpoint(), DR.checkpoint(); h = g["hidden"].reshape(-1, 6656).float(); live = [r for r in range(R) if r % n]; z = h @ ck.get("lm_head.weight").float().T
            X = hidden(dr.tiles(rig.st, 464, 8))[live]; rms = lambda t: t / (t.square().mean(-1, keepdim=True) + 1e-5).sqrt(); want = g["layer4.output"].reshape(-1, 6656).float(); last = want[live]; tn = ck.get("norm.weight").float()
            print(f"OUT   last residual: {err(X, last)}; normed: {err(rms(X) * dw['norm'], h)}; head input {err(rms(dr.tiles(rig.st[3:4], 0, 208, False)[0, 0][live] * tn / dw['norm']) * dw['norm'], h)}; golden's own {err(rms(last) * dw['norm'], h)}")
            x = dr.tiles(rig.st, 208, 64); y = torch.zeros(R, 4, L.VOCAB_CHIP)
            for i in range(26): f, m = 32 * L.head_first_col(i), 32 * L.head_cols(i); y[:, :, f : f + m] = x[:, i, :, :m].transpose(0, 1)
            y = y.reshape(R, -1)[live, : L.VOCAB]; print(f"OUT   logits: {err(y, z)}, scale {float((y * z).sum() / (z * z).sum()):.4f}")
            own1 = lambda r, unit, n: dr.peek([dr.owners[r]], unit * 1024 / (64 * R), n * 2048)[0, 0].to(torch.int64).to(torch.int32).contiguous().view(torch.float32).reshape(n, 2, 16, 16).permute(2, 0, 1, 3).reshape(16, 32 * n)  # owners' tiles have 16 rows
            G = [own1(r, 16, 8)[0] for r in live]; print(f"OUT   projection: {err(torch.stack(G), h @ dw['candidate_selector.hidden_projection'].T)}")
            U = torch.stack([own1(r, 80, 1)[0, 16:] for r in live]); want = torch.stack([y[i, ids[0][i]] for i in range(len(live))]); print(f"OUT   unary against the logits: {float((U - want).abs().max()):.4f}; true top 16 of the device's logits found {sum(len(set(a.tolist()) & set(b.tolist())) for a, b in zip(ids[0], y.topk(16).indices)) / U.numel():.3f}", flush=True)
        if d:
            d = torch.tensor(d); print(f"OUT   scores: rms difference {d.square().mean().sqrt():.4f}, largest {d.abs().max():.3f}, spread of the scores {ws.std():.2f}", flush=True)
    return equal, count, resid


def verdict(res, share=0.8, resid=0.2):
    """exit code: 1 unless `share` of all the drafts equal fp32's and no residual is off by more than `resid` (good builds: 93-98 % of the
    five cases' 70 drafts, 0.03 in bfp8 and 0.10-0.18 with bfp4)"""
    e, n, r = sum(x[0] for x in res), sum(x[1] for x in res), max((x[2] if x[2] == x[2] else float("inf") for x in res), default=float("inf"))
    ok = bool(res) and (n == 0 or e >= share * n) and r <= resid
    print(f"OUT {'PASS' if ok else 'FAIL'}: {e} of {n} drafts equal fp32's (at least {share:.0%}), largest residual error {r:.3f} (at most {resid})", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    cfgs, cases = sys.argv[1].split(","), sys.argv[2].split(","); ck = L.Checkpoint(); mesh = open_mesh(); res = []
    try:
        rigs = {R: Rig(mesh, ck, head=any(c.endswith("H") for c in cfgs), rows=R) for R in sorted({rows_of(c) for c in cases})}; print("OUT loaded", flush=True)
        prog = {(R, c): rig.draft(c) for R, rig in rigs.items() for c in cfgs}
        for case in cases:
            g, rig = golden(case), rigs[rows_of(case)]; text = "agent_requests"; ctx = load_file(f"{REF}tt_goldens/ctx_{text}.safetensors")
            feats = load_file(f"{REF}fp32/{text}.safetensors")["feats"].float()
            for c in cfgs:
                rig.load(g, ctx, feats, "A" not in c); dr = prog[rows_of(case), c]; dr.set_starts(rig.starts)
                for _ in range(2):  # the second launch checks what a launch leaves behind
                    rig.load_record(); dr.run(); ttnn.synchronize_device(mesh)
                print(f"OUT {case} {c}: groups {g['groups'].tolist()}, ring {dr.ring >> 10} KB of {dr.room >> 10}", flush=True); res.append(check(rig, dr, c, g, ctx))
    finally:
        close_mesh(mesh)
    print("OUT done"); sys.exit(verdict(res))
