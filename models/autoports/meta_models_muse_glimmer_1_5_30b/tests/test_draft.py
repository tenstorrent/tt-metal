"""The drafter program against fp32 goldens (tests/draft_goldens.py). args: configurations, cases. A configuration is stages, then the number of
layers of stage B and h for "attention half of the last one only": A, B1h, B1, B5, AB5. The K, V cache holds fp32 values below the rows the
last verify committed, and random numbers from there on; rejected rows get another position's taps."""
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


class Rig:
    """the drafter's inputs without a target program"""

    def __init__(self, mesh, ck, head=True):
        self.mesh = mesh
        cache = os.environ["MUSE_TT_CACHE"]
        self.w = DR.load_weights(mesh, ck.get("norm.weight"), cache)
        self.head = L.upload(mesh, lambda: L.head_tensor(ck), "bfp8", f"{cache}/head") if head else None
        rep = dict(device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh), layout=ttnn.ROW_MAJOR_LAYOUT)
        self.rows = ttnn.from_torch(ck.get("embed_tokens.weight")[None, None].to(torch.bfloat16), dtype=ttnn.bfloat16, **rep)
        st = [D.place()["streams"][s] for s in range(26)]
        self.all = [(x, y) for x in range(D.GRID[0]) for y in range(D.GRID[1])]
        self.taps = D.l1_sharded(mesh, st, torch.zeros(1, 26, 80, 256), ttnn.bfloat16, ttnn.Tile((16, 32)))
        z = lambda cores, n: D.l1_sharded(mesh, cores, torch.zeros(1, len(cores), 1, n, dtype=torch.int32), ttnn.uint32)
        self.pos, self.record, self.tokens = z(self.all, 48), z([DR.WALK], 128), z([DR.WALK], 16)
        self.table = ttnn.from_torch(torch.zeros(1, 1, 64, 16 * PT, dtype=torch.int32), dtype=ttnn.uint32, **rep)
        self.kv = [[self.kv_tensor() for _ in range(2)] for _ in range(5)]
        self.st = st

    def kv_tensor(self, data=None, into=None):
        """data [4 chips, blocks, 32, 32, 32]"""
        rows = BLOCKS // 8 * 32
        x = torch.zeros(4, 1, rows * 32, 256) if data is None else data.reshape(4, BLOCKS // 8, 8, 32, 32, 32).permute(0, 1, 3, 4, 2, 5).reshape(4, 1, rows * 32, 256)
        h = ttnn.from_torch(x, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=0))
        return ttnn.to_device(h, self.mesh, memory_config=L.dram_mem(rows)) if into is None else ttnn.copy_host_to_device_tensor(h, into)

    def draft(self, cfg, **kw):
        stages = "".join(c for c in cfg if c in "AB"); rest = cfg[len(stages):]
        return DR.Draft(self.mesh, self.w, taps=self.taps, pos=self.pos, table=self.table, table_width=PT, kv=self.kv, record=self.record, tokens=self.tokens,
                        embed_rows=self.rows, head=self.head if rest.endswith("H") else None, stages=stages, layers=int(rest[0]) if rest else 5,
                        halves=1 if rest.endswith("h") else 3, **kw)

    def load(self, g, ctx, feats, complete):
        """inputs of a case; complete: the cache also holds the rows the last verify committed (stage B alone)"""
        n = 16 // len(g["groups"]); rng = np.random.default_rng(1); perm = rng.permutation(BLOCKS); self.where = []
        pos, npos, lead, tok, starts = [], [], [], [], [0] * 16; taps = []
        k = torch.randn(5, 4, 2, BLOCKS * 128, 128); v = torch.randn(5, 4, 2, BLOCKS * 128, 128); table = np.zeros((16, PT * 64), np.int64)
        for i, (s, acc, first) in enumerate(g["groups"].tolist()):
            r = i * n; nb = (s + n) // 128 + 2; blocks = perm[:nb]; perm = perm[nb:]; table[r : r + n, :nb] = blocks; starts[r] = first
            p = torch.arange(s if complete else s - acc); phys = torch.tensor(blocks)[p // 128] * 128 + p % 128; keep = p >= first
            for l in range(5):
                for c in range(4):
                    for x in range(2):
                        k[l, c, x, phys[keep]] = ctx[f"k{l}"][2 * c + x][p[keep]]; v[l, c, x, phys[keep]] = ctx[f"v{l}"][2 * c + x][p[keep]]
            vp = torch.arange(s - acc, s - acc + n); self.where.append((s, acc, blocks))
            pos += vp.tolist(); npos += list(range(s, s + n)); lead += [r] * n; tok += [int(g["ids"][i, 0])] + [201818] * (n - 1)
            taps.append(torch.where((vp < s)[:, None], feats[vp.clamp(max=len(feats) - 1)], feats[(vp * 7 + 3) % len(feats)]))
        for l in range(5):
            for x in range(2):
                d = torch.stack([KV.pack(k[l, c, x].reshape(-1, 128, 128), v[l, c, x].reshape(-1, 128, 128)) for c in range(4)])
                self.kv_tensor(d, self.kv[l][x])
        t = torch.from_numpy(table).int().reshape(16, PT, 64)
        t = torch.stack([t[u].roll(4 * u, -1) for u in range(16)]).permute(2, 0, 1).reshape(1, 1, 64, -1).contiguous()
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(t, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh)), self.table)
        i32 = lambda x: torch.tensor(x, dtype=torch.int32)
        D.l1_sharded(self.mesh, self.all, torch.cat([i32(pos), torch.zeros(16, dtype=torch.int32), i32(lead)]).expand(1, len(self.all), 1, 48), ttnn.uint32, into=self.pos)
        rec = torch.zeros(1, 1, 1, 128, dtype=torch.int32); rec[..., 32:48] = i32(npos); rec[..., 48:64] = i32(tok)
        D.l1_sharded(self.mesh, [DR.WALK], rec, ttnn.uint32, into=self.record)
        T = torch.stack(taps).reshape(16, 5, 26, 256).permute(2, 1, 0, 3).reshape(1, 26, 80, 256)
        D.l1_sharded(self.mesh, self.st, T, ttnn.bfloat16, ttnn.Tile((16, 32)), into=self.taps)
        self.starts, self.lead, self.n = starts, lead, n

    def stored(self, l, x):
        """per group: k, v [4 chips, accepted rows, 128] as the cache holds them now"""
        t = self.kv[l][x]; b = torch.stack([ttnn.to_torch(s) for s in ttnn.get_device_tensors(t)]).reshape(4, -1, 32, 32, 8, 32).permute(0, 1, 4, 2, 3, 5).reshape(4, -1, 32, 32, 32)
        k, v = zip(*[KV.unpack(b[c]) for c in range(4)]); k, v = (torch.stack(z).reshape(4, -1, 128) for z in (k, v)); out = []
        for s, acc, blocks in self.where:
            p = torch.arange(s - acc, s); q = torch.tensor(blocks)[p // 128] * 128 + p % 128; out.append((k[:, q], v[:, q]))
        return out


def check(rig, dr, cfg, g, ctx):
    same = lambda x: all(torch.equal(x[0], x[c]) for c in range(1, 4))
    hidden = lambda x: x[0].permute(1, 0, 2).reshape(16, -1)  # [cores, rows, 256] -> [rows, 6656]
    if cfg == "A":
        y = dr.tiles(rig.st, 482, 8); c = hidden(y); w = DR.checkpoint()["hidden_norm"]; c = c / (c.square().mean(-1, keepdim=True) + 1e-5).sqrt() * w
        i = [r for r in range(16) if r % rig.n < rig.where[r // rig.n][1]]; p = [rig.where[r // rig.n][0] - rig.where[r // rig.n][1] + r % rig.n for r in i]
        print(f"OUT   c: {err(c[i], ctx['ctx'][p])}, chips equal {same(y)}", flush=True)
    if "A" in cfg:
        for l in range(5):
            e = [[], []]
            for x in range(2):
                for (s, acc, _), kv in zip(rig.where, rig.stored(l, x)):
                    for j, name in enumerate("kv"):
                        want = torch.stack([ctx[f"{name}{l}"][2 * c + x][s - acc : s] for c in range(4)]); e[j].append(((kv[j] - want).norm(dim=-1) / want.norm(dim=-1)).flatten())
            print(f"OUT   context layer {l}: k {torch.cat(e[0]).mean():.4f} / {torch.cat(e[0]).max():.4f}, v {torch.cat(e[1]).mean():.4f} / {torch.cat(e[1]).max():.4f}", flush=True)
    if "B" in cfg and not cfg.endswith("H"):
        l = dr.layers - 1; y = dr.tiles(rig.st, 464, 8); x = hidden(y); want = g[f"layer{l}." + ("resid_mid" if dr.halves == 1 else "output")].reshape(16, -1).float()
        print(f"OUT   residual after layer {l}{' attention' if dr.halves == 1 else ''}: {err(x, want)}, chips equal {same(y)}, rows {[round(float(v), 3) for v in (x - want).norm(dim=-1) / want.norm(dim=-1)]}", flush=True)
        if dr.halves == 1 and l == 0:
            o = hidden(dr.tiles(rig.st, 482, 8)); print(f"OUT   o: {err(o, g['layer0.attn_o'].reshape(16, -1))}")
            for name, unit, core in (("q", 364, None),):
                q = dr.tiles([dr.sd[0]], 364, 32, False)  # [4 chips, 1, 16, 1024]: heads 8 c ..
                want = g["layer0.q"].reshape(16, 4, 1024) / 128**0.5; print(f"OUT   q: {err(q[:, 0].permute(1, 0, 2), want)}")
            a = dr.tiles(rig.st[:1], 208, 32, False)[:, 0].permute(1, 0, 2); print(f"OUT   attention: {err(a, g['layer0.attn_out'].reshape(16, 4, 1024))}")


if __name__ == "__main__":
    cfgs, cases = sys.argv[1].split(","), sys.argv[2].split(","); ck = L.Checkpoint(); mesh = open_mesh(); ok = True
    try:
        rig = Rig(mesh, ck, head=any(c.endswith("H") for c in cfgs)); print("OUT loaded", flush=True)
        prog = {c: rig.draft(c) for c in cfgs}
        for case in cases:
            g = load_file(f"{REF}tt_goldens/{case}.safetensors"); text = "agent_requests"; ctx = load_file(f"{REF}tt_goldens/ctx_{text}.safetensors")
            feats = load_file(f"{REF}fp32/{text}.safetensors")["feats"].float()
            for c in cfgs:
                rig.load(g, ctx, feats, "A" not in c); dr = prog[c]; dr.set_starts(rig.starts)
                for _ in range(2):  # the second launch checks what a launch leaves behind
                    dr.run(); ttnn.synchronize_device(mesh)
                print(f"OUT {case} {c}: groups {g['groups'].tolist()}, ring {dr.ring >> 10} KB of {dr.room >> 10}", flush=True); check(rig, dr, c, g, ctx)
    finally:
        close_mesh(mesh)
    print("OUT done")
