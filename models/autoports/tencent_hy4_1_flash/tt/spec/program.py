"""The verify pass: up to 8 consecutive positions of one user in one step (SPECULATIVE.md), all rows in one slot. Made from the 16-user
program (tt/decode16, commit 46646cb) with tiles of 8 rows: core roles, L1 image, constants in DRAM, program descriptors; map: tt/kernels/s.hpp.
It works on the one-user program's state: rings, pool, page tables, weights, the host's engram loop and the feed numbers.
Nothing has to be undone after a rejection: all state is addressed by position, and the next pass writes the rejected positions again."""
import os
import re

import numpy as np
import torch

import ttnn
from models.autoports.tencent_hy4_1_flash.tt.backend_api import GREEDY, PAD_ID
from models.autoports.tencent_hy4_1_flash.tt.decode import program as one
from models.autoports.tencent_hy4_1_flash.tt.decode.program import APRON, BURST, DENSE, DSA, ENG, GRID, HEAD, KD, MOE, START, SWA, Hc, S, crs, no_cut, rope_table
from models.autoports.tencent_hy4_1_flash.tt.spec import dfly_weights as DW
from models.autoports.tencent_hy4_1_flash.tt.weights import image as I
from models.autoports.tencent_hy4_1_flash.tt.weights import layout as L
from models.autoports.tencent_hy4_1_flash.tt.weights import sums

U = 8


def _offsets():
    """the uint32 constants of s.hpp, so there is one map"""
    src, env = re.sub(r"//.*", "", open(KD + "s.hpp").read()), {}
    for body in re.findall(r"constexpr uint32_t ([^;(]*);", src):
        for part in body.split(","):
            k, v = part.split("=")
            env[k.strip()] = eval(v, {}, env)
    for body in re.findall(r"enum \w+ : uint32_t \{([^}]*)\}", src):
        for i, k in enumerate(x.strip() for x in body.split(",") if x.strip() and "=" not in x):
            env[k] = i
    return type("M", (), env)


M = _offsets()
FSTART, FUSE, FATT, FMLP, FHEAD, FNORM, FCHAIN = range(7, 14)  # s.hpp
DRAFTER = [(FSTART, 0), (FUSE, 0)] + [(k, j) for j in range(DW.LAYERS) for k in (FATT, FMLP)] + [(FHEAD, 0), (FNORM, 0), (FCHAIN, 0)]


def _batch_offsets():
    """the constants of s_d_map.h (the sparse layers' batches of rows), on top of those of d_map.h"""
    src, env = re.sub(r"static_assert.*|#define.*", "", re.sub(r"//.*", "", open(KD + "s_d_map.h").read())), {k: v for k, v in vars(S).items() if not k.startswith("__")} | {"SV_NU": 72, "SV_YLO": 0}
    for body in re.findall(r"constexpr uint32_t ([^;{]*);", src):
        for part in re.split(r",(?![^()]*\))", body):
            k, v = part.split("=", 1)
            env[k.strip()] = eval(v.replace("/", "//"), {}, env)
    env["fb"] = lambda i: env["FRONT"] + i * env["FS"]
    env["hub_of"] = lambda i: env["HUB"] - i if i < 3 else 18
    return type("SB", (), {k: staticmethod(v) if callable(v) else v for k, v in env.items()})


SB = _batch_offsets()


def faces(x):
    """constants: [..., rows, cols] (multiples of 16) -> the 16x16 faces of every group of 16 rows, one after the other"""
    r, c = x.shape[-2] // 16, x.shape[-1] // 16
    y = np.moveaxis(x.reshape(*x.shape[:-2], r, 16, c, 16), -2, -3)
    return np.ascontiguousarray(y).reshape(*x.shape[:-2], -1)


def unfaces(a, cols):
    """row tiles, flat [..., 8 cols] -> [..., 8, cols]"""
    y = a.reshape(*a.shape[:-1], cols // 16, 8, 16)
    return np.moveaxis(y, -3, -2).reshape(*a.shape[:-1], 8, cols)


class Roles:
    def __init__(self):
        r1 = one.Roles()
        self.noc, self.W, self.lanes = r1.noc, r1.W, r1.lanes
        self.hub = r1.root  # the host's engram loop writes to this core, whichever program runs
        self.k, self.d = r1.k[:U], r1.d  # attention over the latents: window layers, one row each; sparse layers, 24, in two boxes for their multicasts
        free = [c for c in GRID if c not in self.noc and c not in self.lanes and c != self.hub and c not in self.d]
        self.user = sorted(free, key=lambda c: abs(c[0] - 5) + abs(c[1] - 4.6))[:U]
        free = [c for c in free if c not in self.user]
        self.own = free[:32]


class Hd:
    """what the drafter's boundaries need: norm of the output, next norm [4 rows, 3072] each, whether the output is divided by its rms"""

    def __init__(self, w):
        self.w = lambda n: w(DW.P + n).reshape(-1)

    def after(self, kind, j):
        z, w = np.zeros((4, 3072), np.float32), self.w
        if kind == FSTART:  # row 0 the anchor's embedding, row 1 also M.FHID = 5, the target's last hidden state
            return z, np.stack([w("mtp_fusion.enorm.weight"), w("mtp_fusion.hnorm.weight"), z[0], z[0]]), False
        if kind == FUSE:
            return np.stack([w("mtp_fusion.gate"), w("mtp_fusion.gate1"), w("mtp_fusion.gate2"), z[0]]), z + w("0.input_layernorm.weight"), False
        if kind == FATT:
            return z + w(f"{j}.self_attn.post_proj_norm.weight"), z + w(f"{j}.post_attention_layernorm.weight"), True
        if kind == FMLP:
            return z + 1, z + w(f"{j + 1}.input_layernorm.weight" if j + 1 < DW.LAYERS else "final_norm.weight"), False
        return z, z + w("logit_correction.hidden_norm.weight"), False


class Program:
    """items: [(kind, layer)], the table of half-layers this program runs through. drafter: behind them DFly2.1's items, which a second program works on
    (draft()), made from the same sources, over the same L1 image"""

    def __init__(self, share, items, slots=(38, 16), fly=3, bail=0, big=None, drafter=False):
        """share: the one-user program (Decode), whose weights, arena, rings, pool and page tables are used"""
        self.nv = len(items)
        items = list(items) + (DRAFTER if drafter else [])
        m, ck, weights, self.arena = share.m, share.w.ck, share.w, share.arena
        self.m, self.items, self.r, self.slots, self.fly = m, items, Roles(), slots, fly
        self.big = lambda l: big or sums.big(l)  # 1.5 x 2^m, see OEX in s.hpp
        self.defs = [("U_BAIL", str(bail)), ("DEC_BAIL", str(bail))] if bail else []
        self.defs += [("SV_NU", os.environ["HY41_SPEC_UNITS"])] if "HY41_SPEC_UNITS" in os.environ else []  # tests of a batch in parts
        self.defs += [("SV_YLO", os.environ["HY41_SPEC_YLO"])] if "HY41_SPEC_YLO" in os.environ else []  # tests of scores outside the first histogram
        self.defs += [("SV_FIRST", "1")] if os.environ.get("HY41_SPEC_FIRST") else []  # tests: the lists of the first five sparse layers are kept, not the drafter's
        self.defs += [("SV_LOOPS", "1")] if "HY41_SPEC_LOOPS" in os.environ else []  # stamps in the choice of the groups (tests/test_spec.py stages)
        self.defs += [("HAS_DSA", str(int(any(k == DSA for k, _ in items))))]
        assert M.RINGS + sum(slots) * BURST + APRON <= M.HIGH and len(items) <= 128
        assert M.EVR == one.M.EVR and M.EVS == one.M.EVS and M.END == one.M.PM_TOP + 4 * one.M.PM_GEN  # one place for the host's rows
        self.size = M.END
        self.mem = np.zeros((4, 110, self.size // 4), np.uint32)
        self.ix = {c: i for i, c in enumerate(GRID)}
        self.w = weights.layers(sorted({l for k, l in items[: self.nv] if k != START}))
        self.weights, self.off = self.w.buf, self.w.off
        self.hc = Hc(ck)
        self.emb = self.w.embedding() if any(k == START for k, _ in items) else None
        self.host_page = 0  # TokenLoop.host_addr(0): where chip 0 publishes the sampled tokens
        kw = dict(dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=m)
        rep, z = ttnn.ReplicateTensorToMesh(m), lambda *s: torch.zeros(s, dtype=torch.int32)
        # one page in DRAM, read by the hub: no L1 beside the arena (the 16-user program's circular buffers need all but 320 B), and no image
        # that is loaded after the host has written can overwrite it
        self.mbox = ttnn.from_torch(z(1, 1, 1, M.MB_WORDS), memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep, **kw)
        self.reloads = 0
        self.logits = ttnn.from_torch(z(1, 1, 32, 30 * M.H32 // 4), memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep, **kw)
        self.ropet = ttnn.from_torch(torch.from_numpy(rope_table().view(np.int32)), memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep, **kw)
        # the pass leaves every row's groups of the layers that the drafter reads, a page of 2112 B per layer (bank) and row
        self.lists = ttnn.from_torch(z(1, 1, 8 * U, S.TS // 4), memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep, **kw)
        self.drafts = drafter
        if drafter:
            img, self.doff = DW.load()
            self.dw = weights._up(np.fromfile(img.filename, np.int32).reshape(4, 1, -1, I.PAGE // 4), True)
            e = ck.raw("model.embed_tokens.weight").float()
            e = (1 / (e.pow(2).mean(1) + 1e-5).sqrt()).numpy()  # RMS_EPS
            self.rms = ttnn.from_torch(torch.from_numpy(np.pad(e, (0, -len(e) % 1024)).reshape(1, 1, -1, 1024).view(np.int32)), memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep, **kw)
        self.swa, self.dsa = ([l for k, l in items if k == kind] for kind in (SWA, DSA))
        assert share.swa == self.swa and share.dsa == self.dsa
        self.ring, self.rings, self.pool, self.pool_stride = share.ring, share.rings, share.pool, share.pool_stride
        assert M.W_END <= M.END and M.KEND <= M.EVB and M.DBLK == S.DBLK and M.LCNT + 1024 <= M.LDSA and M.KL + 12 * M.KUNIT <= S.DBLK + S.LATW and M.KROPE == S.DBLK + S.ITD and M.KL2 >= S.DBLK + S.STAMPS + 0x600 and M.UW + 256 <= M.EVR and M.TWH + 16384 <= M.EVR
        assert M.LDSA + SB.NB * S.L_SIZE <= M.EVR and SB.KRINGS + S.RINGP * S.KEYPAGE <= SB.SCO and SB.LINA + SB.NLA * S.TS <= S.PT and SB.C_KD < SB.FRONT and SB.PGF + 16 <= M.KL - M.DBLK
        co = self._constants()  # [chips, items x owners, words]: the boundaries' constants, a page per item and owner
        self.consts = ttnn.from_torch(torch.from_numpy(co.view(np.int32))[:, None], memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ShardTensorToMesh(m, dim=0), **kw)
        self._table()

    _sparse_constants = one.Decode._sparse_constants

    def reload(self, tokens, pos, feed, slots=None, temperature=None, seeds=None, drafts=0, limit=0, prev=PAD_ID):
        """the next step consumes tokens[u] at pos[u] (-1: row not in use) with the engram rows of `feed`; later steps go on by themselves. drafts: how many
        the drafter makes behind this pass and the next ones (1-4; 0: no drafter, the pass publishes its tokens); limit: rows at or beyond this position are
        dropped (0: none); prev: the token before row 0's"""
        assert 0 <= drafts <= 4
        self.reloads += 1
        a = np.zeros(M.MB_WORDS, np.uint32)
        pos = np.asarray(pos, np.int64)
        T = np.zeros(U) if temperature is None else np.asarray(temperature, np.float64)
        sd = np.zeros(U, np.uint64) if seeds is None else np.asarray(seeds, np.uint64)
        a[M.MB_RELOAD], a[M.MB_FEED], a[M.MB_DRAFTS], a[M.MB_LIMIT], a[M.MB_PREV] = self.reloads, feed, drafts, limit, prev
        put = lambda at, v: a.__setitem__(slice(at, at + U), v)
        put(M.MB_TOKEN, np.where(pos >= 0, np.asarray(tokens), 0).astype(np.uint32))
        put(M.MB_POS, (pos & 0xFFFFFFFF).astype(np.uint32))
        put(M.MB_SLOT, np.arange(U) if slots is None else np.asarray(slots))
        put(M.MB_INVT, np.where(T > 0, 1 / np.where(T > 0, T, 1), 1).astype(np.float32).view(np.uint32))
        put(M.MB_NOISE, ((T > 0) & (pos >= 0)).astype(np.float32).view(np.uint32))
        put(M.MB_SEED0, (sd & np.uint64(0xFFFFFFFF)).astype(np.uint32))
        put(M.MB_SEED1, (sd >> np.uint64(32)).astype(np.uint32))
        h = ttnn.from_torch(torch.from_numpy(a.view(np.int32))[None, None, None], dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(self.m))
        ttnn.copy_host_to_device_tensor(h, self.mbox)
        self.mail = a

    def raise_limit(self, limit):
        """for the passes submitted from now on (the write takes its place in the queue between programs)"""
        self.mail[M.MB_LIMIT] = limit
        h = ttnn.from_torch(torch.from_numpy(self.mail.view(np.int32))[None, None, None], dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(self.m))
        ttnn.copy_host_to_device_tensor(h, self.mbox)

    def read_logits(self):
        """[8, 120832] of the last pass"""
        x = np.stack([ttnn.to_torch(t).numpy().reshape(32, -1).astype(np.int64).astype(np.uint32).view(np.float32) for t in ttnn.get_device_tensors(self.logits)])
        return np.concatenate([unfaces(x[c], 960).transpose(1, 0, 2).reshape(U, -1)[:, :30208] for c in range(4)], 1)

    def put(self, cores, off, a, chip=slice(None)):
        a = np.ascontiguousarray(a).reshape(-1).view(np.uint32)
        for c in cores:
            self.mem[chip, self.ix[c], off // 4 : off // 4 + a.size] = a

    def _constants(self):
        r, hc, w = self.r, self.hc, self.hc.w
        co = np.zeros((4, len(self.items) * 32, M.CO_BYTES // 4), np.float32)
        count, self.rows = {}, []
        for i, (kind, l) in enumerate(self.items):
            sub = count[kind] = count.get(kind, -1) + 1
            if kind in (SWA, DSA, FATT):  # one list for all: the q norms
                sub = sum(k in (SWA, DSA, FATT) for k, _ in self.items[:i])
            self.rows.append([kind, i, sub])
            if kind in (HEAD, FHEAD, FCHAIN):
                continue
            if i >= self.nv:
                out_norm, n2, norm = Hd(w).after(kind, l)
                fn, base, scale = np.zeros((32, 3072), np.float32), np.zeros(8, np.float32), np.zeros(2, np.float32)
                base[0 if norm else 1] = 1  # s_math.hpp f_root
            else:
                out_norm, fn, base, scale, n2 = hc.boundary(kind, l)
            fn = (np.ascontiguousarray(fn, np.float32).view(np.uint32) + np.uint32(0x1000)).view(np.float32)  # the matmul unpackers truncate: makes them round
            n = np.zeros((4, 16, 3072), np.float32)
            n[:, 0:4], n[:, 4:8] = out_norm, n2
            if kind == MOE:
                b = w(f"model.layers.{l}.mlp.gate.e_score_correction_bias").reshape(-1)
                self.put(r.user, M.TBIAS + sub * 2048, b)
                for c in range(4):
                    for t in range(4):  # routing scores 32 t.. of chip c are summed by owner 12 + t, in its first half tile
                        n[c, 8:12, 96 * (12 + t) : 96 * (12 + t) + 32] = b[128 * c + 32 * t :][:32]
            for o in range(32):
                h = slice(96 * o, 96 * o + 96)
                f = np.concatenate([faces(fn[:, h][:, 32 * j : 32 * j + 32]) for j in range(3)])
                for c in range(4):
                    co[c, i * 32 + o] = np.concatenate([f, faces(n[c][:, h])])
            self.put(r.user, M.HCB + i * 64, np.concatenate([base, scale]).astype(np.float32))
            if kind in (SWA, DSA, FATT):
                q = w((f"{DW.P}{l}" if kind == FATT else f"model.layers.{l}") + ".self_attn.q_a_layernorm.weight")
                for j, core in enumerate(r.W):
                    self.put([core], M.WQN + sub * 128, q[32 * j : 32 * j + 32])
            if kind == SWA:
                a = f"model.layers.{l}.self_attn."
                self.put(r.user, M.LNW + sub * 2048, w(a + "kv_a_layernorm.weight"))
                sink = np.exp(w(a + "learnable_sink_param")).reshape(4, 16)
                for c in range(4):
                    self.put(r.k, M.KSINK + sub * 64, sink[c], c)
            elif kind == FATT:  # behind the target's 12 (s_d_dm.h LSUB)
                assert len(self.dsa) == 12
                self.put([r.d[S.HOME]], S.DBLK + S.LATW + (12 + l) * 2048, w(f"{DW.P}{l}.self_attn.kv_a_layernorm.weight"))
            elif kind == DSA:
                self._sparse_constants(w, f"model.layers.{l}.self_attn.", count[kind])
            elif kind == ENG:
                p = f"model.layers.{l}.engram_layer."
                bias = np.stack([w(p + f"key_projs.{m}.bias") for m in range(4)] + [w(p + "value_proj.bias")]) / 4
                nn = np.stack([w(p + f"norm_key.{m}.weight") * w(p + f"norm_query.{m}.weight") for m in range(4)])
                gamma = w(p + "unified_pre_gamma")
                sg = np.stack([w(p + f"unified_per_hc_scales.{m}") * gamma for m in range(4)])
                e = np.concatenate([nn, sg, np.repeat(gamma[None], 4, 0), np.repeat(bias[4:], 4, 0)]).astype(np.float32)
                k = np.repeat(bias[:4], 4, 0).astype(np.float32)
                for o, core in enumerate(r.own):
                    h = slice(96 * o, 96 * o + 96)
                    self.put([core], M.ECO + sub * M.ECO_BYTES, np.concatenate([faces(e[:, h]), faces(k[:, h])]))
        if self.drafts:
            x = w(DW.P + "logit_correction.slot_scale").reshape(-1)
            self.put([r.hub], M.FSC, np.repeat(x, 64).astype(np.float32))
        return co.view(np.uint32)

    def _table(self):
        """extents: consecutive items of a layer are read as one (as in tt/decode/program.py)"""
        runs = []
        for i, (kind, l) in enumerate(self.items[: self.nv]):
            segs = [] if kind == START else L.head(0, 0, 0) if kind == HEAD else [L.engram, L.attention, L.mlp][{ENG: 0, SWA: 1, DSA: 1}.get(kind, 2)](l, 0, 0, 0)
            n, skip = sum(s.bytes for s in segs), 0
            if l in L.ENGRAM and kind != ENG:
                skip += sum(s.bytes for s in L.engram(l, 0, 0, 0))
            if kind in (MOE, DENSE):
                skip += sum(s.bytes for s in L.attention(l, 0, 0, 0))
            if n and runs and runs[-1]["last"] == i - 1 and runs[-1]["layer"] == l and runs[-1]["skip"] + runs[-1]["n"] == skip:
                runs[-1]["n"] += n
                runs[-1]["last"] = i
                runs[-1]["ends"].append(runs[-1]["n"])
            elif n:
                runs.append(dict(first=i, last=i, layer=l, skip=skip, n=n, ends=[n]))
        self.runs = runs
        by, lasts = {x["first"]: x for x in runs}, {x["last"] for x in runs}
        # the drafter: one extent from the fusion to the last MLP, the target's LM head, the chain
        at = {self.nv + DRAFTER.index(k): k for k in ((FUSE, 0), (FHEAD, 0), (FCHAIN, 0))}
        lasts |= {self.nv + DRAFTER.index(k) for k in ((FMLP, DW.LAYERS - 1), (FHEAD, 0), (FCHAIN, 0))} if self.drafts else set()
        for i, (kind, l) in enumerate(self.items):
            x = by.get(i)
            for rd in range(4):
                static, n, big = 0, x["n"] if x else 0, int(np.float32(self.big(l) if kind == MOE else 0).view(np.uint32))
                if i >= self.nv:
                    experts = self.emb.buffer_address()
                    if i in at and kind == FHEAD:
                        static, n = self.weights[L.HEAD].buffer_address() + self.off[L.HEAD]["streams"][rd][0], by[self.nv - 1]["n"]
                    elif i in at:
                        p = self.doff["parts"]
                        a, n = (0, p["chain"][0]) if kind == FUSE else p["chain"]
                        static = self.dw.buffer_address() + self.doff["streams"][rd] + a
                    big = self.rms.buffer_address() if kind == FCHAIN else 0
                else:
                    static = self.weights[l].buffer_address() + self.off[l]["streams"][rd][0] + x["skip"] if x else 0
                    experts = self.emb.buffer_address() if kind == START else self.weights[l].buffer_address() + self.off[l].get("expert_base", 0)
                row = np.array(self.rows[i] + [static, -(-n // BURST), experts, int(i in lasts), big], np.uint32)
                self.put([c for c in GRID if (self.r.W.index(c) % 4 if c in self.r.noc else 0) == rd], M.TABLE + i * 32, row)

            if kind in (DSA, FATT):  # exp(sink) of the head of each W core
                sink = np.exp(self.hc.w((f"{DW.P}{l}" if kind == FATT else f"model.layers.{l}") + ".self_attn.learnable_sink_param")).reshape(4, 8).astype(np.float32)
                for c in range(4):
                    for j, core in enumerate(self.r.W):
                        self.put([core], M.TABLE + i * 32 + 28, sink[c, j // 4 : j // 4 + 1], c)

    def upload(self):
        """puts the L1 contents the program starts from in place. They are kept in DRAM as image "verify" of the
        arena (tt/decode/arena.py): every counter starts again from zero with it, so the image reaches over all packets' last words and the slots
        that must hold zeros; behind it only the host's feed flags are cleared.
        After a switch of programs the next step must be a reload()."""
        assert self.arena.size >= self.size
        self.l1 = self.arena.l1
        used = max((int(np.flatnonzero(self.mem.any((0, 1)))[-1]) + 1) * 4, M.ECO, M.LCNT + 1024, M.LDSA + SB.NB * S.L_SIZE, M.KL, M.TWH + 16384, M.FEND)
        if self.mem.shape[2] < self.arena.size // 4:  # its last page is a whole one
            self.mem = np.concatenate([self.mem, np.zeros((4, 110, self.arena.size // 4 - self.mem.shape[2]), np.uint32)], 2)
        self.arena.put("verify", self.mem, used, [a for a in [M.EVR + g * M.EVS for g in range(4)] if a >= used])
        self.arena.load("verify")

    def read(self):
        return np.stack([ttnn.to_torch(x).numpy().reshape(110, -1).astype(np.int64).astype(np.uint32) for x in ttnn.get_device_tensors(self.l1)])

    def role(self, c):
        r = self.r
        for n, cs in (("W", r.W), ("own", r.own), ("user", r.user), ("lane", r.lanes), ("hub", [r.hub]), ("K", r.d)):
            if c in cs:
                return f"{n}{cs.index(c)}"

    def parts(self, mem):
        """[4 chips] parts behind the first one of batches of rows that did not fit (s_d_map.h NU), since the image was loaded; the drafter's among them"""
        return mem[:, self.ix[self.r.d[SB.HUB]], (SB.DBLK + SB.SAVE) // 4 + 12].astype(np.int64) // (2 * SB.K)

    def cuts(self, mem):
        """[2]: choices of 511 groups whose cut lay outside the first window of scores, and all of them, since the image was loaded; chip 0's, all chips make the same"""
        w = (SB.DBLK + SB.SAVE) // 4 + 13
        return sum(mem[0, self.ix[self.r.d[SB.HUB - i if i < 3 else 18]], w : w + 2].astype(np.int64) for i in range(4))

    def stuck(self, mem):
        """waits that gave up: (chip, core's role, RISC, counter, wanted, had)"""
        names, out = {}, []
        for k, v in vars(M).items():
            if k.startswith("S_"):
                names[v] = names.get(v, "") + ("/" if v in names else "") + k
        for ch in range(4):
            for c in GRID:
                for who in range(3 if self.role(c) else 0):
                    a, want, had = mem[ch, self.ix[c], (M.STUCK + 16 * who) // 4 :][:3]
                    if a:
                        off = int(a) - self.l1.buffer_address()
                        near = max((k for k in names if k <= off), default=0)
                        out.append((ch, self.role(c), ["DM0", "DM1", "TR"][who], names[near] + f"+{off - near}" if off < 0x1000 else hex(off), int(want), int(had)))
        return out

    def xy(self, c):
        v = self.m.worker_core_from_logical_core(ttnn.CoreCoord(*c))
        return int(v.x) | int(v.y) << 8

    def _cbs(self):
        b8, b4, b16, f32 = ttnn.bfloat8_b, ttnn.bfloat4_b, ttnn.bfloat16, ttnn.float32
        W, V = crs(self.r.W), crs(self.r.own + self.r.user + [self.r.hub])

        def cb(cores, i, dt, shape):
            t = ttnn.Tile(shape)
            s = t.get_tile_size(dt)
            return ttnn.CBDescriptor(total_size=s, core_ranges=cores, format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=dt, page_size=s, tile=ttnn.TileDescriptor(t))])

        def sync(cores, i, pages):
            return ttnn.CBDescriptor(total_size=16 * pages, core_ranges=cores, format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.uint32, page_size=16)])

        c = [cb(W, *a) for a in ((0, b8, (32, 32)), (1, b8, (32, 16)), (2, b4, (32, 32)), (3, b16, (32, 32)), (9, b4, (32, 16)), (4, b16, (8, 32)), (5, b16, (16, 16)), (6, f32, (8, 32)), (10, f32, (32, 32)),
                                 (13, f32, (32, 32)), (14, f32, (16, 16)), (15, f32, (16, 32)), (18, b8, (16, 32)), (19, b16, (32, 32)), (20, b16, (16, 16)), (21, b16, (16, 32)))]  # fmt: skip
        KS = crs(self.r.k)
        c += [cb(KS, *a) for a in ((0, b16, (16, 32)), (1, b16, (32, 32)), (2, b16, (16, 32)), (5, f32, (32, 32)))] + [sync(KS, i, 8) for i in (3, 4, 6)]
        if self.dsa:
            D = crs(self.r.d)
            c += [cb(D, *a) for a in ((S.C_F32, f32, (32, 32)), (S.C_Q, b16, (16, 32)), (S.C_KEY, b8, (32, 16)), (S.C_L, b16, (32, 32)), (S.C_INT, ttnn.uint32, (32, 32)), (S.C_S, f32, (4, 16)), (S.C_O32, f32, (32, 32)),
                                      (S.C_ROW16, b16, (4, 16)), (S.C_INTO, ttnn.uint32, (16, 16)), (S.C_P, b16, (32, 32)), (S.C_B16, b16, (16, 16)), (S.C_H32, f32, (16, 32)), (S.C_F16, f32, (16, 16)))]  # fmt: skip
            c += [sync(D, S.KR, S.RINGP), sync(D, S.SA, 64), sync(D, S.SB, 64), sync(D, S.SC, 4)]
        c += [sync(W, 8, self.slots[0]), sync(W, 12, self.slots[1]), sync(W, 16, 8), sync(W, 17, 2), sync(W, 7, 2)]
        c += [cb(V, *a) for a in ((0, f32, (32, 32)), (4, f32, (32, 32)))]
        c += [cb(crs(self.r.own), *a) for a in ((1, f32, (16, 16)), (2, b16, (16, 16)), (3, f32, (16, 16)), (5, b16, (16, 16)), (6, b16, (16, 32)), (7, f32, (32, 32)), (12, b16, (16, 32)), (13, f32, (32, 32)), (14, f32, (16, 32)))]
        c += [cb(crs(self.r.user), 6, b16, (32, 32))]
        return c + [sync(V, i, 2) for i in (8, 9, 10, 11)]

    def program(self, chip, items, draft=False):
        r, m, P, N = self.r, self.m, ttnn.DataMovementProcessor, ttnn.NOC
        page = self.host_page if chip == 0 else 0
        common = [self.l1.buffer_address(), self.mbox.buffer_address(), items, len(self.items), chip, self.xy(r.hub), self.logits.buffer_address(), self.ropet.buffer_address(), page & 0xFFFFFFFF, page >> 32,
                  self.consts.buffer_address()]  # fmt: skip
        # the sparse layers' arguments (d_map.h) follow those of the kernels that take part in them
        box = lambda p, q: self.xy(p) | self.xy(q) << 16
        B = self.l1.buffer_address()
        sparse = [B + M.DBLK, B + M.LDSA, B + M.OSUM, B + M.S_DO, 0, chip, *[t.buffer_address() for t in self.pool], *self.pool_stride, box(r.d[0], r.d[15]), box(r.d[16], r.d[23])] + [self.xy(c) for c in r.d + r.lanes + r.W] + [self.lists.buffer_address()] if self.dsa else []
        at = [("DSA_ARG0", str(len(common)))]
        ks, K = [], ttnn.KernelDescriptor

        def add(src, cores, args, config, ct=(), common=common, defs=(), opt=None):
            ra = ttnn.RuntimeArgs()
            for x, y in cores:
                ra[x][y] = args((x, y))
            ks.append(K(kernel_source=KD + src, source_type=K.SourceType.FILE_PATH, core_ranges=crs(cores), compile_time_args=list(ct), defines=self.defs + list(defs), runtime_args=ra, common_runtime_args=common, config=config, **({"opt_level": opt} if opt else {})))

        def dm(noc, risc):
            return ttnn.DataMovementConfigDescriptor(processor=[P.RISCV_0, P.RISCV_1][risc], noc=[N.NOC_0, N.NOC_1][noc])

        def cc(to_dest, full=True, fidelity=ttnn.MathFidelity.HiFi4):  # full: all eight fp32 tiles of DEST at once
            modes = [ttnn.UnpackToDestMode.Default] * 64
            for i in to_dest:
                modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
            c = ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, math_approx_mode=False, fp32_dest_acc_en=True, dst_full_sync_en=full)
            c.unpack_to_dest_mode = ttnn._ttnn.program_descriptor.VectorUnpackToDestMode(modes)
            return c

        kc, kw = [self.xy(c) for c in r.k], common + [self.ring.buffer_address(), self.rings] + [self.xy(c) for c in r.W[::2]] + [self.xy(c) for c in r.k]
        own, user = [self.xy(c) for c in r.own], [self.xy(c) for c in r.user]
        a, b = self.xy((0, 0)), self.xy((10, 9))
        # the lanes first: the fabric connections are appended to kernel 0's arguments
        add("s_lane.cpp", r.lanes, lambda c: [r.lanes.index(c)] + own[r.lanes.index(c) :: 2], dm(1, 0), common=common + sparse, defs=at)
        if self.dsa:
            add("s_lane_take.cpp", r.lanes, lambda c: [r.lanes.index(c)], dm(0, 1), common=common + sparse, defs=at)
        for n in (0, 1):  # NoC of the bank reads
            cs = [c for c in r.W if r.noc[c] == n]
            add("s_read.cpp", cs, lambda c: [r.W.index(c) // 4, r.W.index(c) % 4], dm(n, 1 - n), ct=[self.fly, *self.slots, APRON])
            add("s_w_io.cpp", cs, lambda c: [r.W.index(c)] + own + [self.xy(p) for p in r.W[r.W.index(c) // 4 * 4 :][:4]] + kc + user, dm(1 - n, n), common=common + sparse, defs=at)
        add("s_w_c.cpp", r.W, lambda c: [r.W.index(c)], cc([13, 14, 15], False, ttnn.MathFidelity.HiFi3), ct=[*self.slots, APRON])
        add("s_own_dm.cpp", r.own, lambda c: [r.own.index(c), self.xy(r.lanes[r.own.index(c) & 1])] + user, dm(1, 0))
        add("s_own_prep.cpp", r.own, lambda c: [r.own.index(c)], dm(0, 1))
        add("s_own_c.cpp", r.own, lambda c: [r.own.index(c)], cc([0, 1, 14]))
        add("s_user_dm.cpp", r.user, lambda c: [r.user.index(c)] + kc, dm(1, 0))
        add("s_user_half.cpp", r.user, lambda c: [r.user.index(c)], dm(0, 1))
        add("s_user_c.cpp", r.user, lambda c: [], cc([0]))
        add("s_hub_dm.cpp", [r.hub], lambda c: [a & 0xFF, a >> 8, b & 0xFF, b >> 8, 110, self.xy(r.lanes[0])], dm(1, 0))
        add("s_hub_c.cpp", [r.hub], lambda c: [], cc([0]))
        at = [("DSA_ARG0", str(len(kw)))]
        # window and sparse kernels of a K core must fit the kernel buffer together (68.8 KB of text): the compute kernel for size. O2 (tests): that one
        # at O2, the data movement for size
        level = ttnn._ttnn.operations.experimental.fabric_mux.KernelBuildOptLevel
        alt = os.environ.get("HY41_SPEC_OPT") == "O2"
        opt = {"s_k_c.cpp": level.O2 if alt else level.Os} | ({"s_k_a.cpp": level.Os, "s_k_b.cpp": level.Os} if alt else {})
        if draft:  # no window layers
            opt = {}
        for src, cfg in (("s_k_a.cpp", dm(0, 1)), ("s_k_b.cpp", dm(1, 0)), ("s_k_c.cpp", cc([5] + ([S.C_F32, S.C_INT] if self.dsa else []), False, ttnn.MathFidelity.HiFi3))):
            if draft:
                add(src, r.d, lambda c: [r.d.index(c)], cfg, common=kw + sparse, defs=at + [("K_SPARSE_ONLY", "1")])
                continue
            if self.swa or self.dsa:
                add(src, r.k, lambda c: [r.d.index(c)], cfg, common=kw + sparse, defs=at, opt=opt.get(src))
            if self.dsa:
                add(src, r.d[U:], lambda c: [r.d.index(c)], cfg, common=kw + sparse, defs=at + [("K_SPARSE_ONLY", "1")], opt=opt.get(src))
        p = ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=self._cbs())
        nid = lambda i: m.get_fabric_node_id(ttnn.MeshCoordinate(0, i % 4))
        for h, c in enumerate(r.lanes):
            for d in (1, 3):  # to the right, to the left
                p.kernels[0].runtime_args[c[0]][c[1]].extend(ttnn.setup_fabric_connection(m, nid(chip), nid(chip + d), h, p, ttnn.CoreCoord(*c)))
        return p

    def run(self, n=None, defs=()):
        """the pass. n: only the first items. defs: other kernels from the same sources, over the same L1 image"""
        if n is not None:
            no_cut(self.runs, n, self.slots[0])
        self._go(self.nv if n is None else n, defs, False)

    def draft(self):
        """after a pass: accepts its rows, drafts, lays out the rows of the next pass"""
        self._go(len(self.items) - self.nv, [("DFLY", "1")], True)

    def _go(self, n, defs, draft):
        d, own = ttnn.MeshProgramDescriptor(), self.defs
        self.defs = own + list(defs)
        for c in range(4):
            k = ttnn.MeshCoordinate(0, c)
            d[ttnn.MeshCoordinateRange(k, k)] = self.program(c, n, draft)
        self.defs = own
        ttnn.generic_op([self.l1, self.mbox, self.logits, self.ropet, self.consts, self.ring, self.lists, *([self.dw, self.rms] if self.drafts else []), *self.pool, *self.weights.values(), *([self.emb] if self.emb is not None else []), self.l1], d)


class Verify:
    """The pass beside the one-user step (tt/backend.py OneUser) whose state it uses. After a switch in either direction the next step must be a forced one"""

    def __init__(self, one, bail=0, drafter=False):
        self.one, self.m, self.trace, self.dtrace, self.rtrace = one, one.m, None, None, None
        body = [x for x in one.d.items if x[0] not in (START, HEAD)]
        self.d = Program(one.d, [x for x in one.d.items if x[0] == START] + body + [x for x in one.d.items if x[0] == HEAD], bail=bail, drafter=drafter)
        if one.loop:
            self.d.host_page = one.loop.host_addr(0)
        self.d.upload()

    def block(self, tokens, pos, slot=0, sampling=GREEDY, drafts=0, limit=0, flow=False):
        """the next pass reads tokens[2:] at pos, pos + 1, ..; tokens[0:2] are the two before them. Row i's result is the token for pos + i + 1.
        flow: rounds are under way and stay so (turns.py: two at most, so the loop has room for the reload).
        drafts: draft() follows this pass and every later one; its line is what tokens() gives (s.hpp L_ACC), and the host's rows follow from it"""
        n, o = len(tokens) - 2, self.one
        assert 1 <= n <= (drafts + 1 if drafts else U)
        if self.d.arena.load("verify"):
            ttnn.synchronize_device(self.m)  # the host's rows must not come before the image that clears their flags
        o.feed += 1
        o.forced += 1
        if o.forced % 8 == 0 and not (flow and o.loop and o.feed - o.loop.served < 32):  # the host's loop holds a limited number of reloads
            ttnn.synchronize_device(self.m)
        t = [int(x) for x in tokens]
        if o.loop:
            o.loop.reload(o.feed, [t[i : i + 3] if i < n else [PAD_ID] * 3 for i in range(16)], [3 * (i <= drafts) if drafts else int(i < n) for i in range(16)])  # 3: engram.cpp
        self.d.reload([t[i + 2] if i < n else PAD_ID for i in range(U)], [pos + i if i < n else -1 for i in range(U)], o.feed, [slot] * U, [sampling.temperature] * U, [sampling.seed] * U, drafts, limit, t[1])

    def step(self, blocking=False):
        """submits one pass; returns the feed number under which its tokens appear. Without a new block every row goes on by its own token"""
        if self.trace is None:
            self.d.run()
        else:
            ttnn.execute_trace(self.m, self.trace, cq_id=0, blocking=blocking)
        self.one.feed += 1
        return self.one.feed

    def capture(self):
        """after one untraced pass: the capture runs nothing"""
        t = ttnn.begin_trace_capture(self.m, cq_id=0)
        self.d.run()
        ttnn.end_trace_capture(self.m, t, cq_id=0)
        self.trace = t

    def draft(self, blocking=False):
        """after a pass: the drafter, which also lays out the next pass's rows. The first call runs without a trace, the second captures one"""
        if self.dtrace is None:
            self.d.draft()
            self.dtrace = 0
            return
        if self.dtrace == 0:
            t = ttnn.begin_trace_capture(self.m, cq_id=0)
            self.d.draft()
            ttnn.end_trace_capture(self.m, t, cq_id=0)
            self.dtrace = t
        ttnn.execute_trace(self.m, self.dtrace, cq_id=0, blocking=blocking)

    # ---- what tt/spec/loop.py calls, beside block()
    def round(self):
        """submits a pass and its drafter, as one trace after capture_round() -> the feed number of the line they publish"""
        if self.rtrace is None:
            self.d.run()
            self.d.draft()
        else:
            ttnn.execute_trace(self.m, self.rtrace, cq_id=0, blocking=False)
        self.one.feed += 1
        return self.one.feed

    def capture_round(self):
        """after one untraced round"""
        t = ttnn.begin_trace_capture(self.m, cq_id=0)
        self.d.run()
        self.d.draft()
        ttnn.end_trace_capture(self.m, t, cq_id=0)
        self.rtrace = t

    def raise_limit(self, limit):
        self.d.raise_limit(limit)

    def single(self, last3, pos, slot, sampling):
        self.block(last3, pos, slot, sampling)
        return int(self.tokens(self.step())[0])

    def line(self, feed, timeout_s=10.0):
        if timeout_s == 0 and self.one.loop.served < feed:
            return None
        return self.one.loop.tokens(feed, timeout_s or 1.0)

    def header(self):
        """the hub's step header: what the last program left (s.hpp HDR)"""
        return self.d.read()[0, self.d.ix[self.d.r.hub], M.HDR // 4 :][: M.HDR_BYTES // 4]

    def tokens(self, feed, timeout_s=10.0):
        """the ids by row; a row not in use has none (0x1ffff)"""
        return self.one.loop.tokens(feed, timeout_s)[:U]

    def read_logits(self):
        """[8, 120832] of the last pass"""
        return self.d.read_logits()

    def close(self):
        if self.trace is not None:
            ttnn.release_trace(self.m, self.trace)
        for t in (self.dtrace, self.rtrace):
            if t:
                ttnn.release_trace(self.m, t)
        self.trace = self.dtrace = self.rtrace = None
