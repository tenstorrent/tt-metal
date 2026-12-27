"""The resident decode program: core roles, L1 image (constants, tables) and program descriptors. See tt/kernels/dec.hpp."""
import os
import re

import numpy as np
import torch

import ttnn
from models.autoports.tencent_hy4_1_flash.tt.cores import w_cores
from models.autoports.tencent_hy4_1_flash.tt.weights import layout as L
from models.autoports.tencent_hy4_1_flash.tt.weights.device import Weights

KD = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "kernels/")
GRID = [(x, y) for y in range(10) for x in range(11)]
SWA, DSA, MOE, DENSE, START, ENG, HEAD = range(7)
SWITCHES = dict(dsa=[("DSA_FAST", "1")], lists=[("DSA_LISTS", "1")], late=[("KV_LATE", "1")], page=[("KV_PAGE", "1")], eng=[("ENG_EARLY", "1")], ring=[])  # HY41_STEP1=name,name (default dsa,ring,page; empty: none): changes of the one-user program; the others are off (DESIGN.md, "The gap to the floor, one user")
BURST, APRON = 16384, 8192


def _offsets(src=None):
    """the uint32 constants of dec.hpp, so there is one map"""
    env = {}
    src = src or open(KD + "k_map.h").read() + open(KD + "dec.hpp").read().replace("kmap::", "")
    for body in re.findall(r"constexpr uint32_t ([^;(]*);", src):
        for part in body.split(","):
            k, v = part.split("=")
            env[k.strip()] = eval(v, {}, env)
    for body in re.findall(r"enum \w+ : uint32_t \{([^}]*)\}", src):
        for i, k in enumerate(x.strip() for x in body.split(",") if x.strip() and "=" not in x):
            env[k] = i
    return type("M", (), env)


M = _offsets()
S = _offsets(re.sub(r"//.*", "", open(KD + "d_map.h").read()))  # the sparse attention's block on its K cores


def tile(rows):
    """up to [32, 32] fp32 -> 1024 values in face order"""
    t = np.zeros((32, 32), np.float32)
    t[: len(rows)] = rows
    return np.ascontiguousarray(t.reshape(2, 16, 2, 16).transpose(0, 2, 1, 3)).reshape(-1)


def word_of(p):
    return p // 32 * 1024 + p % 32 // 8 * 256 + p % 8 // 2 * 64 + p % 2


def rope_table():
    """[1, 1, 2048, 256] fp32: pages 0-1023 the angles of 1024 p, then of p. cos, sin (each value twice) at 1e4, then at 1e7"""
    p = np.concatenate([np.arange(1024) * 1024.0, np.arange(1024)])[:, None]
    out = []
    for theta in (1e4, 1e7):
        a = p * theta ** (-np.arange(0, 64, 2) / 64)
        out += [np.cos(a).repeat(2, 1), np.sin(a).repeat(2, 1)]
    return np.ascontiguousarray(np.concatenate(out, 1), np.float32)[None, None]


def ring_pages(rows):
    """[1024, 640] bf16 bits (latent 512, k_rot high 64, low 64; row = position % 1024) -> the 32 DRAM pages of a ring, uint32"""
    x = rows.reshape(32, 2, 16, 20, 2, 16)
    return np.ascontiguousarray(x.transpose(0, 3, 1, 4, 2, 5)).reshape(32, -1).view(np.uint32)


def hi_lo(x):
    """fp32 -> two bf16 whose sum is x to 16 bits, along the last axis"""
    h = bf16(x)
    return np.concatenate([h, bf16(x - (h.astype(np.uint32) << 16).view(np.float32))], -1)


def key_pages(x):
    """[blocks, 16, 128] keys -> bfp8 pages [blocks, 2176 bytes]: four [16 x 32] tiles. Never the byte 0x80: the unpacker reads a
    negative zero as a huge number"""
    v = x.reshape(-1, 16, 4, 2, 16).transpose(0, 2, 3, 1, 4)  # tile, face, row, 16
    e = np.floor(np.log2(np.maximum(np.abs(v).max(-1), 1e-30))).astype(np.int32)
    m = np.clip(np.rint(np.abs(v) * np.exp2(6.0 - e)[..., None]), 0, 127).astype(np.uint8)
    m |= ((v < 0) & (m > 0)).astype(np.uint8) << 7
    return np.concatenate([(e + 127).astype(np.uint8).reshape(len(v), 4, 32), m.reshape(len(v), 4, 512)], -1).reshape(len(v), -1)


def crs(cores):
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in cores])


def bf16(x):
    """fp32 -> bfloat16 bits, to nearest even"""
    u = np.ascontiguousarray(x, np.float32).view(np.uint32)
    return ((u + 0x7FFF + (u >> 16 & 1)) >> 16).astype(np.uint16)


class Roles:
    def __init__(self):
        self.noc = {c: n for bank in w_cores() for c, n in bank}
        self.W = list(self.noc)  # bank * 4 + reader
        self.lanes = [(4, 0), (5, 0)]
        free = [c for c in GRID if c not in self.noc and c not in self.lanes]
        near = sorted(free, key=lambda c: abs(c[0] - 5) + abs(c[1] - 4.6))
        self.root, self.topk = near[0], near[1]
        free = [c for c in free if c not in (self.root, self.topk)]
        # K cores: 16 for the attention over the sliding window, these and 8 more for the sparse one, which multicasts to the two boxes
        self.k = [(x, y) for y in range(6, 10) for x in range(2, 6)]
        self.d = self.k + [(x, y) for y in (7, 8) for x in range(7, 11)]
        free = [c for c in free if c not in self.d]
        self.own, self.lat = free[:48], free[48]  # owners, latent core


class Hc:
    """what a boundary needs of the half-layer that follows it, and of the output norm of the one before"""

    def __init__(self, ck):
        self.w = lambda n: ck.raw(n).float().numpy()

    def after(self, l, attn):
        p = f"model.layers.{l}."
        if attn:
            return self.w(p + "self_attn.post_proj_norm.weight"), *self.start(l, False)
        if l == 41:
            return self.w(p + "mlp.combine_output_norm.weight"), *self.end()
        out = self.w(p + ("mlp.post_fc2_norm.weight" if l == 0 else "mlp.combine_output_norm.weight"))
        return out, *self.start(l + 1, True)

    def start(self, l, attn):
        """fn [32, 3072], base [8], scale [2], input norm of a half-layer"""
        p = f"model.layers.{l}."
        hc, n = (p + "hc_attn_layer.hc_pre.hc_", p + "input_layernorm.weight") if attn else (p + "hc_mlp_layer.hc_pre.hc_", p + "post_attention_layernorm.weight")
        return self.w(hc + "fn").reshape(32, 3072), self.w(hc + "base"), self.w(hc + "scale"), self.w(n)

    def end(self):
        """the same for the LM head: four weights and one scale, nothing to add back"""
        p, z = "model.hc_head.hc_head_", np.zeros(4, np.float32)
        return np.concatenate([self.w(p + "fn").reshape(16, 3072), np.zeros((16, 3072), np.float32)]), np.r_[self.w(p + "base").reshape(-1), z], np.r_[self.w(p + "scale").reshape(-1), z[:1]], self.w("model.norm.weight")

    def boundary(self, kind, l):
        if kind in (START, ENG):
            return np.zeros(3072, np.float32), *self.start(l, True)
        return self.after(l, kind in (SWA, DSA))


def half_layers(layers, start=False, head=False):
    """the item list of whole layers"""
    out = [(START, layers[0])] if start else []
    for l in layers:
        out += [(ENG, l)] if l in L.ENGRAM else []
        out += [(DSA if l in L.DSA else SWA, l), (MOE if l else DENSE, l)]
    return out + ([(HEAD, L.HEAD)] if head else [])


def no_cut(runs, items, slots):
    """for a program cut short after so many items. The weights of a layer's consecutive items are read as one stretch, booked on the first of them (runs), into a ring of
    `slots` bursts: if the program ends inside it and the rest does not fit, the readers wait for ever"""
    for x in runs:
        if x["first"] < items <= x["last"]:
            rest = -(-x["n"] // BURST) - x["ends"][items - 1 - x["first"]] // BURST
            assert rest <= slots, f"a program of {items} items ends inside layer {x['layer']}: {rest} bursts of its weights would never be taken and the ring holds {slots}, so it would hang; end with a layer: {x['last'] + 1} items"


class Decode:
    """items: [(kind, layer)], the table of half-layers this program runs through"""

    def __init__(self, m, ck, items, slots=(48, 16), fly=3, bail=0, weights=None, rings=1, arena=None, pool_blocks=64):
        """arena: L1 shared with other programs (arena.py), else an allocation of its own. pool_blocks: blocks of 256 tokens of the
        sparse layers' latents and keys"""
        self.arena = arena
        self.m, self.items, self.r, self.slots, self.fly = m, items, Roles(), slots, fly
        self.defs = [("DEC_BAIL", str(bail))] if bail else []
        on = [s for s in os.environ.get("HY41_STEP1", "dsa,ring,page").split(",") if s]
        self.defs += [x for s in on for x in SWITCHES[s]]
        if "ring" in on and slots == (48, 16):  # the experts' ring holds one expert, the other weights' ring all the rest
            self.slots = slots = 56, 8
        assert M.RINGS + (slots[0] + slots[1]) * BURST + APRON <= M.EVR
        self.size = M.PM_TOP + 4 * M.PM_GEN
        self.mem = np.zeros((4, 110, self.size // 4), np.uint32)
        self.ix = {c: i for i, c in enumerate(GRID)}
        self.w = (weights or Weights(m, ck)).layers(sorted({l for k, l in items if k != START}))
        self.weights, self.off = self.w.buf, self.w.off
        self.hc = Hc(ck)
        self.emb = self.w.embedding() if any(k == START for k, _ in items) else None
        self._constants(ck)
        self.host_page = 0  # TokenLoop.host_addr(0): where chip 0 publishes the sampled tokens
        one = lambda n: torch.zeros((1, n), dtype=torch.int32)
        kw = dict(dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=m, mesh_mapper=ttnn.ReplicateTensorToMesh(m))
        mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, ttnn.ShardSpec(crs([self.r.root]), [1, 16], ttnn.ShardOrientation.ROW_MAJOR))
        self.mbox = ttnn.from_torch(one(16), memory_config=mc, **kw)
        self.reloads = 0
        # latents and rotated keys of the sliding-window layers: per layer (in table order) and slot a ring of 1024 positions, 32 pages
        self.swa, self.rings = [l for k, l in items if k == SWA], rings
        self.ring = ttnn.from_torch(torch.zeros((1, 1, max(len(self.swa), 1) * rings * 32, 10240), dtype=torch.int32), memory_config=ttnn.DRAM_MEMORY_CONFIG, **kw)
        self._pool(pool_blocks, kw)
        self.logits = ttnn.from_torch(torch.zeros((1, 1, 32, 960), dtype=torch.int32), memory_config=ttnn.DRAM_MEMORY_CONFIG, **kw)
        self.ropet = ttnn.from_torch(torch.from_numpy(rope_table().view(np.int32)), memory_config=ttnn.DRAM_MEMORY_CONFIG, **kw)

    def _pool(self, blocks, kw):
        """DRAM of the sparse layers, see tt/kernels/d_map.h"""
        self.dsa = [l for k, l in self.items if k == DSA]
        self.pool_blocks, self.key_pages, n = blocks, -(-blocks // 8) * 8, max(len(self.dsa), 1)
        if not self.dsa:
            blocks, self.key_pages = 1, 8
        self.pool_stride = blocks * 2 * S.GROUP, self.key_pages // 8 * S.KEYPAGE  # bytes of a layer in each bank
        new = lambda pages, size: ttnn.empty((1, 1, pages, size // 4), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.m, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        self.table = np.zeros((16, S.PTPAGE // 2), np.uint16)
        self.pool = [new(n * blocks * 16, S.GROUP), new(n * self.key_pages, S.KEYPAGE), new(n * 16, S.PARTPAGE), new(16, S.PTPAGE)]
        self._to_all(self.table, self.pool[3])

    def _to_all(self, a, t):
        """host array -> an existing replicated tensor, in order with the programs"""
        a = torch.from_numpy(np.ascontiguousarray(a).view(np.int32)).reshape(t.shape[0], t.shape[1], t.shape[2], t.shape[3])
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(a, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(self.m)), t)

    def write_table(self, slot, first_col, blocks):
        """page table of a slot: column c = pool block of its tokens 256 c .. 256 c + 255. Seen by the steps submitted after this"""
        b = np.asarray(blocks)
        assert b.min(initial=0) >= 0 and b.max(initial=0) < self.pool_blocks
        self.table[slot, first_col : first_col + len(b)] = b
        self._to_all(self.table, self.pool[3])

    def reload(self, token, pos, feed, slot=0, temperature=0.0, seed=0):
        """the next step consumes `token` at `pos` with the engram rows of `feed`; later steps go on by themselves"""
        self.reloads += 1
        a = np.zeros(16, np.uint32)
        inv = np.float32(1 / temperature if temperature > 0 else 1).view(np.uint32)
        a[: M.MB_WORDS] = [self.reloads, token, pos, feed, slot, inv, int(temperature > 0), seed & 0xFFFFFFFF, seed >> 32 & 0xFFFFFFFF]
        h = ttnn.from_torch(torch.from_numpy(a.view(np.int32))[None], dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(self.m))
        ttnn.copy_host_to_device_tensor(h, self.mbox)

    def read_logits(self):
        """[120832] of the last step"""
        x = [ttnn.to_torch(t).numpy().reshape(-1)[:30208] for t in ttnn.get_device_tensors(self.logits)]
        return np.concatenate(x).astype(np.int64).astype(np.uint32).view(np.float32)

    def at(self, chip, core, off, dtype=np.float32):
        return self.mem[chip, self.ix[core]].view(dtype)[off // np.dtype(dtype).itemsize :]

    def put(self, cores, off, a, chip=slice(None)):
        a = np.ascontiguousarray(a)
        a = a.reshape(-1).view(np.uint32)
        for c in cores:
            self.mem[chip, self.ix[c], off // 4 : off // 4 + a.size] = a

    def _constants(self, ck):
        r, hc, w = self.r, self.hc, self.hc.w
        count, runs = {}, []
        for i, (kind, l) in enumerate(self.items):
            sub = count[kind] = count.get(kind, -1) + 1
            if kind in (SWA, DSA):  # one list for both: the q norms
                sub = sum(k in (SWA, DSA) for k, _ in self.items[:i])
            if kind != HEAD:
                out_norm, fn, base, scale, n2 = hc.boundary(kind, l)
                # the matmul unpacker truncates to 10 mantissa bits: half a unit added here makes it round
                fn = (np.ascontiguousarray(fn).view(np.uint32) + np.uint32(0x1000)).view(np.float32)
                c = M.CONSTS + i * M.CONST_BYTES
                for k, core in enumerate(r.own):
                    h = slice(64 * k, 64 * k + 64)
                    self.put([core], c + M.C_F, np.concatenate([tile(fn[:, h][:, :32]), tile(fn[:, h][:, 32:]), out_norm[h], n2[h]]))
                self.put([r.root], M.HCB + i * 64, np.concatenate([base, scale]))
            if kind in (SWA, DSA):
                a = f"model.layers.{l}.self_attn."
                self.put([r.root], M.QWS + sub * 4096, w(a + "q_a_layernorm.weight"))
                sink = np.exp(w(a + "learnable_sink_param"))
                if kind == SWA:
                    self.put([r.lat], M.LNW + sub * 2048, w(a + "kv_a_layernorm.weight"))
                    for c in range(4):
                        self.put(r.k, M.KSINK + sub * 64, hi_lo(sink.reshape(4, 16))[c], c)
                else:
                    self._sparse_constants(w, a, count[kind])
            elif kind == MOE:
                b = w(f"model.layers.{l}.mlp.gate.e_score_correction_bias").reshape(-1)
                self.put([r.topk], M.TBIAS + sub * 2048, b)
                for c in range(4):
                    for o in (6, 7):
                        self.put([r.own[o]], M.BIAS + sub * 256, b[128 * c + 64 * (o - 6) :][:64], c)
            elif kind == ENG:
                p = f"model.layers.{l}.engram_layer."
                bias = np.stack([w(p + f"key_projs.{m}.bias") for m in range(4)] + [w(p + "value_proj.bias")]) / 4
                nn = np.stack([w(p + f"norm_key.{m}.weight") * w(p + f"norm_query.{m}.weight") for m in range(4)])
                gamma = w(p + "unified_pre_gamma")
                sg = np.stack([w(p + f"unified_per_hc_scales.{m}") * gamma for m in range(4)])
                for k, core in enumerate(r.own):
                    h = slice(64 * k, 64 * k + 64)
                    rows = lambda a: a[:, h].reshape(4, 4, 16).transpose(1, 0, 2).reshape(-1)  # face: row 4 g + i = values 16 g.. of stream i
                    self.put([core], M.EB4 + sub * 4096, bias[:, h])
                    self.put([core], M.ECE + sub * 4096, np.concatenate([rows(nn), rows(sg), rows(np.repeat(gamma[None], 4, 0))]))
            # extents: consecutive items of a layer are read as one
            segs = [] if kind == START else L.head(0, 0, 0) if kind == HEAD else [L.engram, L.attention, L.mlp][{ENG: 0, SWA: 1, DSA: 1}.get(kind, 2)](l, 0, 0, 0)
            n = sum(s.bytes for s in segs)
            skip = 0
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
            self.rows = getattr(self, "rows", []) + [[kind, i, sub]]
        by = {x["first"]: x for x in runs}
        lasts = {x["last"] for x in runs}
        self.runs = runs
        for i, (kind, l) in enumerate(self.items):
            x = by.get(i)
            for rd in range(4):
                static = self.weights[l].buffer_address() + self.off[l]["streams"][rd][0] + x["skip"] if x else 0
                experts = self.emb.buffer_address() if kind == START else self.weights[l].buffer_address() + self.off[l]["expert_base"]
                row = np.array(self.rows[i] + [static, -(-x["n"] // BURST) if x else 0, experts, int(i in lasts), 0], np.uint32)
                self.put([c for c in GRID if (r.W.index(c) % 4 if c in r.noc else 0) == rd], M.TABLE + i * 32, row)
            if kind == DSA:  # exp(sink) of the head of each W core
                sink = np.exp(hc.w(f"model.layers.{l}.self_attn.learnable_sink_param")).reshape(4, 8)
                for c in range(4):
                    for j, core in enumerate(r.W):
                        self.put([core], M.TABLE + i * 32 + 4 * M.T_SINK, sink[c, j // 4 : j // 4 + 1], c)
        # receive buffers that announce themselves by their last word start out as "nothing here"
        none = np.array([M.EMPTY], np.uint32)
        for d in range(16):
            self.put(r.W, M.OL + d * 64 + 60, none)
            for h in range(16):
                self.put([r.k[d]], M.KBLK + M.OFF_Q + d * M.SLOT + 512 + h * 32 + 28, none)
        assert S.DBLK + S.SIZE <= M.EVR and len(self.items) <= 128 and M.CONSTS + len(self.items) * M.CONST_BYTES <= self.size

    def _sparse_constants(self, w, a, n):
        """layer number n of the sparse layers: norm of the latents on HOME, what pools the keys on core n"""
        r, c = self.r, a + "compressed_indexer."
        self.put(r.d, S.DBLK + S.ONES, bf16(np.ones(1024)))
        self.put([r.d[S.HOME]], S.DBLK + S.LATW + n * 2048, w(a + "kv_a_layernorm.weight"))
        tiles = lambda x: bf16(x.T.reshape(4, 2, 16, 4, 2, 16).transpose(0, 3, 1, 4, 2, 5))
        ape = np.zeros((4, 2, 16, 16), np.float32)  # four [16 x 32] tiles, token i in row 4 i
        ape[:, :, ::4] = w(c + "intra_group_ape").reshape(4, 4, 2, 16).transpose(1, 2, 0, 3)
        t = 3 * 1e7 ** (-np.arange(0, 64, 2) / 64)
        for off, x in ((S.KM_V, tiles(w(c + "key_value_projection.weight"))), (S.KM_G, tiles(w(c + "key_gate_projection.weight"))), (S.KN_T, w(c + "token_key_norm.weight")), (S.KN_K, w(c + "key_norm.weight")),
                       (S.ROPE3, np.concatenate([np.cos(t).repeat(2), np.sin(t).repeat(2)]).astype(np.float32)), (S.APE, ape)):  # fmt: skip
            self.put([r.d[n]], S.DBLK + off, x)

    def fill_pool(self, layer, slot, latent, k_rot, keys, part, send=True):
        """tests: a slot's tokens 0.. of a sparse layer: fp32 [n, 512], [n, 64], pooled keys [groups, 128], token keys of the
        unfinished group [0-3, 128]. The slot's table must be written; everything else in the pool is lost. send: False while more layers follow"""
        n, i, P = len(latent), self.dsa.index(layer), self.pool_blocks
        rows = np.zeros((-(-n // 256) * 256, 576), np.uint16)
        rows[:n] = np.concatenate([bf16(latent), bf16(k_rot)], 1)
        nb = len(rows) // 256
        k = np.zeros((nb * 64, 128), np.float32)
        k[: len(keys)] = keys
        if getattr(self, "pool_h", None) is None:
            self.pool_h = [np.zeros((4, t.shape[2], t.shape[3]), np.uint32) for t in self.pool[:3]]
        lat, key, tk = self.pool_h
        t = self.table[slot, :nb].astype(np.int64)
        rows, k = rows.reshape(nb, 16, 4, 4, 36, 16), k.reshape(nb, 16, 4, 128)  # block, group in block, chip, token, piece
        for c in range(4):
            lat[c].reshape(len(self.dsa), P, 16, -1)[i, t] = np.ascontiguousarray(rows[:, :, c].transpose(0, 1, 3, 2, 4)).reshape(nb, 16, -1).view(np.uint32)
            key[c].reshape(len(self.dsa), self.key_pages, -1)[i, t] = np.ascontiguousarray(key_pages(k[:, :, c])).view(np.uint32)
        if len(part):
            tk[:, i * 16 + slot].reshape(4, 4, 64)[:, : len(part)] = np.ascontiguousarray(bf16(part)).view(np.uint32)
        for a, d in zip(self.pool_h, self.pool if send else []):
            h = ttnn.from_torch(torch.from_numpy(a.view(np.int32))[:, None], dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ShardTensorToMesh(self.m, dim=0))
            ttnn.copy_host_to_device_tensor(h, d)

    def upload(self):
        if self.arena:
            assert self.arena.size >= self.size
            self.l1, self.full, regs = self.arena.l1, self.arena.full, [M.EVR + g * M.EVS for g in range(4)]
            used = (int(np.flatnonzero(self.mem.any((0, 1)))[-1]) + 1) * 4
            self.arena.put("one", self.mem, max(used, M.CONSTS), [a for a in regs + [a + 28672 for a in regs] if a >= used])
            return self.arena.load("one")
        if getattr(self, "l1", None) is not None:
            ttnn.deallocate(self.l1)
        full = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(10, 9))])
        mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, ttnn.ShardSpec(full, [1, self.size // 4], ttnn.ShardOrientation.ROW_MAJOR))
        self.full = full
        self.l1 = ttnn.from_torch(torch.from_numpy(self.mem.view(np.int32))[:, None], dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.m, memory_config=mc, mesh_mapper=ttnn.ShardTensorToMesh(self.m, dim=0))

    def fill_ring(self, layer, slot, first, latent, k_rot, send=True):
        """rows of positions first.. (fp32 [n, 512], [n, 64]) of an SWA layer; rows not given are lost"""
        a = np.zeros((self.ring.shape[-2] // 32, 1024, 640), np.uint16) if getattr(self, "ring_h", None) is None else self.ring_h
        self.ring_h = a
        a[self.swa.index(layer) * self.rings + slot, np.arange(first, first + len(latent)) % 1024] = np.concatenate([bf16(latent), hi_lo(k_rot)], 1)
        if not send:
            return
        x = np.concatenate([ring_pages(r) for r in a])[None, None]
        h = ttnn.from_torch(torch.from_numpy(x.view(np.int32)), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(self.m))
        ttnn.copy_host_to_device_tensor(h, self.ring)

    def read(self):
        return np.stack([ttnn.to_torch(x).numpy().reshape(110, -1).astype(np.int64).astype(np.uint32) for x in ttnn.get_device_tensors(self.l1)])

    def last(self, off, n=1, core=None):
        """words of one core of chip 0 (the root by default)"""
        w = self.read()[0, self.ix[core or self.r.root], off // 4 :][:n].copy()
        return int(w[0]) if n == 1 else w

    def stuck_report(self):
        k = self.stuck(self.read())
        if k:
            seen = {}
            for ch, c, role, who, *w in k:  # one line per kind of core, RISC and wait
                seen.setdefault((role.rstrip("0123456789"), who, *w), []).append(f"{ch}:{role}")
            print(f"RES STUCK {len(k)} waits")
            for (role, who, name, want, had), cs in sorted(seen.items(), key=lambda x: str(x[0])):
                print(f"RES   {role:5s} {who} {name} wanted {want} had {had}: {len(cs)} cores, {cs[:6]}")
        return bool(k)

    def stuck(self, mem):
        """waits that gave up: (chip, core, role, RISC, counter, wanted, had)"""
        names = {v: k for k, v in vars(M).items() if k.startswith("S_")}
        role = {c: "W" for c in self.r.W} | {c: "own" for c in self.r.own} | {c: "lane" for c in self.r.lanes} | {c: "K" for c in self.r.d} | {self.r.root: "root", self.r.topk: "topk", self.r.lat: "lat"}
        out = []
        for ch in range(4):
            for c in role:
                for who in range(3):
                    a, want, had = mem[ch, self.ix[c], (M.STUCK + 16 * who) // 4 :][:3]
                    if a:
                        off = int(a) - self.l1.buffer_address()
                        out.append((ch, c, f"{role[c]}{(self.r.W if c in self.r.W else self.r.own if c in self.r.own else self.r.lanes if c in self.r.lanes else self.r.d if c in self.r.d else [c]).index(c)}", ["DM0", "DM1", "TR"][who], names.get(off, hex(off)), int(want), int(had)))
        return out

    def xy(self, c):
        v = self.m.worker_core_from_logical_core(ttnn.CoreCoord(*c))
        return int(v.x) | int(v.y) << 8

    def _cbs(self):
        b8, b4, b16, f32 = ttnn.bfloat8_b, ttnn.bfloat4_b, ttnn.bfloat16, ttnn.float32
        W, V = crs(self.r.W), crs(self.r.own + [self.r.root, self.r.topk, self.r.lat])

        def cb(cores, i, dt, shape, pages=1):
            s = ttnn.Tile(shape).get_tile_size(dt)
            return ttnn.CBDescriptor(total_size=s * pages, core_ranges=cores, format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=dt, page_size=s, tile=ttnn.TileDescriptor(ttnn.Tile(shape)))])

        def sync(cores, i, pages):
            return ttnn.CBDescriptor(total_size=16 * pages, core_ranges=cores, format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.uint32, page_size=16)])

        c = [cb(W, *a) for a in ((0, b8, (32, 32)), (1, b8, (32, 16)), (2, b4, (32, 32)), (3, b16, (32, 32)), (9, b4, (32, 16)), (4, b16, (1, 32)), (6, f32, (1, 32)), (10, f32, (32, 32)),
                                 (13, f32, (32, 32)), (14, f32, (16, 16)), (15, b16, (16, 16)),
                                 (18, b8, (16, 32)), (5, b16, (16, 16)), (19, b16, (32, 32)))]  # fmt: skip
        c += [sync(W, 8, self.slots[0]), sync(W, 12, self.slots[1]), sync(W, 16, 8), sync(W, 17, 2)]
        c += [cb(V, *a) for a in ((0, f32, (32, 32)), (1, f32, (32, 32)), (2, f32, (16, 32)), (3, f32, (16, 32)), (4, f32, (32, 32)), (5, b16, (1, 32)), (6, b16, (16, 16)),
                                  (12, f32, (16, 16)), (13, b16, (32, 32)))]  # fmt: skip
        if self.dsa:
            D = crs(self.r.d)
            c += [cb(D, *a) for a in ((S.C_F32, f32, (32, 32)), (S.C_Q, b16, (16, 32)), (S.C_KEY, b8, (32, 16)), (S.C_L, b16, (32, 32)), (S.C_INT, ttnn.uint32, (32, 32)), (S.C_S, f32, (4, 16)), (S.C_O32, f32, (32, 32)),
                                      (S.C_ROW16, b16, (4, 16)), (S.C_INTO, ttnn.uint32, (16, 16)), (S.C_P, b16, (32, 32)), (S.C_B16, b16, (16, 16)), (S.C_H32, f32, (16, 32)), (S.C_F16, f32, (16, 16)))]  # fmt: skip
            c += [sync(D, S.KR, S.RINGP), sync(D, S.SA, 64), sync(D, S.SB, 64), sync(D, S.SC, 4)]
        KS = crs(self.r.k)
        c += [cb(KS, *a) for a in ((0, b16, (16, 32)), (1, b16, (32, 32)), (2, b16, (16, 32)))] + [sync(KS, i, 8) for i in (3, 4)]
        return c + [sync(V, i, 2) for i in (8, 9, 10, 11)]

    def program(self, chip, items):
        no_cut(self.runs, items % len(self.items), self.slots[0])
        r, m, P, N = self.r, self.m, ttnn.DataMovementProcessor, ttnn.NOC
        B = self.l1.buffer_address()
        page = self.host_page if chip == 0 else 0
        common = [B, self.mbox.buffer_address(), items, len(self.items), chip, self.xy(r.root), self.xy(r.topk), self.logits.buffer_address(), self.ropet.buffer_address(), page & 0xFFFFFFFF, page >> 32]
        # the sparse attention's arguments (d_map.h) follow those of the kernels that take part in it
        box = lambda p, q: self.xy(p) | self.xy(q) << 16
        sparse = [B + S.DBLK, B + S.LBLK, B + M.OSUM, B + M.S_OL, 0, chip, *[t.buffer_address() for t in self.pool], *self.pool_stride, box(r.d[0], r.d[15]), box(r.d[16], r.d[23])] + [self.xy(c) for c in r.d + r.lanes + r.W]
        ks, K = [], ttnn.KernelDescriptor

        def add(src, cores, args, config, ct=(), defs=(), common=common):
            ra = ttnn.RuntimeArgs()
            for x, y in cores:
                ra[x][y] = args((x, y))
            ks.append(K(kernel_source=KD + src, source_type=K.SourceType.FILE_PATH, core_ranges=crs(cores), compile_time_args=list(ct), defines=list(defs) + self.defs, runtime_args=ra, common_runtime_args=common, config=config))

        def dm(noc, risc):
            return ttnn.DataMovementConfigDescriptor(processor=[P.RISCV_0, P.RISCV_1][risc], noc=[N.NOC_0, N.NOC_1][noc])

        def cc(to_dest, fidelity=ttnn.MathFidelity.HiFi4):
            modes = [ttnn.UnpackToDestMode.Default] * 64
            for i in to_dest:
                modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
            c = ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, math_approx_mode=False, fp32_dest_acc_en=True)
            c.unpack_to_dest_mode = ttnn._ttnn.program_descriptor.VectorUnpackToDestMode(modes)
            return c

        own = [self.xy(c) for c in r.own]
        kl = [self.xy(c) for c in r.k + [r.lat]]
        a, b = self.xy((0, 0)), self.xy((10, 9))
        at = ("DSA_ARG0", str(len(common)))
        # lanes first: the fabric connections are appended to kernel 0's arguments
        add("dec_lane.cpp", r.lanes, lambda c: [r.lanes.index(c)], dm(1, 0), defs=[("SEND", "1"), at], common=common + sparse)
        add("dec_lane.cpp", r.lanes, lambda c: [r.lanes.index(c)] + [a & 0xFF, a >> 8, b & 0xFF, b >> 8, 110], dm(0, 1), defs=[("SEND", "0"), at], common=common + sparse)
        for n in (0, 1):  # NoC of the bank reads
            cs = [c for c in r.W if r.noc[c] == n]
            add("dec_read.cpp", cs, lambda c: [r.W.index(c) // 4, r.W.index(c) % 4], dm(n, 1 - n), ct=[self.fly, *self.slots, APRON])
            add("dec_w_io.cpp", cs, lambda c: [r.W.index(c)] + own + [self.xy(p) for p in r.W[r.W.index(c) // 4 * 4 :][:4]] + kl, dm(1 - n, n), defs=[at], common=common + sparse)
        add("dec_w_c.cpp", r.W, lambda c: [r.W.index(c)], cc([13, 14], getattr(ttnn.MathFidelity, os.environ.get("HY41_W_FID", "HiFi3"))), ct=[*self.slots, APRON], defs=[("HAS_SPARSE", str(int(bool(self.dsa))))])
        add("dec_own_dm.cpp", r.own, lambda c: [r.own.index(c), self.xy(r.lanes[r.own.index(c) & 1])], dm(1, 0))
        add("dec_own_prep.cpp", r.own, lambda c: [], dm(0, 1))
        add("dec_own_c.cpp", r.own, lambda c: [r.own.index(c)], cc([0, 12]))
        add("dec_root_dm.cpp", [r.root], lambda c: [a & 0xFF, a >> 8, b & 0xFF, b >> 8, 110, self.xy(r.lanes[0])], dm(1, 0))
        add("dec_root_c.cpp", [r.root], lambda c: [], cc([0, 12]))
        add("dec_topk_dm.cpp", [r.topk], lambda c: [], dm(1, 0))
        add("dec_topk_half.cpp", [r.topk], lambda c: [], dm(0, 1))
        add("dec_topk_c.cpp", [r.topk], lambda c: [], cc([0]))
        add("dec_lat_dm.cpp", [r.lat], lambda c: kl[:16], dm(1, 0))
        add("dec_lat_c.cpp", [r.lat], lambda c: [], cc([0]))
        # K cores: k_common.h has their arguments
        kc = [B + M.KBLK, 0, self.ring.buffer_address(), 0, 0] + [v & 0xFF | v >> 8 << 16 for v in kl[:16] + [self.xy(c) for c in r.W]] + [B, items, len(self.items), self.rings]
        ct = [1, 1, 0, 0, 1, 2, 3, 4]
        if self.dsa:  # kd_*.cpp: the same kernels with the sparse layers' in the same loop
            for src, cfg in (("kd_a.cpp", dm(0, 1)), ("kd_b.cpp", dm(1, 0)), ("kd_c.cpp", cc([S.C_F32, S.C_INT], ttnn.MathFidelity.HiFi3))):
                defs = [("DEC_K", "1"), ("DSA_ARG0", str(len(kc)))]
                add(src, r.k, lambda c: [r.d.index(c)], cfg, ct=ct, defs=defs, common=kc + sparse)
                add(src, r.d[16:], lambda c: [r.d.index(c)], cfg, ct=ct, defs=defs + [("KD_SPARSE_ONLY", "1")], common=kc + sparse)
        else:
            for src, cfg in (("k_a.cpp", dm(0, 1)), ("k_b.cpp", dm(1, 0)), ("k_compute.cpp", cc([], ttnn.MathFidelity.HiFi3))):
                add(src, r.k, lambda c: [r.k.index(c)], cfg, ct=ct, defs=[("DEC_K", "1")], common=kc)
        p = ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=self._cbs())
        nid = lambda i: m.get_fabric_node_id(ttnn.MeshCoordinate(0, i % 4))
        for h, c in enumerate(r.lanes):
            for d in (1, 3):  # to the right, to the left
                p.kernels[0].runtime_args[c[0]][c[1]].extend(ttnn.setup_fabric_connection(m, nid(chip), nid(chip + d), h, p, ttnn.CoreCoord(*c)))
        return p

    def run(self, n=None):
        d = ttnn.MeshProgramDescriptor()
        for c in range(4):
            k = ttnn.MeshCoordinate(0, c)
            d[ttnn.MeshCoordinateRange(k, k)] = self.program(c, n or len(self.items))
        ttnn.generic_op([self.l1, self.mbox, self.logits, self.ropet, self.ring, *self.pool, *self.weights.values(), *([self.emb] if self.emb is not None else []), self.l1], d)
