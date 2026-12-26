"""The resident decode program for 16 users: core roles, L1 image, constants in DRAM and program descriptors. See tt/kernels/u.hpp
and DECODE16.md. The item list, the weights and the host-side helpers are those of the one-user program (tt/decode)."""
import os
import re

import numpy as np
import torch

import ttnn
from models.autoports.tencent_hy4_1_flash.tt.decode import program as one
from models.autoports.tencent_hy4_1_flash.tt.decode.program import APRON, BURST, DENSE, DSA, ENG, GRID, HEAD, KD, MOE, START, SWA, Hc, S, bf16, crs, half_layers, rope_table  # noqa: F401
from models.autoports.tencent_hy4_1_flash.tt.weights import layout as L
from models.autoports.tencent_hy4_1_flash.tt.weights.device import Weights

U = 16


def _offsets():
    """the uint32 constants of u.hpp, u_dsa.hpp and u_guess.hpp, so there is one map"""
    src, env = "".join(re.sub(r"//.*", "", open(KD + n).read()) for n in ("u.hpp", "u_dsa.hpp", "u_guess.hpp")), {}
    for body in re.findall(r"constexpr uint32_t ([^;(]*);", src):
        for part in (p for p in body.split(",") if "=" in p):
            k, v = part.split("=")
            env[k.strip()] = eval(v, {}, env)
    for body in re.findall(r"enum \w+ : uint32_t \{([^}]*)\}", src):
        for i, k in enumerate(x.strip() for x in body.split(",") if x.strip() and "=" not in x):
            env[k] = i
    return type("M", (), env)


M = _offsets()


def _selection():
    """the constants of v_map.h (on top of d_map.h), and the places of its runtime arguments"""
    env = {}
    for f in ("d_map.h", "v_map.h"):
        src = re.sub(r"//.*|dsa::", "", open(KD + f).read())
        for body in re.findall(r"constexpr uint32_t ([^;(]*);", src) + re.findall(r"enum Arg : uint32_t \{([^}]*)\}", src)[: f == "v_map.h"]:
            last = -1
            for part in body.split(","):
                k, _, v = part.partition("=")
                last = env[k.strip()] = eval(v, {}, env) if v else last + 1
    return type("V", (), env)


V = _selection()


def faces(x):
    """[..., rows, cols] (multiples of 16) -> the 16x16 faces of every group of 16 rows, one after the other: half tiles in a row"""
    r, c = x.shape[-2] // 16, x.shape[-1] // 16
    y = np.moveaxis(x.reshape(*x.shape[:-2], r, 16, c, 16), -2, -3)
    return np.ascontiguousarray(y).reshape(*x.shape[:-2], -1)


def unfaces(a, cols):
    """half tiles of 16 rows, flat [..., 16 cols] -> [..., 16, cols]"""
    y = a.reshape(*a.shape[:-1], cols // 16, 16, 16)
    return np.moveaxis(y, -3, -2).reshape(*a.shape[:-1], 16, cols)


class Roles:
    def __init__(self):
        r1 = one.Roles()
        self.noc, self.W, self.lanes = r1.noc, r1.W, r1.lanes
        self.hub = r1.root  # the host's engram loop writes to this core, whichever program runs
        self.k, self.d = r1.k, r1.d  # attention over the latents: window layers, one user each; sparse layers, 8 more, in two boxes for their multicasts
        free = [c for c in GRID if c not in self.noc and c not in self.lanes and c != self.hub and c not in self.d]
        self.user = sorted(free, key=lambda c: abs(c[0] - 5) + abs(c[1] - 4.6))[:16]
        free = [c for c in free if c not in self.user]
        self.own = free[:32]


def defines(sparse, items, bail=0):
    """of every kernel; also for tools/stack_build.py"""
    d = [("U_BAIL", str(bail)), ("DEC_BAIL", str(bail))] if bail else []
    d += [("HAS_DSA", str(sparse * int(any(k == DSA for k, _ in items))))]
    if sparse == 2:
        d += [("K_WHEN", os.environ.get("HY41_KWHEN", "0")), ("U_GUESS", os.environ.get("HY41_GUESS", "0")), ("U_SUM", os.environ.get("HY41_SUM", "0"))]
    return d


class Decode16:
    """items: [(kind, layer)], the table of half-layers this program runs through"""

    def __init__(self, m, ck, items, slots=(38, 16), fly=3, bail=0, weights=None, arena=None, rings=16, ring=None, big=None, pool_blocks=64, share=None, sparse=None):
        """rings: slots of latents per sliding-window layer. ring: the one-user program's rings (Decode.ring, same layout), to share them.
        share: the one-user program (Decode), whose rings, pool and page tables are used; else pool_blocks blocks of 256 tokens of its own.
        sparse: 1 = the users of a sparse layer one after the other on the one-user kernels, 2 = all at once (u_dsa.hpp), the default"""
        if "HY41_SLOTS" in os.environ:  # the readers' ring of a core, e.g. 30,24: 16 KB bursts for resident weights, for experts (8 an expert)
            slots = tuple(int(v) for v in os.environ["HY41_SLOTS"].split(","))
        self.sparse = int(sparse or os.environ.get("HY41_SPARSE", 2))
        self.m, self.items, self.r, self.slots, self.fly = m, items, Roles(), slots, fly
        self.big = lambda l: big or 6.0  # 1.5 x 2^m, see OEX in u.hpp
        self.defs = defines(self.sparse, items, bail)
        assert M.RINGS + sum(slots) * BURST + APRON <= M.HIGH and len(items) <= 128
        assert M.EVR == one.M.EVR and M.EVS == one.M.EVS and M.END == one.M.PM_TOP + 4 * one.M.PM_GEN  # one place for the host's rows
        self.size, self.arena = M.END, arena
        self.mem = np.zeros((4, 110, self.size // 4), np.uint32)
        self.ix = {c: i for i, c in enumerate(GRID)}
        self.w = (weights or Weights(m, ck)).layers(sorted({l for k, l in items if k != START}))
        self.weights, self.off = self.w.buf, self.w.off
        self.hc = Hc(ck)
        self.emb = self.w.embedding() if any(k == START for k, _ in items) else None
        self.host_page = 0  # TokenLoop.host_addr(0): where chip 0 publishes the sampled tokens
        kw = dict(dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=m)
        rep, z = ttnn.ReplicateTensorToMesh(m), lambda *s: torch.zeros(s, dtype=torch.int32)
        mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, ttnn.ShardSpec(crs([self.r.hub]), [1, M.MB_WORDS], ttnn.ShardOrientation.ROW_MAJOR))
        self.mbox = ttnn.from_torch(z(1, M.MB_WORDS), memory_config=mc, mesh_mapper=rep, **kw)
        self.reloads = 0
        self.logits = ttnn.from_torch(z(1, 1, 32, 30 * M.H32 // 4), memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep, **kw)
        self.ropet = ttnn.from_torch(torch.from_numpy(rope_table().view(np.int32)), memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep, **kw)
        self.swa, self.rings = [l for k, l in items if k == SWA], rings
        if share is not None:
            assert share.swa == self.swa and share.dsa == [l for k, l in items if k == DSA]
            ring, self.rings = share.ring, share.rings
            self.dsa, self.pool, self.pool_stride, self.pool_blocks, self.key_pages = share.dsa, share.pool, share.pool_stride, share.pool_blocks, share.key_pages
        else:
            self._pool(pool_blocks, kw)
        self.ring = ring if ring is not None else ttnn.empty((1, 1, max(len(self.swa), 1) * rings * 32, M.KUNIT // 4), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=m, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        assert M.W_END <= M.END and M.KEND <= M.EVB and M.DBLK == S.DBLK and M.LCNT + 1024 <= M.LDSA and M.KL + 12 * M.KUNIT <= S.DBLK + S.LATW and M.KROPE == S.DBLK + S.ITD and M.KL2 >= S.DBLK + S.STAMPS + 0x600 and M.UW + 256 <= M.EVR and M.TWH + 16384 <= M.EVR
        assert M.VBK >= M.KL + 12 * M.KUNIT and M.VBK + V.VB_SIZE <= M.KL2 and M.VKK + V.VK_SIZE <= M.EVR and M.VUK_BYTES >= V.VU_SIZE and M.LVK + V.VL_SIZE <= M.LIQ and M.LDSA_END <= M.EVR
        assert M.UW + 256 <= M.UIQ and M.UUN_END <= M.END and M.LDSA >= M.LCNT + 1024
        co = self._constants()  # [chips, items x owners, words]: the boundaries' constants, a page per item and owner
        self.consts = ttnn.from_torch(torch.from_numpy(co.view(np.int32))[:, None], memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ShardTensorToMesh(m, dim=0), **kw)
        self._table()

    fill_ring, _pool, _to_all, write_table, fill_pool, _sparse_constants = (getattr(one.Decode, n) for n in ("fill_ring", "_pool", "_to_all", "write_table", "fill_pool", "_sparse_constants"))

    def write_rings(self):
        """tests: ring_h, uint16 [layers x slots, 1024 positions, 640], to DRAM"""
        x = np.concatenate([one.ring_pages(r) for r in self.ring_h])[None, None]
        h = ttnn.from_torch(torch.from_numpy(x.view(np.int32)), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(self.m))
        ttnn.copy_host_to_device_tensor(h, self.ring)

    def reload(self, tokens, pos, feed, slots=None, temperature=None, seeds=None):
        """the next step consumes tokens[u] at pos[u] (-1: row not in use) with the engram rows of `feed`; later steps go on by themselves"""
        self.reloads += 1
        a = np.zeros(M.MB_WORDS, np.uint32)
        pos = np.asarray(pos, np.int64)
        T = np.zeros(U) if temperature is None else np.asarray(temperature, np.float64)
        sd = np.zeros(U, np.uint64) if seeds is None else np.asarray(seeds, np.uint64)
        a[M.MB_RELOAD], a[M.MB_FEED] = self.reloads, feed
        put = lambda at, v: a.__setitem__(slice(at, at + U), v)
        put(M.MB_TOKEN, np.where(pos >= 0, np.asarray(tokens), 0).astype(np.uint32))
        put(M.MB_POS, (pos & 0xFFFFFFFF).astype(np.uint32))
        put(M.MB_SLOT, np.arange(U) if slots is None else np.asarray(slots))
        put(M.MB_INVT, np.where(T > 0, 1 / np.where(T > 0, T, 1), 1).astype(np.float32).view(np.uint32))
        put(M.MB_NOISE, ((T > 0) & (pos >= 0)).astype(np.float32).view(np.uint32))
        put(M.MB_SEED0, (sd & np.uint64(0xFFFFFFFF)).astype(np.uint32))
        put(M.MB_SEED1, (sd >> np.uint64(32)).astype(np.uint32))
        h = ttnn.from_torch(torch.from_numpy(a.view(np.int32))[None], dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(self.m))
        ttnn.copy_host_to_device_tensor(h, self.mbox)

    def read_logits(self):
        """[16, 120832] of the last step"""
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
            if kind in (SWA, DSA):  # one list for both: the q norms
                sub = sum(k in (SWA, DSA) for k, _ in self.items[:i])
            self.rows.append([kind, i, sub])
            if kind == HEAD:
                continue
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
            if kind in (SWA, DSA):
                q = w(f"model.layers.{l}.self_attn.q_a_layernorm.weight")
                for j, core in enumerate(r.W):
                    self.put([core], M.WQN + sub * 128, q[32 * j : 32 * j + 32])
            if kind == SWA:
                a = f"model.layers.{l}.self_attn."
                self.put(r.user, M.LNW + sub * 2048, w(a + "kv_a_layernorm.weight"))
                sink = np.exp(w(a + "learnable_sink_param")).reshape(4, 16)
                for c in range(4):
                    self.put(r.k, M.KSINK + sub * 64, sink[c], c)
            elif kind == DSA and self.sparse == 2:
                n, a = count[kind], f"model.layers.{l}.self_attn."
                self.put(r.user, M.LNW + sub * 2048, w(a + "kv_a_layernorm.weight"))
                sink = np.exp(w(a + "learnable_sink_param")).reshape(4, 8).astype(np.float32)
                for c in range(4):
                    self.put(r.user, M.USINK + n * 64, sink[c], c)
                self.put(r.user, M.UONES, bf16(np.ones(1024)))
                self._key_constants(w, a + "compressed_indexer.", n)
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
        return co.view(np.uint32)

    def _key_constants(self, w, c, n):
        """sparse layer number n: what pools the new tokens' keys (as Decode._sparse_constants), on K core 16 + n % 8"""
        tiles = lambda x: bf16(x.T.reshape(4, 2, 16, 4, 2, 16).transpose(0, 3, 1, 4, 2, 5))
        ape = np.zeros((4, 2, 16, 16), np.float32)  # four [16 x 32] tiles, token i in row 4 i
        ape[:, :, ::4] = w(c + "intra_group_ape").reshape(4, 4, 2, 16).transpose(1, 2, 0, 3)
        t = 3 * 1e7 ** (-np.arange(0, 64, 2) / 64)
        rope3 = np.concatenate([np.cos(t).repeat(2), np.sin(t).repeat(2)]).astype(np.float32)
        for off, x in ((V.KC_V, tiles(w(c + "key_value_projection.weight"))), (V.KC_G, tiles(w(c + "key_gate_projection.weight"))), (V.KC_NT, w(c + "token_key_norm.weight")), (V.KC_NK, w(c + "key_norm.weight")), (V.KC_R3, rope3), (V.KC_APE, ape)):  # fmt: skip
            self.put([self.r.d[V.KEY0 + n % 8]], M.VKK + n // 8 * V.KCS + off, x)

    def _table(self):
        """extents: consecutive items of a layer are read as one (as in tt/decode/program.py)"""
        runs = []
        for i, (kind, l) in enumerate(self.items):
            segs = [] if kind == START else L.head(0, 0, 0) if kind == HEAD else [L.engram, L.attention, L.mlp][{ENG: 0, SWA: 1, DSA: 1}.get(kind, 2)](l, 0, 0, 0)
            n, skip = sum(s.bytes for s in segs), 0
            if l in L.ENGRAM and kind != ENG:
                skip += sum(s.bytes for s in L.engram(l, 0, 0, 0))
            if kind in (MOE, DENSE):
                skip += sum(s.bytes for s in L.attention(l, 0, 0, 0))
            if n and runs and runs[-1]["last"] == i - 1 and runs[-1]["layer"] == l and runs[-1]["skip"] + runs[-1]["n"] == skip:
                runs[-1]["n"] += n
                runs[-1]["last"] = i
            elif n:
                runs.append(dict(first=i, last=i, layer=l, skip=skip, n=n))
        by, lasts = {x["first"]: x for x in runs}, {x["last"] for x in runs}
        for i, (kind, l) in enumerate(self.items):
            x = by.get(i)
            for rd in range(4):
                static = self.weights[l].buffer_address() + self.off[l]["streams"][rd][0] + x["skip"] if x else 0
                experts = self.emb.buffer_address() if kind == START else self.weights[l].buffer_address() + self.off[l].get("expert_base", 0)
                row = np.array(self.rows[i] + [static, -(-x["n"] // BURST) if x else 0, experts, int(i in lasts), int(np.float32(self.big(l) if kind == MOE else 0).view(np.uint32))], np.uint32)
                self.put([c for c in GRID if (self.r.W.index(c) % 4 if c in self.r.noc else 0) == rd], M.TABLE + i * 32, row)

            if kind == DSA:  # exp(sink) of the head of each W core
                sink = np.exp(self.hc.w(f"model.layers.{l}.self_attn.learnable_sink_param")).reshape(4, 8).astype(np.float32)
                for c in range(4):
                    for j, core in enumerate(self.r.W):
                        self.put([core], M.TABLE + i * 32 + 28, sink[c, j // 4 : j // 4 + 1], c)

    def upload(self):
        """puts the L1 contents the program starts from in place. With an arena (tt/decode/arena.py) they are kept in DRAM as image
        "sixteen": every counter starts again from zero with it, so the image reaches over all packets' last words and the slots
        that must hold zeros; behind it only the host's feed flags are cleared.
        After a switch of programs the next step must be a reload()."""
        if self.arena:
            assert self.arena.size >= self.size
            self.l1 = self.arena.l1
            used = max((int(np.flatnonzero(self.mem.any((0, 1)))[-1]) + 1) * 4, M.ECO, M.LCNT + 1024, M.LDSA + S.L_SIZE, M.KL, M.TWH + 16384, *([M.UUN, M.VBK + V.VB_SIZE, M.LDSA_END] if self.dsa and self.sparse == 2 else []), *([M.GEND] if ("U_GUESS", "0") not in self.defs and self.sparse == 2 else []))  # the hub's scores of the experts start from zero too
            if self.mem.shape[2] < self.arena.size // 4:  # its last page is a whole one
                self.mem = np.concatenate([self.mem, np.zeros((4, 110, self.arena.size // 4 - self.mem.shape[2]), np.uint32)], 2)
            self.arena.put("sixteen", self.mem, used, [a for a in [M.EVR + g * M.EVS for g in range(4)] if a >= used])
            return self.arena.load("sixteen")
        if getattr(self, "l1", None) is not None:
            ttnn.deallocate(self.l1)
        grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(10, 9))])
        mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, ttnn.ShardSpec(grid, [1, self.size // 4], ttnn.ShardOrientation.ROW_MAJOR))
        self.l1 = ttnn.from_torch(torch.from_numpy(self.mem.view(np.int32))[:, None], dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.m, memory_config=mc, mesh_mapper=ttnn.ShardTensorToMesh(self.m, dim=0))

    def read(self):
        return np.stack([ttnn.to_torch(x).numpy().reshape(110, -1).astype(np.int64).astype(np.uint32) for x in ttnn.get_device_tensors(self.l1)])

    def role(self, c):
        r = self.r
        for n, cs in (("W", r.W), ("own", r.own), ("user", r.user), ("lane", r.lanes), ("hub", [r.hub]), ("K", r.d)):
            if c in cs:
                return f"{n}{cs.index(c)}"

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
        W, OUH = crs(self.r.W), crs(self.r.own + self.r.user + [self.r.hub])

        def cb(cores, i, dt, shape):
            t = ttnn.Tile(shape)
            s = t.get_tile_size(dt)
            return ttnn.CBDescriptor(total_size=s, core_ranges=cores, format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=dt, page_size=s, tile=ttnn.TileDescriptor(t))])

        def sync(cores, i, pages):
            return ttnn.CBDescriptor(total_size=16 * pages, core_ranges=cores, format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.uint32, page_size=16)])

        c = [cb(W, *a) for a in ((0, b8, (32, 32)), (1, b8, (32, 16)), (2, b4, (32, 32)), (3, b16, (32, 32)), (9, b4, (32, 16)), (4, b16, (16, 32)), (5, b16, (16, 16)), (6, f32, (16, 32)), (10, f32, (32, 32)),
                                 (13, f32, (32, 32)), (14, f32, (16, 32)), (18, b8, (16, 32)), (19, b16, (32, 32)), (20, b16, (16, 16)))]  # fmt: skip
        KS = crs(self.r.k)
        c += [cb(KS, *a) for a in ((0, b16, (16, 32)), (1, b16, (32, 32)), (2, b16, (16, 32)), (5, f32, (32, 32)))] + [sync(KS, i, 8) for i in (3, 4, 6)]
        if self.dsa:
            D = crs(self.r.d)
            c += [cb(D, *a) for a in ((S.C_F32, f32, (32, 32)), (S.C_Q, b16, (16, 32)), (S.C_KEY, b8, (32, 16)), (S.C_L, b16, (32, 32)), (S.C_INT, ttnn.uint32, (32, 32)), (S.C_S, f32, (4, 16)), (S.C_O32, f32, (32, 32)),
                                      (S.C_ROW16, b16, (4, 16)), (S.C_INTO, ttnn.uint32, (16, 16)), (S.C_P, b16, (32, 32)), (S.C_B16, b16, (16, 16)), (S.C_H32, f32, (16, 32)), (S.C_F16, f32, (16, 16)))]  # fmt: skip
            if self.sparse == 2:
                c += [sync(D, S.KR, V.RINGP), sync(D, S.SA, 2), sync(D, S.SB, V.ADRP), sync(D, S.SC, 4)]
                Us = crs(self.r.user)  # u_user_cbs.hpp
                c += [cb(Us, 20, ttnn.uint32, (32, 32)), cb(Us, 21, ttnn.uint32, (16, 16)), sync(Us, 26, 2)] + [sync(Us, i, 4) for i in (14, 15, 16, 17, 18)]
            else:
                c += [sync(D, S.KR, S.RINGP), sync(D, S.SA, 64), sync(D, S.SB, 64), sync(D, S.SC, 4)]
        c += [sync(W, 8, self.slots[0]), sync(W, 12, self.slots[1]), sync(W, 16, 8), sync(W, 17, 2), sync(W, 7, 2)]
        O = crs(self.r.own + self.r.user)
        c += [cb(OUH, *a) for a in ((0, f32, (32, 32)), (4, f32, (32, 32)))]
        c += [cb(O, *a) for a in ((1, f32, (16, 32)), (2, b16, (16, 32)), (3, f32, (16, 32)), (5, b16, (16, 32)), (6, b16, (32, 32)), (7, f32, (32, 32)), (12, b16, (32, 32)), (13, f32, (32, 32)))]
        return c + [sync(OUH, i, 2) for i in (8, 9, 10, 11)]

    def program(self, chip, items):
        r, m, P, N = self.r, self.m, ttnn.DataMovementProcessor, ttnn.NOC
        page = self.host_page if chip == 0 else 0
        common = [self.l1.buffer_address(), self.mbox.buffer_address(), items, len(self.items), chip, self.xy(r.hub), self.logits.buffer_address(), self.ropet.buffer_address(), page & 0xFFFFFFFF, page >> 32,
                  self.consts.buffer_address()]  # fmt: skip
        # the sparse layers' arguments (d_map.h) follow those of the kernels that take part in them
        box = lambda p, q: self.xy(p) | self.xy(q) << 16
        B = self.l1.buffer_address()
        sparse = [B + M.DBLK, B + M.LDSA, B + M.OSUM, B + M.S_DO, 0, chip, *[t.buffer_address() for t in self.pool], *self.pool_stride, box(r.d[0], r.d[15]), box(r.d[16], r.d[23])] + [self.xy(c) for c in r.d + r.lanes + r.W] if self.dsa else []
        at = [("DSA_ARG0", str(len(common)))]
        two = self.dsa and self.sparse == 2
        if two:  # v_map.h's, then the pool of latents
            sparse = [B + M.VBK, B + M.VUK, B + M.LVK, chip, self.pool[1].buffer_address(), self.pool_stride[1], self.pool[3].buffer_address()] + [self.xy(c) for c in r.d + r.user + r.lanes]
            sparse += [self.pool[2].buffer_address(), B + M.VKK, self.pool[0].buffer_address(), self.pool_stride[0]]
            at = [("V_ARG0", str(len(common)))]
        ks, K = [], ttnn.KernelDescriptor

        def add(src, cores, args, config, ct=(), common=common, defs=()):
            ra = ttnn.RuntimeArgs()
            for x, y in cores:
                ra[x][y] = args((x, y))
            ks.append(K(kernel_source=KD + src, source_type=K.SourceType.FILE_PATH, core_ranges=crs(cores), compile_time_args=list(ct), defines=self.defs + list(defs), runtime_args=ra, common_runtime_args=common, config=config))

        def dm(noc, risc):
            return ttnn.DataMovementConfigDescriptor(processor=[P.RISCV_0, P.RISCV_1][risc], noc=[N.NOC_0, N.NOC_1][noc])

        def cc(to_dest, full=True, fidelity=ttnn.MathFidelity.HiFi4):  # full: all eight fp32 tiles of DEST at once
            modes = [ttnn.UnpackToDestMode.Default] * 64
            for i in to_dest:
                modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
            c = ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, math_approx_mode=False, fp32_dest_acc_en=True, dst_full_sync_en=full)
            c.unpack_to_dest_mode = ttnn._ttnn.program_descriptor.VectorUnpackToDestMode(modes)
            return c

        kc, kw = [self.xy(c) for c in r.k], common + [self.ring.buffer_address(), self.rings] + [self.xy(c) for c in r.W[::2]]
        own, user = [self.xy(c) for c in r.own], [self.xy(c) for c in r.user]
        a, b = self.xy((0, 0)), self.xy((10, 9))
        # the lanes first: the fabric connections are appended to kernel 0's arguments
        add("u_lane.cpp", r.lanes, lambda c: [r.lanes.index(c)] + own[r.lanes.index(c) :: 2], dm(1, 0), common=common + sparse, defs=at)
        if self.dsa and not two:
            add("u_lane_take.cpp", r.lanes, lambda c: [r.lanes.index(c)], dm(0, 1), common=common + sparse, defs=at)
        for n in (0, 1):  # NoC of the bank reads
            cs = [c for c in r.W if r.noc[c] == n]
            add("u_read.cpp", cs, lambda c: [r.W.index(c) // 4, r.W.index(c) % 4], dm(n, 1 - n), ct=[self.fly, *self.slots, APRON])
            add("u_w_io.cpp", cs, lambda c: [r.W.index(c)] + own + [self.xy(p) for p in r.W[r.W.index(c) // 4 * 4 :][:4]] + kc + user, dm(1 - n, n), common=common + sparse, defs=at)
        add("u_w_c.cpp", r.W, lambda c: [r.W.index(c)], cc([13, 14], False, ttnn.MathFidelity.HiFi3), ct=[*self.slots, APRON])
        add("u_own_dm.cpp", r.own, lambda c: [r.own.index(c), self.xy(r.lanes[r.own.index(c) & 1])] + user, dm(1, 0))
        add("u_own_prep.cpp", r.own, lambda c: [r.own.index(c)], dm(0, 1))
        add("u_own_c.cpp", r.own, lambda c: [r.own.index(c)], cc([0, 1]))
        uc, ud = (common + sparse, at) if two else (common, [])
        more = [self.xy(x) for x in r.lanes + r.W[::4]] if two else []
        ua = lambda c: [r.user.index(c), kc[r.user.index(c)], *more]
        add("u_user_dm.cpp", r.user, ua, dm(1, 0), common=uc, defs=ud)
        add("u_user_half.cpp", r.user, ua if two else lambda c: [r.user.index(c)], dm(0, 1), common=uc, defs=ud)
        add("u_user_c.cpp", r.user, ua if two else lambda c: [], cc([0, 20] if two else [0], fidelity=ttnn.MathFidelity.HiFi3 if two else ttnn.MathFidelity.HiFi4), common=uc, defs=ud)
        add("u_hub_dm.cpp", [r.hub], lambda c: [a & 0xFF, a >> 8, b & 0xFF, b >> 8, 110, self.xy(r.lanes[0])], dm(1, 0))
        add("u_hub_c.cpp", [r.hub], lambda c: [], cc([0]))
        at = [("V_ARG0" if two else "DSA_ARG0", str(len(kw)))]
        for src, cfg in (("u_k_a.cpp", dm(0, 1)), ("u_k_b.cpp", dm(1, 0)), ("u_k_c.cpp", cc([5] + ([S.C_F32, S.C_INT] if self.dsa else []), False, ttnn.MathFidelity.HiFi3))):
            if self.swa or self.dsa:
                add(src, r.k, lambda c: [r.d.index(c)], cfg, common=kw + sparse, defs=at)
            if self.dsa:
                add(src, r.d[16:], lambda c: [r.d.index(c)], cfg, common=kw + sparse, defs=at + [("K_SPARSE_ONLY", "1")])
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
        ttnn.generic_op([self.l1, self.mbox, self.logits, self.ropet, self.consts, self.ring, *self.pool, *self.weights.values(), *([self.emb] if self.emb is not None else []), self.l1], d)
