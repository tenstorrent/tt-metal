# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The fused decode program (DESIGN.md "Decode program"): one persistent program per chip."""

from __future__ import annotations

import math
import os
import struct
from pathlib import Path

import torch

import ttnn

from . import layout as L
from .placement import GRID, banks_of, place

KD = str(Path(__file__).resolve().parent / "kernels/decode") + "/"  # absolute: a relative path is looked up in the working folder, then in the installed checkout
CC = ttnn.CoreCoord
HUBS = [(5, 0), (6, 0)]
PREP = [(3 + u // 8, u % 8) for u in range(16)]  # one per user; at 32 rows one for users u and u + 16
SDPA, KVB = 64, 34816  # KV block j of user u is handled by SDPA core (j + 4 u) % 64
PARTS = (8, 10)  # groups of 4 K rows of gate and of up that a stream core's two helpers compute (HA, HB of common.hpp)
WIDE = 16  # activation slices from this one on go to every core
RING_UNIT = 9792  # a multiple of 64 B, a bfp8 and a bfp4 tile
FMT = {"bfp8": ttnn.bfloat8_b, "bfp4": ttnn.bfloat4_b}
FP32_CBS = (1, 5, 6, 7, 8, 9, 10, 15, 17, 23, 28, 30, 31, 32, 33, 34, 37, 38, 39, 44, 48, 49, 50, 53, 54, 59, 60)


def crs(cores):
    return ttnn.CoreRangeSet([ttnn.CoreRange(CC(*c), CC(*c)) for c in cores])


def l1_sharded(mesh, cores, data, dtype, tile=None, into=None):
    """data [4 or 1, len(cores), h, w] -> one L1 shard per core of `cores` (chips differ in dim 0). `into`: write an
    existing tensor from the host (ttnn.copy loses half of a 16-row fp32 tile and writes outside its buffer)"""
    order = [(int(c.x), int(c.y)) for c in ttnn.corerange_to_cores(crs(cores), None, True)]
    data = data[:, [cores.index(c) for c in order]].expand(L.CHIPS, -1, -1, -1)
    h, w = data.shape[-2:]
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                           ttnn.ShardSpec(crs(cores), [h, w], ttnn.ShardOrientation.ROW_MAJOR))  # fmt: skip
    kw = dict(layout=ttnn.TILE_LAYOUT, tile=tile) if tile else dict(layout=ttnn.ROW_MAJOR_LAYOUT)
    if into is not None:
        host = ttnn.from_torch(data.reshape(L.CHIPS, 1, -1, w), dtype=dtype,
                               mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0), **kw)  # fmt: skip
        return ttnn.copy_host_to_device_tensor(host, into)
    return ttnn.from_torch(data.reshape(L.CHIPS, 1, -1, w), dtype=dtype, device=mesh, memory_config=mc,
                           mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0), **kw)  # fmt: skip


def read_sharded(t, cores):
    """[4, len(cores), h, w] in the order of `cores`"""
    order = [(int(c.x), int(c.y)) for c in ttnn.corerange_to_cores(crs(cores), None, True)]
    x = torch.stack([ttnn.to_torch(s) for s in ttnn.get_device_tensors(t)])
    x = x.reshape(L.CHIPS, len(cores), -1, x.shape[-1])
    return x[:, [order.index(c) for c in cores]]


def rope_tables(theta=5e5):
    """cos | sin of (1024 a) * f and of b * f, a, b < 1024: a position's angles by angle addition"""
    f = 1.0 / theta ** (torch.arange(0, 128, 2, dtype=torch.float64) / 128)
    n = torch.arange(1024, dtype=torch.float64)[:, None]
    return [torch.cat([torch.cos(n * k * f), torch.sin(n * k * f)], 1).float() for k in (1024, 1)]


def embed_tensors(mesh, ck, rows=None):
    """(the raw bf16 rows, shared with prefill; 1 / rms of every row, 16 to a page)"""
    kw = dict(layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
    e = ck.get("embed_tokens.weight")
    scale = torch.rsqrt(e.double().square().mean(-1) + 1e-5).float().reshape(1, 1, -1, 16)
    rows = rows if rows is not None else ttnn.from_torch(e[None, None].to(torch.bfloat16), dtype=ttnn.bfloat16, **kw)
    return rows, ttnn.from_torch(scale, dtype=ttnn.float32, **kw)


class Decode:
    def __init__(self, mesh, weights: list, post_w: torch.Tensor, *, kv=None, embed=None, head=None, tokens=None, ids=None, x_from=None,
                 max_blocks=8192, rows=16, valid=16, fidelity="HiFi3", dtypes=("bfp8", "bfp8", "bfp8"), ring_kb=None, kv_ring=None, window=4, dump=False, help=None, keep_x=False, groups=False, taps=False, like=None):  # fmt: skip
        """weights: per layer {"A": tensor, "M": tensor}, either alone for one half; post_w [halves, 6656]: the post norms' w in
        execution order; kv: per layer the KV tensor; ids: the layers' numbers; max_blocks: KV blocks per user;
        embed: (rows, scales) of embed_tensors() or None: start from set_x(), or with x_from from pages 0 .. rows - 1 of that
        replicated row-major fp32 DRAM tensor [.., 6656]; head: the LM head tensor or None; tokens: (core,
        address) in L1 where the sampler leaves the 16 (32) token ids, None: this class's own `tok`; like: a program of 16 rows whose
        post-norm tensor this one of 32 uses too"""
        self.groups = groups  # rows may be consecutive tokens of one request (set_pos)
        self.places = 32 if rows > 16 else 16  # of the fields of positions, tokens and leaders
        face = self.face = min(rows, 16)  # rows of a tile's face
        # [5 taps][8 tiles] bf16 per stream core: the residual after layers 1, 13, 25, 37, 49, for the drafter; 32 rows: in DRAM, [5][26] pages.
        # `taps` may be the buffer of a lane with more rows: they are read in the cycle that wrote them
        self.taps = None
        self.mesh, self.weights, self.rows, self.valid, self.kv = mesh, weights, rows, valid, kv
        self.fidelity, self.dtypes, self.window = fidelity, dtypes, window
        self.halves = ("A" in weights[0]) + 2 * ("M" in weights[0]) if weights else 0  # no layers: embedding or set_x, then the head
        # the SDPA cores compute part of the FFN's first matmuls while DRAM would idle (common.hpp): needs whole layers
        self.help = PARTS if (rows > 4 if help is None else help) and self.halves == 3 else None
        self.kv_ring = kv_ring or (int(os.environ.get("MUSE_KVRING", 5)) if self.help else 10)  # 5 and not 6: room for the drafter's buffers
        self.maxb = int(os.environ.get("MUSE_MAXB", (self.kv_ring + 1) // 2))  # KV blocks per accumulation: the rest of the ring fills meanwhile
        # so many rows of a group share their KV blocks, 4 of them are multiplied as one tile (attend_unit.hpp); 0: row by row, the same bits.
        # 8: the reads hide behind the compute, and 16 would need L1 of the KV ring
        self.joint = min(rows, int(os.environ.get("MUSE_JOINT", 8))) if self.groups and self.help and rows <= 16 else 0
        assert self.joint in (0, 4, 8), self.joint  # whole units; without helpers the SDPA cores do not learn when ACT_H's place is free
        self.ring_kb = ring_kb
        self.layers, self.ids = len(weights), list(ids if ids is not None else range(len(weights)))
        self.norms = self.layers * (2 if self.halves == 3 else 1)  # half layers
        assert not weights or len(post_w) == self.norms
        p = place()
        self.st = [p["streams"][s] for s in range(L.STREAMS)]
        self.strips = p["strips"]
        self.strip_cores = [(x, y) for (x0, y0), (x1, y1) in self.strips for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)]
        assert not set(HUBS + PREP) & set(self.strip_cores)
        self.sd = [c for c in p["free"] if c not in HUBS + PREP][:SDPA]
        strip = [c for c in self.sd if c in self.strip_cores]
        self.helpers = [strip[: L.STREAMS], [c for c in self.sd if c not in self.strip_cores][: L.STREAMS]]
        self.cores = [(x, y) for x in range(GRID[0]) for y in range(GRID[1])]
        self.tile, self.tile16 = ttnn.Tile((rows, 32)), ttnn.Tile((16, 32))
        self.tile8 = ttnn.Tile((8, 32))  # attention of one user: a row per head
        self.sync = l1_sharded(mesh, self.cores, torch.zeros(1, len(self.cores), 1, 1280, dtype=torch.int32), ttnn.uint32)
        self.pos = l1_sharded(mesh, self.cores, torch.zeros(1, len(self.cores), 1, 3 * self.places, dtype=torch.int32), ttnn.uint32)  # positions, tokens, group leaders
        # the residual: a tensor only where the host fills it (set_x)
        self.x = l1_sharded(mesh, self.st, torch.zeros(1, 26, rows, 256), ttnn.float32, self.tile) if keep_x or (embed is None and x_from is None) else None
        s = torch.zeros(2 * rows, 32, dtype=torch.int32)
        for t in range(2):
            s[t * rows : t * rows + valid, :26] = -1
        # row-major words in tile order: faces of 16 columns
        f = s.reshape(2, rows // face, face, 2, 16).permute(0, 1, 3, 2, 4).reshape(1, 1, 1, -1)
        self.sums = l1_sharded(mesh, [HUBS[0]], f, ttnn.uint32)
        dram = dict(device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
        if like is not None:
            assert like.face == face and like.norms == self.norms
            self.w = like.w
        else:
            w = torch.ones(max(self.norms, 1) * 208, 1, face, 32)
            if self.norms:
                w[:, 0, 0] = (1 + post_w).reshape(-1, 32)
            self.w = ttnn.from_torch(w.reshape(1, 1, -1, 32), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, tile=ttnn.Tile((face, 32)), **dram)
        if taps is True and rows > 16:
            self.taps = ttnn.from_torch(torch.zeros(1, 1, 5 * 26, 8 * rows * 16, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, **dram)
        elif taps is not False:
            self.taps = taps if taps is not True else l1_sharded(mesh, self.st, torch.zeros(1, 26, 5 * rows, 256), ttnn.bfloat16, self.tile)
        self.io = [self.w, self.sums] + ([self.taps] if self.taps is not None else []) + ([self.x] if self.x is not None else [])
        if self.halves & 1:
            self.pt_w = -(-max_blocks // SDPA // 16) * 16  # table entries per user and SDPA core
            self.table = ttnn.from_torch(torch.zeros(1, 1, SDPA, valid * self.pt_w, dtype=torch.int32), dtype=ttnn.uint32,
                                         layout=ttnn.ROW_MAJOR_LAYOUT, **dram)  # fmt: skip
            self.rope = [ttnn.from_torch(t[None, None], dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, **dram) for t in rope_tables()]
            self.io += [self.table, *self.rope, *kv, self.pos]
        self.dump = None
        if dump:  # LAND (32 bf16 tiles), INV 2, Y 8, G 12, W 8 fp32 tiles per stream core
            self.dump = l1_sharded(mesh, self.st, torch.zeros(1, 26, 1, (32 * rows * 64 + 30 * rows * 128) // 4, dtype=torch.int32), ttnn.uint32)
            self.io.append(self.dump)
        assert x_from is None or (rows <= 16 and embed is None and x_from.shape[-2] == rows)
        self.embed, self.head, self.x_from = embed, head, x_from
        self.io += [*(embed or ()), *([x_from] if x_from is not None else []), *([head] if head is not None else [])]
        one = lambda fill, n=16: l1_sharded(mesh, [HUBS[1]], torch.full((1, 1, 1, n), fill, dtype=torch.int32), ttnn.uint32)  # noqa: E731
        self.state, self.tok = one(-1, 2 * self.places), one(0, self.places)  # positions, advanced by the program, and group leaders
        self.token_src = tokens or (HUBS[1], self.tok.buffer_address())
        self.base = None  # L1 address of the first CB, known after the first launch
        self.launches, self.mpd, self.room = 0, None, None

    # ---------------------------------------------------------------- descriptors
    def _cbs(self):
        """(descriptors, {CB: offset from CB LAND}); a CB starts at the highest end of the earlier ones on any of its cores"""
        t16, t32, n = self.rows * 64, self.rows * 128, self.valid
        if self.room is None:  # L1 below the persistent buffers: build every program's buffers before the first program
            self.room = ttnn.get_memory_view(self.mesh, ttnn.BufferType.L1).largest_contiguous_bytes_free_per_bank // 64 * 64
        td, tq, te = (ttnn.TileDescriptor(t) for t in (self.tile, self.tile16, self.tile8))
        a, m, h = (L.TILE_BYTES[d] for d in self.dtypes)
        fd = lambda i, f, page, tile=None: ttnn.CBFormatDescriptor(buffer_index=i, data_format=f, page_size=page, **({"tile": tile} if tile else {}))  # noqa: E731,E501
        st, hub, h0, sc, pc, sd = self.st, HUBS, [HUBS[0]], self.strip_cores, PREP, self.sd
        end, off, out = {}, {}, []

        def cb(size, cores, *fmts):
            size = -(-size // 64) * 64
            at = max(end.get(c, 0) for c in cores)
            end.update({c: at + size for c in cores})
            for f in fmts:
                off[f.buffer_index] = at
            out.append(ttnn.CBDescriptor(total_size=size, core_ranges=crs(cores), format_descriptors=list(fmts)))

        act = lambda i, k, cores: cb(k * t16, cores, fd(i, ttnn.bfloat16, t16, td))  # noqa: E731
        f32 = lambda i, k, cores: cb(k * t32, cores, fd(i, ttnn.float32, t32, td))  # noqa: E731
        q16 = lambda i, k, cores: cb(k * 1024, cores, fd(i, ttnn.bfloat16, 1024, tq))  # noqa: E731
        q32 = lambda i, k, cores: cb(k * 2048, cores, fd(i, ttnn.float32, 2048, tq))  # noqa: E731
        e16 = lambda i, k, cores: cb(k * 512, cores, fd(i, ttnn.bfloat16, 512, te))  # noqa: E731
        v32 = lambda i, k, cores: cb(k * 4096, cores, fd(i, ttnn.float32, 4096))  # noqa: E731
        tok = lambda i, cores, k=4: cb(16 * k, cores, fd(i, ttnn.uint8, 16))  # noqa: E731
        maxb = self.maxb

        def ring(cores):  # the weight ring takes what is left
            room = self.room - max(end[c] for c in cores)
            self.ring = min(room, (self.ring_kb or 1 << 20) * 1024) // RING_UNIT * RING_UNIT
            cb(self.ring, cores, fd(18, ttnn.uint8, 64), fd(19, FMT[self.dtypes[0]], a), fd(20, FMT[self.dtypes[1]], m), fd(25, FMT[self.dtypes[2]], h))  # fmt: skip

        def private():  # stream cores
            f32(6, 8, st), f32(7, 12, st), f32(8, 8, st), f32(9, 2, st), f32(10, 1, st), f32(23, 3, st), f32(60, 24, st)
            for i in (11, 12, 13, 14, 61):
                tok(i, st)
            if self.x_from is not None:
                f32(27, 8, st)
            if self.x is None:
                f32(5, 8, st)
            if self.embed:
                act(27, 8, st), f32(28, 1, st), cb(576 * n, st, fd(29, ttnn.uint8, 576))

        def prep():
            m = 2 if self.rows > 16 else 1  # users
            for i, k in ((31, 4 * m), (32, 8), (33, 1), (34, 1), (37, 4 * m), (38, m)):
                q32(i, k, pc)
            v32(39, 8 * m, pc), v32(44, m, pc)
            q16(35, 4, pc), cb(8 * 544, pc, fd(36, ttnn.bfloat8_b, 544, tq)), q16(40, 4, pc), tok(41, pc), tok(42, pc)

        def sdpa(cores=sd):
            if self.joint:  # E and EU in one place (common.hpp)
                keep = dict(off)
                cb(4 * maxb * 2048, cores, fd(47, ttnn.bfloat16, 512, te), fd(40, ttnn.bfloat16, 2048))
                off.update(keep)  # the kernels' addresses of these numbers are the prep cores'
            else:
                e16(47, 4 * maxb, cores)
            v32(49, 2, cores), v32(53, 2, cores)
            tok(51, cores), tok(52, cores), tok(56, cores), tok(62, cores)
            if self.rows <= 16:
                f32(59, 12, cores)
            pt = n * (self.pt_w * 4 + 64 * (n > 16)); cb(pt, cores, fd(55, ttnn.uint8, pt))
            if not self.groups:
                q32(48, 5, cores)

        kvring = lambda cores: cb(self.kv_ring * KVB, cores, fd(45, ttnn.uint8, 64), fd(46, ttnn.bfloat8_b, 1088))  # noqa: E731

        def sums():  # groups: partial sums of a unit's rows (common.hpp, UNIT) between the chunks of shared blocks
            if self.groups:
                keep = dict(off)
                for cores in ([c for c in sd if c in sc], [c for c in sd if c not in sc]):
                    if cores:
                        q32(48, 5 * (1 if self.joint else 4), cores)  # joint: single rows only
                        if self.joint:  # QU and EACCU; 16 rows: EACCU lies in ACT_H
                            cb(self.joint * 2048, cores, fd(35, ttnn.bfloat16, 2048))
                            if self.rows < 16:
                                v32(39, 9 * self.joint // 4, cores)
                off.update(keep)

        if self.rows <= 16:
            act(0, 64, self.cores), f32(1, 2, self.cores)  # the same address on every core
            if self.halves & 1:
                e16(24, 5 * n, self.cores)
        # the gated FFN activations; after the last layer the logits
        act_f = lambda cores: cb(156 * t16, cores, fd(3, ttnn.bfloat16, t16, td), fd(26, ttnn.float32, t32, td))  # noqa: E731
        if not self.help:
            act(4, 208, hub), act(21, 208, hub), act(2, 208, sc), act_f(sc), act(22, 32, sc)
            private(), tok(16, h0), f32(17, 1, h0)
            if self.halves & 1:
                q32(30, 12, pc), prep(), v32(54, -(-n // 8) * 8, sd), v32(50, -(-n // 8), sd), sdpa(sd), kvring(sd), sums()
            ring(st)
        elif self.rows > 16:
            # Tiles are twice as large and buffers whose data are not needed at the same time share L1 (common.hpp: R1_AT ..): below INV the
            # all-reduce, the helpers' partial sums and the logits, on the SDPA cores the KV ring and what goes with it; from `mid` on the
            # activations ACT_H, then the queries and, behind them, the group sums, then ACT_O, then ACT_F. The hubs collect in the same place.
            assert self.help and self.groups and self.embed
            strip, inner = [c for c in sd if c in sc], [c for c in sd if c not in sc]
            low, land = 256 << 10, fd(0, ttnn.bfloat16, t16, td)
            cb(low, st, land, fd(26, ttnn.float32, t32, td), fd(60, ttnn.float32, t32, td), fd(29, ttnn.uint8, 64))
            cb(self.kv_ring * KVB, sd, fd(45, ttnn.uint8, 64), fd(46, ttnn.bfloat8_b, 1088), land), sdpa(), q32(48, 5 * 4, sd)
            cb(24 * 2048, pc, fd(30, ttnn.float32, 2048, tq), land), prep()
            cb(t16, [c for c in self.cores if c not in end], land)
            assert max(end.values()) <= low, max(end.values())
            for at in set(end.values()) - {low}:
                cb(low - at, [c for c in self.cores if end[c] == at], fd(63, ttnn.uint8, 64))
            f32(1, 2, self.cores)
            mid = [fd(24, ttnn.bfloat16, 512, te)]
            hid, ffn, att, col = fd(2, ttnn.bfloat16, t16, td), fd(3, ttnn.bfloat16, t16, td), fd(22, ttnn.bfloat16, t16, td), fd(21, ttnn.bfloat16, t16, td)
            r1, hp = [fd(i, ttnn.float32, 4096) for i in (54, 50)], fd(59, ttnn.float32, t32, td)
            sizes = ((st, [hid, ffn, att]), (strip, [hid, *r1]), (inner, [hid, *r1, hp]), ([HUBS[1]], [col]))
            for cores, fmts in (*sizes, ([c for c in self.cores if not any(c in s for s, _ in sizes)], [])):
                cb(208 * t16, cores, *mid, *fmts)
            act(4, 208, hub), tok(16, h0), f32(17, 1, h0)
            f32(59, 12, strip)
            for cores, k in ((strip, 0), (inner, 1)):
                assert set(self.helpers[k]) <= set(cores)
                cb(self.help[k] * 2 * 24 * m, self.helpers[k], fd(57, ttnn.uint8, 64), fd(58, FMT[self.dtypes[1]], m))
            cb(8 * t32, st, fd(6, ttnn.float32, t32, td), fd(28, ttnn.float32, t32, td)), cb(12 * t32, st, fd(7, ttnn.float32, t32, td), fd(27, ttnn.bfloat16, t16, td))
            f32(5, 8, st), f32(8, 8, st), f32(9, 2, st), f32(10, 1, st), f32(23, 3, st)
            for i in (11, 12, 13, 14, 61):
                tok(i, st)
            ring(st)
        else:
            # The helpers' weights take what the landing buffers leave: buffers of one kind of core lie beside those of the others,
            # ACT_H's last slices (from WIDE on) and Q are free on every core, ACT_F lands in the helpers' weight buffer (it is
            # filled after ACT_F has been used)
            helpers = [set(self.helpers[i]) for i in range(2)]
            strip = [c for c in sd if c in sc]
            rest = [c for c in self.cores if c not in sc]
            pad = lambda size, cores: cb(size, cores, fd(63, ttnn.uint8, 64)) if size and cores else None  # noqa: E731
            hring = lambda i: cb(self.help[i] * 2 * 24 * m, self.helpers[i], fd(57, ttnn.uint8, 64), fd(58, FMT[self.dtypes[1]], m))  # noqa: E731
            v32(54, -(-n // 8) * 8, sd), v32(50, -(-n // 8), sd), private()
            # between the attention's activations and the feed-forward's the SDPA cores keep the sums of joint rows in ACT_H (sdpa_n.cpp)
            shared = [fd(39, ttnn.float32, 4096)] if self.joint and self.rows == 16 else []
            assert not shared or 9 * self.joint // 4 * 4096 <= (208 - WIDE * 8) * t16
            def act_h(k, cores):
                # the program places a buffer by its own cores' ends: bring them level (number 23 is a buffer of the stream cores only)
                at = max(end.get(c, 0) for c in cores)
                for e in {end.get(c, 0) for c in cores} - {at}:
                    low = [c for c in cores if end.get(c, 0) == e]
                    assert not set(low) & set(st)
                    cb(at - e, low, fd(23, ttnn.uint8, 64))
                for cs, more in (([c for c in cores if c not in sd], []), ([c for c in cores if c in sd], shared)):
                    cb(k * t16, cs, fd(2, ttnn.bfloat16, t16, td), *more)
                    assert off[2] == at
            act_h(208, sc)
            inner = [c for c in sd if c not in sc]
            if self.rows == 16:  # beside ACT_H's first slices; they need more than smaller batches leave there
                sdpa(inner)
            tail = off[2] + WIDE * 8 * t16
            for at in {end.get(c, 0) for c in rest}:
                assert at <= tail
                pad(tail - at, [c for c in rest if end.get(c, 0) == at])
            keep = dict(off)
            act_h(208 - WIDE * 8, rest)
            assert off[2] == tail
            off.update(keep)
            q32(30, 12, pc), prep()
            if self.rows != 16:
                sdpa(inner)
            act(4, 208, hub), act(21, 208, hub), tok(16, h0), f32(17, 1, h0)
            act(22, 32, sc), act_f(st)
            hring(0), pad(156 * t16, [c for c in strip if c not in helpers[0]])
            assert self.help[0] * 2 * 24 * m >= 156 * t16
            sdpa(strip), hring(1)
            kvring(strip), kvring([c for c in sd if c in helpers[1]]), kvring([c for c in sd if c not in sc and c not in helpers[1]]), sums()
            ring(st)
        if os.environ.get("MUSE_L1"):
            kinds = dict(stream=st, hub=HUBS, prep=PREP, sdpa_strip=[c for c in sd if c in sc], sdpa_inner=[c for c in sd if c not in sc])
            print("L1 left", {k: self.room - max(end.get(c, 0) for c in v) for k, v in kinds.items() if v}, "of", self.room, flush=True)
        assert max(end.values()) <= self.room, (max(end.values()), self.room)
        s = ttnn.cb_descriptor_from_sharded_tensor(15, self.sums)
        s.format_descriptors = [fd(15, ttnn.float32, t32, td)]
        if self.taps is not None and self.rows <= 16:
            t = ttnn.cb_descriptor_from_sharded_tensor(43, self.taps)
            t.format_descriptors, t.total_size = [fd(43, ttnn.bfloat16, t16, td)], 5 * 8 * t16
            out.append(t)
        return out + [s] + ([ttnn.cb_descriptor_from_sharded_tensor(5, self.x)] if self.x is not None else []), off

    def _program(self, chip: int):
        mesh, st = self.mesh, self.st
        v = lambda c: mesh.worker_core_from_logical_core(CC(*c))  # noqa: E731
        xy = lambda cores: [q for c in cores for q in (v(c).x, v(c).y)]  # noqa: E731
        sync = self.sync.buffer_address()
        cbs, off = self._cbs()
        parts = [t for t in "AM" if self.weights and t in self.weights[0]]
        tb = dict(zip("AMH", (L.TILE_BYTES[d] for d in self.dtypes)))
        lens = {t: [L.stream_len(t, s) for s in range(L.STREAMS)] for t in parts}
        if self.head is not None:
            lens["H"] = [L.head_len(s) for s in range(L.STREAMS)]
        box = lambda lo, hi: xy([hi, lo])  # noqa: E731  NoC1 runs up and left: the far corner first
        rect = [q for lo, hi in self.strips for q in box(lo, hi)]
        root, col = v(HUBS[0]), v(HUBS[1])
        glob = sum(1 << i for i, l in enumerate(self.ids) if L.is_global(l))
        f32 = lambda x: str(struct.unpack("<I", struct.pack("<f", x))[0]) + "u"  # noqa: E731
        defs = [("ROWS", str(self.rows)), ("NV", str(self.valid)), ("LAYERS", str(self.layers)), ("CHIP", str(chip)),
                ("HALVES", str(self.halves)), ("GLOBAL_LO", f"{glob & 0xFFFFFFFF}u"), ("GLOBAL_HI", f"{glob >> 32}u"),
                ("SYNC", str(sync)), ("POS", str(self.pos.buffer_address())), ("UA", str(24 * tb["A"] // 64)),
                ("UM", str(24 * tb["M"] // 64)), ("UH", str(24 * tb["H"] // 64)),
                ("HEAD", str(int(self.head is not None))), ("EMBED", str(1 if self.embed else 2 if self.x_from is not None else 0)), ("GRP", str(2 if self.rows > 4 else 13)),
                ("HELP", str(int(bool(self.help)))), ("HA", str(PARTS[0])), ("HB", str(PARTS[1])), ("GROUPS", str(int(self.groups))), ("JOINT", str(int(self.joint))), ("TAPS", str(0 if self.taps is None else 2 if self.rows > 16 else 1)), ("MAXB", str(self.maxb)), ("KVWIN", os.environ.get("MUSE_KVWIN", "8")),
                ("Q_SCALE", f32(3.87 / math.sqrt(128)))]  # fmt: skip
        defs += [("O_" + n, str(off.get(i, 0))) for n, i in dict(
            INV=1, Q=24, ACT_H=2, ACT_F=3, ACT_O=22, HUBIN=4, COL=21, P_IN=30, P_R2=39, P_S2=44, R1=54, R1_S=50, GH=60).items()]  # fmt: skip
        if self.halves & 1:
            defs += [("PT_W", str(self.pt_w)), ("PT_PAGE", str(self.valid * self.pt_w * 4))]
        if self.dump is not None:
            defs.append(("DUMP", "1"))
        if os.environ.get("MUSE_STALL"):  # tests: DRAM idle time of the stream cores (stream_b.cpp)
            defs.append(("STALL", "1"))
        if os.environ.get("MUSE_MARKS"):  # tests: stage times of one layer
            defs.append(("MARKL", os.environ["MUSE_MARKS"]))
        defs += [tuple(d.split("=")) for d in os.environ.get("MUSE_DEFS", "").split(",") if d and self.groups]  # tests: switches of single causes
        if os.environ.get("MUSE_NOKV"):  # tests: the attention's compute without its DRAM reads (sdpa_b.cpp)
            defs.append(("NOKV", "1"))
        if os.environ.get("MUSE_ABL"):  # tests: parts of the attention's compute left out (sdpa_c.cpp, prep_c.cpp)
            defs.append(("ABL", os.environ["MUSE_ABL"]))
        rb, rn, rc, hb, hn, hc, cn, pn, pc, sb, sn, sc = (ttnn.RuntimeArgs() for _ in range(12))
        for s, c in enumerate(st):
            bk = [b for b, _ in banks_of(s)]
            shape = []
            for t in "AMH":
                row = int(L.place(lens[t], s, torch.tensor([0]))[1][0]) if t in lens else 0
                shape += [row * tb[t], lens[t][s] // 24, 24 * tb[t]] if t in lens else [0, 0, 0]
            at = [w[t].buffer_address() for w in self.weights for t in parts]
            at += [self.head.buffer_address()] if self.head is not None else []
            rb[c[0]][c[1]] = [sync, s & 3, self.window, len(bk)] + (bk + [0] * 4)[:4] + shape + at
            h = v(HUBS[s // 13])
            rn[c[0]][c[1]] = [sync, s, col.x, col.y, h.x, h.y, s % 13, root.x, root.y, self.sums.buffer_address(),
                              self.w.buffer_address()] + xy((PREP * 2)[: self.valid]) + ([self.taps.buffer_address()] if self.taps is not None and self.rows > 16 else []) + (
                              [t.buffer_address() for t in self.embed] if self.embed else [self.x_from.buffer_address(), 0] if self.x_from is not None else [0, 0])  # fmt: skip
            if self.dump is not None:
                rn[c[0]][c[1]].append(self.dump.buffer_address())
            rc[c[0]][c[1]] = [sync, s, self.launches * self.norms & 1]
        for h, c in enumerate(HUBS):
            me = v(c)
            hb[c[0]][c[1]] = [sync, *((2, 1) if h == 0 else (1, 2)), me.x, me.y, self.norms] + xy(st[13 * h : 13 * h + 13])
        c = HUBS[0]
        nsum = 2 * self.norms + (self.head is not None)
        hn[c[0]][c[1]] = [sync, nsum, self.sums.buffer_address()] + rect + box(PREP[0], PREP[-1])
        hc[c[0]][c[1]] = [nsum]
        full, (tc, ta) = box((0, 0), (GRID[0] - 1, GRID[1] - 1)), self.token_src
        cn[HUBS[1][0]][HUBS[1][1]] = [sync] + rect + full + [self.state.buffer_address(), *xy([tc]), ta]
        if self.halves & 1:
            kv = [t.buffer_address() for t in self.kv]
            for u, c in enumerate(PREP[: min(self.valid, 16)]):
                pn[c[0]][c[1]] = [u, col.x, col.y, *(t.buffer_address() for t in self.rope), *full, *xy(PREP[:1])]
                pc[c[0]][c[1]] = [u]
            for i, c in enumerate(self.sd):
                sb[c[0]][c[1]] = [i, self.table.buffer_address()] + kv
                sn[c[0]][c[1]] = [i] + kv + xy(self.sd) + xy((PREP * 2)[: self.valid])
                sc[c[0]][c[1]] = [i]
                if self.help:
                    h = next((h for h in range(2) if c in self.helpers[h]), None)
                    if h is None:
                        sb[c[0]][c[1]].append(0), sn[c[0]][c[1]].append(2), sc[c[0]][c[1]].append(0)
                        continue
                    s = self.helpers[h].index(c)
                    g0, bk = 52 - PARTS[0] - PARTS[1] + (PARTS[0] if h else 0), [b for b, _ in banks_of(s)]
                    row = int(L.place(lens["M"], s, torch.tensor([0]))[1][0]) * tb["M"]
                    sb[c[0]][c[1]].extend([PARTS[h], g0, len(bk), i & 3] + (bk + [0] * 4)[:4] + [w["M"].buffer_address() + row for w in self.weights])
                    sn[c[0]][c[1]].extend([h, v(st[s]).x, v(st[s]).y])
                    sc[c[0]][c[1]].extend([PARTS[h], 4 * g0 - (0 if c in self.strip_cores or self.rows > 16 else 8 * WIDE)])  # where the core's ACT_H starts
        dm = lambda n: ttnn.DataMovementConfigDescriptor(  # noqa: E731
            processor=(ttnn.DataMovementProcessor.RISCV_0, ttnn.DataMovementProcessor.RISCV_1)[n],
            noc=(ttnn.NOC.RISCV_0_default, ttnn.NOC.RISCV_1_default)[n])  # fmt: skip
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for i in FP32_CBS + ((27,) if self.x_from is not None else ()):
            modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
        def comp():
            cfg = ttnn.ComputeConfigDescriptor(math_fidelity=getattr(ttnn.MathFidelity, self.fidelity),
                                               fp32_dest_acc_en=True, dst_full_sync_en=True, math_approx_mode=False)  # fmt: skip
            cfg.unpack_to_dest_mode = ttnn._ttnn.program_descriptor.VectorUnpackToDestMode(modes)
            return cfg
        kern = lambda f, cores, rt, cfg: ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=KD + f, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=crs(cores),
            compile_time_args=[], runtime_args=rt, config=cfg, defines=defs)  # fmt: skip
        ks = [kern("hub_b.cpp", HUBS, hb, dm(0)), kern("stream_b.cpp", st, rb, dm(0)), kern("stream_n.cpp", st, rn, dm(1)),
              kern("stream_c.cpp", st, rc, comp()), kern("root_n.cpp", [HUBS[0]], hn, dm(1)),
              kern("root_c.cpp", [HUBS[0]], hc, comp()), kern("collector_n.cpp", [HUBS[1]], cn, dm(1))]  # fmt: skip
        if self.halves & 1:
            up = PREP[: self.valid]
            ks += [kern("prep_n.cpp", up, pn, dm(1)), kern("prep_c.cpp", up, pc, comp()), kern("sdpa_b.cpp", self.sd, sb, dm(0)),
                   kern("sdpa_n.cpp", self.sd, sn, dm(1)), kern("sdpa_c.cpp", self.sd, sc, comp())]  # fmt: skip
        prog = ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs)
        node = lambda i: mesh.get_fabric_node_id(ttnn.MeshCoordinate(0, i % 4))  # noqa: E731
        for h, c in enumerate(HUBS):
            for peer in (chip + 1, chip + 3):
                fab = ttnn.setup_fabric_connection(mesh, node(chip), node(peer), h, prog, CC(*c))
                prog.kernels[0].runtime_args[c[0]][c[1]].extend(fab)
        return prog

    def run(self):
        """queue one step (traceable when the number of half layers is even: then no argument changes between launches)"""
        if self.mpd is None or self.norms % 2:
            self.mpd = ttnn.MeshProgramDescriptor()
            for chip in range(L.CHIPS):
                m = ttnn.MeshCoordinate(0, chip)
                self.mpd[ttnn.MeshCoordinateRange(m, m)] = self._program(chip)
        ttnn.generic_op([*self.io, self.state, self.tok, self.sync], self.mpd)
        self.launches += 1

    # ---------------------------------------------------------------- logits
    def logits_address(self) -> int:
        """L1 address of the raw logits on the stream cores: valid from the end of a launch until another program runs there"""
        if self.base is None:
            b = self.words()[:, [self.cores.index(c) for c in self.st], 47].unique().tolist()
            assert len(b) == 1 and b[0], "no launch yet"
            self.base = b[0]
        return self.base + self._cbs()[1][26]

    def export_logits(self):
        """queue the copy of the raw logits to `self.out` in DRAM"""
        R = self.rows
        if not hasattr(self, "out"):
            self.out = ttnn.from_torch(torch.zeros(1, 1, R, L.VOCAB_CHIP), dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT,
                                       device=self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                       mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh))  # fmt: skip
        rt = ttnn.RuntimeArgs()
        for s, c in enumerate(self.st):
            rt[c[0]][c[1]] = [self.logits_address(), self.out.buffer_address(), L.head_first_col(s), L.head_cols(s), R, L.VOCAB_CHIP * 4]
        k = ttnn.KernelDescriptor(kernel_source=KD + "export.cpp", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                  core_ranges=crs(self.st), compile_time_args=[], runtime_args=rt,
                                  config=ttnn.WriterConfigDescriptor())  # fmt: skip
        ttnn.generic_op([self.sync, self.out], ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[]))

    def host_logits(self, out=None, live=None) -> torch.Tensor:
        """[rows, vocab] final logits (softcap applied); rows not in `live` are zero"""
        parts = [ttnn.to_torch(s)[0, 0] for s in ttnn.get_device_tensors(out or self.out)]
        live = list(range(self.rows)) if live is None else list(live)
        x = torch.zeros(self.rows, L.VOCAB)
        for r in live:
            y = torch.cat([p[r] for p in parts])
            x[r] = torch.tanh_(y[: L.VOCAB].mul_(0.19611613513818404 / 20)).mul_(20)
        return x

    # ---------------------------------------------------------------- inputs
    def set_pos(self, pos: list, leaders: list | None = None):
        """the positions the next launch consumes (-1: idle row); every launch advances them. leaders (groups): per row the first
        row of its group; a group's rows are consecutive, and so are their positions"""
        n = self.places
        p = torch.full((1, 1, 1, 2 * n), -1, dtype=torch.int32)
        p[..., n:] = torch.arange(n)
        if leaders is not None:
            assert self.groups
            p[..., n : n + len(leaders)] = torch.tensor(leaders, dtype=torch.int32)
        p[..., : len(pos)] = torch.tensor(pos, dtype=torch.int32)
        l1_sharded(self.mesh, [HUBS[1]], p, ttnn.uint32, into=self.state)

    def set_tokens(self, tokens: list):
        p = torch.zeros(1, 1, 1, self.places, dtype=torch.int32)
        p[..., : len(tokens)] = torch.tensor(tokens, dtype=torch.int32)
        l1_sharded(self.mesh, [HUBS[1]], p, ttnn.uint32, into=self.tok)

    def set_table(self, blocks: torch.Tensor):
        """blocks [users, n]: the physical block of every logical one"""
        t = torch.zeros(self.valid, self.pt_w * SDPA, dtype=torch.int32)
        t[: len(blocks), : blocks.shape[1]] = blocks.int()
        t = t.reshape(self.valid, self.pt_w, SDPA)
        t = torch.stack([t[u].roll(4 * u, -1) for u in range(self.valid)])  # core P is logical core (P - 4 u) % 64
        t = t.permute(2, 0, 1).reshape(1, 1, SDPA, -1)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(t.contiguous(), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                                                        mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh)), self.table)  # fmt: skip

    # ---------------------------------------------------------------- test access
    def set_x(self, x: torch.Tensor):
        """x [rows, 6656]"""
        l1_sharded(self.mesh, self.st, x.reshape(self.rows, 26, 256).permute(1, 0, 2)[None], ttnn.float32, self.tile, self.x)

    def get_x(self) -> torch.Tensor:
        """[4, rows, 6656]"""
        return read_sharded(self.x, self.st).permute(0, 2, 1, 3).reshape(L.CHIPS, self.rows, L.H)

    def marks(self) -> torch.Tensor:
        """[4, 26, 3 RISCs, 64] raw cycle counts of the stream cores"""
        s = read_sharded(self.sync, self.cores).to(torch.int64) & 0xFFFFFFFF
        return s[:, [self.cores.index(c) for c in self.st], 0, 1024 : 1024 + 192].reshape(L.CHIPS, 26, 3, 64)

    def dumped(self) -> dict:
        """each stream core's buffers after a one-layer launch: {"land": [4, 26, 4 chips, rows, 256], "inv": [4, 26, 2, rows],
        "y", "w": [4, 26, rows, 256], "gate", "up": [4, 26, rows, 192]}"""
        R = self.rows
        raw = read_sharded(self.dump, self.st).to(torch.int64).to(torch.int32).contiguous().reshape(L.CHIPS, 26, -1)
        n16 = 32 * R * 16
        untile = lambda t: t.reshape(*t.shape[:-3], 2, R, 16).transpose(-3, -2).reshape(*t.shape[:-3], R, 32)  # noqa: E731
        land = raw[:, :, :n16].contiguous().view(torch.bfloat16).float().reshape(L.CHIPS, 26, 32, 2, R, 16)
        f = raw[:, :, n16:].contiguous().view(torch.float32).reshape(L.CHIPS, 26, 30, 2, R, 16)
        cat = lambda t: untile(t).transpose(-3, -2).reshape(*t.shape[:-4], R, -1)  # noqa: E731
        return {"land": cat(land.reshape(L.CHIPS, 26, 4, 8, 2, R, 16)), "inv": untile(f[:, :, :2])[..., 0],
                "y": cat(f[:, :, 2:10]), "gate": cat(f[:, :, 10:16]), "up": cat(f[:, :, 16:22]), "w": cat(f[:, :, 22:30])}

    def words(self) -> torch.Tensor:
        """[4, cores, 256] the sync words of every program core"""
        return (read_sharded(self.sync, self.cores).to(torch.int64) & 0xFFFFFFFF)[:, :, 0, :1024:4]
