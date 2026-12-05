# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""qmk matvec stage (kernels/stages/matvec.hpp) and the broadcast stages (kernels/stages/bcast.hpp).

Matvec: y[B, N] = x[B, K] @ W[K, N] per chip on the reader cores. W is stored DRAM-sharded per bank in the order the
readers stream it (stream-K split, see matvec.hpp), bf16 / bf8 / bf4, fp32 accumulation, output bf16 or fp32 to a DRAM
tensor (OutDram) or to L1 buffers on consumer cores + a semaphore (OutL1). x comes from the readers' x landing buffer
(an XFeed epoch: a producer multicasts it, the matvec waits for the epoch). Consecutive matvecs stream back to back:
the weight streamer never waits for activations.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import torch

import ttnn

from .builder import DTYPES, NBANKS, TILE, Call, MkBuilder, Stage, tile_bytes

FID = {"lofi": ttnn.MathFidelity.LoFi, "hifi2": ttnn.MathFidelity.HiFi2, "hifi3": ttnn.MathFidelity.HiFi3,
       "hifi4": ttnn.MathFidelity.HiFi4}  # fmt: skip
# HiFi4 for bf8 / bf16 (HiFi2 on bf16 weights biases the gain low by 0.2-0.4%, GDN agent; same speed: DRAM-bound)
DEFAULT_FID = {"bf4": "lofi", "bf8": "hifi4", "bf16": "hifi4"}


def quantize(w: torch.Tensor, dtype: str) -> torch.Tensor:
    """w as the device stores it (block-float rounding per tile), back in float32"""
    if dtype == "fp32":
        return w.float()
    t = ttnn.from_torch(w.float(), dtype=DTYPES[dtype], layout=ttnn.TILE_LAYOUT)
    return ttnn.to_torch(t).float()


# ---------------------------------------------------------------------------------------------------------------------
# destinations
# ---------------------------------------------------------------------------------------------------------------------
@dataclass
class OutDram:
    """y to a DRAM-interleaved tensor [1, 1, TR, N_pad] (tile [TR, 32], one page per tile); no signal"""

    tensor: object = None  # created by the stage when None


@dataclass
class OutL1:
    """y tiles [n0, n1) to `addr` (+ (n - n0) * tile bytes) on each core, then semaphore `sem_key` += 1 from every
    reader (target per core: MkBuilder.sem_add -> self.targets[core] after setup)"""

    cores: list
    addr: object  # int or a tensor (its buffer address)
    sem_key: object
    n0: int = 0
    n1: int | None = None
    targets: dict = field(default_factory=dict)
    # optional per destination (n0, n1, absolute): tiles [n0, n1) to addr + (n - n0) tb, or addr + n tb if absolute;
    # or a list of such ranges for one core (e.g. kgroups partials [(g NT + s, g NT + s + 1, True) for g ...]); the core's
    # semaphore still gets one increment per reader; or (kgroups matvec) a grouped dest (n0, n1, absolute, G) with
    # G = kgroups for every entry: tiles [g NT + n0, g NT + n1) for all g < G, one word (absolute: at addr + tile tb;
    # else packed group after group) (compact runtime args only: OUT_MODE 3)
    dests: list | None = None


# ---------------------------------------------------------------------------------------------------------------------
# x broadcast
# ---------------------------------------------------------------------------------------------------------------------
class Bcast(Stage):
    """Multicast a buffer from a producer core to a landing buffer on every core of the reader rectangles, then set
    the landing's epoch semaphore to this broadcast's epoch (kernels/stages/bcast.hpp). Source: a DRAM tensor (`src`,
    interleaved, `pages` pages of `page_bytes`) or this core's L1 buffer `buf` (a tensor) once semaphore in_key
    reaches in_target (int or callable, resolved at build)."""

    headers = ("stages/bcast.hpp",)
    kind = "bcast"
    # producer RISC(s): "split" (default) = NCRISC / NOC 1 multicasts the rectangles west of the producer, BRISC / NOC 0
    # those east of it, in parallel (each NoC's direct direction; the readers' DRAM traffic is on NOC 0, eastward from
    # the DRAM columns); "nc" / "br" = one RISC for all rectangles
    risc = os.environ.get("QMK_FEED_RISC", "split")

    def __init__(self, name, core, *, pages: int, page_bytes: int, src=None, buf=None, in_key=None, in_target=None):
        self.name, self.core = name, tuple(core)
        self.pages, self.page_bytes = pages, page_bytes
        self.src, self.buf, self.in_key, self.in_target = src, buf, in_key, in_target

    def landing(self, b: MkBuilder):
        """(landing key, shard shape, dtype, tile rows) of this kind's landing buffer"""
        raise NotImplementedError

    def setup(self, b: MkBuilder):
        if self.core in b.rect_cores:
            raise ValueError(f"{self.name}: producer {self.core} inside the reader rectangles")
        role = f"prod_{self.core[0]}_{self.core[1]}"
        if role not in b.roles:
            b.role(role, [self.core])
        self.role = role
        st = b.state.setdefault(self.kind, dict(epoch=0, width=0, users={}))
        st["epoch"] += 1
        self.epoch = st["epoch"]
        st["users"][self.epoch] = []
        self.sem_id = b.sem(f"{self.kind}_epoch", b.rect_cores)
        self.val_sem = {r: b.sem(("bval", self.core, r), [self.core]) for r in ("br", "nc")}  # epoch word per RISC
        self.declare(b, st)
        # rectangles per producer RISC
        px = b.noc_xy(self.core)[0]
        groups = {"nc": [], "br": []}
        for r in b.readers.rects:
            x0, x1 = b.noc_xy((r[0], r[1]))[0], b.noc_xy((r[2], r[3]))[0]
            risc = self.risc if self.risc != "split" else ("br" if x0 > px else "nc")
            groups[risc].append(r)
        self.groups = {k: v for k, v in groups.items() if v}
        self.stage_cb, self.sp = {}, 1
        if self.src is not None and self.buf is None:
            # staging for a DRAM source: a program CB per producer RISC on the producer only (an L1 tensor would take
            # its size on every core: the L1 allocator is lockstep over all banks)
            self.sp = max(1, min(self.pages, 32768 // self.page_bytes))  # pages per slot (2 slots, <= 64 KB)
            for risc in self.groups:
                self.stage_cb[risc] = b.cb(("bstage", self.kind, self.core, risc), [self.core], "u32", 2 * self.sp,
                                           page_bytes=self.page_bytes)  # fmt: skip

    def tensors(self):
        return [t for t in (self.src, self.buf) if t is not None]

    def calls(self, b: MkBuilder):
        land = b.state[self.kind]["land"].buffer_address()
        from_dram = self.src is not None
        in_sem = b.sem(self.in_key, [self.core]) if self.in_key is not None else 0
        tgt = self.in_target() if callable(self.in_target) else (self.in_target or 0)
        buf = 0 if from_dram else self.buf.buffer_address()
        xd = self.src.buffer_address() if from_dram else 0
        ct = list(ttnn.TensorAccessorArgs(self.src).get_compile_time_args()) if from_dram else []
        out = []
        for risc, rs in self.groups.items():
            rects = []
            for x0, y0, x1, y1 in rs:
                a, c = b.noc_xy((x0, y0)), b.noc_xy((x1, y1))
                rects += [a[0], a[1], c[0], c[1], (x1 - x0 + 1) * (y1 - y0 + 1)]
            consts = dict(FROM_DRAM=int(from_dram), IN_SEM=in_sem, IN_TARGET=tgt, XTB=self.page_bytes, KT=self.pages,
                          VAL_SEM=self.val_sem[risc], X_SEM=self.sem_id, EPOCH=self.epoch, NRECT=len(rs),
                          STAGE_CB=self.stage_cb.get(risc, 0), SP=self.sp)  # fmt: skip
            out.append(
                Call(self.role, risc, "xfeed", consts, rt=lambda chip, core, r=rects: [land, buf, xd] + r, ct=ct)
            )
        return out


class XFeed(Bcast):
    """One x epoch: x [TR, K] bf16 (tile [TR, 32]) to the readers' x landing buffer. x_dram: [1, 1, TR, K] DRAM tensor;
    or buf (an L1 tensor on the producer, e.g. a matvec's OutL1) after in_key reaches in_target."""

    kind = "x"

    def __init__(self, name, core, k: int, *, x_dram=None, buf=None, in_key=None, in_target=None):
        self.k = k
        super().__init__(name, core, pages=k // TILE, page_bytes=0, src=x_dram, buf=buf, in_key=in_key,
                         in_target=in_target)  # fmt: skip

    def declare(self, b, st):
        self.page_bytes = tile_bytes("bf16", b.tr)
        st["width"] = max(st["width"], self.k)
        b.cb_tensor("x_land", b.rect_cores, "bf16", tile_rows=b.tr)
        _hook(b, _alloc_x_landing)


def _hook(b: MkBuilder, fn):
    hooks = b.state.setdefault("pre_build", [])
    if fn not in hooks:
        hooks.append(fn)


def _alloc_x_landing(b: MkBuilder):
    st = b.state["x"]
    # an epoch's users must be consecutive reader stages (the first pushes the whole x_land CB, the last pops it)
    spans = sorted((min(u.index for u in us), max(u.index for u in us), e) for e, us in st["users"].items() if us)
    for (a0, a1, e0), (b0, b1, e1) in zip(spans, spans[1:]):
        if b0 < a1:
            raise ValueError(f"x epochs {e0} and {e1} interleave: the users of one x epoch must be consecutive")
    t = b.l1_sharded(b.rect_cores, [b.tr, st["width"]], "bf16", tile_rows=b.tr)
    st["land"] = t
    st["kmax"] = st["width"]
    b.bind_cb("x_land", t)


# ---------------------------------------------------------------------------------------------------------------------
# matvec
# ---------------------------------------------------------------------------------------------------------------------
class Matvec(Stage):
    """y[B, N] = x[B, K] @ W[K, N] (per chip). w: [K, N] torch (same on every chip) or a list of one per chip.
    xfeed: the XFeed whose epoch is x. out: OutDram / OutL1 (default: a new OutDram tensor)."""

    compact_out = True  # OutL1 runtime args: one word per destination (mode 3); False: 5 words (mode 1, legacy)

    headers = ("stages/matvec.hpp",)

    def __init__(self, name, w, xfeed: XFeed, *, wdtype="bf8", out_dtype="bf16", out=None, fidelity=None,
                 nc: int | None = None, layout: str = "contig", kgroups: int = 1, x_local: bool = False,
                 x_pre: dict | None = None):  # fmt: skip
        self.name, self.xfeed = name, xfeed
        # x_pre (GR "mid on the W_up readers", gr_stage QMK_GR_MIDRD): x = bf16(silu(sum_g d_g / 4)) formed on every
        # reader from the W_down partials in L1 instead of an x_land epoch: dict(land = the fp32 [TR, 32]-tile L1 tensor
        # on the readers (tile g nd + k), out = the W_down OutL1 (its semaphore / per-core target), dg, nd). xfeed only
        # gives K (not an x_land user)
        self.x_pre = x_pre
        self.w = w if isinstance(w, (list, tuple)) else None
        self.w1 = w if not isinstance(w, (list, tuple)) else None
        self.wdtype, self.out_dtype = wdtype, out_dtype
        self.out = out if out is not None else OutDram()
        self.fid = os.environ.get("QMK_MV_FID") or fidelity or DEFAULT_FID[wdtype]  # env: experiments only
        self.nc_req = nc
        self.layout = layout
        # kgroups G > 1: one partial output per K group (K tiles [g K/G, (g + 1) K/G)): output tile g * NT + n (NT =
        # ceil(N / 32)) = x[:, group g] @ W[group g, n]. Runs as a matvec over [K/G, G * NT * 32] "virtual" columns
        # whose x tiles are offset by g * K/G (wq / N / nt are the virtual ones)
        self.kgroups = kgroups
        # x_local (kgroups only): every reader computes one K group only and finds ITS group's x at x_land tile 0
        # (x_land width K/G, not K): the x producer lands K tiles [g K/G, (g + 1) K/G) on the readers of group g only
        # (x_ranges() after setup: per group the reader rectangles)
        self.x_local = x_local
        if x_local and kgroups < 2:
            raise ValueError(f"{name}: x_local needs kgroups > 1")

    # ---- partition ---------------------------------------------------------------------------------------------
    def _split(self, R, nc):
        G = self.nt // nc
        U = G * self.kt
        rng = [(r * U // R, (r + 1) * U // R) for r in range(R)]
        split = any((u0 % self.kt) != 0 or (u1 % self.kt) != 0 for u0, u1 in rng)
        return rng, split

    def setup(self, b: MkBuilder):
        ws = self.w if self.w is not None else [self.w1] * b.chips
        G = self.kgroups
        self.xg_nt = None
        if G > 1:
            K0, N0 = int(ws[0].shape[0]), int(ws[0].shape[1])
            if K0 % (G * TILE):
                raise ValueError(f"{self.name}: K {K0} not a multiple of {G} x 32")
            if (K0 // G if self.x_local else K0) > self.xfeed.k:
                raise ValueError(f"{self.name}: K {K0} (x_local: K / {G}) > x width {self.xfeed.k}")
            nt0, kg = -(-N0 // TILE), K0 // G
            self.xg_nt = nt0

            def virt(w):
                v = torch.zeros(kg, G * nt0 * TILE, dtype=w.dtype)
                for g in range(G):
                    v[:, g * nt0 * TILE : g * nt0 * TILE + N0] = w[g * kg : (g + 1) * kg]
                return v

            ws = [virt(w) for w in ws]
        self.K, self.N = int(ws[0].shape[0]), int(ws[0].shape[1])
        if self.K % TILE:
            raise ValueError(f"{self.name}: K {self.K} not a multiple of 32")
        self.kt, self.nt = self.K // TILE, -(-self.N // TILE)
        if self.K > self.xfeed.k:
            raise ValueError(f"{self.name}: K {self.K} > x width {self.xfeed.k}")
        rd = b.readers
        R = rd.n
        cands = [self.nc_req] if self.nc_req else [c for c in (4, 2, 1) if self.nt % c == 0]
        if self.xg_nt is not None:  # a column group must not straddle K groups
            cands = [c for c in cands if self.xg_nt % c == 0]
        for nc in cands:
            rng, split = self._split(R, nc)
            if not split or nc == 1:
                break
        if split and nc != 1:
            raise ValueError(f"{self.name}: nc {nc} with split groups")
        self.nc, self.ranges, self.split = nc, rng, split
        if self.x_local:
            gpg = self.xg_nt // nc  # column groups per K group
            self.x_group = []
            for r, (u0, u1) in enumerate(rng):
                g0, g1 = u0 // self.kt // gpg, (u1 - 1) // self.kt // gpg
                if g0 != g1:
                    raise ValueError(f"{self.name}: x_local: reader {r} spans K groups {g0}..{g1} (units {u0}..{u1})")
                self.x_group.append(g0)
        self.tb = tile_bytes(self.wdtype)
        ch_fmt = max(1, b.chunk_bytes // self.tb)
        self.ch = max(nc, ch_fmt // nc * nc)
        # owners / contributors
        self.contrib = {}  # rank -> (owner rank, slot)
        self.owner = {}  # rank -> (target, n)
        if split:
            for g in range(self.nt // nc):
                lo, hi = g * self.kt, (g + 1) * self.kt
                touch = [r for r, (u0, u1) in enumerate(rng) if u0 < hi and u1 > lo]
                own = [r for r in touch if rng[r][0] <= lo < rng[r][1]][0]
                others = [r for r in touch if r != own]
                if not others:
                    continue
                slots = b.state.setdefault("inbox_slots", {})
                base = slots.get(own, 0)
                slots[own] = base + len(others)
                for i, r in enumerate(others):
                    self.contrib[r] = (own, base + i)
                self.owner[own] = (b.sem_add("mv_red", rd.cores[own], len(others)), len(others))
        # x epoch bookkeeping
        tr = b.tr
        if self.x_pre is None:
            b.state["x"]["users"][self.xfeed.epoch].append(self)
            self.cb_x = b.cb_index("x_land")
        else:
            xp = self.x_pre
            if self.kgroups > 1:
                raise ValueError(f"{self.name}: x_pre with kgroups")
            if self.kt > xp["nd"]:
                raise ValueError(f"{self.name}: x_pre: K tiles {self.kt} > landed tiles per group {xp['nd']}")
            self.cb_x = b.cb("mv_xpre", rd.cores, "bf16", self.kt, tile_rows=tr)
            self.cb_d = b.cb_tensor("mv_d", rd.cores, "fp32", tile_rows=tr, fp32_dest=True)
            b.bind_cb("mv_d", xp["land"])
            self.d_sem = b.sem(xp["out"].sem_key, rd.cores)
            tg = {xp["out"].targets[tuple(c)] for c in rd.cores}
            if len(tg) != 1:
                raise ValueError(f"{self.name}: x_pre: readers wait for different W_down counts {tg}")
            self.d_tgt = tg.pop()
        b.state.setdefault("rings", set()).add(self.wdtype)
        self.cb_w = b.cb(("ring", self.wdtype), rd.cores, self.wdtype, 3 * self.ch)
        self.cb_part = b.cb("mv_part", rd.cores, "fp32", 2, tile_rows=b.ptr)
        self.cb_own = b.cb("mv_own", rd.cores, "fp32", 2, tile_rows=b.ptr, fp32_dest=True)
        self.cb_inbox = b.cb("mv_inbox", rd.cores, "fp32", 1, tile_rows=b.ptr, fp32_dest=True)
        self.cb_out = b.cb(("mv_out", self.out_dtype), rd.cores, self.out_dtype, 8, tile_rows=tr)
        self.red_sem = b.sem("mv_red", rd.cores)
        self.x_sem = b.sem("x_epoch", b.rect_cores)
        if isinstance(self.out, OutL1):
            o = self.out
            o.n1 = o.n1 if o.n1 is not None else self.nt
            self.dest_sem = b.sem(o.sem_key, o.cores)
            o.targets = {tuple(c): b.sem_add(o.sem_key, c, R) for c in o.cores}
        self._weights(b, ws)
        if isinstance(self.out, OutDram) and self.out.tensor is None:
            self.out.tensor = ttnn.from_torch(
                torch.zeros(1, 1, tr, self.nt * TILE), dtype=DTYPES[self.out_dtype], layout=ttnn.TILE_LAYOUT,
                tile=ttnn.Tile([tr, TILE]), device=b.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(b.mesh))  # fmt: skip

    def x_ranges(self, b: MkBuilder) -> list:
        """x_local: [(g, k tile0, k tile1 (of the real K), [(x0, y0, x1, y1)] logical rectangles of group g's readers)]:
        the x producer lands x tiles [k tile0, k tile1) at x_land tile 0 of exactly these rectangles"""
        from models.autoports.qwen_qwen4_35b_a3b.tt.mk.builder import rects_of

        kg = self.kt
        out = []
        for g in range(self.kgroups):
            cores = [b.readers.cores[r] for r, gr in enumerate(self.x_group) if gr == g]
            out.append((g, g * kg, (g + 1) * kg, rects_of(cores)))
        return out

    def _weights(self, b: MkBuilder, ws):
        rd = b.readers
        kt, nt, nc = self.kt, self.nt, self.nc
        tiles_r = [(u1 - u0) * nc for u0, u1 in self.ranges]
        nch = max(-(-t // self.ch) for t in tiles_r)
        if self.layout == "contig":
            tmax = max(tiles_r)
            self.region = lambda j: j * tmax * self.tb
            self.stride = self.ch * self.tb
            shard_tiles = rd.rpb * tmax
        else:  # chunk-interleaved: chunk c of reader j at ((c * rpb + j) * CH) tiles
            self.region = lambda j: j * self.ch * self.tb
            self.stride = rd.rpb * self.ch * self.tb
            shard_tiles = nch * rd.rpb * self.ch
        zero = kt * nt  # index of the zero tile
        idx = torch.full((NBANKS, shard_tiles), zero, dtype=torch.long)
        for r, (u0, u1) in enumerate(self.ranges):
            bank, j = rd.banks[r], rd.idx[r]
            u = torch.arange(u0, u1)
            g, k = u // kt, u % kt
            n = (g[:, None] * nc + torch.arange(nc)[None, :]).reshape(-1)
            kk = k[:, None].expand(-1, nc).reshape(-1)
            flat = kk * nt + n  # tile (k, n)
            t = torch.arange(flat.numel())
            if self.layout == "contig":
                pos = j * (shard_tiles // rd.rpb) + t
            else:
                pos = ((t // self.ch) * rd.rpb + j) * self.ch + t % self.ch
            idx[bank, pos] = flat
        # tile map for other readers of the weights (prefill gathers from this copy): tile (k, n) of the padded
        # [kt * 32, nt * 32] weight (kgroups: of the virtual [K / G, G * NT * 32] one) is tile pos of bank `bank`'s
        # shard: bank-local DRAM address wt.buffer_address() + pos * tb; tile_src = bank * shard_tiles + pos, -1 if unused
        self.shard_tiles = shard_tiles
        self.tile_src = torch.full((kt * nt,), -1, dtype=torch.long)
        used = idx != zero
        self.tile_src[idx[used]] = (torch.arange(NBANKS)[:, None] * shard_tiles + torch.arange(shard_tiles)[None, :])[
            used
        ]
        self.wq = []
        shards = []
        for w in ws:
            wp = torch.zeros(kt * TILE, nt * TILE)
            wp[: self.K, : self.N] = w.float()
            wq = quantize(wp, self.wdtype)
            self.wq.append(wq[: self.K, : self.N].clone())
            tiles = wp.reshape(kt, TILE, nt, TILE).permute(0, 2, 1, 3).reshape(kt * nt, TILE, TILE)
            tiles = torch.cat([tiles, torch.zeros(1, TILE, TILE)])
            sh = tiles[idx.reshape(-1)].reshape(NBANKS, shard_tiles * TILE, TILE)  # [bank, rows, 32]
            shards.append(sh.permute(1, 0, 2).reshape(shard_tiles * TILE, NBANKS * TILE))
        host = ttnn.from_torch(torch.stack(shards), dtype=DTYPES[self.wdtype], layout=ttnn.TILE_LAYOUT,
                               mesh_mapper=ttnn.ShardTensorToMesh(b.mesh, dim=0))  # fmt: skip
        spec = ttnn.ShardSpec(ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(NBANKS - 1, 0))]),
                              [shard_tiles * TILE, TILE], ttnn.ShardOrientation.ROW_MAJOR)  # fmt: skip
        mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM, spec)
        self.wt = ttnn.to_device(host, b.mesh, memory_config=mc)
        self.tiles_r = tiles_r
        self.dram_bytes = sum(tiles_r) * self.tb  # per chip (the floor's bytes; zero padding not counted)

    def finalize(self, b: MkBuilder):
        # ring capacity: the ring budget split over the formats in use, a multiple of every chunk size is not needed
        # (chunks never cross the ring's end: skip), >= 3 chunks of the largest stage chunk
        rings = sorted(b.state["rings"])
        per = b.ring_kb * 1024 // len(rings)
        req = b.cb_reqs[("ring", self.wdtype)]
        cap = max(per // self.tb, req["pages"])
        req["pages"] = cap
        b.cb_reqs["mv_inbox"]["pages"] = max(1, max(b.state.get("inbox_slots", {}).values(), default=1))
        if self.x_pre is not None:  # its own CB_X: popped by itself
            self.x_wait, self.x_pop = False, True
            return
        users = b.state["x"]["users"][self.xfeed.epoch]
        self.x_wait = users[0] is self
        self.x_pop = users[-1] is self

    def tensors(self):
        out = [self.wt]
        if isinstance(self.out, OutDram):
            out.append(self.out.tensor)
        elif hasattr(self.out.addr, "buffer_address"):
            out.append(self.out.addr)
        return out

    def calls(self, b: MkBuilder):
        rd = b.readers
        cap = b.cb_reqs[("ring", self.wdtype)]["pages"]
        xcap = b.state["x"]["kmax"] // TILE if self.x_pre is None else self.kt
        rank = {c: r for r, c in enumerate(rd.cores)}
        waddr = self.wt.buffer_address()
        tr = b.tr
        otb = tile_bytes(self.out_dtype, tr)
        ptb = tile_bytes("fp32", b.ptr)

        def rt_stream(chip, core):
            r = rank[core]
            return [rd.banks[r], rd.banks[r] & 3, waddr + self.region(rd.idx[r]), self.tiles_r[r]]

        s_consts = dict(CB_W=self.cb_w, TB=self.tb, CAP=cap, CH=self.ch, MAXTX=b.max_tx, STRIDE=self.stride)

        def rt_comp(chip, core):
            r = rank[core]
            return [*self.ranges[r], self.owner.get(r, (0, 0))[1]]

        c_consts = dict(CB_X=self.cb_x, XCAP=xcap, X_POP=int(self.x_pop), CB_W=self.cb_w, CAP=cap, CH=self.ch,
                        NC=self.nc, KT=self.kt, FID=int(FID[self.fid].value), CB_OUT=self.cb_out, CB_PART=self.cb_part,
                        CB_OWN=self.cb_own, CB_INBOX=self.cb_inbox, HW_A=self.cb_x, HW_B=self.cb_w, HW_OUT=self.cb_out,
                        PTR=b.ptr, XG_NT=(1 << 16) if self.x_local else (self.xg_nt or self.nt),
                        REINIT=int(os.environ.get("QMK_MV_REINIT", "0")))  # fmt: skip
        xp_c = {}
        if self.x_pre is not None:  # (absent otherwise: the default path's consts / generated code are unchanged)
            dn = self.x_pre["dg"] * self.x_pre["nd"]
            xp_c = dict(X_PRE=1, CB_D=self.cb_d, DN=dn, DG=self.x_pre["dg"], ND=self.x_pre["nd"])
            c_consts.update(xp_c)
            xp_c = dict(xp_c, D_SEM=self.d_sem, D_TGT=self.d_tgt)
        out = self.out
        if isinstance(out, OutDram):
            gstride = 0
            mode, ndest, dsem = 0, 0, 0
            ct = list(ttnn.TensorAccessorArgs(out.tensor).get_compile_time_args())
            dargs = [out.tensor.buffer_address()]
        else:
            gstride = 0
            ndest, dsem, ct = len(out.cores), self.dest_sem, []
            addr = out.addr.buffer_address() if hasattr(out.addr, "buffer_address") else int(out.addr)
            # compact (mode 3, one word per destination) unless a subclass patches the 5-word legacy args (mode 1)
            if self.compact_out and type(self).calls is Matvec.calls:
                mode, dargs = 3, [addr]
                dests = out.dests or [(out.n0, out.n1, False)] * len(out.cores)
                flat = [e for d in dests for e in ([d] if isinstance(d, tuple) else d)]
                grouped = [len(e) > 3 for e in flat]
                if any(grouped) and not all(grouped):
                    raise ValueError(f"{self.name}: OutL1.dests: grouped (4-tuple) and plain entries mixed")
                gstride = self.xg_nt if all(grouped) and self.kgroups > 1 else 0
                for c, d in zip(out.cores, dests):
                    x, y = b.noc_xy(c)
                    for i, dd in enumerate([d] if isinstance(d, tuple) else list(d)):
                        n0, n1, ab = dd[:3]
                        if len(dd) > 3 and dd[3] != (gstride and self.kgroups):
                            raise ValueError(
                                f"{self.name}: grouped dest {dd}: G must be kgroups {self.kgroups} for all"
                            )
                        assert x < 32 and y < 32 and 0 <= n0 <= n1 < 1024, (x, y, n0, n1)
                        # bit 20: extra range of the same core (no semaphore increment: one per core and reader)
                        dargs.append((x << 27) | (y << 22) | (int(ab) << 21) | (int(i > 0) << 20) | (n0 << 10) | n1)
                ndest = len(dargs) - 1
            else:
                assert out.dests is None, "OutL1.dests needs the compact mode"
                mode, dargs = 1, []
                for c in out.cores:
                    dargs += [*b.noc_xy(c), addr, out.n0, out.n1]

        def rt_io(chip, core):
            r = rank[core]
            if r in self.contrib:
                o, slot = self.contrib[r]
                cx, cy = b.noc_xy(rd.cores[o])
                con = [cx, cy, slot]
            else:
                con = [0, 0, 0]
            return [*self.ranges[r], *con, *self.owner.get(r, (0, 0)), *dargs]

        io_consts = dict(X_WAIT=int(self.x_wait), X_SEM=self.x_sem, X_EPOCH=self.xfeed.epoch, CB_X=self.cb_x,
                         XCAP=xcap, CB_PART=self.cb_part, CB_OUT=self.cb_out, CB_INBOX=self.cb_inbox,
                         RED_SEM=self.red_sem, PART_TB=ptb, OUT_TB=otb, NC=self.nc, KT=self.kt, OUT_MODE=mode,
                         NDEST=ndest, DEST_SEM=dsem, GSTRIDE=gstride)  # fmt: skip
        io_consts.update(xp_c)
        return [
            Call("readers", "br", "mv_stream", s_consts, rt=rt_stream),
            Call("readers", "tr", "mv_compute", c_consts, rt=rt_comp),
            Call("readers", "nc", "mv_io", io_consts, rt=rt_io, ct=ct),
        ]

    # ---- reference / readback ------------------------------------------------------------------------------------
    def reference(self, x: torch.Tensor, chip: int = 0) -> torch.Tensor:
        """x [B, K] (bf16-rounded as the device sees it) @ the quantized W, fp32 (kgroups: the G partials side by
        side, [B, G * NT * 32])"""
        if self.kgroups > 1:
            G, kg, w = self.kgroups, self.K, self.wq[chip]
            cw = w.shape[1] // G
            return torch.cat([x.float()[:, g * kg : (g + 1) * kg] @ w[:, g * cw : (g + 1) * cw] for g in range(G)], 1)
        return x.float()[:, : self.K] @ self.wq[chip]

    def result(self, chip: int = 0, rows: int | None = None) -> torch.Tensor:
        o = self.out
        if isinstance(o, OutL1):  # the first destination's buffer (a tensor), tiles [n0, n1)
            t = ttnn.to_torch(ttnn.get_device_tensors(o.addr)[chip]).float().reshape(-1, (o.n1 - o.n0) * TILE)
            return t[: rows if rows else t.shape[0], : min(self.N - o.n0 * TILE, (o.n1 - o.n0) * TILE)]
        t = ttnn.get_device_tensors(self.out.tensor)[chip]
        y = ttnn.to_torch(t).float().reshape(-1, self.nt * TILE)
        return y[: rows if rows else y.shape[0], : self.N]
