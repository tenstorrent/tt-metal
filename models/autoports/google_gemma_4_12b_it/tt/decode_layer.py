# SPDX-License-Identifier: Apache-2.0
"""Host builder of the fused decode-layer program (M-core part; the attention stage comes from tt/attn_stage.py).

See doc/DECODE_DESIGN.md. Activations are [TH=16 rows (users), cols] in [16,32] bf16 tiles.
"""
import os
import struct
from dataclasses import dataclass

import torch

import ttnn

from .cores import m_cores
from .l1cfg import L1_ALLOC_BASE_DEFAULT, cfg_ring_extra

HERE = os.path.dirname(os.path.abspath(__file__))
KDIR = os.path.join(os.path.dirname(HERE), "kernels")

TH = 16
ACT_TILE = ttnn.Tile([TH, 32])
ATB = TH * 32 * 2  # bf16 activation tile bytes
PTB = TH * 32 * 4  # fp32 partial tile bytes
NSL = 8
ACT_SL = 30  # act tiles of the half-0 owner (60 per bank, 30 / 30)
ACT_PB = 60
N_OWNERS = 16
WTILE_BYTES = {ttnn.bfloat8_b: 1088, ttnn.bfloat4_b: 576, ttnn.bfloat16: 2048}

# CB ids (kernels/m_common.hpp)
CB_IN, CB_W, CB_ATTN, CB_ACT, CB_QKV, CB_SL, CB_X, CB_H, CB_SQ, CB_PART = range(10)
CB_PA, CB_PB = 10, 11
CB_S, CB_ONES, CB_WV, CB_XS, CB_ACTS, CB_LOG, CB_XIN, CB_TS = range(15, 23)
SEM_IDS_M = list(range(10))


def f32_bits(x):
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def l1_sharded(dev, cores, shard_hw, dtype=ttnn.bfloat16, tile=ACT_TILE):
    """Zeroed L1 height-sharded tensor, one [shard_h, shard_w] shard per core (same address on every core)."""
    h, w = shard_hw
    mc = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(
            ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores]), [h, w], ttnn.ShardOrientation.ROW_MAJOR
        ),
    )
    t = torch.zeros(h * len(cores), w)
    return ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT, tile=tile, device=dev, memory_config=mc)


@dataclass
class MBuffers:
    """Persistent L1 buffers of the M cores (shared by all layer programs and the LM head program)."""

    xn: ttnn.Tensor  # 16 owners x 8 tiles, owner-major
    big: ttnn.Tensor  # attention output (<=256 tiles) / act (480 tiles)
    x: ttnn.Tensor  # residual slice, 8 tiles

    @staticmethod
    def columns(dev):
        """All cores of the M columns (16 M cores + 4 A cores): the attention stage multicasts its output tiles and
        SEM_ATTN increments to whole columns, so the buffers' range and SEM_ATTN must exist on all of them."""
        xs = sorted({c.x for c in m_cores(dev)})
        g = dev.compute_with_storage_grid_size()
        return [ttnn.CoreCoord(x, y) for x in xs for y in range(g.y)]

    @staticmethod
    def all_cores(dev):
        """Column cores first, then every other worker core."""
        cols = MBuffers.columns(dev)
        g = dev.compute_with_storage_grid_size()
        seen = {(c.x, c.y) for c in cols}
        return cols + [ttnn.CoreCoord(x, y) for x in range(g.x) for y in range(g.y) if (x, y) not in seen]

    # L1 allocation is lockstep across cores, so a buffer on the column cores also takes its address range on every
    # other core. `big` is therefore sharded over ALL worker cores: on the column cores it is the M engine's
    # attention / act buffer, on the other cores the same range (ARENA_BYTES per core at big.buffer_address()) is the
    # attention stage's persistent arena.
    ARENA_BYTES = TH * 8 * ACT_PB * 32 * 2

    @classmethod
    def create(cls, dev):
        cores = cls.columns(dev)
        return cls(
            xn=l1_sharded(dev, cores, (TH, N_OWNERS * NSL * 32)),
            big=l1_sharded(dev, cls.all_cores(dev), (TH, 8 * ACT_PB * 32)),
            x=l1_sharded(dev, cores, (TH, NSL * 32)),
        )

    def addresses(self):
        return [self.xn.buffer_address(), self.big.buffer_address(), self.x.buffer_address()]

    def release(self):
        """Free the persistent L1 (prefill's ttnn ops need the whole L1 for their circular buffers)."""
        self._addr = self.addresses()
        self._spec = [(t.shape, t.dtype, t.layout, t.memory_config(), t.tile) for t in (self.xn, self.big, self.x)]
        for t in (self.xn, self.big, self.x):
            ttnn.deallocate(t)

    def restore(self, dev):
        """Re-allocate (no data written) in the same order; the allocator returns the same addresses as long as nothing
        else holds L1 meanwhile. Decode programs and traces have those addresses baked in, so a move is fatal."""
        from ttnn.tools.trace_allocation_tracker import corruptible_allocation_scope

        # These are the decode traces' own working buffers (rewritten every step), re-allocated at their captured
        # addresses: trace replay writing them is intended, so they are acknowledged to the trace allocation tracker.
        with corruptible_allocation_scope(dev):
            ts = [
                ttnn.allocate_tensor_on_device(ttnn.TensorSpec(sh, dt, ly, memory_config=mc, tile=tl), dev)
                for sh, dt, ly, mc, tl in self._spec
            ]
        self.xn, self.big, self.x = ts
        if self.addresses() != self._addr:
            raise RuntimeError(f"decode L1 buffers moved after prefill: {self._addr} -> {self.addresses()}")


def cbd(idx, cores_crs, ntiles, dtype=ttnn.bfloat16, tile=ACT_TILE, tensor=None, page=None):
    page = page or (
        WTILE_BYTES[dtype]
        if tile.tile_shape[0] == 32
        else tile.tile_shape[0] * 32 * {ttnn.bfloat16: 2, ttnn.float32: 4}[dtype]
    )
    fmt = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=page, tile=ttnn.TileDescriptor(tile))
    if tensor is not None:
        d = ttnn.cb_descriptor_from_sharded_tensor(idx, tensor)
        d.core_ranges = cores_crs
        d.total_size = ntiles * page
        d.format_descriptors = [fmt]
        return d
    return ttnn.CBDescriptor(total_size=ntiles * page, core_ranges=cores_crs, format_descriptors=[fmt])


def decode_fidelity():
    f = os.environ.get("GEMMA4_DECODE_FIDELITY", "hifi3").lower()  # hifi2 biases q/k/v gains -0.8%; hifi3 +1%
    return {
        "lofi": ttnn.MathFidelity.LoFi,
        "hifi2": ttnn.MathFidelity.HiFi2,
        "hifi3": ttnn.MathFidelity.HiFi3,
        "hifi4": ttnn.MathFidelity.HiFi4,
    }[f]


class _RA(dict):
    """rt[x][y] = args, converted to ttnn.RuntimeArgs per kernel core set."""

    def __missing__(self, x):
        self[x] = {}
        return self[x]

    def to_ttnn(self, cores, pad_to=0):
        """pad_to: zero-pad every core's args to this length, so sliding and full layers (different segment counts
        and QKV tables) are one cached program with one CB layout: a program change costs ~20 us between programs."""
        r = ttnn.RuntimeArgs()
        for c in cores:
            v = list(self[c.x][c.y])
            assert len(v) <= max(pad_to, len(v))
            r[c.x][c.y] = v + [0] * max(0, pad_to - len(v))
        return r


# max over layer kinds (6 segments, 17 QKV tiles); reader + carry (start, ghost, carry groups, next segment)
RD_ARGS, CP_ARGS, WR_ARGS = 9 + 8 * 6 + 3 + 8, 4 + 8 * 6 + 1, 34 + 2 * 17 + 4


def ring_groups(segs):
    """Group sizes (tiles) in ring order, exactly as m_reader.cpp stream_segment issues them."""
    out = []
    for kind, _a, _b, _nt, kt, _j0, ncols, ct in segs:
        for c0 in range(0, ncols, ct):
            w = min(ct, ncols - c0)
            tpr = 2 * w if kind == 1 else w
            rpg = 1 if tpr >= 4 else -(-4 // tpr)
            out += [tpr * rpg] * len(range(0, kt, rpg))
    return out


def ring_walk(pos, groups, ring):
    """Ring position after `groups` starting at `pos` (wrap rule of Ring::begin/commit)."""
    for g in groups:
        if pos + g > ring:
            pos = 0
        pos += g
        if pos == ring:
            pos = 0
    return pos


def carry_count(pos, groups, ring, limit):
    """How many leading groups fit in `limit` ring tiles (wrap skips included) starting at `pos`."""
    used = n = 0
    for g in groups:
        skip = ring - pos if pos + g > ring else 0
        if used + skip + g > limit:
            break
        used += skip + g
        pos = (0 if skip else pos) + g
        pos = 0 if pos == ring else pos
        n += 1
    return n


def l1_floor(dev, known_addr):
    """Lowest allocated L1 address (the allocator is lockstep over cores): a probe tensor of the largest free block
    lands in the free region below every L1 buffer (the bottom region is by far the largest), so its end is the floor.
    `known_addr` (a live L1 buffer) must lie at or above it."""
    view = ttnn.get_memory_view(dev, ttnn.BufferType.L1)
    n = view.largest_contiguous_bytes_free_per_bank // 4096 * 4096
    mc = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(
            ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))]),
            [n // 64, 32],
            ttnn.ShardOrientation.ROW_MAJOR,
        ),
    )
    t = ttnn.allocate_tensor_on_device(
        ttnn.TensorSpec([n // 64, 32], ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, memory_config=mc), dev
    )
    floor = t.buffer_address() + n
    ttnn.deallocate(t)
    if floor > known_addr:
        raise RuntimeError(f"L1 floor probe {floor} above a live buffer at {known_addr}")
    return floor


def sl_fp32():
    """O-projection and down-projection output slices (CB_SL) in fp32 instead of bf16: they feed the post-attention
    and post-feedforward RMS norms, whose output is added to the residual at full weight, so their bf16 rounding was
    the largest rounding the bf16 CPU simulation did not have (tests/debug_spike.py + local-error attribution)."""
    return int(os.environ.get("GEMMA4_SL_FP32", "0") == "1")  # off until validated (rows, carry, speed)


def carry_tiles():
    """Tiles of the next layer's weights a layer's reader prefetches into the ring during its tail (0: off)."""
    return int(
        os.environ.get("GEMMA4_CARRY", "1024")
    )  # capped at the ring; sweep 0/256/448/640/1024: b1 4K 29.55/29.24/29.00/28.70/28.62 ms


def seg(kind, a, b, nt, kt, j0, ncols, ct):
    return [kind, a, b, nt, kt, j0, ncols, ct]


class DecodeLayerM:
    """Builds the M-core kernels of one layer program (or the LM head program)."""

    def __init__(self, dev, cfg, bufs: MBuffers, ring_tiles=None, th=None):
        self.dev = dev
        # activation tile height = rows (users) computed: the decode bucket rounded up to 1/2/4/8/16
        self.th = th or int(os.environ.get("GEMMA4_TH", "16"))
        assert self.th in (1, 2, 4, 8, 16)
        self.tile = ttnn.Tile([self.th, 32])
        self.atb = self.th * 32 * 2
        self.ptb = self.th * 32 * 4
        self.cfg = cfg
        self.bufs = bufs
        self.cores = m_cores(dev)
        self.crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in self.cores])
        self.xy = []
        for c in self.cores:
            v = dev.worker_core_from_logical_core(c)
            self.xy.append((v.x << 16) | v.y)
        # multicast rectangles of the two M columns (virtual coords; writer is on NOC1: start = larger y)
        cols = sorted({c.x for c in self.cores})
        assert len(cols) == 2
        g = dev.compute_with_storage_grid_size()
        self.mc = []
        for cx in cols:
            vs = [dev.worker_core_from_logical_core(ttnn.CoreCoord(cx, y)) for y in range(g.y)]
            vys = sorted(v.y for v in vs)
            assert len({v.x for v in vs}) == 1 and vys == list(range(vys[0], vys[0] + g.y)), vys
            self.mc += [vs[0].x, vys[-1], vys[0], g.y]
        self.col_of = [cols.index(c.x) for c in self.cores]
        # Half-0 cores (bank workers) read on NOC0 and write on NOC1; half-1 cores (partners) the other way round:
        # partners reading on NOC0 share the bank worker's router (probe: 16 readers 357-371 GB/s), on NOC1 428-459.
        self.halves = [[c for o, c in enumerate(self.cores) if o % 2 == h] for h in (0, 1)]
        self.ring_fixed = ring_tiles or (
            int(os.environ["GEMMA4_RING_TILES"]) if "GEMMA4_RING_TILES" in os.environ else 0
        )
        self.set_l1_floor(942080)
        # constant tiles in DRAM
        self.ones = ttnn.from_torch(torch.ones(32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)

    def set_l1_floor(self, floor):
        """Weight ring: as many bfp8 tiles as fit between the static CBs and the lowest L1 buffer (`floor`, from
        l1_floor() when the programs are built), 8 KB spare. Non-ring static CB bytes measured from the clash reports:
        158144 at TH 4, 282560 at TH 16 (linear in TH)."""
        # The static CBs start at the L1 allocator base, which moves up by the bytes worker L1 gives to the
        # kernel-config ring (tt/l1cfg.py); the non-ring CBs were measured as 116672 B at the default base.
        try:  # python wrapper (ttnn/ttnn/device.py); its binding may be absent from an older _ttnn.so
            base = ttnn.device.get_allocator_base_address(self.dev, ttnn.BufferType.L1)
        except AttributeError:
            base = L1_ALLOC_BASE_DEFAULT + cfg_ring_extra()  # trust l1cfg (every opener uses device_kwargs)
        shift = base - L1_ALLOC_BASE_DEFAULT
        if shift != cfg_ring_extra():
            if cfg_ring_extra() != 0:
                raise RuntimeError(
                    f"L1 allocator base {base}, tt/l1cfg.py expects {L1_ALLOC_BASE_DEFAULT + cfg_ring_extra()}: open "
                    "the device with **l1cfg.device_kwargs(...) (serve.sh passes worker_l1_size from it)"
                )
            if not getattr(DecodeLayerM, "_base_warned", False):  # default worker L1: keep the ring as measured
                print(
                    f"WARNING: L1 allocator base {base} != {L1_ALLOC_BASE_DEFAULT} at the default worker L1", flush=True
                )
                DecodeLayerM._base_warned = True
            shift = 0
        # fp32 CB_SL (sl_fp32): NSL more bf16-tile-sized pages (512 B per activation row)
        auto = (floor - 8192 - (116672 + shift + (10368 + 512 * sl_fp32()) * self.th)) // 1088 // 8 * 8
        self.ring_tiles = self.ring_fixed or auto

    def wv_tensor(self, w_post_attn, w_post_ff):
        """[TH, 256*32]: tiles 0..119 post_attn (all rows equal), 128..247 post_ff."""
        t = torch.zeros(self.th, 256 * 32)
        t[:, :3840] = w_post_attn[None, :]
        t[:, 128 * 32 : 128 * 32 + 3840] = w_post_ff[None, :]
        return ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, tile=self.tile, device=self.dev)

    def segments(self, L, full, half):
        q_nt = 256 if full else 128
        k_nt = 16 if full else 64
        segs = []
        segs.append(seg(0, L["wq"].buffer_address(), 0, q_nt, 120, half * q_nt // 16, q_nt // 16, 8))
        segs.append(seg(0, L["wk"].buffer_address(), 0, k_nt, 120, half * k_nt // 16, k_nt // 16, 8))
        if not full:
            segs.append(seg(0, L["wv"].buffer_address(), 0, k_nt, 120, half * k_nt // 16, k_nt // 16, 8))
        n_attn = (8192 if full else 4096) // 32
        nsl = NSL if half == 0 else 7  # 15 hidden tiles per bank: halves 8 + 7
        segs.append(seg(0, L["wo"].buffer_address(), 0, 120, n_attn, half * NSL, nsl, 8))
        acols = ACT_SL if half == 0 else ACT_PB - ACT_SL
        segs.append(seg(1, L["wg"].buffer_address(), L["wu"].buffer_address(), 480, 120, half * ACT_SL, acols, 4))
        segs.append(seg(0, L["wd"].buffer_address(), 0, 120, 480, half * NSL, nsl, 8))
        return segs, n_attn

    def qkv_pages(self, full, bank, half):
        """Logical output columns (debug DRAM pages) of the q/k/v tiles in compute output order."""
        q_nt = 256 if full else 128
        k_nt = 16 if full else 64
        out = []
        base = 0
        for nt in [q_nt, k_nt] if full else [q_nt, k_nt, k_nt]:
            j0, nc = half * nt // 16, nt // 16
            out += [base + bank + 8 * (j0 + c) for c in range(nc)]
            base += nt
        return out

    def build(
        self,
        L,
        layer_idx,
        wv,
        x_from_dram=False,
        x_dram=None,
        attn_from_dram=False,
        attn_dram=None,
        qkv_out=1,
        qkv_table=None,
        dbg=None,
        x_dbg=False,
        attn_units=0,
        qkv_cols=0,
        dbg_parts=None,
        tokens=None,
        ts=None,
        fidelity=None,
        carry_in=None,
        next_L=None,
    ):
        """Returns (kernels, cbs, semaphores) for the M cores of one layer.

        Cross-layer carry: with next_L given, each reader prefetches the first groups of the next layer's first segment
        into the ring after its own stream (during the layer's tail); the next layer's program, built with carry_in =
        this build's self.carry_out, starts its ring where this one ended and skips those groups' reads. Valid only
        when the next program runs right after this one on the same CB layout (the decode chain)."""
        full = self.cfg.is_full(layer_idx)
        wdt = L["wq"].dtype
        ring = self.ring_for(wdt)
        limit = min(carry_tiles(), ring) if next_L is not None and next_L["wq"].dtype == wdt else 0
        self.carry_out = {}
        named = [
            ("ring_tiles", self.ring_for(wdt)),
            ("w_tile_bytes", WTILE_BYTES[wdt]),
            ("act_tile_bytes", self.atb),
            ("part_tile_bytes", self.ptb),
            ("th", self.th),
            ("x_from_dram", int(x_from_dram)),  # 0 residual in L1, 1 x tiles in DRAM (tests), 2 embedding gather
            ("attn_from_dram", int(attn_from_dram)),
            ("lmhead", 0),
            ("qkv_out", qkv_out),
            ("x_dbg", int(x_dbg)),
            ("log_page", 2048),
            ("ts", int(ts is not None)),
            ("rs_mode", int(os.environ.get("GEMMA4_RS_MODE", "0"))),
            ("norm_sfpu", int(os.environ.get("GEMMA4_NORM_SFPU", "1"))),
        ]
        self._sl_fp32 = sl_fp32() and not x_dbg  # the x_dbg dump copies CB_SL as bf16 pages
        rd, wr, cp = _RA(), _RA(), _RA()
        scalar = f32_bits(L["scalar"])
        for o, c in enumerate(self.cores):
            bank, half = o // 2, o % 2
            segs, n_attn = self.segments(L, full, half)
            flat = [v for s in segs for v in s]
            start, ghost = carry_in[o] if carry_in else (0, 0)
            end = ring_walk(start, ring_groups(segs), ring)
            nseg, n_carry = [0] * 8, 0
            if limit:
                nseg = self.segments(next_L, self.cfg.is_full(layer_idx + 1), half)[0][0]
                n_carry = carry_count(end, ring_groups([nseg]), ring, limit)
            self.carry_out[o] = (end, n_carry) if n_carry else (0, 0)
            rd[c.x][c.y] = (
                [
                    bank,
                    half,
                    self.ones.buffer_address(),
                    wv.buffer_address(),
                    x_dram.buffer_address() if x_dram is not None else 0,
                    tokens.buffer_address() if tokens is not None else 0,
                    attn_dram.buffer_address() if attn_dram is not None else 0,
                    n_attn,
                    len(segs),
                ]
                + flat
                + [start, ghost, n_carry]
                + nseg
            )
            cp[c.x][c.y] = [8 if half == 0 else 7, n_attn, scalar, len(segs)] + flat + [start]
            if qkv_out == 2:
                pages = self.qkv_pages(full, bank, half)
                tbl = [v for p in pages for v in (p, 0)]
            elif qkv_out == 1:
                tbl = [v for e in qkv_table[o] for v in e]
            else:
                tbl = []
            n_out = len(tbl) // 2
            if x_dbg:
                tbl = tbl + [qkv_cols // 32, bank, half, dbg_parts.buffer_address() if dbg_parts is not None else 0]
            wr[c.x][c.y] = (
                [o]
                + self.xy
                + self.mc_for(o)
                + [self.col_of[o]]
                + [
                    self.bufs.xn.buffer_address(),
                    self.bufs.big.buffer_address(),
                    self.bufs.x.buffer_address(),
                    n_attn,
                    attn_units,
                    dbg.buffer_address() if dbg is not None else 0,
                    ts.buffer_address() if ts is not None else 0,
                    n_out,
                ]
                + tbl
            )
        return self._program(named, rd, wr, cp, n_attn, wdt, fidelity or decode_fidelity())

    def build_lmhead(self, lm_head, logits, fidelity=None, ts=None):
        named = [
            ("ring_tiles", self.ring_for(lm_head.dtype)),
            ("w_tile_bytes", WTILE_BYTES[lm_head.dtype]),
            ("act_tile_bytes", self.atb),
            ("part_tile_bytes", self.ptb),
            ("th", self.th),
            ("x_from_dram", 0),
            ("attn_from_dram", 0),
            ("lmhead", 1),
            ("qkv_out", 0),
            ("x_dbg", 0),
            ("log_page", 2048 if logits.tile.tile_shape[0] == 32 else self.atb),
            ("ts", int(ts is not None)),
            ("rs_mode", 0),
            ("norm_sfpu", 1),
        ]
        rd, wr, cp = _RA(), _RA(), _RA()
        nt = lm_head.shape[-1] // 32
        per = nt // 16
        for o, c in enumerate(self.cores):
            bank, half = o // 2, o % 2
            s = seg(0, lm_head.buffer_address(), 0, nt, 120, half * per, per, 8)
            rd[c.x][c.y] = [bank, half, 0, 0, 0, 0, 0, 0, 1] + s
            cp[c.x][c.y] = [8, 0, 0, 1] + s
            pages = [bank + 8 * (half * per + j) for j in range(per)]
            wr[c.x][c.y] = (
                [o]
                + self.xy
                + self.mc_for(o)
                + [self.col_of[o]]
                + [
                    self.bufs.xn.buffer_address(),
                    0,
                    0,
                    0,
                    0,
                    logits.buffer_address(),
                    ts.buffer_address() if ts is not None else 0,
                    per,
                ]
                + pages
            )
        return self._program(named, rd, wr, cp, 0, lm_head.dtype, fidelity or decode_fidelity(), lmhead=True)

    def ring_for(self, wdt):
        """Ring tiles for a weight dtype: the same L1 bytes as ring_tiles bfp8 tiles, a multiple of 8 tiles."""
        return self.ring_tiles if wdt == ttnn.bfloat8_b else (self.ring_tiles * 1088 // WTILE_BYTES[wdt]) // 8 * 8

    @staticmethod
    def _unpack_modes(named):
        """CB_S (fp32 row scale) unpacks straight to DST in fp32 when the norms run on the SFPU."""
        m = [ttnn.UnpackToDestMode.Default] * 64
        if dict(named).get("norm_sfpu", 0):
            m[CB_S] = ttnn.UnpackToDestMode.UnpackToDestFp32
        vec = getattr(ttnn, "VectorUnpackToDestMode", None) or getattr(
            ttnn._ttnn.program_descriptor, "VectorUnpackToDestMode", None
        )
        return vec(m) if vec else m

    def mc_for(self, o):
        """Multicast rectangles in the order of owner o's writer NOC (NOC1 for half 0: start = larger y)."""
        if o % 2 == 0:
            return list(self.mc)
        m = list(self.mc)
        for c in range(2):
            m[4 * c + 1], m[4 * c + 2] = m[4 * c + 2], m[4 * c + 1]
        return m

    def _cbd(self, idx, cores_crs, ntiles, tile=None, **kw):
        return cbd(idx, cores_crs, ntiles, tile=tile or self.tile, **kw)

    def _program(self, named, rd, wr, cp, n_attn, wdt, fidelity, lmhead=False):
        crs = self.crs
        src = lambda n: os.path.join(KDIR, n)
        kernels = []
        for h, cores in enumerate(self.halves):
            hcrs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
            rnoc, wnoc = (ttnn.NOC.NOC_0, ttnn.NOC.NOC_1) if h == 0 else (ttnn.NOC.NOC_1, ttnn.NOC.NOC_0)
            kernels += [
                ttnn.KernelDescriptor(
                    kernel_source=src("m_reader.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=hcrs,
                    named_compile_time_args=named,
                    runtime_args=rd.to_ttnn(cores, RD_ARGS),
                    config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=rnoc),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=src("m_writer.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=hcrs,
                    named_compile_time_args=named,
                    runtime_args=wr.to_ttnn(cores, WR_ARGS),
                    config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=wnoc),
                ),
            ]
        ccfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=fidelity, fp32_dest_acc_en=True, dst_full_sync_en=True, math_approx_mode=False
        )
        ccfg.unpack_to_dest_mode = self._unpack_modes(named)
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=src("m_compute.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=crs,
                named_compile_time_args=named,
                runtime_args=cp.to_ttnn(self.cores, CP_ARGS),
                config=ccfg,
            )
        )
        T32 = ttnn.Tile([32, 32])
        b = self.bufs
        cbs = [
            self._cbd(CB_IN, crs, N_OWNERS * NSL, tensor=b.xn),
            self._cbd(CB_W, crs, self.ring_for(wdt), dtype=wdt, tile=T32),
            self._cbd(CB_TS, crs, 1, tile=T32, page=2048),
        ]
        if lmhead:
            cbs.append(self._cbd(CB_LOG, crs, 8))
        else:
            cbs += [
                # same CB layout for sliding and full layers (a layout change costs ~20 us between programs)
                self._cbd(CB_ATTN, crs, 256, tensor=b.big),
                self._cbd(CB_ACT, crs, 8 * ACT_PB, tensor=b.big),
                self._cbd(CB_QKV, crs, 16),
                self._cbd(CB_SL, crs, NSL, dtype=ttnn.float32 if self._sl_fp32 else ttnn.bfloat16),
                self._cbd(CB_X, crs, NSL, tensor=b.x),
                self._cbd(CB_H, crs, NSL),
                self._cbd(CB_SQ, crs, NSL),
                self._cbd(CB_PART, crs, 1, dtype=ttnn.float32),
                self._cbd(CB_PA, crs, N_OWNERS, dtype=ttnn.float32),
                self._cbd(CB_PB, crs, N_OWNERS, dtype=ttnn.float32),
                self._cbd(CB_XIN, crs, NSL, tensor=b.x),
                self._cbd(CB_S, crs, 1, dtype=ttnn.float32),
                self._cbd(CB_ONES, crs, 1, tile=T32, page=2048),
                self._cbd(CB_WV, crs, 2 * NSL),
                self._cbd(CB_XS, crs, NSL),
                self._cbd(CB_ACTS, crs, ACT_SL),
            ]
        col_crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in MBuffers.columns(self.dev)])
        sems = [
            ttnn.SemaphoreDescriptor(id=i, core_ranges=col_crs if i == 0 else crs, initial_value=0) for i in SEM_IDS_M
        ]
        return kernels, cbs, sems
