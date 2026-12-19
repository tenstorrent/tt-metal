# SPDX-License-Identifier: Apache-2.0
"""Attention stage of the fused decode layer (gemma-4-12B, one Blackhole chip): runs on the A cores.

H cores normalise and rope the raw q/k/v head tiles the M cores send, chunk cores run flash decode over the paged bfp8
KV cache (the core holding a segment's newest tile row patches the new K/V row into it and writes it back), RPH
reducers per q head combine the partials of HDT / RPH output tiles each and write them to the output cores (free cores
of the M columns), which multicast them down their column and increment SEM_ATTN there. See kernels/attn_common.hpp for the argument layout and doc/DECODE_DESIGN.md for the contract.

Usage:
    st = AttnStage(dev, cfg, weights, bufs, layout)  # once, after the KV cache exists: L1 buffers, RoPE tables
    kernels, cbs, sems, qkv_table, attn_units = st.build(layer, th, kv, inputs)   # per layer and tile height
"""
import json
import os

import torch

import ttnn

from .cores import m_cores

HERE = os.path.dirname(os.path.abspath(__file__))
KDIR = os.path.join(os.path.dirname(HERE), "kernels")

# kernels/attn_common.hpp (CB ids)
CB_PLAN = 0
CB_K = 1
CB_V = 2
CB_MASK = 3
CB_SCAL = 4
CB_ZERO = 5
CB_QRM = 6
CB_Q = 7
CB_S = 8
CB_P = 9
CB_MA = 10
CB_MB = 11
CB_LA = 12
CB_LB = 13
CB_STK = 14
CB_OA = 15
CB_OB = 16
CB_FIN = 17
CB_ORM = 18
CB_HX = 19
CB_COS = 20
CB_RSTG = 21
CB_NW = 22
CB_SQ = 23
CB_HSC = 24
CB_RS = 25
CB_XN = 26
CB_QT = 27
CB_QROWS = 28
CB_KOUT = 29
CB_VOUT = 30
CB_OSTK = 31
CB_CORR = 32
CB_MREF = 33
CB_SEL = 34
CB_E = 35
CB_ET = 36
CB_W = 37
CB_LINV = 38
CB_ACC = 39
CB_ROUT = 40
CB_WSCR = 41
CB_RSCR = 42
CB_OSTG = 43
CB_NEG = 44
CB_RTOK = 45
CB_PIECE = 46
CB_WPC = 47
RA_COUNT = 54
RA_DBG = 19  # kernels/attn_common.hpp: the last per-core arg compute reads
N_XY = 90  # writer common runtime args: xy of the chunk cores, then (ATTN_WEIGHTS) the plan weights
# per-core K/V read weights (rows y = 0..9, columns x = 1..6, 8..10): calibrated on full-layer B=16 32K with the
# NOC1 reader on rows 0-2 (tests/test_attn_stage.py ATTN_GRID=1 + rate = chunks / reader time, 3 undamped passes)
_RW = [
    [1.569, 1.555, 1.552, 1.522, 1.292, 0.787, 0.774, 0.516, 0.519],
    [1.568, 1.565, 1.554, 1.530, 1.301, 0.796, 0.761, 0.518, 0.516],
    [1.568, 1.570, 1.552, 1.519, 1.288, 0.789, 0.780, 0.519, 0.516],
    [0.313, 0.296, 0.307, 0.339, 0.369, 0.433, 0.467, 0.603, 0.776],
    [0.294, 0.294, 0.303, 0.317, 0.341, 0.367, 0.392, 0.502, 0.708],
    [0.319, 0.309, 0.322, 0.368, 0.435, 0.499, 0.561, 0.799, 1.120],
    [0.375, 0.361, 0.400, 0.489, 0.640, 0.794, 0.918, 1.419, 1.512],
    [1.359, 1.016, 1.074, 1.362, 1.534, 1.534, 1.564, 1.562, 1.547],
    [1.576, 1.567, 1.558, 1.558, 1.558, 1.562, 1.556, 1.561, 1.548],
    [1.576, 1.566, 1.564, 1.561, 1.559, 1.564, 1.562, 1.559, 1.537],
]
READ_WEIGHTS = {f"{x},{y}": _RW[y][i] for y in range(10) for i, x in enumerate((1, 2, 3, 4, 5, 6, 8, 9, 10))}
HK_NONE, HK_Q, HK_K, HK_V, HK_KV = range(5)
NONE = 0xFFFFFFFF
SEM_QKV, SEM_H, SEM_HUB, SEM_FREE, SEM_OUT = 8, 9, 10, 11, 12
SEM_ATTN = 0
KV_TILE_BYTES = {ttnn.bfloat16: 2048, ttnn.bfloat8_b: 1088}  # K/V cache tile (dtype of the cache)
BMAXU = 16  # users per batch (plan tables)
# most pieces (partial softmaxes) per user and kv group: the split of a user's keys into pieces depends only on its
# position (batch invariance); a reducer combines a user's pieces in the user's own 32-slot stack blocks
NPU = {False: int(os.environ.get("ATTN_NPU_SLIDING", "9")), True: int(os.environ.get("ATTN_NPU_FULL", "90"))}
PSMIN = {False: 1, True: int(os.environ.get("ATTN_PSMIN_FULL", "4"))}  # fewest chunks per piece


def max_pieces(npu, psmin, taper, nch_max, ps2=0):
    """Most pieces of one segment over nch = 1..nch_max (kernels/attn_plan.hpp Plan::init)."""
    best = 0
    for nch in range(1, nch_max + 1):
        ps = max(psmin, -(-nch // npu))
        if ps2 and ps > (ps2 >> 16):
            ps = max(ps2 >> 16, -(-nch // (ps2 & 0xFFFF)))
        npc = -(-nch // ps)
        if taper:
            pss = max(1, ps // (taper >> 8))
            nbig = (nch - nch * (taper & 0xFF) // 16) // ps
            npc = nbig + -(-(nch - nbig * ps) // pss)
        best = max(best, npc)
    return best


def taper_arg(full):
    """CT_TAPER (kernels/attn_plan.hpp) from ATTN_TAPER_FULL / ATTN_TAPER_SLIDING = "F,T": the last ~T/16 of each
    segment's chunks in pieces of max(1, ps/F) chunks (off when unset). Returns (arg, F, T)."""
    v = os.environ.get("ATTN_TAPER_FULL" if full else "ATTN_TAPER_SLIDING", "")
    if not v:
        return 0, 0, 0
    f, t = (int(x) for x in v.split(","))
    assert f >= 1 and 1 <= t <= 16, v
    return (f << 8) | t, f, t


# persistent L1 arena of the chunk cores (byte offsets; the arena is bufs.big's range on the non-column cores).
# Common to all roles: stamps, the q rows multicast by the hub. Then per role: H cores their head buffers, reducers
# their partial stack; the rest of each core's arena holds its K/V chunk buffers (as deep as fits, up to KVD).
OFF_DBG = 0  # DBG_SLOTS x DBG_WORDS uint32
OFF_CNT = 7168  # reducers: per-user piece arrival counters (16 uint32)
DBG_SLOTS = 48  # stamps per layer in the chain (ATTN_CHAIN_DBG=1): slot = layer
OFF_QALL = 8192  # q rows [B][16][hd] bf16 for B <= QALL_B (hub gather + multicast)
QALL_B = 2
OFF_COMMON_END = OFF_QALL + QALL_B * 16 * 512 * 2
OFF_HIN = OFF_COMMON_END  # H: 16 x 2 KB slots, raw [TH,32] head tiles from the M cores
OFF_QROWS = OFF_HIN + 32768  # H: q rows [32 users, hd] bf16
OFF_KVP = OFF_QROWS + 32768  # H: K (16 tiles) then V (16), in the cache dtype
OFF_H_END = OFF_KVP + 32 * 2048
# reducer stack: ring of RING 32-slot blocks (users' blocks in order); 15 leaves the reducer cores 2 bf16 K/V chunks
# ATTN_O_FP32=1: partial rows (O, l, m) in fp32 (double row bytes, so a ring of 7 blocks fits)
O_FP32 = os.environ.get("ATTN_O_FP32", "0") == "1"
RING = int(os.environ.get("ATTN_RING", "7" if O_FP32 else "15"))
PMAX = RING * 32  # reducer stack rows
RB_MAX = 384 * (2 if O_FP32 else 1)  # reducer stack row bytes ((HD / RPH + 64) * element bytes)
OFF_OSTK = OFF_COMMON_END  # R: reducer stack, PMAX rows
OFF_R_END = OFF_OSTK + PMAX * RB_MAX
ARENA_BYTES = 491520
ARENA_NEED = OFF_H_END + 2 * 2 * 32 * 2048  # >= 2 chunks (K + V) of bf16 tiles on every role
ARENA_SHAPE = (16, 15360)  # bf16, 491520 B per core (MBuffers.ARENA_BYTES)
MAXP_K = 48  # kernels/attn_common.hpp MAXP
_CW_CHECKED = set()
N_QH = 16
DBG_WORDS = 32
assert (
    DBG_SLOTS * DBG_WORDS * 4 <= OFF_CNT
    and OFF_CNT + 64 <= OFF_QALL
    and ARENA_SHAPE[0] * ARENA_SHAPE[1] * 2 == ARENA_BYTES >= ARENA_NEED
)


def _xy(dev, c):
    v = dev.worker_core_from_logical_core(c)
    return (v.x << 16) | v.y


def _l1_rm(dev, cores, shard_hw, dtype=ttnn.bfloat16):
    """Zeroed row-major L1 height-sharded tensor (same address on every core)."""
    h, w = shard_hw
    mc = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(
            ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores]), [h, w], ttnn.ShardOrientation.ROW_MAJOR
        ),
    )
    tdt = {ttnn.float32: torch.float32, ttnn.uint32: torch.int32}.get(dtype, torch.bfloat16)
    t = torch.zeros(h * len(cores), w, dtype=tdt)
    return ttnn.from_torch(t, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=mc)


def rect_crs(cores):
    """CoreRangeSet of the given cores as few rectangles: the dispatcher sends kernel binaries, CB configs and
    semaphores once per range, so one range per core made every program switch (sliding <-> full) re-send them
    ~90 times."""
    pts = {(c.x, c.y) for c in cores}
    runs = {}  # x -> list of (y0, y1) runs
    for x in sorted({x for x, _ in pts}):
        ys = sorted(y for xx, y in pts if xx == x)
        r = []
        for y in ys:
            if r and y == r[-1][1] + 1:
                r[-1][1] = y
            else:
                r.append([y, y])
        runs[x] = [tuple(v) for v in r]
    rects = []  # merge equal runs of adjacent columns
    for x in sorted(runs):
        for y0, y1 in runs[x]:
            for rc in rects:
                if rc[2] == x - 1 and rc[1] == y0 and rc[3] == y1:
                    rc[2] = x
                    break
            else:
                rects.append([x, y0, x, y1])
    return ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1)) for x0, y0, x1, y1 in rects]
    )


def full_q_only_skip(full):
    return not full and os.environ.get("ATTN_QALL_SLIDING", "0") != "1"


def _cb(idx, crs, ntiles, dtype=ttnn.bfloat16, tensor=None, offset=0, page=None):
    page = page or {ttnn.bfloat16: 2048, ttnn.float32: 4096, ttnn.bfloat8_b: 1088}[dtype]
    fmt = ttnn.CBFormatDescriptor(
        buffer_index=idx,
        data_format=dtype,
        page_size=page,
        tile=ttnn.TileDescriptor(ttnn.Tile([16 if page == 1024 else 32, 32])),
    )
    if tensor is not None:
        d = ttnn.cb_descriptor_from_sharded_tensor(idx, tensor, address_offset=offset)
        d.core_ranges = crs
        d.total_size = ntiles * page
        d.format_descriptors = [fmt]
        return d
    return ttnn.CBDescriptor(total_size=ntiles * page, core_ranges=crs, format_descriptors=[fmt])


def _rects(dev, cores, full_columns=True):
    """Virtual-coordinate rectangles covering `cores` (whole logical columns, consecutive virtual x)."""
    gy = dev.compute_with_storage_grid_size().y
    cols = sorted({c.x for c in cores})
    runs = []
    for x in cols:
        v0 = dev.worker_core_from_logical_core(ttnn.CoreCoord(x, 0))
        v1 = dev.worker_core_from_logical_core(ttnn.CoreCoord(x, gy - 1))
        assert v1.y - v0.y == gy - 1, "virtual y not contiguous"
        if runs and runs[-1][2] + 1 == v0.x and runs[-1][1] == v0.y:
            runs[-1][2] = v0.x
        else:
            runs.append([v0.x, v0.y, v0.x, v1.y])
    return runs


class AttnStage:
    def __init__(self, dev, cfg, weights=None, bufs=None, layout=None, max_pos=None, cores_m=None):
        """weights (Gemma4Weights), bufs (MBuffers) and layout (KVLayout) are needed by build(); the test harness
        passes none of them and calls build_stage() directly."""
        self.dev = dev
        self.weights = weights
        self.bufs = bufs
        self.layout = layout
        self._nw = {}
        if max_pos is None and layout is not None:
            max_pos = layout.max_seq_len
        self.cfg = cfg
        g = dev.compute_with_storage_grid_size()
        self.m = cores_m or m_cores(dev)
        mcols = sorted({c.x for c in self.m})
        self.mcols = mcols
        # chunk cores: all cores of the columns without M cores (column-major)
        self.cores = [ttnn.CoreCoord(x, y) for x in range(g.x) if x not in mcols for y in range(g.y)]
        self.N = len(self.cores)
        assert self.N == N_XY, self.N
        # reducers per q head (sliding, full): each owns HDT / RPH output tiles
        rph = os.environ.get("ATTN_RPH", "2,4").split(",")
        self.rph = {False: int(rph[0]), True: int(rph[1])}
        swap = os.environ.get("ATTN_NOC_SWAP") == "1"
        self.rd_noc = ttnn.NOC.NOC_1 if swap else ttnn.NOC.NOC_0
        self.wr_noc = ttnn.NOC.NOC_0 if swap else ttnn.NOC.NOC_1
        self.crs = rect_crs(self.cores)
        self.rects = _rects(dev, self.cores)
        assert len(self.rects) <= 4
        self.col_cores = [ttnn.CoreCoord(x, y) for x in mcols for y in range(g.y)]
        # output cores: one free (non-M) core per M column; it receives all output tiles and multicasts them down
        mset = {(c.x, c.y) for c in self.m}
        self.out_cores = []
        frees = [[ttnn.CoreCoord(x, y) for y in range(g.y) if (x, y) not in mset] for x in mcols]
        self.out_per_col = min(len(f) for f in frees)
        assert self.out_per_col in (1, 2, 4), frees
        for f in frees:
            self.out_cores += f[: self.out_per_col]
        assert len(self.out_cores) <= 8
        self.out_crs = rect_crs(self.out_cores)
        AttnStage.last = self  # profiling hook (tests/attn_chain_probe.py)
        self.out_dbg = None  # test-only stamps on the output cores (allocated by build_stage(dbg=True))
        self.xy = [_xy(dev, c) for c in self.cores]
        # persistent L1 arena (same address on every chunk core): bufs.big (sharded over all cores; its range on the
        # non-column cores belongs to this stage), or an own tensor when run standalone (tests)
        if bufs is not None:
            from .decode_layer import MBuffers

            assert MBuffers.ARENA_BYTES >= ARENA_BYTES, (MBuffers.ARENA_BYTES, ARENA_BYTES)
            self.arena = bufs.big
            self.own_arena = False
        else:
            self.arena = _l1_rm(dev, self.cores, ARENA_SHAPE)
            self.own_arena = True
        base = self.arena.buffer_address()
        self.h_in, self.q_rows, self.kvp, self.ostk, self.dbg = (
            base + o for o in (OFF_HIN, OFF_QROWS, OFF_KVP, OFF_OSTK, OFF_DBG)
        )
        # RoPE tables (fp32 row-major [max_pos, n_rot], one row per DRAM page)
        from .weights import rope_cos_sin

        self.max_pos = max_pos or cfg.max_context
        pos = torch.arange(self.max_pos)
        self.rope = {}
        for full in (False, True):
            c, s = rope_cos_sin(cfg, full, pos)
            cs = torch.cat([c, s], dim=1).float().contiguous()  # one row per position: cos | sin
            assert cs.shape[1] * 4 <= 1024
            self.rope[full] = (
                ttnn.from_torch(
                    cs,
                    dtype=ttnn.float32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=dev,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                ),
                cs.shape[1] * 4,
            )

    # ---------------- geometry ----------------
    def kv_depth(self, role, ct_tiles, kvdt):
        """K/V chunk buffers (each K and V, ct_tiles tiles) that fit a role's free arena range, at most ATTN_KVDEPTH."""
        start = {"H": OFF_H_END, "R": OFF_R_END, "C": OFF_COMMON_END}[role]
        kvd = int(os.environ.get("ATTN_KVDEPTH", "3"))
        return min(kvd, (ARENA_BYTES - start) // (2 * ct_tiles * KV_TILE_BYTES[kvdt]))

    def geom(self, full):
        cfg = self.cfg
        hd = cfg.fa_head_dim if full else cfg.sl_head_dim
        G = cfg.fa_kv_heads if full else cfg.sl_kv_heads
        hdt = hd // 32
        return dict(
            hd=hd,
            HDT=hdt,
            G=G,
            NQ=cfg.n_heads // G,
            KB=2 if full else int(os.environ.get("ATTN_KB_SLIDING", "4")),  # tile rows per chunk (default 32 K tiles)
            NRT=2 if full else 4,
            NKVH=1 if full else 2 * G,
            RPH=self.rph[full],  # reducers per q head
        )

    def roles(self, full):
        """Chunk-core index of each H role and reducer."""
        gm = self.geom(full)
        q = list(range(N_QH))
        if full:
            k = [16]
            v = [16]
            nh = 17
        else:
            k = [16 + g for g in range(gm["G"])]
            v = [24 + g for g in range(gm["G"])]
            nh = 32
        red = list(range(nh, nh + N_QH * gm["RPH"]))  # reducer r = head * RPH + part
        assert len(red) + nh < self.N  # hub = N - 1
        return q, k, v, red

    def qkv_order(self, full):
        """Per owner o = 2*bank + half: [(part, n)] in the M writer's output order; part 'q'|'k'|'v', n = logical
        column tile of that projection's output (head n // hd_t, tile n % hd_t)."""
        gm = self.geom(full)
        q_nt, k_nt = N_QH * gm["HDT"], gm["G"] * gm["HDT"]
        parts = [("q", q_nt), ("k", k_nt)] + ([] if full else [("v", k_nt)])
        out = []
        for o in range(16):
            bank, half = o // 2, o % 2
            ent = []
            for part, nt in parts:
                per = nt // 16
                ent += [(part, bank + 8 * (half * per + c)) for c in range(per)]
            out.append(ent)
        return out

    def qkv_table(self, full):
        """Per owner o = 2*bank + half: [(noc_xy, l1_addr)] in the M writer's output order (q tiles, k, then v)."""
        HDT = self.geom(full)["HDT"]
        q, k, v, _ = self.roles(full)
        cores = dict(q=q, k=k, v=v)
        base = self.h_in
        return [
            [(self.xy[cores[part][n // HDT]], base + (n % HDT) * 2048) for part, n in ent]
            for ent in self.qkv_order(full)
        ]

    def norm_weights(self, q_norm, k_norm, full):
        """q_norm/k_norm [hd] -> DRAM bf16 tiles [32, hd] with every row equal to the weight."""
        kw = dict(dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        rep = lambda w: w.float().reshape(1, -1).expand(32, -1).contiguous()
        return dict(q=ttnn.from_torch(rep(q_norm), **kw), k=ttnn.from_torch(rep(k_norm), **kw))

    # ---------------- program ----------------
    def build(self, layer, th, kv, inputs, dbg=False):
        """The stage for decode layer `layer` at tile height th (B <= th users): (kernels, cbs, sems, qkv_table,
        attn_units). kv: per-layer (K, V) caches; inputs: dict with positions [32] int32 and page_tables (per KV
        group), all DRAM. Output tiles [th, 32] go to bufs.big on the M columns."""
        assert self.weights is not None and self.bufs is not None and self.layout is not None
        full = self.cfg.is_full(layer)
        if layer not in self._nw:
            L = self.weights.layers[layer]
            self._nw[layer] = self.norm_weights(L["q_norm"], L["k_norm"], full)
        k_cache, v_cache = kv[layer]
        pt = inputs["page_tables"][self.layout.layer_group[layer]]
        kernels, cbs, sems, units = self.build_stage(
            full,
            th,
            k_cache,
            v_cache,
            inputs["positions"],
            pt,
            self._nw[layer],
            self.bufs.big.buffer_address(),
            th=th,
            dbg=dbg or os.environ.get("ATTN_CHAIN_DBG") == "1",
            dbg_slot=layer,
            out_dbg=dbg,
        )
        return kernels, cbs, sems, self.qkv_table(full), units

    def claim_xy(self):
        """xy of the core holding the DYN claim counter (SEM_FREE): the first output core (default) or the hub."""
        if os.environ.get("ATTN_CLAIM_AT", "out") == "hub":
            return self.xy[self.N - 1]
        return _xy(self.dev, self.out_cores[0])

    def stop_args(self, nplan, plan_of):
        """DYN late stop: [factor x256 (ATTN_STOP, 0 = off), then per plan core 1 if it may stop]. Cores that read
        slower than average at their location (READ_WEIGHTS < 1) may stop; the others always claim, so every piece is
        still taken."""
        f = int(float(os.environ.get("ATTN_STOP", "0")) * 256)
        core_of = {j: i for i, j in plan_of.items()}
        xy = [(self.cores[core_of[j]].x, self.cores[core_of[j]].y) for j in range(nplan)]
        return [f] + [int(READ_WEIGHTS.get(f"{x},{y}", 1.0) < 1.0) for x, y in xy]

    def plan_weights(self, nplan, plan_of):
        """Cumulative plan-core weights (N + 1 words, last 65536) for the K/V split, or zeros (even split).

        Per-core read rates differ with the core's place on the NoC (measured: on NOC0 the rows nearest below the
        DRAM endpoints read up to ~2.5x faster than the top rows), so cores get work in proportion to their rate.
        ATTN_WEIGHTS: off | path of a json {"x,y": weight}; default READ_WEIGHTS."""
        src = os.environ.get("ATTN_WEIGHTS", "off")  # off: faster with fixed-size pieces (b16 full 32K 1628 vs 2046 us)
        if src == "off":
            return [0] * (nplan + 1)
        table = READ_WEIGHTS if src == "default" else {k: float(v) for k, v in json.load(open(src)).items()}
        if not table:
            return [0] * (nplan + 1)
        core_of = {j: i for i, j in plan_of.items()}
        w = [table.get(f"{self.cores[core_of[j]].x},{self.cores[core_of[j]].y}", 1.0) for j in range(nplan)]
        avg = sum(w) / nplan
        w = [max(v, avg / 4.5) for v in w]  # every core >= 1 unit when U >= 5N (WMIN_UNITS)
        tot = sum(w)
        cw, acc = [0], 0.0
        for v in w:
            acc += v
            cw.append(int(round(acc / tot * 65536)))
        cw[-1] = 65536
        # pieces per core (kernels/attn_plan.hpp core_pieces) must stay <= MAXP_K for any piece count
        n_max = BMAXU * max(8 * 9, NPU[True])
        for ntot in [] if tuple(cw) in _CW_CHECKED else range(5 * nplan, n_max + 1):
            M = min(128, ntot)
            per = [(M * cw[c + 1] >> 16) - (M * cw[c] >> 16) for c in range(nplan)]
            assert max(per) * -(-ntot // M) <= MAXP_K, (ntot, max(per))
        _CW_CHECKED.add(tuple(cw))
        return cw

    def build_stage(
        self,
        full,
        B,
        k_cache,
        v_cache,
        positions,
        page_table,
        nw,
        attn_addr,
        th=16,
        dbg=True,
        fidelity=None,
        dbg_slot=0,
        out_dbg=None,
    ):
        """Kernels, CBs and semaphores of the attention stage for one layer, plus the SEM_ATTN count per M core.

        positions: int32 [32] row-major DRAM (-1 = inactive). page_table: int32 [32, nb] row-major DRAM of the layer's
        KV group. k_cache/v_cache: bfp8 paged caches (sliding [nb, 8, bs, 256], full [nb, 1, 4*bs, 512]).
        th: tile height of the q/k/v tiles in and the attention tiles out ([th, 32] bf16).
        """
        gm = self.geom(full)
        HDT, G, NQ, KB, NRT, NKVH, RPH = (gm[k] for k in ("HDT", "G", "NQ", "KB", "NRT", "NKVH", "RPH"))
        HDTR = HDT // RPH
        assert th in (2, 4, 8, 16) and 1 <= B <= th
        assert (HDT // RPH + 2) * 32 * (4 if O_FP32 else 2) <= RB_MAX
        npu, psmin = NPU[full], PSMIN[full]
        assert 1 <= npu <= RING * 32
        taper, tf, tt_ = taper_arg(full)
        # ATTN_PS2_FULL / ATTN_PS2_SLIDING = "PSBIG,NPU2": segments whose pieces would exceed PSBIG chunks split into
        # ~NPU2 pieces (at most the stack ring; off when unset)
        # default full: 6,270 (b1 262K 38.10 -> 37.21 ms, 128K -0.30, <= 32K and b16 unchanged; attn_gate PASS at 79aa72be808)
        v = os.environ.get("ATTN_PS2_FULL" if full else "ATTN_PS2_SLIDING", "6,270" if full else "")
        psbig, npu2 = (int(x) for x in v.split(",")) if v else (0, 0)
        npu2 = min(npu2, RING * 32 - 8)
        ps2 = (psbig << 16) | npu2 if v else 0
        if taper or ps2:
            # pieces per segment stay within the reducer stack ring; dealt (non-DYN) pieces would overflow MAXP
            nch_max = -(-(1024 if not full else self.max_pos) // 32 // KB) + 1
            assert max_pieces(npu, psmin, taper, nch_max, ps2) <= RING * 32, (npu, psmin, tf, tt_)
            assert os.environ.get("ATTN_DYN", "1") in ("1", "f" if full else "s"), "ATTN_TAPER / ATTN_PS2 need ATTN_DYN"
        cgrp = int(os.environ.get("ATTN_CGRP_FULL" if full else "ATTN_CGRP_SLIDING", "1"))
        pmax = PMAX
        qmax = int(os.environ.get("ATTN_QALL_B", str(QALL_B)))
        # measured: full b1 4K 42 -> 38 us; sliding (2 q heads per core) 22.7 -> 23.5 us, so full layers only
        qall = self.arena.buffer_address() + OFF_QALL if (not full_q_only_skip(full)) and B <= min(qmax, QALL_B) else 0
        assert k_cache.shape[1] == G and k_cache.shape[-1] == gm["hd"] and k_cache.shape[2] % 32 == 0
        BST = k_cache.shape[2] // 32  # tile rows per KV block
        assert page_table.memory_config().buffer_type == ttnn.BufferType.DRAM
        assert positions.memory_config().buffer_type == ttnn.BufferType.DRAM
        kvdt = k_cache.dtype
        assert kvdt in KV_TILE_BYTES and v_cache.dtype == kvdt, (k_cache.dtype, v_cache.dtype)
        KV_TILE = KV_TILE_BYTES[kvdt]
        pt_page = page_table.shape[-1] * 4
        q, k, v, red = self.roles(full)
        hub = self.N - 1
        assert hub not in q + k + v + red
        hkind = [HK_NONE] * self.N
        hhead = [0] * self.N
        rid = [NONE] * self.N
        for h, c in enumerate(q):
            hkind[c], hhead[c] = HK_Q, h
        if full:
            hkind[k[0]] = HK_KV
        else:
            for g in range(G):
                hkind[k[g]], hhead[k[g]] = HK_K, g
                hkind[v[g]], hhead[v[g]] = HK_V, g
        for r, c in enumerate(red):
            rid[c] = r
        rope_t, rope_page = self.rope[full]
        rect_words = []
        for r in self.rects:
            rect_words += r
        rect_words += [0] * (16 - len(rect_words))
        out_words = [_xy(self.dev, c) for c in self.out_cores]
        out_words += [0] * (8 - len(out_words))
        assert q == list(range(q[0], q[0] + len(q))) and red == list(range(red[0], red[0] + len(red)))
        assert k == list(range(k[0], k[0] + len(k))) and v == list(range(v[0], v[0] + len(v)))
        # chunk cores taking K/V work (ATTN_NCHUNK, default all): spread evenly over the chunk cores
        nplan = int(os.environ.get("ATTN_NCHUNK", "0")) or self.N
        plan_of = {round(j * self.N / nplan): j for j in range(nplan)}
        assert len(plan_of) == nplan
        per_core = {}
        for i, c in enumerate(self.cores):
            nwt = 0
            if hkind[i] == HK_Q:
                nwt = nw["q"].buffer_address()
            elif hkind[i] in (HK_K, HK_KV):
                nwt = nw["k"].buffer_address()
            a = [
                plan_of.get(i, 0xFFFF),
                hkind[i],
                hhead[i],
                rid[i],
                B,
                positions.buffer_address(),
                page_table.buffer_address(),
                pt_page,
                k_cache.buffer_address(),
                v_cache.buffer_address(),
                self.q_rows,
                self.kvp,
                self.ostk,
                attn_addr,
                self.h_in,
                rope_t.buffer_address(),
                rope_page,
                nwt,
                self.xy[i],
                self.dbg + dbg_slot * 128 if dbg else 0,
                len(self.rects),
            ]
            a += rect_words
            a += [(len(self.mcols) << 8) | self.out_per_col] + out_words
            a += [q[0], k[0], v[0], red[0]]
            a += [self.xy[hub], 1 if i == hub else 0, qall, self.arena.buffer_address() + OFF_CNT]
            assert len(a) == RA_COUNT, len(a)
            assert a[RA_DBG] == (self.dbg + dbg_slot * 128 if dbg else 0)
            per_core[i] = a
        ct = [
            HDT,
            NQ,
            G,
            KB,
            BST,
            NRT,
            0 if full else 1,
            nplan,
            pmax,
            NKVH,
            RPH,
            th,
            npu,
            psmin,
            RING,
            int(os.environ.get("ATTN_RING_SCHED", RING)),
            int(kvdt == ttnn.bfloat16),
            int(O_FP32),
            int(
                os.environ.get("ATTN_EAGER", "1") == "1"
            ),  # on: b16 32K 63.25 -> 61.57 ms, neutral elsewhere (gate 23:53Z)
            int(os.environ.get("ATTN_SNAKE", "0") == "1"),
            (2 if os.environ.get("ATTN_DYN_FAKE") == "1" else 1)
            * int(
                os.environ.get("ATTN_DYN", "1") in ("1", "f" if full else "s")
            ),  # 1 all, s sliding, f full; FAKE: static pieces through the DYN hand-over (test)
            taper,
            cgrp,  # per role below (1 unless the role's K/V depth is a multiple of it and >= 2 groups)
            ps2,
        ]
        src = lambda n: os.path.join(KDIR, n)
        crs = self.crs
        role = ["R" if rid[i] != NONE else ("H" if hkind[i] != HK_NONE else "C") for i in range(self.N)]
        # chunk / reducer compute: ATTN_FIDELITY (HiFi4 default), ATTN_APPROX=1 for approximate exp
        fid = fidelity or getattr(ttnn.MathFidelity, os.environ.get("ATTN_FIDELITY", "HiFi4"))
        approx = os.environ.get("ATTN_APPROX") == "1"
        # cores whose reader uses the other NOC (and writer the reader's): rows listed in ATTN_NOC1_ROWS
        # (default rows 0-2: measured B=16 32K full 1918 -> 1430 us, with the read weights 1285 us)
        swap_rows = {int(v) for v in os.environ.get("ATTN_NOC1_ROWS", "0,1,2").split(",") if v != ""}
        swap = [self.cores[i].y in swap_rows for i in range(self.N)]
        other = {ttnn.NOC.NOC_0: ttnn.NOC.NOC_1, ttnn.NOC.NOC_1: ttnn.NOC.NOC_0}
        kernels = []
        for r, sw in [(r, sw) for r in ("H", "R", "C") for sw in (False, True)]:
            idx = [i for i in range(self.N) if role[i] == r and swap[i] == sw]
            if not idx:
                continue
            rcrs = rect_crs([self.cores[i] for i in idx])
            # chunk groups need a K/V depth that is a multiple of the group and holds a group plus a chunk in flight
            kvd_r = self.kv_depth(r, KB * HDT, kvdt)
            ct_r = ct[:-2] + [cgrp if kvd_r % cgrp == 0 and kvd_r >= 2 * cgrp else 1] + ct[-1:]
            args = ttnn.RuntimeArgs()
            cargs = ttnn.RuntimeArgs()  # compute reads only RA_HKIND and RA_DBG
            for i in idx:
                args[self.cores[i].x][self.cores[i].y] = per_core[i]
                cargs[self.cores[i].x][self.cores[i].y] = per_core[i][: RA_DBG + 1]
            rd_noc, wr_noc = (other[self.rd_noc], other[self.wr_noc]) if sw else (self.rd_noc, self.wr_noc)
            defines = [("ATTN_ROLE_" + r, "1")] if r != "C" else []
            if approx and r != "H":
                defines.append(("ATTN_EXP_APPROX", "1"))
            if os.environ.get("ATTN_ABLATE_MATH") == "1":
                defines.append(("ATTN_ABLATE_MATH", "1"))
            if os.environ.get("ATTN_ABL"):  # timing ablations (attn_compute.cpp ABL bits)
                defines.append(("ATTN_ABL", os.environ["ATTN_ABL"]))
            # Each kernel's runtime args and binary go into the 69 KB kernel config ring of every core. When one layer
            # program's config (largest kernel group: H cores) gets too close to the ring size, the trace cannot
            # write the next program's config while this one runs, and every layer boundary stalls ~37 us (b1 decode
            # +1.3 ms at 12:34). So kernels get only the args they read, and debug-only code is compiled out.
            weights = self.plan_weights(nplan, plan_of)
            w_on = any(weights)
            stop = self.stop_args(nplan, plan_of)
            stop_on = stop[0] != 0
            if w_on:
                defines.append(("ATTN_WEIGHTS", "1"))
            if stop_on:
                defines.append(("ATTN_STOP_ON", "1"))
            if dbg:
                defines.append(("ATTN_DBG", "1"))
            common = dict(
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=rcrs,
                compile_time_args=ct_r,
                defines=defines,
            )
            rd_common = list(self.xy) + [self.claim_xy()] + (stop if stop_on else []) + (weights if w_on else [])
            wr_common = list(self.xy) + (weights if w_on else [])
            kernels += [
                ttnn.KernelDescriptor(
                    kernel_source=src("attn_reader.cpp"),
                    config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=rd_noc),
                    runtime_args=args,
                    common_runtime_args=rd_common,
                    **common,
                ),
                ttnn.KernelDescriptor(
                    kernel_source=src("attn_writer.cpp"),
                    config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=wr_noc),
                    runtime_args=args,
                    common_runtime_args=wr_common,
                    **common,
                ),
                ttnn.KernelDescriptor(
                    kernel_source=src("attn_compute.cpp"),
                    config=ttnn.ComputeConfigDescriptor(
                        math_fidelity=(ttnn.MathFidelity.HiFi4 if r == "H" else fid),
                        fp32_dest_acc_en=True,
                        # K/V rows: fp32 dest -> bfp8 through an fp32 pack source (round to nearest); the default
                        # bfp8 pack source measured +0.2..0.35% magnitude bias on the written rows
                        bfp8_pack_precise=(
                            r == "H" and kvdt == ttnn.bfloat8_b and os.environ.get("ATTN_BFP8_PRECISE", "1") == "1"
                        ),
                        dst_full_sync_en=False,
                        math_approx_mode=False,
                    ),
                    runtime_args=cargs,
                    common_runtime_args=[],
                    **common,
                ),
            ]
        gy = self.dev.compute_with_storage_grid_size().y
        out_dbg = dbg if out_dbg is None else out_dbg
        if out_dbg and self.out_dbg is None:
            self.out_dbg = _l1_rm(self.dev, self.out_cores, (1, DBG_WORDS), dtype=ttnn.uint32)
        # output cores: the first of each column multicasts on NOC0, the second on NOC1 (both use the column links)
        heads_per_out = N_QH // self.out_per_col
        tb = th * 64
        for sub, noc in ((0, ttnn.NOC.NOC_0), (1, ttnn.NOC.NOC_1)):
            oargs = ttnn.RuntimeArgs()
            sel = [c for k, c in enumerate(self.out_cores) if (k % self.out_per_col) % 2 == sub]
            if not sel:
                continue
            for c in sel:
                k = self.out_cores.index(c)
                h0 = (k % self.out_per_col) * heads_per_out
                v = self.dev.worker_core_from_logical_core(c)
                v0 = self.dev.worker_core_from_logical_core(ttnn.CoreCoord(c.x, 0))
                v1 = self.dev.worker_core_from_logical_core(ttnn.CoreCoord(c.x, gy - 1))
                assert v1.y - v0.y == gy - 1 and v0.x == v.x == v1.x
                oargs[c.x][c.y] = [
                    attn_addr + h0 * HDT * tb,
                    heads_per_out * HDT * tb,
                    v.x,
                    v0.y,
                    v1.y,
                    v.y,
                    heads_per_out,
                    self.out_dbg.buffer_address() if out_dbg else 0,
                    heads_per_out * RPH,
                ]
            kernels.append(
                ttnn.KernelDescriptor(
                    kernel_source=src("attn_out.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=rect_crs(sel),
                    defines=[("ATTN_DBG", "1")] if out_dbg else [],
                    runtime_args=oargs,
                    config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=noc),
                )
            )
        bf, f32, b8 = ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b
        KVD = int(os.environ.get("ATTN_KVDEPTH", "3"))
        # CBs used only by one role sit on that role's cores (cores of different roles reuse the same L1)
        hcrs = rect_crs([self.cores[i] for i in range(self.N) if role[i] == "H"])
        rcrs = rect_crs([self.cores[i] for i in range(self.N) if role[i] == "R"])
        CT = KB * HDT
        ccrs = rect_crs([self.cores[i] for i in range(self.N) if role[i] == "C"])
        # K/V chunk buffers: in each role's free arena range, as many chunks as fit (<= KVD, >= 1)
        kvcbs = []
        self.kvd = {}
        for rr, rc, start in (("H", hcrs, OFF_H_END), ("R", rcrs, OFF_R_END), ("C", ccrs, OFF_COMMON_END)):
            if not any(role[i] == rr for i in range(self.N)):
                continue
            d = self.kv_depth(rr, CT, kvdt)
            assert d >= 2, (rr, start, CT, KV_TILE)  # the reader keeps a chunk in flight while compute holds one
            self.kvd[rr] = d
            kvcbs += [
                _cb(CB_K, rc, d * CT, kvdt, tensor=self.arena, offset=start, page=KV_TILE),
                _cb(CB_V, rc, d * CT, kvdt, tensor=self.arena, offset=start + d * CT * KV_TILE, page=KV_TILE),
            ]
        W = HDTR + 2  # reducer stack tiles per 32-slot block
        m_exact = os.environ.get("ATTN_M_EXACT", "1") == "1"
        mdt = ttnn.bfloat16 if m_exact else f32
        odt = f32 if O_FP32 else ttnn.bfloat16  # partial rows and reducer stack
        WF = HDT + 2 * RPH  # finalized partial (all reducer segments)
        nblk = pmax // 32
        cbs = [
            _cb(CB_PLAN, crs, 1),
            _cb(CB_MASK, crs, cgrp * KB),
            _cb(CB_SCAL, crs, 1),
            _cb(CB_ZERO, crs, 1),
            _cb(CB_QRM, crs, HDT),
            _cb(CB_Q, crs, HDT),
            _cb(CB_S, crs, cgrp * KB, f32),
            _cb(
                CB_P, crs, cgrp * KB, f32 if os.environ.get("ATTN_P_FP32", "0") == "1" else ttnn.bfloat16
            ),  # P = exp(S - m) for PV and l
            # ATTN_M_EXACT=1: m rounded to bf16 before any use, so the bf16 partial rows hold it exactly
            _cb(CB_MA, crs, 1, mdt),
            _cb(CB_MB, crs, 1, mdt),
            _cb(CB_LA, crs, 1, f32),
            _cb(CB_LB, crs, 1, f32),
            _cb(CB_CORR, crs, 1, f32),
            _cb(CB_OA, crs, HDT),
            _cb(CB_OB, crs, HDT),
            _cb(CB_FIN, crs, W if O_FP32 else WF, odt),
            _cb(
                CB_ORM, crs, WF, odt
            ),  # all RPH parts: compute must finish a piece without waiting for the writer (ring credit)
            _cb(CB_HX, hcrs, HDT, tensor=self.arena, offset=OFF_HIN),
            _cb(CB_COS, hcrs, 2 * NRT, f32),
            _cb(CB_RSTG, hcrs, 2 * NRT, f32),
            _cb(CB_NW, hcrs, HDT),
            _cb(CB_SQ, hcrs, HDT, f32),
            _cb(CB_HSC, hcrs, 1),
            _cb(CB_RS, hcrs, 1, f32),
            _cb(CB_XN, hcrs, HDT),
            _cb(CB_QT, hcrs, HDT),
            _cb(CB_QROWS, hcrs, HDT, tensor=self.arena, offset=OFF_QROWS),
            _cb(CB_KOUT, hcrs, HDT, kvdt, tensor=self.arena, offset=OFF_KVP, page=KV_TILE),
            _cb(CB_VOUT, hcrs, HDT, kvdt, tensor=self.arena, offset=OFF_KVP + 16 * KV_TILE, page=KV_TILE),
            _cb(CB_OSTK, rcrs, RING * W, odt, tensor=self.arena, offset=OFF_OSTK),
            # the reducer streams the stack one 32-slot block at a time
            _cb(CB_STK, rcrs, 2 * W, odt),
            _cb(CB_MREF, rcrs, 2),
            _cb(CB_SEL, rcrs, 2),
            _cb(CB_E, rcrs, 1, f32),
            _cb(CB_ET, rcrs, 1, f32),
            _cb(CB_W, rcrs, 1, f32 if m_exact else ttnn.bfloat16),  # combine weights
            _cb(CB_LINV, rcrs, 1, f32),
            _cb(CB_ACC, rcrs, HDTR + 1, f32),
            _cb(CB_ROUT, rcrs, HDTR),
            _cb(CB_WSCR, crs, 1),
            _cb(CB_RSCR, crs, 2),
            _cb(CB_OSTG, rcrs, HDTR, page=1024),
            _cb(CB_NEG, crs, 1),
            _cb(CB_RTOK, rcrs, 2, page=1024),
            # DYN claims: a few words per page (ATTN_PIECE_PAGE only to test the L1 effect of larger pages)
            _cb(CB_PIECE, crs, 4, page=int(os.environ.get("ATTN_PIECE_PAGE", "64"))),
            _cb(CB_WPC, crs, 4, page=int(os.environ.get("ATTN_PIECE_PAGE", "64"))),
        ] + kvcbs
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=crs, initial_value=0) for i in (SEM_QKV, SEM_H, SEM_HUB)]
        # DYN claim counter: on an output core (quiet until the outputs arrive) unless ATTN_CLAIM_AT=hub
        sems.append(ttnn.SemaphoreDescriptor(id=SEM_FREE, core_ranges=crs.merge(self.out_crs), initial_value=0))
        sems.append(ttnn.SemaphoreDescriptor(id=SEM_OUT, core_ranges=self.out_crs, initial_value=0))
        return kernels, cbs, sems, N_QH

    def cb_bytes(self, cbs):
        """Largest static CB bytes on one core (CBs backed by the arena excluded)."""
        per = {}
        for d in cbs:
            if d.has_buffer():
                continue
            for r in d.core_ranges.ranges():
                for x in range(r.start.x, r.end.x + 1):
                    for y in range(r.start.y, r.end.y + 1):
                        per[(x, y)] = per.get((x, y), 0) + d.total_size
        return max(per.values())

    def _arena_shards(self):
        """{chunk core index: raw bytes (uint8) of its arena shard}, matched by the xy stamp in dbg word 15."""
        t = ttnn.to_torch(self.arena).contiguous()
        if self.arena.layout == ttnn.TILE_LAYOUT:  # bufs.big: [16, 32] tiles -> the L1 byte order (face 0, face 1)
            th = self.arena.tile.tile_shape[0]
            assert th == ARENA_SHAPE[0] and t.shape[-1] % 32 == 0
            t = t.reshape(-1, th, t.shape[-1] // 32, 2, 16).permute(0, 2, 3, 1, 4).contiguous()
        u8 = t.view(torch.uint8).reshape(-1)
        n = u8.numel() // (ARENA_SHAPE[0] * ARENA_SHAPE[1] * 2)
        u8 = u8.reshape(n, -1)
        pos = {xy: i for i, xy in enumerate(self.xy)}
        out = {}
        for k in range(n):
            w = u8[k, OFF_DBG : OFF_DBG + 4 * DBG_WORDS].view(torch.int32).to(torch.int64) & 0xFFFFFFFF
            i = pos.get(int(w[15]), -1)
            if i >= 0:
                out[i] = u8[k]
        return out

    def reset_dbg(self, garbage=True):
        """Tests only: fill the stand-alone arena with NaN (garbage=True: as in a real step, the arena is never
        cleared, so nothing may rely on its contents) or zeros, with zeroed stamps; zero the output-core stamps."""
        assert self.own_arena
        rows, w = ARENA_SHAPE
        t = torch.full(tuple(self.arena.shape), float("nan") if garbage else 0.0, dtype=torch.bfloat16)
        r, c = OFF_DBG // (2 * w), (OFF_DBG % (2 * w)) // 2
        assert c + 2 * DBG_WORDS <= w
        t.view(-1, rows, w)[:, r, c : c + 2 * DBG_WORDS] = 0
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT), self.arena
        )
        if self.out_dbg is not None:
            z = torch.zeros(tuple(self.out_dbg.shape), dtype=torch.int32)
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(z, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT), self.out_dbg
            )

    def shard(self, off, nbytes, i):
        """Raw bytes (uint8) [off, off + nbytes) of chunk core i's arena."""
        return self._arena_shards()[i][off : off + nbytes]

    def read_dbg(self, slot=0, sh=None):
        sh = sh if sh is not None else self._arena_shards()
        out = torch.zeros(self.N, DBG_WORDS, dtype=torch.int64)
        o = OFF_DBG + slot * 128
        for i, u in sh.items():
            out[i] = u[o : o + 4 * DBG_WORDS].view(torch.int32).to(torch.int64) & 0xFFFFFFFF
        return out
