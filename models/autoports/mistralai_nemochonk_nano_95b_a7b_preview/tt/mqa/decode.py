"""Sparse-MQA decode stage: one fused program per chip (kernels/mqa_decode_role.cpp, kernels/mqa_ccl_role.cpp).

The caches are sharded by sequence (cache.py): chip c holds positions [32c, 32c+32) of every block of 32*ND. Per step
and user u (all users of the batch at once), on every chip with all 16 heads:
  append K|V row and indexer key of position t = pos[u] (on the chip that holds t), score the chip's cached keys
  <= t with the lightning indexer, select the mesh top-2048 (all of 0..t while t < 2048) by radix histograms merged
  over the chip's cores and then over the chips, attend over the chip's selected rows, and combine the chips'
  partials flash-decoding style (max, sum-exp, weighted V): chip c outputs heads 4c..4c+3.
One CCL core per chip carries the cross-chip traffic (q heads, two chip histograms, partial rows) over the fabric.

Stage inputs (DRAM, ROW_MAJOR, one row per user; the projections' streamers write them):
  q     [B, 1024] bf16  this chip's 4 attention heads (h*256 + d), unscaled (the chips exchange them)
  qi    [B, 512]  bf16  indexer q after q-LayerNorm and wq_b (h*128 + d), replicated
  wi    [B, 32]   bf16  indexer head weights x 128^-0.5 x 4^-0.5 in cols 0..3, replicated
  kvnew [B, 512]  bf16  K | V of the new token (cache row format), replicated
  kinew [B, 128]  bf16  indexer key of the new token after k-LayerNorm, replicated
  pos   [B]       int32 position t of each user (tokens already cached = t), replicated; the kernel reads the first
                        B entries of page 0. t < 0: inactive row (no cache append, no page-table use, output row 0)
  pt    [B, NPT]  int32 block table rows (blocks of 32*ND positions), replicated
Output: out [B, 1024] bf16 per chip (attention output of the chip's 4 heads, before wo).
"""

from __future__ import annotations

import math
import os
import re

import torch

import ttnn

from ..fused.mesh import line
from ..fused.program import KERNEL_DIR as _FK, FusedProgram, Role, Variant, cb_addr, crs  # noqa: F401
from . import cache as C

KERNEL = os.path.join(C.KERNEL_DIR, "mqa_decode_role.cpp")
CCL_KERNEL = os.path.join(C.KERNEL_DIR, "mqa_ccl_role.cpp")
COMMON_HPP = os.path.join(os.path.dirname(__file__), "kernels", "mqa_decode_common.hpp")
TOPK = 2048
SELCAP = 2048
KRING_KEYS = 8192  # kring: ring bytes / 2 (16 KB: 8192 16-bit / 4096 sel24 keys, B=16 G=2 32K without a spill)
KRING_KEYS_B1 = 16384  # batch 1 (fused 1M margin ~190 KB): 32 KB, G=32 at 1M (8192 keys per core) without a spill
MAXR = 3  # rectangles per user group (mqa_decode_role.cpp P_R0)
N_CONST = 26
N_IN = 11
N_QA = 8
LROW = 576
LPAGES = 9


def _hpp_consts() -> dict:
    """Integer constants of mqa_decode_common.hpp (constexpr NAME = expr;), evaluated in order."""
    vals = {}
    for m in re.finditer(r"constexpr\s+uint\d+_t\s+(\w+)\s*=\s*([^;]+);", open(COMMON_HPP).read()):
        expr = re.sub(r"(0x[0-9A-Fa-f]+)u", r"\1", m.group(2))
        try:
            vals[m.group(1)] = int(eval(expr, {}, dict(vals)))
        except Exception:
            pass
    return vals


HPP = _hpp_consts()
assert HPP["N_CONST"] == N_CONST and HPP["N_IN"] == N_IN and HPP["N_QA"] == N_QA and HPP["LROW"] == LROW
X_WORDS = HPP["X_WORDS"]


def ln_consts(W, wqi=None):
    """Per-layer LayerNorm constants of the landing mode from golden.load_weights(block): c1 = row sums of the
    streamed gamma-folded indexer wq_b (`wqi` [512, 3072], the deployed values the streamers multiply; default the
    fp32 fold i_wq * i_qn_w), c2 = i_wq @ i_qn_b, and the k-norm gamma / beta."""
    if wqi is None:
        wqi = W["i_wq"] * W["i_qn_w"][None, :]
    return dict(c1=wqi.double().sum(1).float(), c2=(W["i_wq"].double() @ W["i_qn_b"].double()).float(),
                kg=W["i_kn_w"].float(), kb=W["i_kn_b"].float())


def const_tiles(R: int = 1, ln=None, qlnx: bool = False) -> torch.Tensor:
    """[N_CONST*32, 32] bf16 constant tiles (mqa_decode_common.hpp K_*); R = rows per landing tile (rows_for(B)),
    ln = ln_consts(...) of the layer (landing mode; zeros otherwise)."""
    t = torch.zeros(N_CONST, 32, 32)
    HP = HPP
    for i in range(32):
        for rr in range(32):
            if rr % R == i % R:
                t[HP["K_SELR"], i, rr] = 1
    if ln is not None:
        for k in range(4):
            for h in range(4):
                t[HP["K_C1"], 4 * k + h] = ln["c1"][128 * h + 32 * k: 128 * h + 32 * k + 32]
                t[HP["K_C2"], 4 * k + h] = ln["c2"][128 * h + 32 * k: 128 * h + 32 * k + 32]
                if qlnx:  # bf16 lo parts in rows 16..31 (the stage folds them into rows 0..15: c1 / c2 to 16 bits)
                    for key in ("K_C1", "K_C2"):
                        v = ln["c1" if key == "K_C1" else "c2"][128 * h + 32 * k: 128 * h + 32 * k + 32].float()
                        t[HP[key], 16 + 4 * k + h] = v - v.bfloat16().float()
                t[HP["K_PT0"] + k, h, 4 * k + h] = 1
        t[HP["K_KG"], :4] = ln["kg"].reshape(4, 32)
        t[HP["K_KB"], :4] = ln["kb"].reshape(4, 32)
    for m in range(8):
        for h in range(4):
            t[m, 4 * m + h, h] = 1  # P_m
            t[8, 4 * m + h, h] = 1  # Pall
    for r in range(4):
        for m in range(8):
            for h in range(4):
                t[9 + r, 8 * r + m, 4 * m + h] = 1  # C_r
    for rr in range(32):
        t[13, rr % 4, rr] = 1  # Sel4
        t[16, rr % 16, rr] = 1  # Sel16
    t[15] = 1
    return t.reshape(N_CONST * 32, 32)


def group_shape(batch: int, ncores: int = 64):
    """Cores per user G and the rectangle width GX (8x8 area)."""
    nb = 1 << max(0, math.ceil(math.log2(batch)))
    G = max(1, ncores // nb)
    GX = {64: 8, 32: 8, 16: 4, 8: 4, 4: 2, 2: 2, 1: 1}[G]
    return G, GX


def _rm(mesh, shape, dtype, data=None, shard_dim=None):
    if data is None:
        data = torch.zeros(shape, dtype=torch.int32 if dtype in (ttnn.int32, ttnn.uint32) else torch.bfloat16)
    mapper = ttnn.ReplicateTensorToMesh(mesh) if shard_dim is None else ttnn.ShardTensorToMesh(mesh, dim=shard_dim)
    return ttnn.from_torch(data, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                           memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=mapper)


def line_rects(batch, cores, ncores=32):
    """User groups over an ordered list of free cores [(x, y)] (e.g. the fused program's free rows): the first
    `ncores` are cut into `batch` runs of G = ncores / batch consecutive cores, each run split into rectangles of
    consecutive x within a row (a run crosses at most MAXR rows)."""
    G = ncores // batch
    assert G * batch == ncores and len(cores) >= ncores
    out = []
    for u in range(batch):
        run, rl = cores[u * G:(u + 1) * G], []
        for x, y in run:
            if rl and rl[-1][1] == y and rl[-1][2] == x - 1:
                rl[-1] = (rl[-1][0], y, x, y)
            else:
                rl.append((x, y, x, y))
        out.append(rl)
    return out


def to_rtiles(x, R, RT):
    """[B, K] -> flat [RT * K/32 * R * 32]: [R,32] tiles (face 0 = cols 0..15 of the R rows, then face 1), row tile
    rt holds users rt R .. rt R + R - 1, tiles in column order."""
    B, K = x.shape
    out = torch.zeros(RT, K // 32, 2, R, 16, dtype=x.dtype)
    for b in range(B):
        xb = x[b].reshape(K // 32, 2, 16)
        out[b // R, :, :, b % R, :] = xb
    return out.reshape(-1)


def from_rtiles(flat, R, RT, K, B):
    """Inverse of to_rtiles -> [B, K]."""
    t = flat.reshape(RT, K // 32, 2, R, 16)
    return torch.stack([t[b // R, :, :, b % R, :].reshape(K) for b in range(B)])


# L1 objects shared by MQADecode instances: key -> [object, users]
_SHARED = {}


def _shared(key, make):
    if key not in _SHARED:
        _SHARED[key] = [make(), 0]
    _SHARED[key][1] += 1
    return _SHARED[key][0]


def _unshare(key):
    """Drop one user; returns the object when it was the last one (the caller frees it), else None."""
    e = _SHARED.get(key)
    if e is None:
        return None
    e[1] -= 1
    if e[1] > 0:
        return None
    del _SHARED[key]
    return e[0]


def mqa_exp(batch: int, landing: bool) -> set:
    """NEMO_MQA_EXP's flags for an MQADecode of `batch` rows, plus the defaults: qlnx (the exact LayerNorm square as
    bf16 hi + lo, kernel EXP_QLNX) in landing mode at B=16 (the fused free-core placement), where the plain path had a
    teacher-forced KL max 0.563 vs interim and qlnx 0.018 (mqaf16_e3); NEMO_MQA_EXP=noqlnx turns it off."""
    exp = set(filter(None, os.environ.get("NEMO_MQA_EXP", "").split(",")))
    if landing and batch == 16 and "noqlnx" not in exp:
        exp.add("qlnx")
    return exp


class MQADecode:
    """Decode stage program of one MQA layer (one cache) for a fixed batch. Inputs/outputs are persistent tensors
    (attributes q, qi, wi, kvnew, kinew, pos, pt, out); write them (ttnn.copy / copy_host_to_device) and call run()."""

    def __init__(self, mesh, cache: C.MQACache, batch: int, max_ctx: int, *, ncores: int = 64, debug: bool = False,
                 trace: bool = False, io=None, ccl_core=(8, 0), rects=None, prog=None, land=None, ln=None):
        """rects: optional core map, per user one rectangle (x0, y0, x1, y1) of logical cores or a list of up to
        MAXR of them (a group spread over several rectangles, e.g. core rows the fused program leaves free); every
        user has G cores in all (G a power of two, 1..64). Core g of a user counts row-major through its rectangles
        in order; core 0 (the first rectangle's (x0, y0)) is its leader. Default: the 8x8 area at (0, 0) split by
        group_shape(batch, ncores).

        prog: a FusedProgram to add the stage's roles to (the fused mixer program; its names get the prefix "mqa.");
        default: an own program (run()).
        land: None: inputs / output as DRAM rows (io). Otherwise the role form: inputs from [R,32]-tile landings
        (R = rows_for(batch)), output face rows into the relay's landing, pos / pt still from io:
          dict(act=(addr, sem, count), idx=(addr, sem, count), qkv=(addr, sem, count), out=(addr, sem, (x, y)))
          act: h [B, 3072] bf16 (96 tiles); idx: fp32 qi_raw 16 | ki_raw 4 | wi 1 tiles; qkv: bf16 q 32 (this
          chip's heads) | K|V 16 tiles; out: relay core (logical) landing of 32 bf16 tiles, one increment per user;
          sems: program semaphore ids on the stage's worker cores (out: on the relay core).
          "self": the standalone test form (own landings, written by write_land(); semaphores preset to their
          counts; output landing on the CCL core, read by read_land_out()).
        ln: ln_consts(W) of the layer (landing mode: the LayerNorms run in the stage)."""
        self.mesh, self.cache, self.batch = mesh, cache, batch
        nd = int(mesh.shape[1])
        assert cache.nd == nd and cache.block_size == 32 * nd, "caches must be sharded by sequence over the mesh line"
        self.nd = nd
        BLK = cache.block_size
        if rects is None:
            G, GX = group_shape(batch, ncores)
            GY = G // GX
            ngx = 8 // GX
            rects = [((u % ngx) * GX, (u // ngx) * GY, (u % ngx) * GX + GX - 1, (u // ngx) * GY + GY - 1)
                     for u in range(batch)]
        assert len(rects) == batch
        rects = [[tuple(r)] if isinstance(r[0], int) else [tuple(q) for q in r] for r in rects]
        assert all(1 <= len(r) <= MAXR for r in rects), f"at most {MAXR} rectangles per user"
        area = lambda q: (q[2] - q[0] + 1) * (q[3] - q[1] + 1)  # noqa: E731
        sizes = {sum(area(q) for q in r) for r in rects}
        assert len(sizes) == 1, "every user group needs the same core count"
        G = sizes.pop()
        assert G & (G - 1) == 0 and 2 <= G <= 64 or G == 1, f"G={G} must be a power of two"
        GX = rects[0][0][2] - rects[0][0][0] + 1
        self.G, self.GX, self.rects = G, GX, rects
        npt = -(-max_ctx // BLK)
        npt = -(-npt // 16) * 16
        self.npt = npt
        ptb = npt * 4
        # ---- io tensors (shared between layers when `io` is given)
        if io is None:
            io = dict(
                q=_rm(mesh, (batch, nd * 1024), ttnn.bfloat16, shard_dim=1),
                qi=_rm(mesh, (batch, 512), ttnn.bfloat16),
                wi=_rm(mesh, (batch, 32), ttnn.bfloat16),
                kvnew=_rm(mesh, (batch, 512), ttnn.bfloat16),
                kinew=_rm(mesh, (batch, 128), ttnn.bfloat16),
                pos=_rm(mesh, (1, 32), ttnn.int32),
                pt=_rm(mesh, (batch, npt), ttnn.int32),
                out=_rm(mesh, (batch, nd * 1024), ttnn.bfloat16, shard_dim=1),
                const=ttnn.from_torch(const_tiles(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                                      memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                      mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)),
            )
        from ..fused.hub import rows_for

        self.R, self.RT = rows_for(batch)
        self.land_mode = land is not None
        if self.land_mode:
            assert ln is not None, "landing mode needs the layer's LayerNorm constants (ln_consts)"
            self.const_t = ttnn.from_torch(const_tiles(self.R, ln, "qlnx" in mqa_exp(batch, True)), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                           device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                           mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
        else:
            self.const_t = io["const"]
        self.io = io
        for k, v in io.items():
            setattr(self, k, v)
        self.dbg = self.dbgk = None
        ngroups_max = -(-npt // G)  # local key groups (one per block) per core
        self.keycap = -(-ngroups_max // 32) * 1024  # keys: 32 per owned group (key_code in mqa_decode_role.cpp)
        # kring (DEFAULT; NEMO_MQA_EXP=nokring: the max_ctx-sized key array; off with the opt-in spec / nsplit, not
        # built with them; mqa_kring, mqa_kringt, mqa_l1t: outputs identical to the key array): dm independent of max_ctx. The 16-bit keys live in an L1 ring of KRING_KEYS (32 KB); a user
        # with more owned keys writes each score tile's keys (2 KB) to a DRAM scratch page per (user, core) (the debug
        # key page layout) and the round-2 histogram and the compaction stream them back. The page table keeps only
        # this core's groups j = g + i G (every access is to an own group): ceil(npt / G) entries
        exp0 = set(filter(None, os.environ.get("NEMO_MQA_EXP", "").split(",")))
        self.kring = "nokring" not in exp0 and not ({"spec", "nsplit"} & exp0)
        # sel24 (opt-in): 32-bit keys, a 3rd radix round (24-bit select), hi/lo head weights and ReLU operand
        # (kernel EXP_SEL24; mqa_fp8a + CPU emulations emu_sel24 / emu_split: the 16-bit select was out of bounds)
        self.sel24 = "sel24" in exp0
        if self.sel24 and ("spec" in exp0 or "nsplit" in exp0):
            raise ValueError("NEMO_MQA_EXP=sel24 is not built with spec / nsplit")
        self.kby = 4 if self.sel24 else 2  # bytes per key
        # ring: NEMO_MQA_KL1 16-bit keys' bytes (32 KB) -> KL1 keys of kby bytes (tests: spill at short ctx)
        self.kl1 = int(os.environ.get("NEMO_MQA_KL1", KRING_KEYS_B1 if batch == 1 else KRING_KEYS)) * 2 // self.kby
        assert self.kl1 >= 1024 and self.kl1 & (self.kl1 - 1) == 0, f"ring {self.kl1} keys: a power of two >= 1024"
        self.kspill = self.kring and self.keycap > self.kl1
        if debug or self.kspill:
            self.dbgk = _rm(mesh, (batch * G, self.keycap * self.kby // 4), ttnn.uint32,
                            data=torch.zeros(batch * G, self.keycap * self.kby // 4, dtype=torch.int32))
            # dbg page per core: [n, info.., sel list (SELCAP)] then, with dbgo, its own 2064-word dump area (the dump
            # used to overwrite words 272.. of the sel list: core-0 lists past 256 keys came back garbled, mqa_diag)
            self.dbgw = 16 + SELCAP + (2064 if ("dbgo" in exp0 and debug) else 0)
            self.dbg = _rm(mesh, (batch * G, self.dbgw), ttnn.uint32,
                           data=torch.zeros(batch * G, self.dbgw, dtype=torch.int32))

        # ---- cores: user u -> rectangle of the 8x8 area; one CCL core
        cores, where = [], {}
        group_cores = []  # per user: [(x, y, rect index)] in core order g
        for u, rl in enumerate(rects):
            gc = [(x, y, ri) for ri, (x0, y0, x1, y1) in enumerate(rl)
                  for y in range(y0, y1 + 1) for x in range(x0, x1 + 1)]
            for g, (x, y, _) in enumerate(gc):
                assert (x, y) not in where, f"core {(x, y)} in two groups"
                cores.append(ttnn.CoreCoord(x, y))
                where[(x, y)] = (u, g)
            group_cores.append(gc)
        self.cores = cores
        leaders = [ttnn.CoreCoord(rl[0][0], rl[0][1]) for rl in rects]
        cc = ttnn.CoreCoord(*ccl_core)
        assert (cc.x, cc.y) not in where
        self.ccl_core = cc
        virt = lambda x, y: mesh.worker_core_from_logical_core(ttnn.CoreCoord(x, y))  # noqa: E731
        vcc = virt(cc.x, cc.y)

        # ---- program
        own = prog is None
        P = FusedProgram(mesh, "mqa_decode") if own else prog
        pfx = "" if own else "mqa."
        bf, f32, b8 = ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b
        SROWS = max(32, 16 * G)
        RT = SROWS // 32
        assert RT <= 32  # the combiner's weighted selection tiles reuse cb_qsel (32 pages)
        ndt_max = -(-8 // G)
        al = lambda n: -(-n // 64) * 64  # noqa: E731
        o_pt = 0
        # kring: this core's page-table entries; 16-bit block ids when the pool has <= 65536 blocks (PT16)
        # (a pool over 65536 blocks keeps 32-bit entries; 16-bit entries are only built when every block id fits)
        self.pt16 = self.kring and int(getattr(cache, "num_blocks", 1 << 30)) <= 65536
        assert not self.pt16 or int(cache.num_blocks) <= 65536, "PT16: block ids must fit 16 bits"
        o_xchg = o_pt + al(-(-npt // G) * (2 if self.pt16 else 4) if self.kring else ptb)
        o_keys = o_xchg + al(X_WORDS * 4)
        o_sel = o_keys + al(min(self.keycap, self.kl1 if self.kring else self.keycap) * self.kby)
        o_stage = o_sel + al((16 + SELCAP) * 4)
        o_lq = o_stage + 8192
        o_lh = o_lq + nd * 2048
        HB = HPP["HWORDS"] * 4  # chip histogram packet: bins | slice totals
        exp = mqa_exp(batch, land is not None)  # opt-in paths (kernel EXP_*), plus the defaults mqa_exp adds
        spec = "spec" in exp
        nhs = 3 if spec else 2  # chip histogram slots per chip / user (spec: round 1 carries 2)
        dm_bytes = o_lh + nhs * nd * HB
        # fp8 indexer (cache.IDX_FP8, NEMOCHONK_MQA_FP8IDX=1: one switch with prefill and the cache format): bf16 key
        # tiles holding fp8-qdq'd keys, qI / the new key quantized in the stage (kernel FP8IDX); kidx 32 bf16 pages
        # (2 sub-pushes of 16 per S_r tile) instead of 64 bfp8_b
        fp8 = bool(getattr(C, "IDX_FP8", False))
        if self.kring and "nsplit" in exp:
            raise ValueError("NEMO_MQA_EXP=kring is not built with nsplit (NCRISC's key half bypasses the ring)")
        if fp8 and "ksplit" in exp:
            raise ValueError("NEMO_MQA_EXP=ksplit is not built for the fp8 indexer (NEMOCHONK_MQA_FP8IDX=1)")
        kdt, kpages = (bf, 32) if fp8 else (b8, 64)
        cb = {}
        for name, dt, pages in (
            ("const", bf, N_CONST), ("in", bf, N_IN + self.sel24), ("meta", bf, 1), ("qa", bf, N_QA),
            ("qsel", bf, 32), ("wsel", bf, 8 if self.sel24 else 4), ("tmp", f32, 2), ("kidx", kdt, kpages), ("kold", kdt, 4), ("patched", kdt, 4),
            ("relu", f32, 8), ("scores", f32, 2), ("kvrm", bf, 32), ("kv", bf, 32), ("amask", bf, 2),
            ("s", f32, 4), ("p", f32, 2), ("m", f32, 2), ("l", f32, 2), ("cm", f32, 1), ("corr", f32, 2),
            ("x", f32, 2), ("o", f32, 16), ("mx", f32, 2), ("M", f32, 5), ("ofin", bf, 16), ("qrm", bf, N_QA),
            # stackrm: the combiners' (O | l) stack tiles, written by the cores as tile faces; stack: the leader's landing
            ("stackrm", bf, ndt_max * RT * 2), ("stack", bf, LPAGES),
            ("cout", bf, ndt_max + 8),
        ):
            cb["cb_" + name] = P.cb(pfx + name, cores, dt, pages)
        # the CCL core holds dm and land too, so it resolves their (common) addresses for its packets
        cb["cb_dm"] = P.cb(pfx + "dm", cores + [cc], ttnn.uint32, 1, page=dm_bytes)
        cb["cb_land"] = P.cb(pfx + "land", cores + [cc], bf, LPAGES)
        sems = {f"s_{n}": P.sem(pfx + n, cores)
                for n in ("const", "in", "merged", "glob", "comb", "meta", "patch", "sel", "stat", "qln", "kln")}
        sems.update({f"s_{n}": P.sem(pfx + n, [cc]) for n in ("cq", "ch0", "ch1", "cp", "entry", "entok")})
        sems["s_ch2"] = P.sem(pfx + "ch2", [cc]) if self.sel24 else 0  # sel24: round 3's CCL phase count
        # nsplit: NCRISC's pass-1 half -> BRISC (score tiles done); unused (0) otherwise
        sems["s_nsp"] = P.sem(pfx + "nsp", cores) if "nsplit" in exp else 0
        # ---- landing mode: landings, their semaphores, the output landing
        self.lands = None
        lw = dict(A_LACT=0, A_LIDX=0, A_LQKV=0, A_LOUT=0, out_core=cc)
        lsem = dict(s_lact=0, c_lact=0, s_lidx=0, c_lidx=0, s_lqkv=0, c_lqkv=0, s_out=0)
        if isinstance(land, dict) and "mcomb" in exp and land.get("out_incs", 1) != min(G, 8):
            # the relay counts the output increments: mcomb sends min(G, 8) per user (one per combiner)
            raise ValueError(f"NEMO_MQA_EXP=mcomb: the output landing gets {min(G, 8)} increments per user; pass "
                             f"land['out_incs'] = {min(G, 8)} and count B x that on the relay")
        if land == "self":
            from ..fused.resident import Landings

            L = Landings(mesh, batch)
            self.lands = dict(act=L.get("act", 96), idx=L.get("mqa_idx", 21, ttnn.float32),
                              qkv=L.get("mqa_qkv", 48), out=L.get("mqa_o", 32))
            self.land_obj = L
            land = dict(act=(self.lands["act"].buffer_address(), P.sem(pfx + "lact", cores, initial=1), 1),
                        idx=(self.lands["idx"].buffer_address(), P.sem(pfx + "lidx", cores, initial=1), 1),
                        qkv=(self.lands["qkv"].buffer_address(), P.sem(pfx + "lqkv", cores, initial=1), 1),
                        out=(self.lands["out"].buffer_address(), P.sem(pfx + "out", [cc]), (cc.x, cc.y)))
        if land is not None:
            for key, nm in (("act", "lact"), ("idx", "lidx"), ("qkv", "lqkv")):
                a_, s_, c_ = land[key]
                lw["A_" + nm.upper()] = a_
                lsem["s_" + nm], lsem["c_" + nm] = s_, c_
            a_, s_, xy = land["out"]
            lw["A_LOUT"], lsem["s_out"] = a_, s_
            lw["out_core"] = ttnn.CoreCoord(*xy)
        vout = virt(lw["out_core"].x, lw["out_core"].y)
        # landing mode: increments on the output semaphore per user (mcomb: every combiner writes its own d tiles)
        self.out_incs = min(G, 8) if "mcomb" in exp else 1
        # lscale: default since mqa_decode_test at b4ce6093d78 (NEMO_MQA_EXP=nolscale for the old path); mask (NoC-copy
        # mask build): default since mqa_flags / mqa_times at 7a1a576e6d0 (nomask: the store loop)
        named = dict(EXP_LSCALE=int("nolscale" not in exp), EXP_MASK=int("nomask" not in exp), EXP_KSPLIT=int("ksplit" in exp), EXP_SPEC=int(spec), EXP_OUTW=int("outw" in exp), EXP_FASTH=int("fasth" in exp), EXP_MCOMB=int("mcomb" in exp), EXP_NSPLIT=int("nsplit" in exp), EXP_DBGO=int("dbgo" in exp and debug), EXP_R7EVEN=int("nor7even" not in exp), FP8IDX=int(fp8), KRING=int(self.kring), PT16=int(self.pt16), EXP_SEL24=int(self.sel24), EXP_QFAST=int("noqfast" not in exp), EXP_SCAN4=int("scan4" in exp), EXP_KLNX=int("noklnx" not in exp), EXP_KLNX3=int("klnx3" in exp), EXP_KX=int("kx" in exp and self.kring), EXP_QLNX=int("qlnx" in exp and land is not None), KL1=self.kl1, KDUMP=int(debug), DBGW=getattr(self, "dbgw", 16 + SELCAP), IDXB=int(getattr(C, "IDX_TILE_BYTES", 1088)), IN_LAND=int(land is not None), RR=self.R, NW=min(G, 3 * self.R), COUT_PAGES=ndt_max + 8, **lsem,
                     G=G, GX=GX, ND=nd, NB=batch, SELCAP=SELCAP, SROWS=SROWS, KEYCAP=self.keycap, o_pt=o_pt,
                     o_xchg=o_xchg, o_keys=o_keys, o_sel=o_sel, o_stage=o_stage, o_lq=o_lq, o_lh=o_lh, **cb, **sems)

        # ---- cross-chip: CCL staging (L1 on the CCL core) and global semaphores on the group cores
        q_off, h_off, p_off = 0, batch * 2048, batch * 2048 + nhs * batch * HB
        # speculative round 2 (EXP_SPEC): per user, word 0 = the previous step's round-1 bucket + 1 (0: none)
        self.spec = _rm(mesh, (batch, 16), ttnn.uint32, data=torch.zeros(batch, 16, dtype=torch.int32))
        stg_bytes = p_off + batch * (nd - 1) * 4 * LROW  # partial rows: no slot for this chip
        # the staging is a program landing (fused/README "Entry handshake"): written only by this chip's group cores
        # inside the program, read by the CCL core's fabric sends; no L1 resident. The CCL core's cross-chip writes
        # go into the peers' leaders' program CBs (cb_dm, cb_land) under the entry handshake. The global semaphores
        # are shared by every instance with the same group cores (the MQA blocks run one after another; each waiter
        # resets its semaphore after use)
        # stglocal (default since mqa_stgl at ea6f01d0394 + decode_mqaf_b16g2d at 405b19bfb76, StepTrace marks cleared
        # by mqa_stdiag at 0596e392b7b; nostglocal: the program-wide landing): a one-core landing on the CCL core
        # (every access is the CCL core's: the group cores write it through ccl_addr, the CCL kernel sends from it):
        # saves stg_bytes (180 KB at B=16, nd=4) on every other core of the program. Resolving its address freezes the
        # program-wide landings (a later one raises)
        if "nostglocal" not in exp:
            stg = P.landing_addr(P.local_landing(pfx + "stg", cc, stg_bytes))
        else:
            _, stg = P.landing(pfx + "stg", ttnn.uint32, 1, page=stg_bytes)
        self.stg = None
        self._gkey = (id(mesh), tuple(sorted((c.x, c.y) for c in cores)))
        self.gsem_handles = _shared(self._gkey, lambda: [ttnn.create_global_semaphore(mesh, crs(cores), 0)
                                                        for _ in range(4)])
        GQ, GH0, GH1, GP = [int(ttnn.get_global_semaphore_address(h)) for h in self.gsem_handles]

        addr = lambda t: t.buffer_address()  # noqa: E731

        def common(chip):
            return [addr(cache.idx), addr(cache.kv), addr(io["pt"]), ptb, addr(io["pos"]), addr(io["q"]),
                    addr(io["qi"]), addr(io["wi"]), addr(io["kvnew"]), addr(io["kinew"]), addr(io["out"]),
                    addr(self.const_t), addr(self.dbg) if self.dbg is not None else 0,
                    addr(self.dbgk) if self.dbgk is not None else 0,
                    chip[1], vcc.x | (vcc.y << 16), stg + q_off, stg + h_off, stg + p_off, GQ, GH0, GH1, GP,
                    lw["A_LACT"], lw["A_LIDX"], lw["A_LQKV"], lw["A_LOUT"], vout.x | (vout.y << 16), addr(self.spec)]

        def per_core(chip, c):
            u, g = where[(c.x, c.y)]
            rw = []
            for ri in range(MAXR):
                if ri < len(rects[u]):
                    x0, y0, x1, y1 = rects[u][ri]
                    a, b = virt(x0, y0), virt(x1, y1)
                    rw += [a.x, a.y, b.x, b.y, area(rects[u][ri])]
                else:
                    rw += [0, 0, 0, 0, 0]
            peers = []
            for x, y, _ in group_cores[u]:
                v = virt(x, y)
                peers.append(v.x | (v.y << 16))
            return [u, g, len(rects[u]), group_cores[u][g][2]] + rw + peers

        P.add_role(Role(
            name="mqa", source=KERNEL, named=named, variants=[Variant(cores)],
            fidelity=ttnn.MathFidelity.HiFi4, fp32_dest=True,
            # qi_raw / ki_raw unpack to DST exactly (through srcA they lose 13 mantissa bits, truncating: the
            # indexer q off by ~1.3e-3 relative, the top-2048 margin past 1e-3 vs fp32)
            unpack_fp32_cbs=(cb["cb_x"],),
            common={"ncrisc": common, "brisc": common, "trisc": common},
            per_core={"ncrisc": per_core, "brisc": per_core, "trisc": per_core},
        ))

        if nd > 1:
            geo = line(mesh)
            vl = [virt(c.x, c.y) for c in leaders]

            from ..fused.resident import entry_sem

            esem = entry_sem(mesh, [cc])

            def ccl_args(chip, core, direction):
                r = chip[1]
                fwd = direction == "fwd"
                rng = (nd - 1 - r) if fwd else r
                # entry handshake: the waiter is BRISC when it has chips to send to, else NCRISC; the other RISC
                # follows the waiter's local signal (s_entok)
                waiter = (nd - 1 - r > 0) if fwd else (nd - 1 - r == 0)
                entry = [esem, sems["s_entry"], len(leaders), vcc.x, vcc.y, nd - 1, 1 if waiter else 2,
                         sems["s_entok"]]
                ph = []
                # landing mode: q lands after the indexer inputs, so its exchange follows the histogram rounds
                order = (((sems["s_ch0"], batch, 0), (sems["s_ch1"], batch, 1), (sems["s_cq"], batch, None))
                         if self.land_mode else
                         ((sems["s_cq"], batch, None), (sems["s_ch0"], batch, 0), (sems["s_ch1"], batch, 1)))
                if self.sel24:  # round 3 in round 1's slots (GH0), its own count
                    order += ((sems["s_ch2"], batch, 0),)
                for sem, cnt, rnd in order:
                    pk = []
                    if rng:
                        for u in range(batch):
                            if rnd is None:
                                pk.append([stg + q_off + u * 2048, 2048, vl[u].x, vl[u].y,
                                           cb_addr(cb["cb_dm"], o_lq + r * 2048), GQ, 1, rng])
                            else:
                                if spec:  # round 1: [high | low] 2 HB per user / chip; round 2 after them
                                    src = h_off + (2 * batch * HB + u * HB if rnd else u * 2 * HB)
                                    dst = o_lh + (2 * nd * HB + r * HB if rnd else r * 2 * HB)
                                else:
                                    src, dst = h_off + (rnd * batch + u) * HB, o_lh + (rnd * nd + r) * HB
                                pk.append([stg + src, (HB if rnd or not spec else 2 * HB), vl[u].x, vl[u].y,
                                           cb_addr(cb["cb_dm"], dst), (GH1 if rnd else GH0), 1, rng])
                    ph.append((sem, cnt, pk))
                pk = []
                for u in range(batch):
                    for d in range(nd):
                        if d == r or (d > r) != fwd:
                            continue
                        pk.append([stg + p_off + (u * (nd - 1) + d - (d > r)) * 4 * LROW, 4 * LROW, vl[u].x, vl[u].y,
                                   cb_addr(cb["cb_land"], 4 * r * LROW), GP, abs(d - r), 1])
                ph.append((sems["s_cp"], 9 * batch, pk))
                w = [rng, len(ph)] + entry
                for sem, cnt, pk in ph:
                    w += [sem, cnt, len(pk)]
                    for p in pk:
                        w += p
                return w

            def fabric(chip, seed):
                r = chip[1]
                out = {"ncrisc": {}, "brisc": {}}
                key = (cc.x, cc.y)
                if r + 1 < nd:
                    out["brisc"][key] = ttnn.setup_fabric_connection(mesh, geo.nodes[r], geo.nodes[r + 1], 0, seed, cc)
                if r > 0:
                    out["ncrisc"][key] = ttnn.setup_fabric_connection(mesh, geo.nodes[r], geo.nodes[r - 1], 0, seed, cc)
                return out

            P.add_role(Role(
                name="mqa_ccl", source=CCL_KERNEL, named={}, variants=[Variant([cc])],
                per_core={"brisc": lambda chip, c: ccl_args(chip, c, "fwd"),
                          "ncrisc": lambda chip, c: ccl_args(chip, c, "bwd")},
                fabric=fabric,
            ))
        if trace and own:
            P.enable_trace()  # after the roles (it covers their cores); the role's trace_addr is set at descriptor()
        self.prog = P
        self._desc = None
        # tensors the program reads / writes (a host program passes them to its run)
        self._shared_gsems = True
        self.extra = ([cache.idx, cache.kv, self.const_t, self.spec] + [v for v in io.values() if v is not self.const_t]
                      + [t for t in (self.dbg, self.dbgk) if t is not None]
                      + (list(self.lands.values()) if self.lands else []))

    def release(self):
        """Free the program's device buffers (L1 staging, trace, debug); the io tensors stay (they may be shared)."""
        own_lands = list(self.lands.values()) if self.lands else []  # land="self": this instance's landings
        for t in [getattr(self.prog, "trace_tensor", None), self.dbg, self.dbgk, self.spec] + own_lands:
            if t is not None:
                ttnn.deallocate(t)
        if getattr(self, "_shared_gsems", False):
            _unshare(self._gkey)
            self._shared_gsems = False
        self.lands = None
        self.spec = None
        self.gsem_handles = []
        self.prog = self._desc = None

    def run(self):
        if self._desc is None:
            self._desc = self.prog.descriptor()
        return self.prog.run(self.extra, self._desc)

    # ------------------------------------------------------------------ host helpers (tests)
    def write_inputs(self, *, q, qi, wi, kvnew, kinew, pos, pt):
        """Host tensors: q [B, 4096] (all 16 heads; chips take 1024 each), qi [B, 512], wi [B, 4], kvnew [B, 512], kinew [B, 128],
        pos [B] ints, pt [B, n] ints."""
        B = self.batch
        wpad = torch.zeros(B, 32)
        wpad[:, : wi.shape[1]] = wi
        if self.sel24:  # lo half of the head weights in cols 4..7 (kernel I_WLO)
            wf = torch.as_tensor(wi, dtype=torch.float32)[:, :4]
            wpad[:, 4:8] = wf - wf.bfloat16().float()
        p = torch.zeros(1, 32, dtype=torch.int32)
        p[0, :B] = torch.as_tensor(pos, dtype=torch.int32)
        ptp = torch.zeros(B, self.npt, dtype=torch.int32)
        ptp[:, : pt.shape[1]] = torch.as_tensor(pt, dtype=torch.int32)
        q = q[:, : 1024 * self.nd]
        for name, val, dt, sd in (("q", q, ttnn.bfloat16, 1), ("qi", qi, ttnn.bfloat16, None),
                                  ("wi", wpad, ttnn.bfloat16, None), ("kvnew", kvnew, ttnn.bfloat16, None),
                                  ("kinew", kinew, ttnn.bfloat16, None), ("pos", p, ttnn.int32, None),
                                  ("pt", ptp, ttnn.int32, None)):
            dtv = torch.int32 if dt == ttnn.int32 else torch.bfloat16
            mapper = (ttnn.ReplicateTensorToMesh(self.mesh) if sd is None
                      else ttnn.ShardTensorToMesh(self.mesh, dim=sd))
            host = ttnn.from_torch(val.to(dtv).contiguous(), dtype=dt, layout=ttnn.ROW_MAJOR_LAYOUT,
                                   mesh_mapper=mapper)
            ttnn.copy_host_to_device_tensor(host, self.io[name])

    def _land_put(self, name, per_chip):
        """per_chip: list (one per chip) of flat landing contents -> the landing on every grid core."""
        t = self.lands[name]
        ncore = len(self.land_obj.cores)
        width = t.shape[-1]
        tdt = torch.float32 if t.dtype == ttnn.float32 else torch.bfloat16
        full = torch.cat([x.to(tdt).reshape(1, -1).expand(ncore, -1).reshape(-1, width) for x in per_chip])
        host = ttnn.from_torch(full.contiguous(), dtype=t.dtype, layout=ttnn.ROW_MAJOR_LAYOUT,
                               mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=0))
        ttnn.copy_host_to_device_tensor(host, t)

    def write_land(self, *, h, qi_raw, ki_raw, wi, q, kv, pos, pt):
        """Landing mode ("self"): h [B, 3072], qi_raw [B, 512], ki_raw [B, 128], wi [B, 4] (fp32 as streamed),
        q [B, 4096] (all heads; chip c lands 1024c..), kv [B, 512]; pos / pt as write_inputs."""
        B, R, RT, nd = self.batch, self.R, self.RT, self.nd
        wpad = torch.zeros(B, 32)
        wpad[:, : wi.shape[1]] = wi
        self._land_put("act", [to_rtiles(h, R, RT)] * nd)
        self._land_put("idx", [to_rtiles(torch.cat([qi_raw, ki_raw, wpad], 1), R, RT)] * nd)
        self._land_put("qkv", [to_rtiles(torch.cat([q[:, 1024 * c: 1024 * (c + 1)], kv], 1), R, RT)
                               for c in range(nd)])
        p = torch.zeros(1, 32, dtype=torch.int32)
        p[0, :B] = torch.as_tensor(pos, dtype=torch.int32)
        ptp = torch.zeros(B, self.npt, dtype=torch.int32)
        ptp[:, : pt.shape[1]] = torch.as_tensor(pt, dtype=torch.int32)
        for name, val in (("pos", p), ("pt", ptp)):
            host = ttnn.from_torch(val.contiguous(), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT,
                                   mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh))
            ttnn.copy_host_to_device_tensor(host, self.io[name])

    def read_land_out(self):
        """Landing mode ("self"): the output landing on the CCL core -> [B, 1024 * chips] fp32."""
        t = self.lands["out"]
        g = self.mesh.compute_with_storage_grid_size()
        ci = self.ccl_core.y * g.x + self.ccl_core.x
        outs = []
        for d in ttnn.get_device_tensors(t):
            x = ttnn.to_torch(d).float()
            per = x.shape[0] // len(self.land_obj.cores)
            outs.append(from_rtiles(x[ci * per:(ci + 1) * per].reshape(-1), self.R, self.RT, 1024, self.batch))
        return torch.cat(outs, 1)

    def read_out(self):
        """[B, 1024 * chips] fp32 (chip c holds heads 4c..4c+3)."""
        return ttnn.to_torch(self.out, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=1)).float()

    def local_to_pos(self, code, chip):
        """Local position code j*32 + r on `chip` -> sequence position."""
        return (code // 32) * 32 * self.nd + 32 * chip + code % 32

    def read_dbg(self, chip=0):
        """Per user: (selected positions sorted, per-core info [tau, above, ties_needed, my quota]) of `chip`."""
        a = ttnn.to_torch(ttnn.get_device_tensors(self.dbg)[chip]).to(torch.int64) & 0xFFFFFFFF
        res = []
        for u in range(self.batch):
            sel, info = [], []
            for g in range(self.G):
                row = a[u * self.G + g]
                n = int(row[0])
                sel.append(self.local_to_pos(row[16 : 16 + n], chip))
                info.append(row[1:5].tolist())
            res.append((torch.sort(torch.cat(sel)).values, info))
        return res

    def read_keys(self, chip=0, full=False):
        """Per user: (positions, 16-bit keys) of the positions `chip` scored (sparse steps only; 0 = not scored).
        full (sel24 only): the 32-bit keys (tests: device scores vs the golden's)."""
        a = ttnn.to_torch(ttnn.get_device_tensors(self.dbgk)[chip]).to(torch.int64) & 0xFFFFFFFF
        if full:
            assert self.sel24, "full keys: sel24 only"
            k = a
        elif self.sel24:  # 32-bit keys: their 16-bit part (0 stays "not a key")
            k = torch.where(a > 0, torch.clamp(a >> 16, min=1), a)
        else:
            k = torch.stack([a & 0xFFFF, a >> 16], -1).reshape(a.shape[0], -1)  # [B*G, keycap]
        res = []
        for u in range(self.batch):
            pos, val = [], []
            for g in range(self.G):
                row = k[u * self.G + g]
                n = torch.arange(row.shape[0])  # key n = 32 i + c (mqa_decode_role.cpp key_code)
                pos.append(self.local_to_pos((g + (n // 32) * self.G) * 32 + n % 32, chip))
                val.append(row)
            res.append((torch.cat(pos), torch.cat(val)))
        return res
