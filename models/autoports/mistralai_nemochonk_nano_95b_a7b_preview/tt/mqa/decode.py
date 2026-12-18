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
MAXR = 3  # rectangles per user group (mqa_decode_role.cpp P_R0)
N_CONST = 17
N_IN = 10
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


def const_tiles() -> torch.Tensor:
    """[N_CONST*32, 32] bf16 constant tiles (mqa_decode_common.hpp K_*)."""
    t = torch.zeros(N_CONST, 32, 32)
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


class MQADecode:
    """Decode stage program of one MQA layer (one cache) for a fixed batch. Inputs/outputs are persistent tensors
    (attributes q, qi, wi, kvnew, kinew, pos, pt, out); write them (ttnn.copy / copy_host_to_device) and call run()."""

    def __init__(self, mesh, cache: C.MQACache, batch: int, max_ctx: int, *, ncores: int = 64, debug: bool = False,
                 trace: bool = False, io=None, ccl_core=(8, 0), rects=None):
        """rects: optional core map, per user one rectangle (x0, y0, x1, y1) of logical cores or a list of up to
        MAXR of them (a group spread over several rectangles, e.g. core rows the fused program leaves free); every
        user has G cores in all (G a power of two, 1..64). Core g of a user counts row-major through its rectangles
        in order; core 0 (the first rectangle's (x0, y0)) is its leader. Default: the 8x8 area at (0, 0) split by
        group_shape(batch, ncores)."""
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
        self.io = io
        for k, v in io.items():
            setattr(self, k, v)
        self.dbg = self.dbgk = None
        ngroups_max = -(-npt // G)  # local key groups (one per block) per core
        self.keycap = -(-ngroups_max // 32) * 1024  # keys: 32 per owned group (key_code in mqa_decode_role.cpp)
        if debug:
            self.dbgk = _rm(mesh, (batch * G, self.keycap // 2), ttnn.uint32,
                            data=torch.zeros(batch * G, self.keycap // 2, dtype=torch.int32))
            self.dbg = _rm(mesh, (batch * G, 16 + SELCAP), ttnn.uint32,
                           data=torch.zeros(batch * G, 16 + SELCAP, dtype=torch.int32))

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
        P = FusedProgram(mesh, "mqa_decode")
        bf, f32, b8 = ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b
        SROWS = max(32, 16 * G)
        RT = SROWS // 32
        assert RT <= 32  # the combiner's weighted selection tiles reuse cb_qsel (32 pages)
        ndt_max = -(-8 // G)
        al = lambda n: -(-n // 64) * 64  # noqa: E731
        o_pt = 0
        o_xchg = o_pt + al(ptb)
        o_keys = o_xchg + al(X_WORDS * 4)
        o_sel = o_keys + al(self.keycap * 2)
        o_stage = o_sel + al((16 + SELCAP) * 4)
        o_lq = o_stage + 8192
        o_lh = o_lq + nd * 2048
        HB = HPP["HWORDS"] * 4  # chip histogram packet: bins | slice totals
        dm_bytes = o_lh + 2 * nd * HB
        cb = {}
        for name, dt, pages in (
            ("const", bf, N_CONST), ("in", bf, N_IN), ("meta", bf, 1), ("qa", bf, N_QA), ("qsel", bf, 32),
            ("wsel", bf, 4), ("tmp", f32, 2), ("kidx", b8, 64), ("kold", b8, 4), ("patched", b8, 4),
            ("relu", f32, 8), ("scores", f32, 2), ("kvrm", bf, 32), ("kv", bf, 32), ("amask", bf, 2),
            ("s", f32, 2), ("p", f32, 2), ("m", f32, 2), ("l", f32, 2), ("cm", f32, 1), ("corr", f32, 2),
            ("rs", f32, 1), ("o", f32, 16), ("mx", f32, 2), ("M", f32, 5), ("ofin", bf, 16), ("qrm", bf, N_QA),
            # stackrm: the combiners' (O | l) stack tiles, written by the cores as tile faces; stack: the leader's landing
            ("stackrm", bf, ndt_max * RT * 2), ("stack", bf, LPAGES),
            ("cout", bf, ndt_max + 8),
        ):
            cb["cb_" + name] = P.cb(name, cores, dt, pages)
        # the CCL core holds dm and land too, so it resolves their (common) addresses for its packets
        cb["cb_dm"] = P.cb("dm", cores + [cc], ttnn.uint32, 1, page=dm_bytes)
        cb["cb_land"] = P.cb("land", cores + [cc], bf, LPAGES)
        sems = {f"s_{n}": P.sem(n, cores) for n in ("const", "in", "merged", "glob", "comb", "meta", "patch", "sel")}
        sems.update({f"s_{n}": P.sem(n, [cc]) for n in ("cq", "ch0", "ch1", "cp")})
        named = dict(G=G, GX=GX, ND=nd, NB=batch, SELCAP=SELCAP, SROWS=SROWS, KEYCAP=self.keycap, o_pt=o_pt,
                     o_xchg=o_xchg, o_keys=o_keys, o_sel=o_sel, o_stage=o_stage, o_lq=o_lq, o_lh=o_lh, **cb, **sems)

        # ---- cross-chip: CCL staging (L1 on the CCL core) and global semaphores on the group cores
        q_off, h_off, p_off = 0, batch * 2048, batch * 2048 + 2 * batch * HB
        stg_bytes = p_off + batch * nd * 4 * LROW
        rows = -(-stg_bytes // 1024)
        shard = ttnn.ShardSpec(crs([cc]), [rows, 256], ttnn.ShardOrientation.ROW_MAJOR)
        mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard)
        self.stg = ttnn.allocate_tensor_on_device(ttnn.Shape([rows, 256]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT,
                                                  mesh, mc)
        stg = self.stg.buffer_address()
        self.gsem_handles = [ttnn.create_global_semaphore(mesh, crs(cores), 0) for _ in range(4)]
        GQ, GH0, GH1, GP = [int(ttnn.get_global_semaphore_address(h)) for h in self.gsem_handles]

        addr = lambda t: t.buffer_address()  # noqa: E731

        def common(chip):
            return [addr(cache.idx), addr(cache.kv), addr(io["pt"]), ptb, addr(io["pos"]), addr(io["q"]),
                    addr(io["qi"]), addr(io["wi"]), addr(io["kvnew"]), addr(io["kinew"]), addr(io["out"]),
                    addr(io["const"]), addr(self.dbg) if self.dbg is not None else 0,
                    addr(self.dbgk) if self.dbgk is not None else 0,
                    chip[1], vcc.x | (vcc.y << 16), stg + q_off, stg + h_off, stg + p_off, GQ, GH0, GH1, GP]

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
            fidelity=ttnn.MathFidelity.HiFi4, fp32_dest=True, unpack_fp32_cbs=(cb["cb_s"],),
            common={"ncrisc": common, "brisc": common, "trisc": common},
            per_core={"ncrisc": per_core, "brisc": per_core, "trisc": per_core},
        ))

        if nd > 1:
            geo = line(mesh)
            vl = [virt(c.x, c.y) for c in leaders]

            def ccl_args(chip, core, direction):
                r = chip[1]
                fwd = direction == "fwd"
                rng = (nd - 1 - r) if fwd else r
                ph = []
                for sem, cnt, rnd in ((sems["s_cq"], batch, None), (sems["s_ch0"], batch, 0),
                                      (sems["s_ch1"], batch, 1)):
                    pk = []
                    if rng:
                        for u in range(batch):
                            if rnd is None:
                                pk.append([stg + q_off + u * 2048, 2048, vl[u].x, vl[u].y,
                                           cb_addr(cb["cb_dm"], o_lq + r * 2048), GQ, 1, rng])
                            else:
                                pk.append([stg + h_off + (rnd * batch + u) * HB, HB, vl[u].x, vl[u].y,
                                           cb_addr(cb["cb_dm"], o_lh + (rnd * nd + r) * HB), (GH1 if rnd else GH0),
                                           1, rng])
                    ph.append((sem, cnt, pk))
                pk = []
                for u in range(batch):
                    for d in range(nd):
                        if d == r or (d > r) != fwd:
                            continue
                        pk.append([stg + p_off + (u * nd + d) * 4 * LROW, 4 * LROW, vl[u].x, vl[u].y,
                                   cb_addr(cb["cb_land"], 4 * r * LROW), GP, abs(d - r), 1])
                ph.append((sems["s_cp"], 9 * batch, pk))
                w = [rng, len(ph)]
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
        if trace:
            P.enable_trace()  # after the roles (it covers their cores); the role's trace_addr is set at descriptor()
        self.prog = P
        self._desc = None
        self.extra = ([cache.idx, cache.kv, self.stg] + list(io.values())
                      + ([self.dbg, self.dbgk] if self.dbg is not None else []))

    def release(self):
        """Free the program's device buffers (L1 staging, trace, debug); the io tensors stay (they may be shared)."""
        for t in [self.stg, getattr(self.prog, "trace_tensor", None), self.dbg, self.dbgk]:
            if t is not None:
                ttnn.deallocate(t)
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

    def read_keys(self, chip=0):
        """Per user: (positions, 16-bit keys) of the positions `chip` scored (sparse steps only; 0 = not scored)."""
        a = ttnn.to_torch(ttnn.get_device_tensors(self.dbgk)[chip]).to(torch.int64) & 0xFFFFFFFF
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
