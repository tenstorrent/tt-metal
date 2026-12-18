"""Sparse-MQA decode stage: one fused program per chip (kernels/mqa_decode_role.cpp).

Per step and user u (all users of the batch at once), on every chip (caches replicated; the chip's 4 q heads):
  append K|V row and indexer key of position t = pos[u], score every cached key 0..t with the lightning indexer,
  select the top-2048 (all of 0..t while t < 2048), attend over the selected rows, write [4 heads x 256].

Stage inputs (DRAM, ROW_MAJOR, one row per user; the projections' streamers write them):
  q     [B, 1024] bf16  this chip's 4 attention heads (h*256 + d), unscaled
  qi    [B, 512]  bf16  indexer q after q-LayerNorm and wq_b (h*128 + d), replicated
  wi    [B, 32]   bf16  indexer head weights x 128^-0.5 x 4^-0.5 in cols 0..3, replicated
  kvnew [B, 512]  bf16  K | V of the new token (cache row format), replicated
  kinew [B, 128]  bf16  indexer key of the new token after k-LayerNorm, replicated
  pos   [1, 32]   int32 position t of each user (tokens already cached = t), replicated
  pt    [B, NPT]  int32 block table rows, replicated
Output: out [B, 1024] bf16 per chip (attention output of the chip's 4 heads, before wo).
"""

from __future__ import annotations

import math
import os

import torch

import ttnn

from ..fused.program import FusedProgram, Role, Variant
from . import cache as C

KERNEL = os.path.join(C.KERNEL_DIR, "mqa_decode_role.cpp")
TOPK = 2048
SELCAP = 2048
N_CONST = 16
N_IN = 18
X_WORDS = 3104  # mqa_decode_common.hpp X_WORDS (checked at build)


def _x_words():
    NB = 256
    X_HIST = 0
    X_INBOX = X_HIST + NB
    X_MERGED = X_INBOX + 2 * NB
    X_MS = X_MERGED + 2 * NB
    X_TIES = X_MS + NB
    X_MX = X_TIES + 256
    X_MYMX = X_MX + 256
    X_META = X_MYMX + 16
    X_SEND = X_META + 16
    return X_SEND + 8 * 128


def const_tiles() -> torch.Tensor:
    """[16*32, 32] bf16 constant tiles (mqa_decode_common.hpp K_*)."""
    t = torch.zeros(N_CONST, 32, 32)
    for m in range(8):
        for h in range(4):
            t[m, 4 * m + h, h] = 1  # P_m
            t[8, 4 * m + h, h] = 1  # Pall
    for r in range(4):
        for m in range(8):
            for h in range(4):
                t[9 + r, 8 * r + m, 4 * m + h] = 1  # C_r
    for h in range(4):
        for rr in range(32):
            if rr % 4 == h:
                t[13, h, rr] = 1  # Sel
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


class MQADecode:
    """Decode stage program of one MQA layer (one cache) for a fixed batch. Inputs/outputs are persistent tensors
    (attributes q, qi, wi, kvnew, kinew, pos, pt, out); write them (ttnn.copy / copy_host_to_device) and call run()."""

    def __init__(self, mesh, cache: C.MQACache, batch: int, max_ctx: int, *, ncores: int = 64, debug: bool = False,
                 trace: bool = False, io=None):
        assert _x_words() == X_WORDS
        self.mesh, self.cache, self.batch = mesh, cache, batch
        BS = cache.block_size
        G, GX = group_shape(batch, ncores)
        GY = G // GX
        self.G, self.GX = G, GX
        ngx = 8 // GX
        npt = -(-max_ctx // BS)
        npt = -(-npt // 16) * 16
        self.npt = npt
        ptb = npt * 4
        nd = mesh.shape[1]  # chips: chip c holds heads 4c..4c+3 (4 chips = all 16 heads)
        self.nd = nd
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
        ngroups_max = -(-(-(-max_ctx // 32)) // G)  # ceil(ceil(ctx / 32) / G)
        self.keycap = ngroups_max * 32
        if debug:
            self.dbgk = _rm(mesh, (batch * G, self.keycap // 2), ttnn.uint32,
                            data=torch.zeros(batch * G, self.keycap // 2, dtype=torch.int32))
            self.dbg = _rm(mesh, (batch * G, 16 + SELCAP), ttnn.uint32,
                           data=torch.zeros(batch * G, 16 + SELCAP, dtype=torch.int32))

        # ---- cores: user u -> rectangle of the 8x8 area
        cores, where = [], {}
        for u in range(batch):
            x0, y0 = (u % ngx) * GX, (u // ngx) * GY
            for g in range(G):
                c = ttnn.CoreCoord(x0 + g % GX, y0 + g // GX)
                cores.append(c)
                where[(c.x, c.y)] = (u, g, x0, y0)
        self.cores = cores
        virt = lambda x, y: mesh.worker_core_from_logical_core(ttnn.CoreCoord(x, y))  # noqa: E731

        # ---- program
        P = FusedProgram(mesh, "mqa_decode")
        bf, f32, b8 = ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b
        RT = max(32, 4 * G) // 32
        ndt_max = -(-8 // G)
        o_pt = 0
        o_xchg = o_pt + -(-ptb // 64) * 64
        o_keys = o_xchg + X_WORDS * 4
        o_sel = o_keys + -(-ngroups_max * 64 // 64) * 64
        o_stage = o_sel + -(-(16 + SELCAP) * 4 // 64) * 64
        dm_bytes = o_stage + 8192
        cb = {}
        for name, dt, pages in (
            ("const", bf, N_CONST), ("in", bf, N_IN), ("meta", bf, 1), ("meta2", bf, 1), ("qsel", bf, 32),
            ("wsel", bf, 4), ("tmp", f32, 2), ("kidx", b8, 64), ("kold", b8, 4), ("patched", b8, 4),
            ("relu", f32, 8), ("scores", f32, 2), ("kvrm", bf, 32), ("kv", bf, 32), ("amask", bf, 1),
            ("s", f32, 2), ("p", f32, 2), ("m", f32, 2), ("l", f32, 2), ("cm", f32, 1), ("corr", f32, 2),
            ("rs", f32, 1), ("o", f32, 16), ("mx", f32, 1), ("M", f32, 1), ("ofin", bf, 9),
            ("stackrm", bf, ndt_max * RT * 2), ("stack", bf, ndt_max * RT * 2), ("cout", bf, ndt_max),
        ):
            cb["cb_" + name] = P.cb(name, cores, dt, pages)
        cb["cb_dm"] = P.cb("dm", cores, ttnn.uint32, 1, page=dm_bytes)
        sems = {f"s_{n}": P.sem(n, cores) for n in ("const", "in", "merged", "ties", "mx", "comb", "meta", "patch",
                                                     "sel")}
        named = dict(G=G, GX=GX, BS=BS, NSC=2, SELCAP=SELCAP, NDT=ndt_max, SROWS=RT * 32, KEYCAP=self.keycap, o_pt=o_pt, o_xchg=o_xchg,
                     o_keys=o_keys, o_sel=o_sel, o_stage=o_stage, **cb, **sems)

        addr = lambda t: t.buffer_address()  # noqa: E731
        common = [addr(cache.idx), addr(cache.kv), addr(io["pt"]), ptb, addr(io["pos"]), addr(io["q"]),
                  addr(io["qi"]), addr(io["wi"]), addr(io["kvnew"]), addr(io["kinew"]), addr(io["out"]),
                  addr(io["const"]), addr(self.dbg) if self.dbg is not None else 0,
                  addr(self.dbgk) if self.dbgk is not None else 0]

        def per_core(chip, c):
            u, g, x0, y0 = where[(c.x, c.y)]
            a, b = virt(x0, y0), virt(x0 + GX - 1, y0 + GY - 1)
            peers = []
            for s in range(G):
                v = virt(x0 + s % GX, y0 + s // GX)
                peers.append(v.x | (v.y << 16))
            return [u, g, a.x, a.y, b.x, b.y] + peers

        P.add_role(Role(
            name="mqa", source=KERNEL, named=named, variants=[Variant(cores)],
            fidelity=ttnn.MathFidelity.HiFi4, fp32_dest=True,
            common={"ncrisc": common, "brisc": common, "trisc": common},
            per_core={"ncrisc": per_core, "brisc": per_core, "trisc": per_core},
        ))
        if trace:
            P.enable_trace()  # after the roles (it covers their cores); the role's trace_addr is set at descriptor()
        self.prog = P
        self._desc = None
        self.extra = [cache.idx, cache.kv] + list(io.values()) + ([self.dbg, self.dbgk] if self.dbg is not None else [])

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

    def read_dbg(self, chip=0):
        """Per user: (selected positions sorted, per-core info [tau, above, ties_needed, my_ties])."""
        a = ttnn.to_torch(ttnn.get_device_tensors(self.dbg)[chip]).to(torch.int64) & 0xFFFFFFFF
        res = []
        for u in range(self.batch):
            sel, info = [], []
            for g in range(self.G):
                row = a[u * self.G + g]
                n = int(row[0])
                sel.append(row[16 : 16 + n])
                info.append(row[1:5].tolist())
            res.append((torch.sort(torch.cat(sel)).values, info))
        return res

    def read_keys(self, chip=0):
        """Per user: {position: 16-bit key} of the scored positions (sparse steps only)."""
        a = ttnn.to_torch(ttnn.get_device_tensors(self.dbgk)[chip]).to(torch.int64) & 0xFFFFFFFF
        k = torch.stack([a & 0xFFFF, a >> 16], -1).reshape(a.shape[0], -1)  # [B*G, keycap]
        res = []
        for u in range(self.batch):
            pos, val = [], []
            for g in range(self.G):
                row = k[u * self.G + g]
                n = torch.arange(row.shape[0])
                pos.append((g + (n // 32) * self.G) * 32 + n % 32)
                val.append(row)
            res.append((torch.cat(pos), torch.cat(val)))
        return res
