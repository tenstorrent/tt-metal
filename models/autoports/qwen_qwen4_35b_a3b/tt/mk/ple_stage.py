# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""PLE (layer 1 only) stages of the fused decode layer program (doc/MK_DESIGN.md "PLE stage"; kernels/stages/ple.hpp).

Table: 16 heads x ~1e7 rows x 128 bf16 (41 GB), sharded BY HEAD: chip c holds heads 4c .. 4c + 3 (10.24 GB per chip,
4 row-major DRAM tensors [RMAX, 128], page = one row), uploaded from the converter's cache (tools/ple_table_convert.py).
Per decode step:
  ids + lookup ("pl" cores): state row -> n-gram rows of this chip's heads -> its 4 x 128 table values per user ->
  x_local [B, 512] on the producer -> all-gather over the 4 chips (FarMatvec placement + all-reduce, exact, as the
  head's candidate exchange: tt/mk/head_stage.py) -> emb [B, 2048] (the reference's 16 heads x 128 order) -> unpack
  to x tiles -> XFeed -> key|value projection [2048 -> 8192 | 2048] (replicated on every chip: 21 M params, bf8 22 MB).
Why all-gather + replicated projections instead of a K-split (each chip projecting its 512 columns, then all-reducing
10240 columns = 5 all-reduces of [B, 2048]): one all-reduce instead of five (B = 1: ~3 us vs ~15; B = 32: ~13 vs ~67
us) for 4x the projection bytes (22 MB, 43 us bf8 floor, vs 5.6 MB / 11 us); totals ~46 vs ~26 us at B = 1 and ~56 vs
~78 us at B = 32, and the projection outputs are then complete and bitwise identical on every chip, so the glue (norms,
gate, conv) runs replicated with no further collective and r stays replicated.
"""

from __future__ import annotations

import json
import os
import time

import numpy as np
import torch

import ttnn

from .builder import Call, Stage
from .far_stage import ArOut, FabricAllReduceStage, FarMatvec
from .head_stage import SplitOutMatvec, placement_weights
from .matvec import OutL1, XFeed

CACHE = "/home/ubuntu/bringup/ple_cache"
EOS = 248044
HPC, DIM = 4, 128
MULS = (23703573157769, 20109073645365, 8052911324071)


class PleTable:
    """the 4 per-chip head-slot tensors in device DRAM (row-major [RMAX, 128] bf16, chip c slot j = head 4c + j)"""

    def __init__(self, mesh, cache: str = CACHE):
        self.meta = json.load(open(os.path.join(cache, "meta.json")))
        self.sizes, self.offsets, self.rmax = self.meta["sizes"], self.meta["offsets"], self.meta["rmax"]
        self.slots = []
        self.upload_s = []
        for j in range(HPC):
            t0 = time.time()
            a = np.load(os.path.join(cache, f"slot{j}.bin"), mmap_mode="r")  # [4, RMAX, 128] uint16
            host = torch.from_numpy(np.ascontiguousarray(a)).view(torch.bfloat16)
            t = ttnn.from_torch(host, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0))  # fmt: skip
            del host, a
            self.slots.append(t)
            self.upload_s.append(time.time() - t0)

    def heads(self, chip: int):
        return [HPC * chip + j for j in range(HPC)]


class _Ids(Stage):
    headers = ("stages/ple.hpp",)

    def __init__(self, pl):
        self.pl, self.name = pl, "ple_ids"

    def tensors(self):
        return [self.pl.state.t, self.pl.dbg] + list(self.pl.table.slots)

    def calls(self, b):
        pl, tab = self.pl, self.pl.table
        rank = {c: i for i, c in enumerate(pl.cores)}
        px, py = b.noc_xy(pl.producer)
        sl = [t.buffer_address() for t in tab.slots]
        ct = list(ttnn.TensorAccessorArgs(pl.state.t).get_compile_time_args())
        for t in tab.slots:
            ct += list(ttnn.TensorAccessorArgs(t).get_compile_time_args())

        def rt(chip, core):
            heads = tab.heads(chip)
            return [rank[core], pl.state.t.buffer_address()] + sl + [pl.xl.buffer_address(), px, py,
                    pl.dbg.buffer_address(), 2 if heads[0] < 8 else 3] + [tab.sizes[h] for h in heads]  # fmt: skip

        m = [v for x in MULS for v in (x & 0xFFFFFFFF, x >> 32)]
        c = dict(B=b.batch, TR=b.tr, NCORE=len(pl.cores), EOS=EOS, MUL0_LO=m[0], MUL0_HI=m[1], MUL1_LO=m[2],
                 MUL1_HI=m[3], MUL2_LO=m[4], MUL2_HI=m[5], IN_SEM=pl.in_sem, SCR=pl.scr)  # fmt: skip
        return [Call("pl", "br", "ple_ids", c, rt=rt, ct=ct), Call("pl", "nc", "ple_ids", c, rt=rt, ct=ct)]


class _Unpack(Stage):
    headers = ("stages/ple.hpp",)

    def __init__(self, pl):
        self.pl, self.name = pl, "ple_unpack"

    def setup(self, b):
        pl = self.pl
        self.role = f"prod_{pl.producer[0]}_{pl.producer[1]}"
        if self.role not in b.roles:
            b.role(self.role, [pl.producer])

    def calls(self, b):
        pl = self.pl
        c = dict(TR=b.tr, BROWS=pl.ar.geom.brows, RES_SEM=pl.res_sem, RES_TARGET=pl.ar.out.targets[pl.producer],
                 OUT_SEM=pl.e_sem)  # fmt: skip
        px, py = b.noc_xy(pl.producer)
        a = [pl.abuf.buffer_address(), pl.xe.buffer_address(), px, py]
        return [Call(self.role, "br", "ple_unpack", c, rt=lambda chip, core: a)]


class _Glue(Stage):
    headers = ("stages/ple.hpp",)

    def __init__(self, pl):
        self.pl, self.name = pl, "ple_glue"

    def tensors(self):
        pl = self.pl
        return [pl.wtab, pl.ring, pl.inbox, pl.res, pl.gdbg, pl.stream.r]

    def calls(self, b):
        pl = self.pl
        lay = pl.stream.lay
        rank = {c: i for i, c in enumerate(pl.workers)}
        wxy = [v for c in pl.workers for v in b.noc_xy(c)]
        rxy = [v for c in pl.stream.cores for v in b.noc_xy(c)]
        ct = list(ttnn.TensorAccessorArgs(pl.state.t).get_compile_time_args()) + list(
            ttnn.TensorAccessorArgs(pl.ring).get_compile_time_args()
        )
        a = [pl.kbuf.buffer_address(), pl.vbuf.buffer_address(), pl.wtab.buffer_address(),
             pl.state.t.buffer_address(), pl.ring.buffer_address(), pl.stream.r.buffer_address(),
             pl.inbox.buffer_address(), pl.res.buffer_address(), pl.gdbg.buffer_address()]  # fmt: skip

        def rt(chip, core):
            return [rank[core]] + a + wxy + rxy

        c = dict(B=b.batch, TR=b.tr, RB=lay.RB, T=lay.T, NG=lay.NG, KT=pl.kt, NW=len(pl.workers), H_INV=f32_bits(1.0 / 2048),
                 EPS=f32_bits(1e-6), K_SEM=pl.k_sem, K_TARGET=pl.k_out.targets[pl.workers[0]], V_SEM=pl.v_sem,
                 V_TARGET=pl.v_out.targets[pl.workers[0]], AGG_SEM=pl.agg_sem,
                 RES_SEM=pl.res_sem_g, SCR=pl.gscr, DONE_SEM=pl.done_sem)  # fmt: skip
        return [Call(r, k, "ple_glue", c, rt=rt, ct=ct) for r in pl.roles for k in ("br", "nc")]


class Ple:
    """handle of the PLE stages in one program (built by add_ple)"""


def f32_bits(x: float) -> int:
    import struct

    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


SIG_N = 2049


def _i32_as_f32(x: torch.Tensor) -> torch.Tensor:
    """round(x) as int32 (saturating), bit-viewed as fp32 (the row-major fp32 upload copies the bits)"""
    return x.round().clamp(-(2**31) + 1, 2**31 - 1).to(torch.int32).view(torch.float32).contiguous()


def _l1_rows(mesh, cores, host: torch.Tensor):
    """per-core rows host [n, words] fp32 -> L1 height-sharded row-major tensor (one row per core), replicated"""
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*c), ttnn.CoreCoord(*c)) for c in cores])
    spec = ttnn.ShardSpec(grid, [1, host.shape[1]], ttnn.ShardOrientation.ROW_MAJOR)
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)
    return ttnn.from_torch(host.float().contiguous(), dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                           memory_config=mc, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip


class PleWeights:
    def __init__(self, ck):
        g = lambda n: ck.text("layers.1.ple." + n)  # noqa: E731
        self.key_proj, self.value_proj = g("key_proj.weight"), g("value_proj.weight")
        self.norm_key, self.norm_query, self.norm_conv = (
            g("norm_key.weight"),
            g("norm_query.weight"),
            g("norm_conv.weight"),
        )
        self.conv = g("conv1d.weight")[:, 0, :]  # [8192, 4]


def ring_rows(conv_state: torch.Tensor, pos: int) -> torch.Tensor:
    """reference conv state [8192, 9] (hist[k] = time pos - 9 + k, pos = the next token's position) -> ring [9, 8192]
    (slot = time % 9)"""
    out = torch.zeros(9, 8192)
    for k in range(9):
        out[(pos - 9 + k) % 9] = conv_state[:, k]
    return out


def add_ple(b, table: PleTable, state, producer, cores, workers, stream, w: PleWeights, *, wdtype: str = "bf8") -> Ple:
    """ids + lookup (cores) -> all-gather -> key / value projections -> glue (workers: 32) -> r (stream) += PLE out"""
    pl = Ple()
    pl.table, pl.state, pl.producer, pl.stream = table, state, tuple(producer), stream
    pl.cores = [tuple(c) for c in cores]
    pl.workers = [tuple(c) for c in workers]
    NW = len(pl.workers)
    assert NW in (16, 32, 64), "glue workers: 16 / 32 / 64 (a worker's key tiles stay inside one branch)"
    pl.kt = 256 // NW
    wpb = NW // 4
    tr = b.tr
    b.role("pl", pl.cores)
    pl.scr = b.cb("pl_scr", pl.cores, "u32", 1, page_bytes=8192)
    pl.dbg = b.l1_sharded(pl.cores, [1, 128], "u32")
    pl.xl = b.l1_sharded([pl.producer], [tr, 512], "bf16", tile_rows=tr)
    pl.xe = b.l1_sharded([pl.producer], [tr, 2048], "bf16", tile_rows=tr)
    brows = b.batch if b.batch <= 16 else 32
    vbytes = 2048 if brows >= 32 else 64 * brows
    pl.abuf = b.l1_sharded([pl.producer], [1, 64 * vbytes // 4], "u32")
    pl.in_sem = b.sem("pl_x", [pl.producer])
    b.add(_Ids(pl))
    xf = b.add(XFeed("pl_embl", pl.producer, 512, buf=pl.xl, in_key="pl_x",
                     in_target=b.sem_add("pl_x", pl.producer, 2 * len(pl.cores))))  # fmt: skip
    pl.ar = FabricAllReduceStage("pl_ar", ArOut([pl.producer], pl.abuf, "pl_res"))
    b.add(FarMatvec("pl_gather", placement_weights(), xf, pl.ar, wdtype="bf8", fidelity="hifi4"))
    b.add(pl.ar)
    pl.res_sem = b.sem("pl_res", [pl.producer])
    pl.e_sem = b.sem("pl_e", [pl.producer])
    b.add(_Unpack(pl))
    pl.xfeed = b.add(XFeed("pl_emb", pl.producer, 2048, buf=pl.xe, in_key="pl_e",
                           in_target=b.sem_add("pl_e", pl.producer, 1)))  # fmt: skip
    # key / value projections straight to the glue workers (worker w: key tiles [w KT, w KT + KT), value tiles of
    # the same columns of its branch)
    # glue workers that are r cores run on the "gr" role (created here as add_gr_read would: PLE comes first in layer 1)
    sc = {tuple(c) for c in stream.cores}
    if any(c in sc for c in pl.workers) and "gr" not in b.roles:
        b.role("gr", [tuple(c) for c in stream.cores])
        b.state.setdefault("dst_full_sync", set()).add("gr")
    pl.roles = []
    if any(c in sc for c in pl.workers):
        pl.roles.append("gr")
    own = [c for c in pl.workers if c not in sc]
    if own:
        b.role("pg", own)
        pl.roles.append("pg")
    # r final -> +1 per glue RISC on every r core (the layer-1 attention GR read waits for DONE_TARGET:
    # add_gr_read(..., wait=(pl.done_key, pl.done_target)))
    pl.done_key, pl.done_target = "ple_done", 2 * NW
    pl.done_sem = b.sem(pl.done_key, [tuple(c) for c in stream.cores])
    pl.kbuf = b.l1_sharded(pl.workers, [tr, pl.kt * 32], "fp32", tile_rows=tr)
    pl.vbuf = b.l1_sharded(pl.workers, [tr, pl.kt * 32], "fp32", tile_rows=tr)
    pl.k_out = OutL1(list(pl.workers), pl.kbuf, "pl_k")
    pl.v_out = OutL1(list(pl.workers), pl.vbuf, "pl_v")
    pl.key = b.add(SplitOutMatvec("pl_key", w.key_proj.float().T.contiguous(), pl.xfeed, wdtype=wdtype,
                                  out_dtype="fp32", out=pl.k_out,
                                  ranges=[(i * pl.kt, (i + 1) * pl.kt) for i in range(NW)]))  # fmt: skip
    pl.val = b.add(SplitOutMatvec("pl_val", w.value_proj.float().T.contiguous(), pl.xfeed, wdtype=wdtype,
                                  out_dtype="fp32", out=pl.v_out,
                                  ranges=[((i % wpb) * pl.kt, (i % wpb + 1) * pl.kt) for i in range(NW)]))  # fmt: skip
    pl.k_sem, pl.v_sem = b.sem("pl_k", pl.workers), b.sem("pl_v", pl.workers)
    pl.agg_sem, pl.res_sem_g = b.sem("pl_agg", pl.workers), b.sem("pl_gres", pl.workers)
    ch = pl.kt * 32
    # int32 per worker: wkq (Q28), 1 + wc (F24), conv taps (Q32), then the sigmoid table (Q31 saturated, x = -16 + i / 64,
    # i < 2049); the fixed-point formats bound the weights (checked)
    wt = torch.zeros(NW, 6 * ch + SIG_N, dtype=torch.float64)
    wkq = (1 + w.norm_key.double()) * (1 + w.norm_query.double())
    assert float(wkq.abs().max()) < 8 and float(w.conv.abs().max()) < 0.5 and float((1 + w.norm_conv).abs().max()) < 64
    for i in range(NW):
        sl = slice(i * ch, (i + 1) * ch)
        wt[i, :ch] = wkq[sl] * 2**28
        wt[i, ch : 2 * ch] = (1 + w.norm_conv.double()[sl]) * 2**24
        wt[i, 2 * ch : 6 * ch] = w.conv.double()[sl].reshape(-1) * 2**32
        wt[i, 6 * ch :] = torch.sigmoid(torch.arange(SIG_N, dtype=torch.float64) / 64 - 16) * 2**31
    pl.wtab = _l1_rows(b.mesh, pl.workers, _i32_as_f32(wt))
    pl.wpb = 64 // pl.kt
    # aggregator inbox: per aggregated user (<= ceil(B / WPB)) 4 WPB records of 4 int64; res: [32][4] x 16 B
    pl.inbox = b.l1_sharded(pl.workers, [1, -(-b.batch // pl.wpb) * 4 * pl.wpb * 8], "u32")
    pl.res = b.l1_sharded(pl.workers, [1, 32 * 4 * 4], "u32")
    pl.gdbg = b.l1_sharded(pl.workers, [1, 256], "u32")
    per_risc = b.batch * ch // 2 * 4 + (-(-b.batch * 32 // 64) * 64) + 5 * ch // 2 * 4 + 128
    pl.gscr = b.cb("pg_scr", pl.workers, "u32", 1, page_bytes=2 * per_risc + 64)
    pl.ring = ttnn.from_torch(torch.zeros(32 * 9, 8192), dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT,
                              device=b.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                              mesh_mapper=ttnn.ReplicateTensorToMesh(b.mesh))  # fmt: skip
    b.add(_Glue(pl))
    return pl


def set_ring(pl, rings: list):
    """rings: per user [9, 8192] (ring_rows), stored as int32 F24 (value x 2^24) bit patterns"""
    host = torch.zeros(32 * 9, 8192, dtype=torch.float64)
    for u, r in enumerate(rings):
        host[u * 9 : u * 9 + 9] = r.double() * 2**24
    h = ttnn.from_torch(_i32_as_f32(host), dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT,
                        mesh_mapper=ttnn.ReplicateTensorToMesh(pl.state.mesh))  # fmt: skip
    ttnn.copy_host_to_device_tensor(h, pl.ring)


def read_kv(pl, B: int, chip: int):
    """key [B, 8192], value [B, 2048] as the glue workers received them"""
    nw = len(pl.workers)
    k = ttnn.to_torch(ttnn.get_device_tensors(pl.kbuf)[chip]).float()
    v = ttnn.to_torch(ttnn.get_device_tensors(pl.vbuf)[chip]).float()
    rows = k.shape[0] // nw
    key = torch.cat([k[i * rows : i * rows + B] for i in range(nw)], 1)
    val = torch.cat([v[i * rows : i * rows + B] for i in range(nw // 4)], 1)
    return key, val


def read_gate(pl, B: int, chip: int) -> torch.Tensor:
    """gate [B, 4]: (user u, branch b) is aggregated by worker b WPB + u % WPB (its dbg word u 4 + b)"""
    d = ttnn.to_torch(ttnn.get_device_tensors(pl.gdbg)[chip]).to(torch.int32).reshape(len(pl.workers), -1)
    d = d.contiguous().view(torch.float32)
    return torch.tensor([[float(d[bb * pl.wpb + u % pl.wpb, u * 4 + bb]) for bb in range(4)] for u in range(B)])


def read_glue_prof(pl, chip: int = 0) -> list:
    """worker 0 glue profile, µs summed over users, per RISC: r reads, phase-1 math, aggregate wait, ring / state
    reads, phase-3 math, writes"""
    d = ttnn.to_torch(ttnn.get_device_tensors(pl.gdbg)[chip]).to(torch.int64)[0] & 0xFFFFFFFF
    return [[round(float(d[128 + 16 * r + i]) / 1350.0, 1) for i in range(6)] for r in range(2)]


def read_rows(pl, B: int, chip: int) -> torch.Tensor:
    """the device's n-gram rows [B, 4] (global table rows) of chip's heads"""
    d = ttnn.to_torch(ttnn.get_device_tensors(pl.dbg)[chip]).to(torch.int64) & 0xFFFFFFFF  # [ncores, 128]
    out = torch.zeros(B, HPC, dtype=torch.int64)
    n = len(pl.cores)
    for u in range(B):
        core = (u // 2) % n
        out[u] = d[core, 4 * u : 4 * u + 4]
    heads = pl.table.heads(chip)
    return out + torch.tensor([pl.table.offsets[h] for h in heads])


def read_emb(pl, B: int, chip: int) -> torch.Tensor:
    """the all-gathered embedding [B, 2048] (x tiles of the projection) on chip"""
    return ttnn.to_torch(ttnn.get_device_tensors(pl.xe)[chip]).float()[:B]
