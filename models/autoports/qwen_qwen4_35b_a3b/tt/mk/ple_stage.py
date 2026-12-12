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
from models.autoports.qwen_qwen4_35b_a3b.reference.common import cache_dir as _cache_dir  # noqa: E402

from .builder import Call, Stage
from .far_stage import ArOut, FabricAllReduceStage, FarMatvec
from .gr_stage import _mat_to_stream, _stream_to_mat
from .head_stage import SplitOutMatvec, placement_weights
from .matvec import Matvec, OutL1, XFeed

CACHE = _cache_dir("ple_cache", "/home/ubuntu/bringup/ple_cache")
# the table's format: "bf16" (default) or "bfp8" (tools/ple_bfp8.py: 136 instead of 256 bytes per row; doc/AB_dtypes.md)
FMT = os.environ.get("QWEN4_PLE_FMT", "bf16")
# bfp8 cache (its own directory name: never the bf16 layout's); absent -> the table is encoded from the checkpoint in
# host RAM at load (no disk copy)
CACHE_BFP8 = _cache_dir("ple_cache_bfp8r1", "/home/ubuntu/bringup/ple_cache_bfp8r1")
EOS = 248044
HPC, DIM = 4, 128
MULS = (23703573157769, 20109073645365, 8052911324071)


def ple_source() -> str:
    """QWEN4_PLE_SOURCE: "cache" (default: per-chip shards converted once into CACHE by tools/ple_table_convert.py)
    or "ckpt" (each head slot assembled in host RAM from the checkpoint's n-gram table at load; no ~39 GB copy on
    disk, e.g. CI runners)."""
    src = os.environ.get("QWEN4_PLE_SOURCE", "cache")
    assert src in ("cache", "ckpt"), f"QWEN4_PLE_SOURCE={src!r}: expected cache or ckpt"
    return src


def _up_rm(mesh, host: torch.Tensor):
    """[4, rows, w] bf16 (raw bits) -> row-major DRAM mesh tensor, chip c = host[c]"""
    return ttnn.from_torch(host, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                           memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0))  # fmt: skip


class PleTable:
    """the 4 per-chip head-slot tensors in device DRAM (row-major [RMAX, 128], chip c slot j = head 4c + j).

    source: "cache" | "ckpt" (default ple_source()). fmt (default QWEN4_PLE_FMT): "bf16", or "bfp8"
    (tools/ple_bfp8.py; doc/AB_dtypes.md): slots = the codes ([RMAX, 128] u8 held as [RMAX, 64] bf16 bits, page 128 B)
    and exps = the block exponents ([ceil(RMAX / 8), 64] u8 held as [., 32] bf16 bits, page 64 B = 8 rows). bfp8 reads
    its own cache CACHE_BFP8 when source is "cache" and that cache exists, else encodes from the checkpoint in host RAM.
    """

    def __init__(self, mesh, cache: str | None = None, source: str | None = None, fmt: str | None = None):
        self.source, self.fmt = source or ple_source(), fmt or FMT
        assert self.fmt in ("bf16", "bfp8"), f"PLE table format {self.fmt!r} not implemented"
        self.bfp8 = self.fmt == "bfp8"
        self.exps = []
        if self.bfp8:
            self._init_bfp8(mesh, cache or CACHE_BFP8)
            return
        cache = cache or CACHE
        if self.source == "ckpt":
            from models.autoports.qwen_qwen4_35b_a3b.reference.weights import Checkpoint
            from models.autoports.qwen_qwen4_35b_a3b.tools import ple_table_convert as conv

            ck = Checkpoint()
            tab = ck.ngram_table()
            self.sizes, self.offsets, self.rmax = conv.table_meta(ck)
            self.meta = dict(rmax=self.rmax, sizes=self.sizes, offsets=self.offsets, source="ckpt")
        else:
            self.meta = json.load(open(os.path.join(cache, "meta.json")))
            self.sizes, self.offsets, self.rmax = self.meta["sizes"], self.meta["offsets"], self.meta["rmax"]
        self.slots = []
        self.upload_s = []
        # test only (timing at 1M context without 8-bit KV): QMK_PLE_DUMMY_ROWS=N keeps a zero table of N rows per head
        # on the device (wrong n-gram embeddings, the same one-row-per-head reads): frees ~10 GB per chip
        dummy = int(os.environ.get("QMK_PLE_DUMMY_ROWS", "0"))
        if dummy:
            print(f"[ple] QMK_PLE_DUMMY_ROWS={dummy}: zero n-gram table (timing only, output invalid)", flush=True)
            self.sizes = [dummy] * len(self.sizes)
        for j in range(HPC):
            if dummy:
                self.slots.append(ttnn.from_torch(torch.zeros(4, dummy, DIM, dtype=torch.bfloat16), dtype=ttnn.bfloat16,
                                                  layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                                                  memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                                  mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0)))  # fmt: skip
                self.upload_s.append(0.0)
                continue
            t0 = time.time()
            if self.source == "ckpt":
                a = np.empty((4, self.rmax, DIM), dtype=np.uint16)
                conv.fill_slot(a, j, tab, self.sizes, self.offsets)
            else:
                a = np.ascontiguousarray(np.load(os.path.join(cache, f"slot{j}.bin"), mmap_mode="r"))  # [4, RMAX, 128]
            host = torch.from_numpy(a).view(torch.bfloat16)
            self.slots.append(self._device_slot(mesh, host))
            del host, a
            self.upload_s.append(time.time() - t0)

    def _device_slot(self, mesh, host: torch.Tensor):
        """host bf16 [4, RMAX, 128] -> one DRAM tensor per chip (dim 0 sharded over the mesh)."""
        return ttnn.from_torch(host, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                               memory_config=ttnn.DRAM_MEMORY_CONFIG,
                               mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0))  # fmt: skip

    def _init_bfp8(self, mesh, cache: str):
        from models.autoports.qwen_qwen4_35b_a3b.tools import ple_bfp8 as PB

        self.slots, self.upload_s = [], []
        have = self.source == "cache" and os.path.exists(os.path.join(cache, "meta.json"))
        if have:
            self.meta = json.load(open(os.path.join(cache, "meta.json")))
            assert self.meta["dtype"] == "bfp8r1", self.meta["dtype"]
        else:
            self.meta = PB.table_meta()
        self.sizes, self.offsets, self.rmax = self.meta["sizes"], self.meta["offsets"], self.meta["rmax"]
        print(f"[ple] bfp8 table ({'cache ' + cache if have else 'encoded from the checkpoint'})", flush=True)
        for j in range(HPC):
            t0 = time.time()
            if have:
                codes = np.load(os.path.join(cache, f"codes{j}.bin"), mmap_mode="r")  # [4, RMAX, 128] u8
                exps = np.load(os.path.join(cache, f"exps{j}.bin"), mmap_mode="r")  # [4, ceil(RMAX/8), 64] u8
            else:
                codes, exps = PB.encode_slot(j)
            hc = torch.from_numpy(np.ascontiguousarray(codes)).view(torch.bfloat16)
            he = torch.from_numpy(np.ascontiguousarray(exps)).view(torch.bfloat16)
            del codes, exps
            self.slots.append(_up_rm(mesh, hc))
            self.exps.append(_up_rm(mesh, he))
            del hc, he
            self.upload_s.append(time.time() - t0)

    def heads(self, chip: int):
        return [HPC * chip + j for j in range(HPC)]


class _Ids(Stage):
    headers = ("stages/ple.hpp",)

    def __init__(self, pl):
        self.pl, self.name = pl, "ple_ids"

    def tensors(self):
        return [self.pl.state.t, self.pl.dbg] + list(self.pl.table.slots) + list(self.pl.table.exps)

    def calls(self, b):
        pl, tab = self.pl, self.pl.table
        rank = {c: i for i, c in enumerate(pl.cores)}
        px, py = b.noc_xy(pl.producer)
        sl = [t.buffer_address() for t in tab.slots]
        ct = list(ttnn.TensorAccessorArgs(pl.state.t).get_compile_time_args())
        for t in list(tab.slots) + list(tab.exps):
            ct += list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        ex = [t.buffer_address() for t in tab.exps]

        def rt(chip, core):
            heads = tab.heads(chip)
            return [rank[core], pl.state.t.buffer_address()] + sl + [pl.xl.buffer_address(), px, py,
                    pl.dbg.buffer_address(), 2 if heads[0] < 8 else 3] + [tab.sizes[h] for h in heads] + ex  # fmt: skip

        m = [v for x in MULS for v in (x & 0xFFFFFFFF, x >> 32)]
        c = dict(B=b.batch, TR=b.tr, NCORE=len(pl.cores), EOS=EOS, MUL0_LO=m[0], MUL0_HI=m[1], MUL1_LO=m[2],
                 MUL1_HI=m[3], MUL2_LO=m[4], MUL2_HI=m[5], IN_SEM=pl.in_sem, SCR=pl.scr, BFP8=int(tab.bfp8))  # fmt: skip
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


class _Glue2(Stage):
    """the glue on the compute engine of the r cores (kernels/stages/ple_sfpu.hpp)"""

    headers = ("stages/ple_sfpu.hpp",)

    def __init__(self, pl):
        self.pl, self.name = pl, "ple_glue"

    def tensors(self):
        pl = self.pl
        return [t for t in (pl.ring, pl.wt, pl.gdbg, pl.step, pl.stream.r, pl.stream.mm, pl.kland, pl.vland)
                if t is not None]  # fmt: skip

    def calls(self, b):
        pl, lay = self.pl, self.pl.stream.lay
        cores = pl.stream.cores
        rank = {c: i for i, c in enumerate(cores)}
        xy = [v for c in cores for v in b.noc_xy(c)]
        cb = pl.cbs
        groups = b._alias_groups()
        pcap = b._alias_size(groups[("glue_scratch",)]) // 4096  # the pool's capacity: the shared region
        c = dict(CB_R=cb["R"], T_W=cb["T_W"], CB_W=cb.get("W", 0), WT_DRAM=int(pl.wt_dram), CB_MM=cb["MM"], CB_P=cb["P"], PCAP=pcap, CB_PA=cb["PA"], CB_TT=cb["TT"],
                 CB_S=cb["S"], CB_GD=cb.get("GD", 0), GD_ON=int(pl.gdbg is not None), T_H=cb["T_H"], T_K=cb["T_K"], T_V=cb["T_V"], T_PT=cb["T_PT"],
                 T_INB=cb["T_INB"], T_GN=cb["T_GN"], RB=lay.RB, T=lay.T, NQ=lay.NQ, HV=lay.HV, NG=lay.NG, TR=b.tr,
                 NWP=pl.nwp, NI=pl.ni, MP=pl.mp, INV_H=f32_bits(1.0 / 2048), EPS_BITS=f32_bits(1e-6),
                 K_SEM=pl.k_sem, V_SEM=pl.v_sem, DONE_SEM=pl.done_sem, SEM_P=pl.sem_p, SUB=int(getattr(pl, "sub", 0)), SIGF=int(getattr(pl, "sigf", 1)),
                 HW_A=cb["R"], HW_B=cb["R"], HW_OUT=cb["P"], B=lay.B, PCH=pl.pch)  # fmt: skip
        ct = (
            list(ttnn.TensorAccessorArgs(pl.ring).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(pl.state.t).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(pl.wt).get_compile_time_args())
        )
        a = [pl.ring.buffer_address(), pl.kland.buffer_address(), pl.vland.buffer_address(), pl.step.buffer_address()]

        def rt_br(chip, core):
            return [rank[core]] + a + [pl.k_out.targets[core], pl.v_out.targets[core], pl.state.t.buffer_address(),
                                  pl.wt.buffer_address()]  # fmt: skip

        def rt_nc(chip, core):
            return [rank[core]] + xy

        return [Call("gr", "br", "ple2_br", c, rt=rt_br, ct=ct), Call("gr", "nc", "ple2_nc", c, rt=rt_nc),
                Call("gr", "tr", "ple2_tr", c, rt=lambda chip, core: [rank[core]])]  # fmt: skip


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


def add_ple(b, table: PleTable, state, producer, cores, workers, stream, w: PleWeights, *, wdtype: str = "bf8",
            glue: str = "sfpu", ring_tiles: int | None = None, gate_debug: bool = False, chain: int = 0) -> Ple:  # fmt: skip
    """ids + lookup (cores) -> all-gather -> key / value projections -> glue -> r (stream) += PLE out.
    glue "sfpu" (default): on the compute engine of the r cores (workers unused; ple_sfpu.hpp); "dm": the integer
    fixed-point glue on the data movers of the 32 workers (ple.hpp ple_glue).
    ring_tiles: request a deeper weight ring (the builder's ("ring", wdtype) CB on the readers, shrunk to fit L1 at
    build): the readers stream key / value weights while the x path (ids, rows, all-gather) runs (default off).
    gate_debug (sfpu glue): keep the gate in an L1 tensor per r core (pl.gdbg, HV x 4 KB lockstep L1) for read_gate;
    off in the stack (tests/test_mk_ple.py turns it on for its gate check).
    chain (sfpu glue): 0 = the batch-uniform ring (step counter); 1..3 = per-row ring slots by position in the chain
    head's row (speculative verify rows, ple_sfpu.hpp C::PCH; a different ring layout: set_ring_pos)."""
    pl = Ple()
    pl.gate_debug = gate_debug
    pl.pch = int(chain)
    assert pl.pch == 0 or glue == "sfpu", "PLE chain mode: sfpu glue only"
    if ring_tiles:
        b.cb(("ring", wdtype), b.readers.cores, wdtype, ring_tiles)
    pl.glue = glue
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
    if glue == "sfpu":
        _add_glue_sfpu(b, pl, w, wdtype)
        return pl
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


def _flat(full: torch.Tensor, NG: int, T: int) -> torch.Tensor:
    """[rows, 8192] -> [NG, 4 T 32 rows] flat streams (core s: chunk j = b T + t: face h, row beta, 16 columns)"""
    rows = full.shape[0]
    return full.reshape(rows, 4, NG, T, 2, 16).permute(2, 1, 3, 4, 0, 5).reshape(NG, -1)


def _sharded_tiles(mesh, cores, st: torch.Tensor):
    """per-core flat streams [n, 1024 k] -> L1 height-sharded fp32 [32, 32]-tile tensor (k pages per core)"""
    mat = _stream_to_mat(st.contiguous())
    n = len(cores)
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*c), ttnn.CoreCoord(*c)) for c in cores])
    spec = ttnn.ShardSpec(grid, [mat.shape[0] // n, 32], ttnn.ShardOrientation.ROW_MAJOR)
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)
    return ttnn.from_torch(mat, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=mc,
                           mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip


def _key_perm(NG: int, T: int) -> torch.Tensor:
    """key projection column order (core-major): new tile s 4T + b T + t <- original tile b 64 + s T + t"""
    idx = []
    for s in range(NG):
        for b in range(4):
            for t in range(T):
                o = b * 64 + s * T + t
                idx += list(range(o * 32, o * 32 + 32))
    return torch.tensor(idx)


def _add_glue_sfpu(b, pl, w: PleWeights, wdtype: str):
    """key / value projections straight into the r cores' L1 (core s: key tiles b 64 + s T + t, value tiles s T + t),
    then the glue on their compute engine (ple_sfpu.hpp)"""
    stream = pl.stream
    lay = stream.lay
    cores = [tuple(c) for c in stream.cores]
    RB, T, NG, NQ, HV, tr = lay.RB, lay.T, lay.NG, lay.NQ, lay.HV, b.tr
    assert HV == 1 or tr == 32, "two glue halves need 32-row landing tiles"
    assert tr >= RB
    if "gr" not in b.roles:
        b.role("gr", cores)
        b.state.setdefault("dst_full_sync", set()).add("gr")
    pl.roles = ["gr"]
    NT = 4 * T
    pl.kland = b.l1_sharded(cores, [tr, NT * 32], "fp32", tile_rows=tr)
    pl.vland = b.l1_sharded(cores, [tr, T * 32], "fp32", tile_rows=tr)
    pl.k_out = OutL1(list(cores), pl.kland, "pl_k")
    pl.k_out.dests = [(s * NT, s * NT + NT, False) for s in range(NG)]
    pl.v_out = OutL1(list(cores), pl.vland, "pl_v")
    pl.v_out.dests = [(s * T, s * T + T, False) for s in range(NG)]
    wk = w.key_proj.float().T[:, _key_perm(NG, T)].contiguous()
    pl.key = b.add(Matvec("pl_key", wk, pl.xfeed, wdtype=wdtype, out_dtype="fp32", out=pl.k_out))
    pl.val = b.add(Matvec("pl_val", w.value_proj.float().T.contiguous(), pl.xfeed, wdtype=wdtype, out_dtype="fp32",
                          out=pl.v_out))  # fmt: skip
    pl.k_sem, pl.v_sem = b.sem("pl_k", cores), b.sem("pl_v", cores)
    # r final -> +1 on this core's DONE semaphore (the layer-1 attention GR read waits for it on every glue core)
    pl.done_key, pl.done_target = "ple_done", 1
    pl.done_sem = b.sem(pl.done_key, cores)
    pl.sem_p = b.sem("pl_p", cores)
    for c in cores:
        b.sem_add("pl_p", c, HV * NG)
    # weights: wkq, 1 + wc, w0..w3 per column, flat with RW = min(RB, 4) replicated rows, NWP pages each
    RW = min(RB, 4)
    pl.nwp = max(1, -(-NT * 32 * RW // 1024))
    ws = [(1 + w.norm_key.float()) * (1 + w.norm_query.float()), 1 + w.norm_conv.float()]
    ws += [w.conv.float()[:, i] for i in range(4)]
    st = torch.zeros(NG, 6, pl.nwp * 1024)
    for i, wv in enumerate(ws):
        f = _flat(wv.reshape(1, -1).expand(RW, -1), NG, T)
        st[:, i, : f.shape[1]] = f
    # wt_dram (validated on device at B 1 / 8 / 32 both ways, s13): DRAM fp32 tiles, interleaved: core s's 6 NWP
    # pages = tiles s 6 NWP .. (the BRISC reads them into the pool; no lockstep L1 tensor); else an L1 tensor
    # default: on at TR >= 8 (the B 8 stack's L1 fit needs the 48 KB; +4..7 µs), off below; QMK_PLE_WT_DRAM=0/1 forces
    ev = os.environ.get("QMK_PLE_WT_DRAM", "")
    pl.wt_dram = ev == "1" if ev in ("0", "1") else tr >= 8
    pl.wt = _sharded_tiles(b.mesh, cores, st.reshape(NG, -1)) if not pl.wt_dram else ttnn.from_torch(_stream_to_mat(st.reshape(NG, -1).contiguous()), dtype=ttnn.float32,
                            layout=ttnn.TILE_LAYOUT, device=b.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                            mesh_mapper=ttnn.ReplicateTensorToMesh(b.mesh))  # fmt: skip
    KC = max(1, RB // 4)
    NP = -(-4 * KC // 8)
    pl.mp = 4 * NP
    pl.ni = NG * pl.mp // 32
    assert NG * pl.mp % 32 == 0
    pl.gdbg = _sharded_tiles(b.mesh, cores, torch.zeros(NG, HV * 1024)) if pl.gate_debug else None
    pl.step = b.l1_sharded(cores, [1, 8], "u32")
    # conv ring: fp32 flat pages, row = slot NG + core (slot = step counter % 9)
    pl.ring = ttnn.from_torch(torch.zeros(9 * NG, HV * NQ * 1024), dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT,
                              device=b.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                              mesh_mapper=ttnn.ReplicateTensorToMesh(b.mesh))  # fmt: skip

    def cb(key, pages, alias=None):
        return b.cb(("ple", key), cores, "fp32", pages, tile_rows=32, fp32_dest=True, alias=alias)

    def token(key, n):
        return b.cb(("ple", key), cores, "u32", n, page_bytes=16)

    NR = HV * NQ
    # the pool (kernels: plg::Pool): taps 2 x 3, key NR, value HV, cv0 NR, message HV, inbox HV NI, gn 2 pages; one
    # region with the GR's gather buffer G (gr_stage: alias b.state["gr_g_alias"]): G is written only on the GR
    # leader, by the n gathers that follow the norm partial all-gather, i.e. after every core's PLE (the BRISC incs
    # DONE after its last pool read; the norm waits for DONE)
    pl.pool_pages = 6 + NR + HV + NR + HV + HV * pl.ni + 2 + (6 * pl.nwp if pl.wt_dram else 0)  # + the weights
    b.state["gr_g_alias"] = ("glue_scratch",)
    pl.cbs = dict(P=cb("P", pl.pool_pages, ("glue_scratch",)))
    sm = ("ple", "small")  # PA / TT / S live one after the other (one page)
    pl.cbs.update(PA=cb("PA", 1, sm), TT=cb("TT", 1, sm), S=cb("S", 1, sm))
    pl.cbs.update(T_H=token("T_H", 2), T_K=token("T_K", 1), T_V=token("T_V", 1), T_PT=token("T_PT", HV),
                  T_INB=token("T_INB", HV), T_GN=token("T_GN", 2), T_W=token("T_W", 1))  # fmt: skip
    for key, t in (("R", stream.r), ("MM", stream.mm), ("W", None if pl.wt_dram else pl.wt), ("GD", pl.gdbg)):
        if t is None:
            continue
        pl.cbs[key] = b.cb_tensor(("ple", key), cores, "fp32", tile_rows=32, fp32_dest=True)
        b.bind_cb(("ple", key), t)
    b.add(_Glue2(pl))


def set_ring(pl, rings: list, pos=None):
    """rings: per user [9, 8192] (ring_rows(conv_state, pos_u): slot = time % 9).
    glue "sfpu": the device ring is batch-uniform (slot = its step counter % 9, +1 per run): pos (int or per user,
    the position of each user's next token; required) rotates every user's ring onto counter 0, and the counter is
    reset to 0. A user admitted later needs its rows rotated onto the current counter (read_step).
    glue "dm": per-user slots = the state row's position % 9 (pos unused); int32 F24 bit patterns"""
    if pl.glue == "dm":
        host = torch.zeros(32 * 9, 8192, dtype=torch.float64)
        for u, r in enumerate(rings):
            host[u * 9 : u * 9 + 9] = r.double() * 2**24
        h = ttnn.from_torch(_i32_as_f32(host), dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT,
                            mesh_mapper=ttnn.ReplicateTensorToMesh(pl.state.mesh))  # fmt: skip
        ttnn.copy_host_to_device_tensor(h, pl.ring)
        return
    if pos is None:
        raise ValueError("set_ring: the sfpu glue needs pos (each user's next-token position)")
    lay = pl.stream.lay
    B = lay.B
    pos = [pos] * len(rings) if isinstance(pos, int) else list(pos)
    dev = torch.zeros(9, B, 8192)
    pch = getattr(pl, "pch", 0)
    for u, r in enumerate(rings):
        for k in range(9):
            if pch:
                # chain mode (ple_sfpu.hpp C::PCH): 18-slot ring per user, time t in slot t % 9 of row
                # u + (B / pch) * ((t % 18) // 9); rings[u] holds times pos - 9 .. pos - 1 (slot time % 9)
                t = pos[u] - 9 + k
                dev[t % 9, u + (B // pch) * ((t % 18) // 9)] = r[t % 9].float()
            else:
                dev[k, u] = r[(pos[u] + k) % 9].float()
    host = torch.cat([lay.to_flat(dev[k]) for k in range(9)])  # [9 NG, HV NQ 1024]: row = slot NG + core
    h = ttnn.from_torch(host.contiguous(), dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT,
                        mesh_mapper=ttnn.ReplicateTensorToMesh(pl.stream.mesh))  # fmt: skip
    ttnn.copy_host_to_device_tensor(h, pl.ring)
    st = ttnn.from_torch(torch.zeros(len(pl.stream.cores), 8, dtype=torch.int32), dtype=ttnn.uint32,
                         layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(pl.stream.mesh))  # fmt: skip
    ttnn.copy_host_to_device_tensor(st, pl.step)


def read_step(pl, chip: int = 0) -> int:
    """the sfpu glue's ring counter (slot of h[t - 9] for the next run)"""
    return int(ttnn.to_torch(ttnn.get_device_tensors(pl.step)[chip])[0, 0])


def read_kv(pl, B: int, chip: int):
    """key [B, 8192], value [B, 2048] as the glue received them"""
    if pl.glue == "sfpu":
        lay = pl.stream.lay
        NG, T = lay.NG, lay.T
        k = ttnn.to_torch(ttnn.get_device_tensors(pl.kland)[chip]).float()
        v = ttnn.to_torch(ttnn.get_device_tensors(pl.vland)[chip]).float()
        rows = k.shape[0] // NG
        kp = torch.cat([k[i * rows : i * rows + B] for i in range(NG)], 1)  # core-major (permuted) columns
        key = torch.zeros_like(kp)
        key[:, _key_perm(NG, T)] = kp
        val = torch.cat([v[i * rows : i * rows + B] for i in range(NG)], 1)
        return key, val
    nw = len(pl.workers)
    k = ttnn.to_torch(ttnn.get_device_tensors(pl.kbuf)[chip]).float()
    v = ttnn.to_torch(ttnn.get_device_tensors(pl.vbuf)[chip]).float()
    rows = k.shape[0] // nw
    key = torch.cat([k[i * rows : i * rows + B] for i in range(nw)], 1)
    val = torch.cat([v[i * rows : i * rows + B] for i in range(nw // 4)], 1)
    return key, val


def _plane(st: torch.Tensor, p: int, lane: int) -> float:
    """DST plane p, lane of a [32, 32] page given as its flat stream (gr_sfpu.hpp)"""
    f, pp = p // 8, p % 8
    row, col = (pp // 2) * 4 + lane // 8, 2 * (lane % 8) + pp % 2
    return float(st[256 * f + 16 * row + col])


def read_gate(pl, B: int, chip: int, core: int = 0) -> torch.Tensor:
    """gate [B, 4] (the signed-sqrt gate)"""
    if pl.glue == "sfpu":
        assert pl.gdbg is not None, "read_gate needs add_ple(..., gate_debug=True)"
        lay = pl.stream.lay
        RB, HV = lay.RB, lay.HV
        KC = max(1, RB // 4)
        d = _mat_to_stream(ttnn.to_torch(ttnn.get_device_tensors(pl.gdbg)[chip]).float()).reshape(-1, HV, 1024)[core]
        out = torch.zeros(B, 4)
        for u in range(B):
            hv, beta = u // RB, u % RB
            for bb in range(4):
                v = bb * KC + (beta // 4 if RB >= 4 else 0)
                g = beta % 4 if RB >= 4 else beta % RB
                out[u, bb] = _plane(d[hv], v, 8 * g)
        return out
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
