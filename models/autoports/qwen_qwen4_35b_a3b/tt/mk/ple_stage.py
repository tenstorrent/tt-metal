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
from .head_stage import placement_weights
from .matvec import Matvec, OutDram, XFeed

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


class Ple:
    """handle of the PLE stages in one program (built by add_ple)"""


def kv_weights(key_proj: torch.Tensor, value_proj: torch.Tensor) -> torch.Tensor:
    """HF key_proj [8192, 2048], value_proj [2048, 2048] -> W [2048, 10240] (key columns then value columns)"""
    return torch.cat([key_proj.float().T, value_proj.float().T], 1).contiguous()


def add_ple(
    b, table: PleTable, state, producer, cores, key_proj, value_proj, *, wdtype: str = "bf8", kv_out=None
) -> Ple:
    """ids + lookup -> all-gather -> key|value projection (output: kv_out, default a DRAM [TR, 10240] fp32 tensor)"""
    pl = Ple()
    pl.table, pl.state, pl.producer = table, state, tuple(producer)
    pl.cores = [tuple(c) for c in cores]
    tr = b.tr
    b.role("pl", pl.cores)
    pl.scr = b.cb("pl_scr", pl.cores, "u32", 1, page_bytes=4096)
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
    pl.kv = b.add(Matvec("pl_kv", kv_weights(key_proj, value_proj), pl.xfeed, wdtype=wdtype, out_dtype="fp32",
                         out=kv_out if kv_out is not None else OutDram()))  # fmt: skip
    return pl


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
