# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""M4b: the next verify's rows built on device from the unread verify (kernels/stages/chain_build.hpp, modes A / B).

ChainDev(stack, mtp_fuse, sel_t, K) owns the per-stack tensors (snapshot, token list, the chain index base) and the
two programs; tok_t feeds the input embedding (DecodeStack.set_input on device: ChainDev.embed)."""

from __future__ import annotations

import torch

import ttnn

from .builder import Call, MkBuilder, Stage
from .far_stage import DEFAULT_LANES
from .layer import PRODUCER, LayerHandle, dense_marks, free_cores, use_l1_pool

ROW_B = 64  # head_stage.STATE_WORDS * 4


class ChainBuild(Stage):
    """one BRISC (kernels/stages/chain_build.hpp); mode 0 = A (acceptance, MTP pass-2 rows), 1 = B (next rows)"""

    headers = ("stages/chain_build.hpp",)

    def __init__(self, core, mode: int, CH: int, NV: int, GB: int, dec, mdec, sel, snap, tok, isc, scb, nsc: int):
        self.name, self.core, self.mode, self.CH, self.NV = f"chain_build{mode}", tuple(core), int(mode), CH, NV
        self.GB = int(GB)
        self.ts = [dec, mdec, sel, snap, tok, isc, scb]
        self.nsc = int(nsc)

    def setup(self, b):
        b.role("chain", [self.core])
        self.scr = b.cb("chain_scr", [self.core], "u32", 1, page_bytes=3 * 32 * ROW_B + 256 + 4 * self.nsc + 128)

    def tensors(self):
        return list(self.ts)

    def calls(self, b):
        args = [t.buffer_address() for t in self.ts]
        ct = []
        for t in self.ts:
            ct += list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        c = dict(B=b.batch, CH=self.CH, GB=self.GB, NV=self.NV, ROW_B=ROW_B, MODE=self.mode, NSC=self.nsc, SCR=self.scr)
        return [Call("chain", "br", "chain_build", c, rt=lambda chip, core: list(args), ct=ct)]


def build_chain_program(mesh, B: int, mode: int, CH: int, NV: int, GB: int, tensors: list, nsc: int, *, tiny=True,
                        l1_extra=None):  # fmt: skip
    h = LayerHandle()
    b = MkBuilder(mesh, batch=B, probe=False, tiny=tiny)
    use_l1_pool(b, None, l1_extra)
    lanes = [tuple(x) for x in DEFAULT_LANES]
    core = free_cores(b, [PRODUCER] + lanes)[-1]
    b.add(ChainBuild(core, mode, CH, NV, GB, *tensors, nsc))
    h.b = b
    h.mark_slot = dense_marks(b)
    h.prog = b.build()
    return h


class ChainDev:
    """per chain stack: A / B programs + their tensors. dec: the target DecodeState tensor; mdec: the MTP head's;
    sel_t: the GDN slot selector [1, 32] int32; F: the stack's MtpFuseDev (isc_chain = the chained fusion's index)"""

    def __init__(self, mesh, ds, F, dec_t, mdec_t, sel_t, K: int, emb_t, GB: int):
        self.mesh, self.ds, self.F, self.K, self.CH = mesh, ds, F, int(K), int(K) + 1
        B = ds.B
        rep = ttnn.ReplicateTensorToMesh(mesh)

        def up(v, dt=ttnn.uint32):
            return ttnn.from_torch(v, dtype=dt, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                                   memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)  # fmt: skip

        self.snap = up(torch.zeros(32, ROW_B // 4, dtype=torch.int32))
        self.tok = up(torch.zeros(1, 32, dtype=torch.int32))
        self.scb = up(F.sc_host.to(torch.int32).reshape(1, -1))
        self.nsc = int(F.sc_host.numel())
        self.emb_t = emb_t
        ts = [dec_t, mdec_t, sel_t, self.snap, self.tok, F.isc_chain, self.scb]
        ex = lambda: ds.l1_tensors() + ds._pool_tensors()
        self.hA = build_chain_program(mesh, B, 0, self.CH, self.K, GB, ts, self.nsc, l1_extra=ex)
        self.hB = build_chain_program(mesh, B, 1, self.CH, self.K, GB, ts, self.nsc, l1_extra=ex)
        # the stack's L1 tensors (l1_extra) only place the CB region at build time; the builder also lists them in the
        # program's io, but a park / restore_l1 of the stack replaces those tensor objects (the stale ones are freed:
        # "Input Tensor is not allocated" at the chain_pre capture, chain_f3a 18:54Z). The kernel uses only ts
        keep = {id(t) for t in ts}
        for h in (self.hA, self.hB):
            h.prog.io = [t for t in h.prog.io if id(t) in keep]
        self.B = B

    def run_a(self):
        self.hA.prog.run()

    def run_b(self):
        self.hB.prog.run()

    def embed(self):
        """the stream r <- embed[tok] over the 4 branches (DecodeStack.set_input from the device token list)"""
        F = self.F
        idx = ttnn.slice(self.tok, [0, 0], [1, self.B])
        e0 = ttnn.embedding(idx, self.emb_t, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        e = ttnn.reshape(e0, (1, 1, self.B, -1))
        x = ttnn.typecast(e, ttnn.float32)
        r = ttnn.concat([x, x, x, x], dim=-1)
        F.write(r)
        for t in (idx, e0, x, r):
            F._free(t)

    def read_snap(self, chip: int = 0) -> torch.Tensor:
        return ttnn.to_torch(ttnn.get_device_tensors(self.snap)[chip]).to(torch.int64) & 0xFFFFFFFF
