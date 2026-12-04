# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Prefill routed experts on the decode expert bank layout (kernels/prefill/pf_xp*.cpp, layout: tt/mk/experts.py ks 2).

PfExperts(mesh, wt).run(xg, plan) -> Y [1, 1, Rp, 2048] fp32 (per chip: this chip's 128-column intermediate slice of
every expert), xg = the rows sorted by expert (tt/prefill.expert_plan; each expert's rows padded to 32). wt is the
decode Experts stage's weight tensor (one copy of the experts in DRAM) or, standalone, bank_tensor(mesh, gus, dns).
Work: each expert's row tiles split into items of <= MB row tiles, items assigned to cores longest-first (each item
reads its expert's 768 weight tiles once)."""

from __future__ import annotations

import heapq
import os
import types

import torch

import ttnn

KDIR = os.path.join("models", "autoports", "qwen_qwen4_35b_a3b", "kernels", "prefill")
H = 2048
MAX_ITEMS = 96  # work items per core per call (runtime args 4 + 3 x 96 words)
WDT = {"bf8": (ttnn.bfloat8_b, 1088), "bf16": (ttnn.bfloat16, 2048)}
FIDS = {"lofi": ttnn.MathFidelity.LoFi, "hifi2": ttnn.MathFidelity.HiFi2, "hifi3": ttnn.MathFidelity.HiFi3,
        "hifi4": ttnn.MathFidelity.HiFi4}  # fmt: skip


def bank_tensor(mesh, gus, dns, wdtype="bf8"):
    """per-chip [256, 2048, 256] gate|up and [256, 128, 2048] down -> the decode Experts layout (bf8, DRAM
    width-sharded over 8 banks, expert e at slot e), exactly as tt/mk/experts.Experts._weights builds it"""
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.experts import Experts

    lay = [Experts._bank_layout(types.SimpleNamespace(ks=2), gu.float(), dn.float()) for gu, dn in zip(gus, dns)]
    host = ttnn.from_torch(torch.stack(lay), dtype=WDT[wdtype][0], layout=ttnn.TILE_LAYOUT,
                           mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0))  # fmt: skip
    rows = lay[0].shape[0]
    spec = ttnn.ShardSpec(ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 0))]),
                          [rows, 32], ttnn.ShardOrientation.ROW_MAJOR)  # fmt: skip
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM, spec)
    return ttnn.to_device(host, mesh, memory_config=mc)


class PfExperts:
    def __init__(self, mesh, wt, *, slot=None, mb: int = 8, fid: str = "hifi4", wdtype: str = "bf8"):
        self.mesh, self.wt, self.mb, self.fid = mesh, wt, mb, fid
        self.wfmt, self.wtb = WDT[wdtype]
        self.slot = slot or (lambda e: e)
        g = mesh.compute_with_storage_grid_size()
        self.cores = [ttnn.CoreCoord(x, y) for y in range(int(g.y)) for x in range(int(g.x))]
        self.crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(int(g.x) - 1, int(g.y) - 1))])
        self.last_items = None

    def items(self, plan):
        """plan [(e, row0, rows_padded, n)] -> per core [(slot, rt0, mb)] (balanced, longest first)"""
        its = []
        for e, r0, nr, _ in plan:
            nt = nr // 32
            nb = -(-nt // self.mb)
            base, extra = divmod(nt, nb)
            rt = r0 // 32
            for i in range(nb):
                m = base + (i < extra)
                its.append((self.slot(e), rt, m))
                rt += m
        # cost: weight read (~3 row tiles of compute-equivalent) + mb
        its.sort(key=lambda t: -t[2])
        heap = [(0.0, i) for i in range(len(self.cores))]
        per = [[] for _ in self.cores]
        for it in its:
            c, i = heapq.heappop(heap)
            per[i].append(it)
            heapq.heappush(heap, (c + 3.0 + it[2], i))
        return per

    def run(self, xg, plan, y=None, wt=None):
        wt = wt if wt is not None else self.wt
        npad = xg.shape[-2]
        if y is None:
            y = ttnn.empty([1, 1, npad, H], ttnn.float32, ttnn.TILE_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG)
        per = self.items(plan)
        self.last_items = per
        base = [xg.buffer_address(), wt.buffer_address(), y.buffer_address()]
        rt = ttnn.RuntimeArgs()
        if max(len(p) for p in per) > MAX_ITEMS:
            raise ValueError(f"pf_xp: {max(len(p) for p in per)} items on a core > {MAX_ITEMS} (raise mb)")
        for c, its in zip(self.cores, per):
            # fixed arg count (the program cache keys on it): pad to MAX_ITEMS items
            rt[c.x][c.y] = base + [len(its)] + [v for it in its for v in it] + [0] * (3 * (MAX_ITEMS - len(its)))
        MB = self.mb

        def cb(idx, fmt, page, n):
            return ttnn.CBDescriptor(total_size=n * page, core_ranges=self.crs, format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=idx, data_format=fmt, page_size=page)])  # fmt: skip

        cbs = [cb(0, ttnn.bfloat16, 2048, 2 * MB * 8), cb(1, self.wfmt, self.wtb, 128), cb(2, ttnn.float32, 4096, MB * 8),
               cb(3, ttnn.bfloat16, 2048, MB * 4), cb(4, self.wfmt, self.wtb, 32), cb(5, ttnn.float32, 4096, 8)]  # fmt: skip
        defs = [("PFXP_MB", str(MB)), ("PFXP_WTB", str(self.wtb))]
        kd = lambda src, cfg, extra=(): ttnn.KernelDescriptor(  # noqa: E731
            kernel_source=os.path.join(KDIR, src), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.crs, compile_time_args=[], runtime_args=rt, defines=defs + list(extra), config=cfg)  # fmt: skip
        dm = lambda p, noc: ttnn.DataMovementConfigDescriptor(processor=p, noc=noc)  # noqa: E731
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=FIDS[self.fid], math_approx_mode=False, fp32_dest_acc_en=True)
        modes = [ttnn.UnpackToDestMode.Default] * 64
        modes[2] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc.unpack_to_dest_mode = ttnn._ttnn.program_descriptor.VectorUnpackToDestMode(modes)
        prog = ttnn.ProgramDescriptor(
            kernels=[
                kd("pf_xp_dm.cpp", dm(ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.RISCV_0_default), [("PFXP_READER", "1")]),
                kd("pf_xp_dm.cpp", dm(ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.RISCV_1_default)),
                kd("pf_xp_compute.cpp", cc),
            ],
            semaphores=[],
            cbs=cbs,
        )  # fmt: skip
        ttnn.generic_op([xg, wt, y], prog)
        return y
