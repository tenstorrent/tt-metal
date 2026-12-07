# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Prefill routed experts on the decode expert bank layout (kernels/prefill/pf_xp*.cpp, layout: tt/mk/experts.py ks 2).

PfExperts(mesh, wt).run(xg, plan) -> Y [1, 1, Rp, 2048] fp32 (per chip: this chip's 128-column intermediate slice of
every expert), xg = the rows sorted by expert (tt/prefill.expert_plan; each expert's rows padded to 32). wt is the
decode Experts stage's weight tensor (one copy of the experts in DRAM) or, standalone, bank_tensor(mesh, gus, dns).
Work: each expert's row tiles split into items of <= MB row tiles, items assigned to cores longest-first (each item
reads its expert's 768 weight tiles once)."""

from __future__ import annotations

import functools
import heapq
import os
import types

import torch

import ttnn
from models.autoports.qwen_qwen4_35b_a3b.tt import pf_desc
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.ksrc import MODEL_DIR
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.ksrc import inline_source as _inline_source  # noqa: E402

inline_source = functools.lru_cache(maxsize=None)(_inline_source)  # once per process (~0.1 ms per kernel per call)

KDIR = os.path.join(MODEL_DIR, "kernels", "prefill")  # sources inlined: snapshot-safe
H = 2048
MAX_ITEMS = 96  # work items per core per call (runtime args 5 + 3 x 96 words)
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
    IW = (1 + 3 * MAX_ITEMS + 15) // 16 * 16  # item-table words per core (items_dram)

    def __init__(self, mesh, wt, *, slot=None, mb: int = 12, fid: str = "hifi4", wdtype: str = "bf8",items_dram: bool = False, split: bool = False, wact: bool = False, gu_stream: bool = False):  # fmt: skip
        """items_dram: the per-core item lists come from a DRAM table (fixed runtime args: traceable). split (xrm + rm
        only): RISC0 reads only the weights (GU, D, row weights; prefetched as the CBs free), RISC1 the x rows and
        the output rows (PFXP_SPLIT). wact (with split): the routing weight scales the activation rows before D (D in
        8-tile groups, 512-B output row segments; PFXP_WACT). gu_stream: GU pushed per K chunk and D per bank, so the
        math overlaps the weight reads (PFXP_GU_STREAM, bitwise equal)"""
        self.mesh, self.wt, self.mb, self.fid = mesh, wt, mb, fid
        self.split, self.wact, self.gu_stream = split, wact, gu_stream
        self.items_dram = items_dram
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

    def item_table(self, per):
        """per-core item lists -> host int32 [ncores, IW]: [n, (slot, rt0, mb) ...]"""
        t = torch.zeros(len(self.cores), self.IW, dtype=torch.int32)
        for i, its in enumerate(per):
            t[i, 0] = len(its)
            if its:
                t[i, 1 : 1 + 3 * len(its)] = torch.tensor([v for it in its for v in it], dtype=torch.int32)
        return t

    def items_buffer(self):
        """a persistent item-table tensor (write it with run(..., items=buf): copied in place)"""
        return ttnn.from_torch(torch.zeros(len(self.cores), self.IW, dtype=torch.int32), dtype=ttnn.uint32,
                               layout=ttnn.ROW_MAJOR_LAYOUT, device=self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                               mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh))  # fmt: skip

    def write_items(self, plan, items):
        """host side of a traced call: the plan's item table copied into the persistent tensor `items`"""
        per = self.items(plan)
        if max(len(p) for p in per) > MAX_ITEMS:
            raise ValueError(f"pf_xp: {max(len(p) for p in per)} items on a core > {MAX_ITEMS} (raise mb)")
        self.last_items = per
        h = ttnn.from_torch(self.item_table(per), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh))  # fmt: skip
        ttnn.copy_host_to_device_tensor(h, items)

    def run(self, xg, plan, y=None, wt=None, dst=None, rm=False, items=None, xrm=False):
        """dst: None -> y [Rp, 2048] in sorted-row order; else a uint32 ROW_MAJOR table of destination rows (pages of
        32 words; rm: 64 words = rows + routing-weight bits): y = the token-major slabs [8 Sp + 32, 2048] (scatter
        writer; fp32 TILE, or rm: weighted bf16 ROW_MAJOR)"""
        wt = wt if wt is not None else self.wt
        assert not xrm or rm, "xrm (row-major x read in the kernel) needs the rm output path"
        npad = xg.shape[-2]
        if y is None:
            assert dst is None
            y = ttnn.empty([1, 1, npad, H], ttnn.float32, ttnn.TILE_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG)
        if self.items_dram:
            if plan is not None:  # eager: write the table now (traced: write_items before the replay, plan None)
                if items is None:
                    items = self.items_buffer()
                self.write_items(plan, items)
            per = None
        else:
            per = self.items(plan)
            self.last_items = per
        if not self.items_dram and max(len(p) for p in per) > MAX_ITEMS:
            raise ValueError(f"pf_xp: {max(len(p) for p in per)} items on a core > {MAX_ITEMS} (raise mb)")

        # the descriptor is a function of (instance, shapes, buffer addresses, flags, item lists): QWEN4_PF_DESC_CACHE
        def build():
            base = [
                xg.buffer_address(),
                wt.buffer_address(),
                y.buffer_address(),
                dst.buffer_address() if dst is not None else 0,
            ]
            rt = ttnn.RuntimeArgs()
            if self.items_dram:
                for i, c in enumerate(self.cores):
                    rt[c.x][c.y] = base + [items.buffer_address(), i]
            else:
                for c, its in zip(self.cores, per):
                    # fixed arg count (the program cache keys on it): pad to MAX_ITEMS items
                    rt[c.x][c.y] = (
                        base + [len(its)] + [v for it in its for v in it] + [0] * (3 * (MAX_ITEMS - len(its)))
                    )
            MB = self.mb

            def cb(idx, fmt, page, n):
                return ttnn.CBDescriptor(total_size=n * page, core_ranges=self.crs, format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=idx, data_format=fmt, page_size=page)])  # fmt: skip

            if self.wtb != 1088:
                raise ValueError("pf_xp: the L1-resident expert block (GU 512 + D 256 tiles) fits L1 only in bf8")
            assert not rm or dst is not None
            cbs = [cb(0, ttnn.bfloat16, 2048, 64), cb(1, self.wfmt, self.wtb, 512), cb(3, ttnn.bfloat16, 2048, MB * 4),
                   cb(4, self.wfmt, self.wtb, 256), cb(6, ttnn.uint32, 256, 1)]  # fmt: skip
            if self.items_dram:
                cbs += [cb(2, ttnn.uint32, self.IW * 4, 1), cb(8, ttnn.uint32, self.IW * 4, 1)]
            if xrm:  # row-major x chunks (32 rows x 16 tiles) + the reader's token-index scratch
                cbs += [cb(9, ttnn.bfloat16, 2048, 32), cb(10, ttnn.uint32, 128, 1)]
            if rm:
                wact = self.split and xrm and self.wact  # 8-tile output groups, double-buffered
                cbs += [cb(5, ttnn.bfloat16, 2048, 16 if wact else 8), cb(7, ttnn.float32, 4096, MB)]
            else:
                cbs += [cb(5, ttnn.float32, 4096, 16)]
            defs = (
                [("PFXP_MB", str(MB)), ("PFXP_WTB", str(self.wtb))]
                + ([("PFXP_SCATTER", "1")] if dst is not None else [])
                + ([("PFXP_RMOUT", "1")] if rm else [])
                + [(d, "1") for d in os.environ.get("PFXP_PROBE", "").split(",") if d]  # timing probes (tests only)
                + ([("PFXP_XRM", "1")] if xrm else [])
                + ([("PFXP_SPLIT", "1")] if (self.split and xrm) else [])
                + ([("PFXP_WACT", "1")] if (self.split and xrm and self.wact) else [])
                + ([("PFXP_ITEMS_DRAM", "1"), ("PFXP_IW", str(self.IW))] if self.items_dram else [])
                + ([("PFXP_GU_STREAM", "1")] if self.gu_stream else [])
            )
            kd = lambda src, cfg, extra=(): ttnn.KernelDescriptor(  # noqa: E731
                kernel_source=inline_source(os.path.join(KDIR, src)), source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                core_ranges=self.crs, compile_time_args=[], runtime_args=rt, defines=defs + list(extra), config=cfg)  # fmt: skip
            dm = lambda p, noc: ttnn.DataMovementConfigDescriptor(processor=p, noc=noc)
            cc = ttnn.ComputeConfigDescriptor(math_fidelity=FIDS[self.fid], math_approx_mode=False, fp32_dest_acc_en=True,
                                              dst_full_sync_en=True)  # fmt: skip
            if rm:
                modes = [ttnn.UnpackToDestMode.Default] * 64
                modes[7] = ttnn.UnpackToDestMode.UnpackToDestFp32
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
            return prog

        prog = pf_desc.get(
            (
                "pfxp",
                id(self),
                npad,
                xg.buffer_address(),
                wt.buffer_address(),
                y.buffer_address(),
                dst.buffer_address() if dst is not None else 0,
                items.buffer_address() if self.items_dram else tuple(tuple(v for it in p for v in it) for p in per),
                bool(rm),
                bool(xrm),
                os.environ.get("PFXP_PROBE", ""),
            ),
            build,
        )
        ttnn.generic_op([xg, wt] + ([dst] if dst is not None else []) + ([items] if self.items_dram else []) + [y],
                        prog)  # fmt: skip
        return y


class PfCombine:
    """out [1, 1, Sp, 2048] fp32 = ysh + sum_k w_k * slab_k (kernels/prefill/pf_comb*): ys = the token-major slabs of
    PfExperts.run(dst=...), wt = fp32 ROW_MAJOR [8 Sp / 32, 32] (k-major: w[t, k] at k Sp + t)"""

    CG = 32  # column tiles per unit (the unit's 8 weight tiles are built once)

    def __init__(self, mesh):
        self.mesh = mesh
        g = mesh.compute_with_storage_grid_size()
        self.cores = [ttnn.CoreCoord(x, y) for y in range(int(g.y)) for x in range(int(g.x))]
        self.crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(int(g.x) - 1, int(g.y) - 1))])

    def run(self, ys, wt, ysh, out=None):
        Sp = ysh.shape[-2]
        if out is None:
            out = ttnn.empty([1, 1, Sp, H], ttnn.float32, ttnn.TILE_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG)

        def build():
            nu = (Sp // 32) * (64 // self.CG)
            nc = len(self.cores)
            rt = ttnn.RuntimeArgs()
            base = [ys.buffer_address(), wt.buffer_address(), ysh.buffer_address(), out.buffer_address(), Sp // 32]
            for i, c in enumerate(self.cores):
                u0, u1 = i * nu // nc, (i + 1) * nu // nc
                rt[c.x][c.y] = base + [u0, u1 - u0]

            def cb(idx, n):
                return ttnn.CBDescriptor(total_size=n * 4096, core_ranges=self.crs, format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=idx, data_format=ttnn.float32, page_size=4096)])  # fmt: skip

            kd = lambda src, cfg, defs=(): ttnn.KernelDescriptor(  # noqa: E731
                kernel_source=inline_source(os.path.join(KDIR, src)), source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                core_ranges=self.crs, compile_time_args=[], runtime_args=rt, defines=list(defs) + [("PFC_CG", str(self.CG))], config=cfg)  # fmt: skip
            dm = lambda p, noc: ttnn.DataMovementConfigDescriptor(processor=p, noc=noc)
            cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                                              fp32_dest_acc_en=True)  # fmt: skip
            modes = [ttnn.UnpackToDestMode.Default] * 64
            modes[0] = modes[1] = ttnn.UnpackToDestMode.UnpackToDestFp32
            cc.unpack_to_dest_mode = ttnn._ttnn.program_descriptor.VectorUnpackToDestMode(modes)
            prog = ttnn.ProgramDescriptor(
                kernels=[
                    kd("pf_comb_dm.cpp", dm(ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.RISCV_0_default), [("PFC_READER", "1")]),
                    kd("pf_comb_dm.cpp", dm(ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.RISCV_1_default)),
                    kd("pf_comb_compute.cpp", cc),
                ],
                semaphores=[],
                cbs=[cb(0, 8), cb(1, 18), cb(2, 4)],
            )  # fmt: skip
            return prog

        prog = pf_desc.get(
            (
                "pfcomb",
                id(self),
                Sp,
                ys.buffer_address(),
                wt.buffer_address(),
                ysh.buffer_address(),
                out.buffer_address(),
            ),
            build,
        )
        ttnn.generic_op([ys, wt, ysh, out], prog)
        return out


def scatter_tables(ids, wts, S, Sp):
    """routes of S real tokens (padded tokens [S, Sp) get experts 0..7 with weight 0, so every slab row is written)
    -> (ids_full [Sp, 8], plan, idx, dst [npad] int64 slab row per sorted row, wk [8 Sp / 32, 32] fp32 k-major)"""
    from models.autoports.qwen_qwen4_35b_a3b.tt.prefill import expert_plan

    idf = torch.cat([ids.long(), torch.arange(8).repeat(Sp - S, 1)]) if Sp > S else ids.long()
    wf = torch.cat([wts.float(), torch.zeros(Sp - S, 8)]) if Sp > S else wts.float()
    plan, idx, pos = expert_plan(idf, Sp, Sp)
    npad = idx.numel()
    dst = 8 * Sp + (torch.arange(npad) % 32)  # padded sorted rows -> the spare tile row
    k = torch.arange(8).repeat(Sp, 1)
    t = torch.arange(Sp)[:, None].expand(Sp, 8)
    dst[pos.reshape(-1)] = (k * Sp + t).reshape(-1)
    wsr = torch.zeros(npad)
    wsr[pos.reshape(-1)] = wf.reshape(-1)
    return idf, plan, idx, dst, wf.t().contiguous().reshape(8 * Sp // 32, 32), wsr


class PfCombineRM:
    """out [1, 1, Sp, 2048] fp32 = ysh + sum_k slab_k (kernels/prefill/pf_combr*): ys = the weighted bf16 ROW_MAJOR
    token-major slabs of PfExperts.run(dst=..., rm=True)"""

    CG = 16

    def __init__(self, mesh):
        self.mesh = mesh
        g = mesh.compute_with_storage_grid_size()
        self.cores = [ttnn.CoreCoord(x, y) for y in range(int(g.y)) for x in range(int(g.x))]
        self.crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(int(g.x) - 1, int(g.y) - 1))])

    def run(self, ys, ysh, out=None, gate=False):
        """gate: ysh is the shared expert's gate [Sp, 32] fp32 (column 0) and ys has the shared expert's 9th slab"""
        Sp = ysh.shape[-2]
        if out is None:
            out = ttnn.empty([1, 1, Sp, H], ttnn.float32, ttnn.TILE_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG)

        def build():
            nu = (Sp // 32) * (64 // self.CG)
            nc = len(self.cores)
            rt = ttnn.RuntimeArgs()
            base = [ys.buffer_address(), ysh.buffer_address(), out.buffer_address(), Sp // 32]
            for i, c in enumerate(self.cores):
                u0, u1 = i * nu // nc, (i + 1) * nu // nc
                rt[c.x][c.y] = base + [u0, u1 - u0]

            def cb(idx, fmt, page, n):
                return ttnn.CBDescriptor(total_size=n * page, core_ranges=self.crs, format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=idx, data_format=fmt, page_size=page)])  # fmt: skip

            defs = [("PFC_CG", str(self.CG))] + ([("PFC_SHG", "1")] if gate else [])
            K = 9 if gate else 8
            kd = lambda src, cfg, extra=(): ttnn.KernelDescriptor(  # noqa: E731
                kernel_source=inline_source(os.path.join(KDIR, src)),
                source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE, core_ranges=self.crs, compile_time_args=[],
                runtime_args=rt, defines=defs + list(extra), config=cfg)  # fmt: skip
            dm = lambda p, noc: ttnn.DataMovementConfigDescriptor(processor=p, noc=noc)
            cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                                              fp32_dest_acc_en=True, dst_full_sync_en=True)  # fmt: skip
            modes = [ttnn.UnpackToDestMode.Default] * 64
            modes[2] = ttnn.UnpackToDestMode.UnpackToDestFp32
            cc.unpack_to_dest_mode = ttnn._ttnn.program_descriptor.VectorUnpackToDestMode(modes)
            CG = self.CG
            prog = ttnn.ProgramDescriptor(
                kernels=[
                    kd("pf_combr_dm.cpp", dm(ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.RISCV_0_default), [("PFC_READER", "1")]),
                    kd("pf_combr_dm.cpp", dm(ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.RISCV_1_default)),
                    kd("pf_combr_compute.cpp", cc),
                ],
                semaphores=[],
                cbs=[cb(0, ttnn.bfloat16, 2048, 2 * CG), cb(1, ttnn.bfloat16, 2048, K * CG), cb(2, ttnn.float32, 4096, 2),
                     cb(3, ttnn.float32, 4096, 2)],
            )  # fmt: skip
            return prog

        prog = pf_desc.get(
            ("pfcombr", id(self), Sp, bool(gate), ys.buffer_address(), ysh.buffer_address(), out.buffer_address()),
            build,
        )
        ttnn.generic_op([ys, ysh, out], prog)
        return out


def rm_table(dst, wf_sorted, idx=None):
    """destination rows [npad] + routing weight per sorted row [npad] (+ idx: token per sorted row, PFXP_XRM) -> uint32
    [npad / 32, 64 or 96] (PFXP_RMOUT table)"""
    npad = dst.numel()
    t = torch.zeros(npad // 32, 64 if idx is None else 96, dtype=torch.int32)
    t[:, :32] = dst.reshape(-1, 32).to(torch.int32)
    t[:, 32:64] = wf_sorted.float().contiguous().view(torch.int32).reshape(-1, 32)
    if idx is not None:
        t[:, 64:] = idx.reshape(-1, 32).to(torch.int32)
    return t


def xp_tables(ids, wts, S, Sp, shared=False):
    """scatter_tables + rm_table(dst, wsr, idx) in one vectorized pass (host ~0.4 ms at 8K tokens vs ~2 ms; same plan
    and table bytes): routes of S real tokens (padded tokens [S, Sp) get experts 0..7 with weight 0) -> (plan [(e,
    row0, rows_padded, n)], int32 table [npad / 32, 96] = destination rows | routing weight bits | token per sorted
    row). shared: the shared expert as slot 256 over all Sp tokens after the routed rows (weight 1, 9th slab rows
    8 Sp + t; the spare rows move to 9 Sp ..: slabs [9 Sp + 32, 2048])"""
    NE, K = 256, 8
    idf = torch.cat([ids.long(), torch.arange(K).repeat(Sp - S, 1)]) if Sp > S else ids.long()
    wf = torch.cat([wts.float(), torch.zeros(Sp - S, K)]) if Sp > S else wts.float()
    e = idf.reshape(-1)
    order = torch.sort(e.to(torch.int16), stable=True).indices  # pairs t K + k by expert, token order kept
    counts = torch.bincount(e, minlength=NE)
    padded = (counts + 31) // 32 * 32
    row0 = torch.cumsum(padded, 0) - padded
    first = torch.cumsum(counts, 0) - counts
    es = e[order]
    rows = row0[es] + torch.arange(order.numel()) - first[es]
    nr = int(padded.sum())
    npad = nr + (Sp if shared else 0)
    tab = torch.zeros(npad, 3, dtype=torch.int32)
    tab[:, 0] = (K + shared) * Sp + (torch.arange(npad) % 32)  # padded sorted rows -> the spare tile row
    tok = order // K
    tab[rows, 0] = ((order % K) * Sp + tok).to(torch.int32)
    tab[rows, 1] = wf.reshape(-1)[order].view(torch.int32)
    tab[rows, 2] = tok.to(torch.int32)
    cl, rl, pl = counts.tolist(), row0.tolist(), padded.tolist()
    plan = [(ex, rl[ex], pl[ex], cl[ex]) for ex in range(NE) if cl[ex]]
    if shared:
        t = torch.arange(Sp)
        tab[nr:, 0] = (K * Sp + t).to(torch.int32)
        tab[nr:, 1] = torch.ones(Sp).view(torch.int32)
        tab[nr:, 2] = t.to(torch.int32)
        plan.append((NE, nr, Sp, Sp))
    return plan, tab.reshape(npad // 32, 32, 3).permute(0, 2, 1).reshape(npad // 32, 96).contiguous()


class PfPlan:
    """the experts kernel's sorted-row table (PFXP_XRM layout) and item table (PFXP_ITEMS_DRAM) built on device from
    the all-gathered top-8 ids (kernels/prefill/pf_plan_dm.cpp): bit-identical to xp_tables + PfExperts.items /
    item_table (host mock check: same bytes). ids: TILE [1, 1, Sp, 8] uint32 or uint16 (every chip all tokens), w:
    fp32 ROW_MAJOR [8, Sp] (w[k, t] = token t's k-th routing weight, 0 past S)."""

    NC = 64  # plan cores (a power of two)

    def __init__(self, mesh, xpk: PfExperts):
        self.mesh, self.xpk = mesh, xpk
        g = mesh.compute_with_storage_grid_size()
        cores = [ttnn.CoreCoord(x, y) for y in range(int(g.y)) for x in range(int(g.x))]
        assert len(cores) >= self.NC
        self.cores = cores[: self.NC]
        self.crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in self.cores])

    @staticmethod
    def rows_max(Sp, shared=True):
        """table pages to allocate: every expert adds at most one partial tile-row"""
        return Sp * 8 // 32 + 256 + (Sp // 32 if shared else 0)

    def scratch(self, Sp, idb):
        al = lambda a: (a + 63) // 64 * 64  # noqa: E731
        own = -(-256 // self.NC)
        ni = self.rows_max(Sp)  # items: at least one row tile each
        ncx = len(self.xpk.cores)
        a = al(16 * 2 * 256 * idb) + 256 * 8 + al(own * 4) + own * Sp * 4
        a = al(a) + 8 * Sp * 4
        a = al(a) + 8 * 96 * 4
        a = al(a) + 4 * (4 * ni + ncx + ni)
        return al(a) + self.xpk.IW * 4 + 64

    def run(self, ids, w, tab, items, S, Sp, shared=True):
        assert Sp % 32 == 0 and Sp <= 8192, Sp  # pair indices / item counts sized for <= 8192 tokens per pass
        id16 = ids.dtype == ttnn.uint16
        assert id16 or ids.dtype == ttnn.uint32, ids.dtype

        def build():
            ncx = len(self.xpk.cores)
            rt = ttnn.RuntimeArgs()
            for i, c in enumerate(self.cores):
                rt[c.x][c.y] = [ids.buffer_address(), w.buffer_address(), tab.buffer_address(), items.buffer_address(),
                                S, Sp, i, self.NC, ncx]  # fmt: skip
            sz = self.scratch(Sp, 2 if id16 else 4)
            cbs = [ttnn.CBDescriptor(total_size=sz, core_ranges=self.crs, format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=sz)])]  # fmt: skip
            defs = [("PFPLAN_MB", str(self.xpk.mb)), ("PFPLAN_IW", str(self.xpk.IW))]
            defs += ([("PFPLAN_SHARED", "1")] if shared else []) + ([("PFPLAN_ID16", "1")] if id16 else [])
            prog = ttnn.ProgramDescriptor(
                kernels=[
                    ttnn.KernelDescriptor(
                        kernel_source=inline_source(os.path.join(KDIR, "pf_plan_dm.cpp")),
                        source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE, core_ranges=self.crs,
                        compile_time_args=[], runtime_args=rt, defines=defs,
                        config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0,
                                                                 noc=ttnn.NOC.RISCV_0_default))
                ],
                semaphores=[],
                cbs=cbs,
            )  # fmt: skip
            return prog

        prog = pf_desc.get(
            (
                "pfplan",
                id(self),
                S,
                Sp,
                bool(shared),
                bool(id16),
                ids.buffer_address(),
                w.buffer_address(),
                tab.buffer_address(),
                items.buffer_address(),
            ),
            build,
        )
        ttnn.generic_op([ids, w, tab, items], prog)
        return tab, items
