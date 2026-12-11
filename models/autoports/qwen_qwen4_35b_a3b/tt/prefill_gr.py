# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Prefill GR tail kernel (kernels/prefill/pf_grx*): x = 1/4 sum_b sigmoid(u_b) * n_b in one pass over the fp32 W_up
output u [Sl, 8192] and the 4 normalized branches n_b [Sl, 2048] (tt/prefill.py Prefill.gr, Opts.gr_tail)."""

from __future__ import annotations

import functools
import os

import ttnn
from models.autoports.qwen_qwen4_35b_a3b.tt import pf_desc
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.ksrc import MODEL_DIR
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.ksrc import inline_source as _inline_source

inline_source = functools.lru_cache(maxsize=None)(_inline_source)  # once per process (~0.1 ms per kernel per call)

KDIR = os.path.join(MODEL_DIR, "kernels", "prefill")
# QWEN4_PF_UPC=u (opt-in, 0 = off): run each op on ceil(units / u) cores at most (short prompts: the host cost of a
# generic_op call grows ~0.7 us per core with runtime args, tests/time_generic_op.py; the device is idle there). The
# unit split only moves units between cores: same per-unit math, same bytes
UPC = int(os.environ.get("QWEN4_PF_UPC", "0"))


# QWEN4_PF_CARGS (kernels/prefill/pf_cargs.hpp): every runtime arg of the prefill custom ops as a common arg, the
# per-core work range computed on device from the core index (same split): ~8 us of host time per generic_op call
# instead of ~125 us on 110 cores (time_generic_op GR3_*). Default on after carg1: last-token logits bitwise equal at
# 150 / 1000 / 3000 tokens, 150-token TTFT 0.215 -> 0.172 s; QWEN4_PF_CARGS=0 reverts
CARGS = os.environ.get("QWEN4_PF_CARGS", "1") == "1"


def wargs(op, cores, base, nu, tail=()):
    """runtime args of an op whose core i gets base + [u0, n] + tail ([u0, u0 + n): its share of nu work units, the
    host split i nu / nc): (per-core RuntimeArgs, common args, extra defines). CARGS: all common (base + [nu, nc] +
    tail), the kernels compute the share (pfca::u0 / pfca::n). op.cores: the grid in x-fastest order"""
    nc = len(cores)
    if CARGS:
        gx = int(op.mesh.compute_with_storage_grid_size().x)
        return ttnn.RuntimeArgs(), list(base) + [nu, nc] + list(tail), [("PF_CARGS", "1"), ("PF_GX", str(gx))]
    rt = ttnn.RuntimeArgs()
    for i, c in enumerate(cores):
        u0, u1 = i * nu // nc, (i + 1) * nu // nc
        rt[c.x][c.y] = list(base) + [u0, u1 - u0] + list(tail)
    return rt, [], []


def _sel(op, nu):
    """the cores (and their range set) an op with nu work units runs on"""
    if UPC <= 0 or nu >= UPC * len(op.cores):
        return op.cores, op.crs
    n = max(1, -(-nu // UPC))
    cs = op.cores[:n]
    return cs, ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cs])


H = 2048


class PfGrTail:
    def __init__(self, mesh):
        self.mesh = mesh
        g = mesh.compute_with_storage_grid_size()
        self.cores = [ttnn.CoreCoord(x, y) for y in range(int(g.y)) for x in range(int(g.x))]
        self.crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(int(g.x) - 1, int(g.y) - 1))])

    def run(self, u, ns, out=None):
        Sl = u.shape[-2]
        assert u.shape[-1] == 4 * H and len(ns) == 4
        if out is None:
            out = ttnn.empty([1, 1, Sl, H], ttnn.float32, ttnn.TILE_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG)

        def build():
            nu = (Sl // 32) * 64
            cores, crs = _sel(self, nu)
            base = [u.buffer_address()] + [n.buffer_address() for n in ns] + [out.buffer_address()]
            rt, ca, cdefs = wargs(self, cores, base, nu)

            def cb(idx, n):
                return ttnn.CBDescriptor(total_size=n * 4096, core_ranges=crs, format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=idx, data_format=ttnn.float32, page_size=4096)])  # fmt: skip

            kd = lambda src, cfg, extra=(): ttnn.KernelDescriptor(  # noqa: E731
                kernel_source=inline_source(os.path.join(KDIR, src)),
                source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE, core_ranges=crs, compile_time_args=[],
                runtime_args=rt, common_runtime_args=ca, defines=list(extra) + cdefs,
                config=cfg)  # fmt: skip
            dm = lambda p, noc: ttnn.DataMovementConfigDescriptor(processor=p, noc=noc)
            cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                                              fp32_dest_acc_en=True, dst_full_sync_en=True)  # fmt: skip
            modes = [ttnn.UnpackToDestMode.Default] * 64
            modes[0] = modes[1] = ttnn.UnpackToDestMode.UnpackToDestFp32
            cc.unpack_to_dest_mode = ttnn._ttnn.program_descriptor.VectorUnpackToDestMode(modes)
            prog = ttnn.ProgramDescriptor(
                kernels=[
                    kd("pf_grx_dm.cpp", dm(ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.RISCV_0_default), [("PFG_READER", "1")]),
                    kd("pf_grx_dm.cpp", dm(ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.RISCV_1_default)),
                    kd("pf_grx_compute.cpp", cc),
                ],
                semaphores=[],
                cbs=[cb(0, 8), cb(1, 8), cb(2, 2)],
            )  # fmt: skip
            return prog

        prog = pf_desc.get(
            (
                "grx",
                id(self),
                UPC,
                CARGS,
                Sl,
                u.buffer_address(),
                tuple(n.buffer_address() for n in ns),
                out.buffer_address(),
            ),
            build,
        )
        ttnn.generic_op([u] + list(ns) + [out], prog)
        return out


class PfInject:
    """r_b += y * c[:, b] for the 4 branch tensors, in place (kernels/prefill/pf_inj*); y fp32 [Sl, 2048], c fp32
    [Sl, 32] (columns 0..3)"""

    CG = 16

    def __init__(self, mesh):
        self.mesh = mesh
        g = mesh.compute_with_storage_grid_size()
        self.cores = [ttnn.CoreCoord(x, y) for y in range(int(g.y)) for x in range(int(g.x))]
        self.crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(int(g.x) - 1, int(g.y) - 1))])

    def run(self, r, y, c):
        Sl = y.shape[-2]

        def build():
            nu = (Sl // 32) * (64 // self.CG)
            cores, crs = _sel(self, nu)
            base = [y.buffer_address(), c.buffer_address()] + [t.buffer_address() for t in r]
            rt, ca, cdefs = wargs(self, cores, base, nu)

            def cb(idx, n):
                return ttnn.CBDescriptor(total_size=n * 4096, core_ranges=crs, format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=idx, data_format=ttnn.float32, page_size=4096)])  # fmt: skip

            kd = lambda src, cfg, extra=(): ttnn.KernelDescriptor(  # noqa: E731
                kernel_source=inline_source(os.path.join(KDIR, src)),
                source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE, core_ranges=crs, compile_time_args=[],
                runtime_args=rt, common_runtime_args=ca, defines=list(extra) + cdefs,
                config=cfg)  # fmt: skip
            dm = lambda p, noc: ttnn.DataMovementConfigDescriptor(processor=p, noc=noc)
            cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                                              fp32_dest_acc_en=True, dst_full_sync_en=True)  # fmt: skip
            modes = [ttnn.UnpackToDestMode.Default] * 64
            modes[0] = modes[1] = modes[2] = ttnn.UnpackToDestMode.UnpackToDestFp32
            cc.unpack_to_dest_mode = ttnn._ttnn.program_descriptor.VectorUnpackToDestMode(modes)
            prog = ttnn.ProgramDescriptor(
                kernels=[
                    kd("pf_inj_dm.cpp", dm(ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.RISCV_0_default), [("PFI_READER", "1")]),
                    kd("pf_inj_dm.cpp", dm(ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.RISCV_1_default)),
                    kd("pf_inj_compute.cpp", cc),
                ],
                semaphores=[],
                cbs=[cb(0, 2), cb(1, 4), cb(2, 8), cb(3, 4), cb(4, 1)],
            )  # fmt: skip
            return prog

        prog = pf_desc.get(
            (
                "inj",
                id(self),
                UPC,
                CARGS,
                Sl,
                y.buffer_address(),
                c.buffer_address(),
                tuple(t.buffer_address() for t in r),
            ),
            build,
        )
        ttnn.generic_op([y, c] + list(r), prog)
        return r


GRH_K = int(os.environ.get("QWEN4_PF_GRH_K", "0"))
# GR head deeper pipeline (pf_grh_dm.cpp -DPFGH_DEEP): bigger r / y / output CBs, 8-tile read batches, 4-tile writes
GRH_DEEP = os.environ.get("QWEN4_PF_GRH_DEEP", "0") == "1"
# QWEN4_PF_GRH_CH (default on; 0 reverts): the K split with the sum of squares chained over the chunks' cores
# (pf_grh.hpp PFGH_CH; bitwise by construction: results/grch1-2 last-token logits equal at 150 / 1K / 4K); K = min(16,
# cores / units), capped by QWEN4_PF_GRH_K. GR head 145 -> 96 us per layer at 150 tok; TTFT 150 tok -4 ms, 1K -2 ms
GRH_CH = os.environ.get("QWEN4_PF_GRH_CH", "1") == "1"


def grh_split(Sl, ncores):
    """GR head column chunks per unit (kernels/prefill/pf_grh_dm.cpp -DPFGH_K): the largest power of 2 <= GRH_K
    with K units <= the cores (1 = no split; needs CARGS)"""
    nu, k = (Sl // 32) * 4, 1
    if GRH_CH:  # any K (chunks of whole 4-tile groups, uneven allowed): the most cores, up to QWEN4_PF_GRH_K (else 16)
        kmax = GRH_K if GRH_K > 0 else 16
        return max(1, min(kmax, 16, ncores // nu)) if CARGS else 1
    while CARGS and k * 2 <= GRH_K and k * 2 * nu <= ncores and 64 % (k * 2 * 4) == 0:
        k *= 2
    return k


class PfGrHead:
    """GR head (kernels/prefill/pf_grh*): per branch n_b = rms_norm(r_b) * (1 + w_b) in fp32 -> (n16 bf16 [Sl, 8192] =
    concat_b bf16(n_b), [n_b fp32 [Sl, 2048]] x 4); r: the 4 fp32 branch tensors, w: the 4 fp32 [1, 1, 1, 2048] scales
    """

    def __init__(self, mesh):
        self.mesh = mesh
        g = mesh.compute_with_storage_grid_size()
        self.cores = [ttnn.CoreCoord(x, y) for y in range(int(g.y)) for x in range(int(g.x))]
        self.crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(int(g.x) - 1, int(g.y) - 1))])

    def run(self, r, w, inj=None):
        """inj: (y fp32 [Sl, 2048], c fp32 [Sl, 32]): r_b <- y * c[:, b] + r_b first, in place (-DPFGH_INJ; the
        PfInject math in the same fp32 op order), and the norms run on the updated r_b"""
        Sl = r[0].shape[-2]
        D = ttnn.DRAM_MEMORY_CONFIG
        n16 = ttnn.empty([1, 1, Sl, 4 * H], ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh, D)
        ns = [ttnn.empty([1, 1, Sl, H], ttnn.float32, ttnn.TILE_LAYOUT, self.mesh, D) for _ in range(4)]

        K = grh_split(Sl, len(self.cores))

        def build():
            nu = (Sl // 32) * 4
            cores, crs = _sel(self, nu)
            if K > 1:  # one (unit, column chunk) per core: cores 0 .. K nu - 1
                nu, cores, crs = K * nu, self.cores[: K * nu], self.crs
            base = ([t.buffer_address() for t in r] + [t.buffer_address() for t in w] + [n16.buffer_address()]
                    + [t.buffer_address() for t in ns])  # fmt: skip
            tail = [inj[0].buffer_address(), inj[1].buffer_address()] if inj is not None else []
            rt, ca, cdefs = wargs(self, cores, base, nu, tail)
            if K > 1:
                cdefs = cdefs + [("PFGH_K", str(K))] + ([("PFGH_CH", "1")] if GRH_CH else [])

            def cb(idx, fmt, page, n):
                return ttnn.CBDescriptor(total_size=n * page, core_ranges=crs, format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=idx, data_format=fmt, page_size=page)])  # fmt: skip

            kd = lambda src, cfg, extra=(): ttnn.KernelDescriptor(  # noqa: E731
                kernel_source=inline_source(os.path.join(KDIR, src)),
                source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE, core_ranges=crs, compile_time_args=[],
                runtime_args=rt, common_runtime_args=ca, defines=list(extra) + cdefs,
                config=cfg)  # fmt: skip
            dm = lambda p, noc: ttnn.DataMovementConfigDescriptor(processor=p, noc=noc)
            cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                                              fp32_dest_acc_en=True, dst_full_sync_en=True)  # fmt: skip
            modes = [ttnn.UnpackToDestMode.Default] * 64
            modes[0] = modes[1] = modes[2] = ttnn.UnpackToDestMode.UnpackToDestFp32
            modes[11] = ttnn.UnpackToDestMode.UnpackToDestFp32  # PFGH_CH accumulator in
            if inj is not None:  # r stream, y, gate tile
                modes[6] = modes[7] = modes[8] = ttnn.UnpackToDestMode.UnpackToDestFp32
            cc.unpack_to_dest_mode = ttnn._ttnn.program_descriptor.VectorUnpackToDestMode(modes)
            f32 = ttnn.float32
            no = 16 if GRH_DEEP else 8  # output CBs (n, n16, injected r)
            cbs = [cb(0, f32, 4096, 128), cb(1, f32, 4096, 8), cb(2, f32, 4096, 1), cb(3, f32, 4096, no),
                   cb(4, ttnn.bfloat16, 2048, no), cb(5, ttnn.uint32, 4 * 64 * 128, 1)]  # fmt: skip
            ex = []
            if inj is not None:
                assert inj[0].dtype == f32 and inj[1].dtype == f32 and inj[1].shape[-1] == 32, (
                    inj[0].dtype,
                    inj[1].shape,
                )
                ni = 32 if GRH_DEEP else 8
                cbs += [cb(6, f32, 4096, ni), cb(7, f32, 4096, ni), cb(8, f32, 4096, 1), cb(9, f32, 4096, no),
                        cb(10, f32, 4096, 1)]  # fmt: skip
                ex = [("PFGH_INJ", "1")]
            if GRH_DEEP:
                cdefs = cdefs + [("PFGH_DEEP", "1")]
            if K > 1 and GRH_CH:
                cbs += [cb(11, f32, 4096, 1), cb(12, f32, 4096, 1), cb(13, f32, 4096, 1)]
            prog = ttnn.ProgramDescriptor(
                kernels=[
                    kd("pf_grh_dm.cpp", dm(ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.RISCV_0_default), [("PFGH_READER", "1")] + ex),
                    kd("pf_grh_dm.cpp", dm(ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.RISCV_1_default), ex),
                    kd("pf_grh_compute.cpp", cc, ex),
                ],
                semaphores=[ttnn.SemaphoreDescriptor(id=i, core_ranges=crs, initial_value=0)
                            for i in range(3 if GRH_CH else 1)] if K > 1 else [],  # fmt: skip
                cbs=cbs,
            )  # fmt: skip
            return prog

        prog = pf_desc.get(
            (
                "grh",
                GRH_CH,
                UPC,
                CARGS,
                K,
                GRH_DEEP,
                id(self),
                Sl,
                tuple(t.buffer_address() for t in r),
                tuple(t.buffer_address() for t in w),
                n16.buffer_address(),
                tuple(t.buffer_address() for t in ns),
                (inj[0].buffer_address(), inj[1].buffer_address(), tuple(inj[1].shape), inj[0].dtype, inj[1].dtype)
                if inj is not None
                else None,
            ),
            build,
        )
        ttnn.generic_op(list(r) + list(w) + (list(inj) if inj is not None else []) + [n16] + ns, prog)
        return n16, ns


class PfGrMid:
    """GR middle (kernels/prefill/pf_grm*): d fp32 [Sl, 288] (W_down | W_inj output) -> (h16 = bf16(silu(d[:, :256] /
    4)) [Sl, 256], c = 2 sigmoid(d[:, 256:288] / 4) fp32 [Sl, 32])"""

    def __init__(self, mesh):
        self.mesh = mesh
        g = mesh.compute_with_storage_grid_size()
        self.cores = [ttnn.CoreCoord(x, y) for y in range(int(g.y)) for x in range(int(g.x))]
        self.crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(int(g.x) - 1, int(g.y) - 1))])

    def run(self, d):
        Sl = d.shape[-2]
        assert d.shape[-1] == 288 and d.dtype == ttnn.float32, d.shape
        D = ttnn.DRAM_MEMORY_CONFIG
        h16 = ttnn.empty([1, 1, Sl, 256], ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh, D)
        c = ttnn.empty([1, 1, Sl, 32], ttnn.float32, ttnn.TILE_LAYOUT, self.mesh, D)

        def build():
            nu = Sl // 32
            cores, crs = _sel(self, nu)
            base = [d.buffer_address(), h16.buffer_address(), c.buffer_address()]
            rt, ca, cdefs = wargs(self, cores, base, nu)

            def cb(idx, fmt, page, n):
                return ttnn.CBDescriptor(total_size=n * page, core_ranges=crs, format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=idx, data_format=fmt, page_size=page)])  # fmt: skip

            kd = lambda src, cfg, extra=(): ttnn.KernelDescriptor(  # noqa: E731
                kernel_source=inline_source(os.path.join(KDIR, src)),
                source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE, core_ranges=crs, compile_time_args=[],
                runtime_args=rt, common_runtime_args=ca, defines=list(extra) + cdefs,
                config=cfg)  # fmt: skip
            dm = lambda p, noc: ttnn.DataMovementConfigDescriptor(processor=p, noc=noc)
            cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                                              fp32_dest_acc_en=True, dst_full_sync_en=True)  # fmt: skip
            modes = [ttnn.UnpackToDestMode.Default] * 64
            modes[0] = ttnn.UnpackToDestMode.UnpackToDestFp32
            cc.unpack_to_dest_mode = ttnn._ttnn.program_descriptor.VectorUnpackToDestMode(modes)
            prog = ttnn.ProgramDescriptor(
                kernels=[
                    kd("pf_grm_dm.cpp", dm(ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.RISCV_0_default), [("PFGM_READER", "1")]),
                    kd("pf_grm_dm.cpp", dm(ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.RISCV_1_default)),
                    kd("pf_grm_compute.cpp", cc),
                ],
                semaphores=[],
                cbs=[cb(0, ttnn.float32, 4096, 18), cb(1, ttnn.bfloat16, 2048, 16), cb(2, ttnn.float32, 4096, 2)],
            )  # fmt: skip
            return prog

        prog = pf_desc.get(
            ("grm", id(self), UPC, CARGS, Sl, d.buffer_address(), h16.buffer_address(), c.buffer_address()), build
        )
        ttnn.generic_op([d, h16, c], prog)
        return h16, c


class PfTopK:
    """router top-8 (kernels/prefill/pf_topk.cpp): fp32 logits [1, 1, Sl, W] TILE -> (values fp32, ids uint32), each
    [1, 1, Sl, 8] TILE, the same as ttnn.topk(logits, 8, dim=-1, largest=True, sorted=True, stable=True) on columns
    0..7 (the padding columns differ: 8..15 zero, 16..31 not written). Rows split over up to Sl cores"""

    K = 8

    def __init__(self, mesh):
        self.mesh = mesh
        g = mesh.compute_with_storage_grid_size()
        self.cores = [ttnn.CoreCoord(x, y) for y in range(int(g.y)) for x in range(int(g.x))]
        self.crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(int(g.x) - 1, int(g.y) - 1))])

    def run(self, logits):
        Sl, W = logits.shape[-2], logits.shape[-1]
        assert logits.dtype == ttnn.float32 and logits.layout == ttnn.TILE_LAYOUT and W % 32 == 0, (logits.dtype, W)
        D = ttnn.DRAM_MEMORY_CONFIG
        v = ttnn.empty([1, 1, Sl, self.K], ttnn.float32, ttnn.TILE_LAYOUT, self.mesh, D)
        i = ttnn.empty([1, 1, Sl, self.K], ttnn.uint32, ttnn.TILE_LAYOUT, self.mesh, D)

        def build():
            cores = self.cores[: min(len(self.cores), Sl)]
            crs = self.crs if CARGS else ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
            rt, ca, cdefs = wargs(self, cores, [logits.buffer_address(), v.buffer_address(), i.buffer_address()], Sl,
                                  [W // 32])  # fmt: skip
            kd = ttnn.KernelDescriptor(
                kernel_source=inline_source(os.path.join(KDIR, "pf_topk.cpp")),
                source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE, core_ranges=crs, compile_time_args=[],
                runtime_args=rt, common_runtime_args=ca, defines=cdefs,
                config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0,
                                                         noc=ttnn.NOC.RISCV_0_default))  # fmt: skip
            sz = (W // 32) * 128 + 128
            cbs = [ttnn.CBDescriptor(total_size=sz, core_ranges=crs, format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=sz)])]  # fmt: skip
            return ttnn.ProgramDescriptor(kernels=[kd], semaphores=[], cbs=cbs)

        prog = pf_desc.get(
            ("topk", id(self), CARGS, Sl, W, logits.buffer_address(), v.buffer_address(), i.buffer_address()), build
        )
        ttnn.generic_op([logits, v, i], prog)
        return v, i


class PfRowX:
    """row r of a [1, 1, 32, N] fp32 TILE tensor (DRAM interleaved) -> [1, 1, 1, N] fp32 ROW_MAJOR (one DRAM page, bank
    0) by kernels/prefill/pf_rowx.cpp; r is a runtime arg (one program per shape)"""

    def __init__(self, mesh):
        self.mesh = mesh
        g = mesh.compute_with_storage_grid_size()
        self.cores = [ttnn.CoreCoord(x, y) for y in range(int(g.y)) for x in range(int(g.x))]
        self.crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(int(g.x) - 1, int(g.y) - 1))])

    def run(self, t, r):
        N = t.shape[-1]
        assert t.dtype == ttnn.float32 and t.layout == ttnn.TILE_LAYOUT and t.shape[-2] == 32 and N % 32 == 0, t.shape
        assert t.memory_config().buffer_type == ttnn.BufferType.DRAM and not t.is_sharded(), t.memory_config()
        out = ttnn.empty([1, 1, 1, N], ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG)
        nt = N // 32
        cores = self.cores[: min(len(self.cores), nt)]
        rt, ca, cdefs = wargs(self, cores, [t.buffer_address(), out.buffer_address(), r], nt)
        key = ("rowx", id(self), N, t.buffer_address(), out.buffer_address(), r)  # r: an arg, not a compile input

        def build():
            crs = self.crs if CARGS else ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
            sz = -(-nt // len(cores)) * 128 + 64
            kd = ttnn.KernelDescriptor(
                kernel_source=inline_source(os.path.join(KDIR, "pf_rowx.cpp")),
                source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE, core_ranges=crs, compile_time_args=[],
                runtime_args=rt, common_runtime_args=ca, defines=cdefs,
                config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0,
                                                         noc=ttnn.NOC.RISCV_0_default))  # fmt: skip
            cbs = [ttnn.CBDescriptor(total_size=sz, core_ranges=crs, format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=sz)])]  # fmt: skip
            return ttnn.ProgramDescriptor(kernels=[kd], semaphores=[], cbs=cbs)

        prog = pf_desc.get(key, build)
        ttnn.generic_op([t, out], prog)
        return out
