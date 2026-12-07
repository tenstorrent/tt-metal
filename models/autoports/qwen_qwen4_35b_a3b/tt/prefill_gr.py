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
            nc = len(self.cores)
            rt = ttnn.RuntimeArgs()
            base = [u.buffer_address()] + [n.buffer_address() for n in ns] + [out.buffer_address()]
            for i, c in enumerate(self.cores):
                u0, u1 = i * nu // nc, (i + 1) * nu // nc
                rt[c.x][c.y] = base + [u0, u1 - u0]

            def cb(idx, n):
                return ttnn.CBDescriptor(total_size=n * 4096, core_ranges=self.crs, format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=idx, data_format=ttnn.float32, page_size=4096)])  # fmt: skip

            kd = lambda src, cfg, extra=(): ttnn.KernelDescriptor(  # noqa: E731
                kernel_source=inline_source(os.path.join(KDIR, src)),
                source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE, core_ranges=self.crs, compile_time_args=[],
                runtime_args=rt, defines=list(extra), config=cfg)  # fmt: skip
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
            ("grx", id(self), Sl, u.buffer_address(), tuple(n.buffer_address() for n in ns), out.buffer_address()),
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
            nc = len(self.cores)
            rt = ttnn.RuntimeArgs()
            base = [y.buffer_address(), c.buffer_address()] + [t.buffer_address() for t in r]
            for i, cc_ in enumerate(self.cores):
                u0, u1 = i * nu // nc, (i + 1) * nu // nc
                rt[cc_.x][cc_.y] = base + [u0, u1 - u0]

            def cb(idx, n):
                return ttnn.CBDescriptor(total_size=n * 4096, core_ranges=self.crs, format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=idx, data_format=ttnn.float32, page_size=4096)])  # fmt: skip

            kd = lambda src, cfg, extra=(): ttnn.KernelDescriptor(  # noqa: E731
                kernel_source=inline_source(os.path.join(KDIR, src)),
                source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE, core_ranges=self.crs, compile_time_args=[],
                runtime_args=rt, defines=list(extra), config=cfg)  # fmt: skip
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
            ("inj", id(self), Sl, y.buffer_address(), c.buffer_address(), tuple(t.buffer_address() for t in r)), build
        )
        ttnn.generic_op([y, c] + list(r), prog)
        return r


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

        def build():
            nu = (Sl // 32) * 4
            nc = len(self.cores)
            rt = ttnn.RuntimeArgs()
            base = ([t.buffer_address() for t in r] + [t.buffer_address() for t in w] + [n16.buffer_address()]
                    + [t.buffer_address() for t in ns])  # fmt: skip
            tail = [inj[0].buffer_address(), inj[1].buffer_address()] if inj is not None else []
            for i, c in enumerate(self.cores):
                u0, u1 = i * nu // nc, (i + 1) * nu // nc
                rt[c.x][c.y] = base + [u0, u1 - u0] + tail

            def cb(idx, fmt, page, n):
                return ttnn.CBDescriptor(total_size=n * page, core_ranges=self.crs, format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=idx, data_format=fmt, page_size=page)])  # fmt: skip

            kd = lambda src, cfg, extra=(): ttnn.KernelDescriptor(  # noqa: E731
                kernel_source=inline_source(os.path.join(KDIR, src)),
                source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE, core_ranges=self.crs, compile_time_args=[],
                runtime_args=rt, defines=list(extra), config=cfg)  # fmt: skip
            dm = lambda p, noc: ttnn.DataMovementConfigDescriptor(processor=p, noc=noc)
            cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                                              fp32_dest_acc_en=True, dst_full_sync_en=True)  # fmt: skip
            modes = [ttnn.UnpackToDestMode.Default] * 64
            modes[0] = modes[1] = modes[2] = ttnn.UnpackToDestMode.UnpackToDestFp32
            if inj is not None:  # r stream, y, gate tile
                modes[6] = modes[7] = modes[8] = ttnn.UnpackToDestMode.UnpackToDestFp32
            cc.unpack_to_dest_mode = ttnn._ttnn.program_descriptor.VectorUnpackToDestMode(modes)
            f32 = ttnn.float32
            cbs = [cb(0, f32, 4096, 128), cb(1, f32, 4096, 8), cb(2, f32, 4096, 1), cb(3, f32, 4096, 8),
                   cb(4, ttnn.bfloat16, 2048, 8), cb(5, ttnn.uint32, 4 * 64 * 128, 1)]  # fmt: skip
            ex = []
            if inj is not None:
                assert inj[0].dtype == f32 and inj[1].dtype == f32 and inj[1].shape[-1] == 32, (
                    inj[0].dtype,
                    inj[1].shape,
                )
                cbs += [cb(6, f32, 4096, 8), cb(7, f32, 4096, 8), cb(8, f32, 4096, 1), cb(9, f32, 4096, 8),
                        cb(10, f32, 4096, 1)]  # fmt: skip
                ex = [("PFGH_INJ", "1")]
            prog = ttnn.ProgramDescriptor(
                kernels=[
                    kd("pf_grh_dm.cpp", dm(ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.RISCV_0_default), [("PFGH_READER", "1")] + ex),
                    kd("pf_grh_dm.cpp", dm(ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.RISCV_1_default), ex),
                    kd("pf_grh_compute.cpp", cc, ex),
                ],
                semaphores=[],
                cbs=cbs,
            )  # fmt: skip
            return prog

        prog = pf_desc.get(
            (
                "grh",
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
            nc = len(self.cores)
            rt = ttnn.RuntimeArgs()
            base = [d.buffer_address(), h16.buffer_address(), c.buffer_address()]
            for i, cr in enumerate(self.cores):
                u0, u1 = i * nu // nc, (i + 1) * nu // nc
                rt[cr.x][cr.y] = base + [u0, u1 - u0]

            def cb(idx, fmt, page, n):
                return ttnn.CBDescriptor(total_size=n * page, core_ranges=self.crs, format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=idx, data_format=fmt, page_size=page)])  # fmt: skip

            kd = lambda src, cfg, extra=(): ttnn.KernelDescriptor(  # noqa: E731
                kernel_source=inline_source(os.path.join(KDIR, src)),
                source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE, core_ranges=self.crs, compile_time_args=[],
                runtime_args=rt, defines=list(extra), config=cfg)  # fmt: skip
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

        prog = pf_desc.get(("grm", id(self), Sl, d.buffer_address(), h16.buffer_address(), c.buffer_address()), build)
        ttnn.generic_op([d, h16, c], prog)
        return h16, c
