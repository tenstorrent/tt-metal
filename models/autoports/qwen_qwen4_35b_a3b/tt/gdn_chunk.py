# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The prefill GDN chunk rule with the recurrent state kept in fp32 (Opts.gdn_fp32_state).

ttnn.transformer.chunk_gated_delta_rule decays its state per 32-token chunk as (dl I) @ S on the matrix engine,
whose fp32 sources are TF32: S and dl (~1 on slowly decaying heads) lose their low mantissa bits every chunk, a
systematic extra decay (layer-0 state rel 0.030 after 32K tokens vs 0.004 with the state in fp32; doc/PREFILL.md).

This path runs the op's phased form with our own scan:
  1. the op's prep prim (stock: v_beta, nkd, q_decay, intra, k_dec_t, dl, t_inv in DRAM; its dl is not used),
  2. (dl - 1) I per (head, chunk) from g: expm1 of the chunk's sum of g, times the identity tile,
  3. the scan program from kernels/gdn_chunk (a copy of the op's phased scan, plain reader: no multicast) whose
     compute adds ((dl - 1) I) @ S + kdec^T @ v_new onto the fp32 state in place (packer L1 accumulation).
Same inputs and outputs as prefill.py's chunk_gated_delta_rule call (flat token-major q / k / v, head-major o)."""

from __future__ import annotations

import functools
import os

import torch

import ttnn
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.ksrc import MODEL_DIR
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.ksrc import inline_source as _inline_source

inline_source = functools.lru_cache(maxsize=None)(_inline_source)
KDIR = os.path.join(MODEL_DIR, "kernels", "gdn_chunk")
_T = ttnn._ttnn.operations.transformer  # the op's prims (not registered as ttnn.transformer operations)
C, K, V, BH, HK = 32, 128, 128, 8, 4  # chunk, key / value dims, value heads and key heads per chip
TB = 4096  # fp32 tile bytes
# CB indices of the phased scan program (chunk_gdn_phased_program_factory.cpp: the prep output slots)
CB_VBETA, CB_NKD, CB_QDECAY, CB_INTRA, CB_KDEC, CB_DL, CB_TINV = 14, 18, 19, 20, 24, 22, 13
CB_S, CB_S2, CB_S3, CB_OUT, CB_FINAL, CB_VNEW, CB_OINTER, CB_EYE = 8, 21, 31, 16, 27, 11, 23, 5


class GdnChunkFp32:
    def __init__(self, mesh):
        self.mesh = mesh
        g = mesh.compute_with_storage_grid_size()
        self.gx, self.gy = int(g.x), int(g.y)
        self.Vt = V // 32
        NV = 1
        for cand in range(self.Vt, 0, -1):  # distribute_scan: one (head, v-block) per core, 1 x NV rows
            if self.Vt % cand == 0 and cand <= self.gx and BH <= (self.gx // cand) * self.gy:
                NV = cand
                break
        self.NV, self.Vtl = NV, self.Vt // NV
        hpr = self.gx // NV
        self.cores = [(h, v, ttnn.CoreCoord((h % hpr) * NV + v, h // hpr)) for h in range(BH) for v in range(NV)]
        self.crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for _, _, c in self.cores])
        self.eyes = {}  # NC -> [BH, NC, 32, 32] identity tiles (fp32)

    def _eye(self, NC):
        if NC not in self.eyes:
            e = torch.eye(32).expand(BH, NC, 32, 32).contiguous()
            self.eyes[NC] = ttnn.from_torch(e, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.mesh,
                                            memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh))  # fmt: skip
        return self.eyes[NC]

    def dlm1(self, g, Sp):
        """g [1, Sp, 8] fp32 (log decay, masked) -> (dl - 1) I per (head, chunk): [BH, NC, 32, 32] fp32"""
        NC = Sp // C
        gt = ttnn.transpose(ttnn.reshape(g, (1, 1, Sp, BH)), -2, -1)  # [1, 1, 8, Sp]
        gs = ttnn.sum(ttnn.reshape(gt, (1, BH, NC, C)), dim=-1, keepdim=True)  # [1, 8, NC, 1]
        e = ttnn.reshape(ttnn.expm1(gs), (BH, NC, 1, 1))
        out = ttnn.multiply(self._eye(NC), e, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        for t in (gt, gs, e):
            ttnn.deallocate(t)
        return out

    def run(self, q, k, v, g, beta, S0, consts):
        """q, k [1, Sp, 512] / v [1, Sp, 1024] bf16 flat (raw conv outputs), g / beta [1, Sp, 8] fp32, S0 [1, 8, 128,
        128] fp32 -> (o [8, Sp, 128] fp32 TILE head-major, S [1, 8, 128, 128] fp32)"""
        Sp = q.shape[-2]
        NC = Sp // C
        eye, tril, ones, masks = consts
        prep = _T.chunk_gdn_prep(q, k, v, g, beta, eye, tril, ones, masks, chunk_size=C, v_flat=True, HV=BH,
                                 qk_norm=True, scale=K**-0.5, qk_flat=True, Hk=HK)  # fmt: skip
        vbeta, nkd, qdecay, intra, kdec, dl_stock, tinv = prep
        ttnn.deallocate(dl_stock)
        dl = self.dlm1(g, Sp)
        s0 = ttnn.reshape(S0, (BH, K, V))
        o = ttnn.empty([BH, NC * C, V], ttnn.float32, ttnn.TILE_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG)
        fs = ttnn.empty([BH, K, V], ttnn.float32, ttnn.TILE_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG)
        ins = [vbeta, nkd, qdecay, intra, kdec, dl, tinv, s0]
        self._scan(ins, o, fs, NC)
        for t in (vbeta, nkd, qdecay, intra, kdec, dl, tinv):
            ttnn.deallocate(t)
        return o, ttnn.reshape(fs, (1, BH, K, V))

    def _scan(self, ins, o, fs, NC):
        Ct, Kt, Vt, Vtf = 1, K // 32, self.Vtl, self.Vt
        cc, ck, cv, kv, kc = Ct * Ct, Ct * Kt, Ct * Vt, Kt * Vt, Kt * Ct
        f32 = ttnn.float32

        def cb(idx, n):
            return ttnn.CBDescriptor(total_size=n * TB, core_ranges=self.crs, format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=idx, data_format=f32, page_size=TB)])  # fmt: skip

        cbs = [cb(CB_VBETA, cv), cb(CB_NKD, ck), cb(CB_QDECAY, ck), cb(CB_INTRA, cc), cb(CB_KDEC, kc), cb(CB_DL, 1),
               cb(CB_TINV, cc), cb(CB_S, kv), cb(CB_S2, kv), cb(CB_S3, kv), cb(CB_OUT, 2 * cv), cb(CB_FINAL, kv),
               cb(CB_VNEW, cv), cb(CB_OINTER, cv), cb(CB_EYE, 1)]  # fmt: skip
        ct = [Ct, Kt, Vt, Vtf]
        rct = list(ct)
        for t in ins:
            rct += list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        rct += [0, 1]  # semaphore ids (unused by the plain reader; the CT layout keeps them)
        wct = list(ct) + list(ttnn.TensorAccessorArgs(o).get_compile_time_args())
        wct += list(ttnn.TensorAccessorArgs(fs).get_compile_time_args())
        addrs = [t.buffer_address() for t in ins]
        rrt, wrt, crt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for h, vb, c in self.cores:
            rrt[c.x][c.y] = [h, vb, NC] + addrs
            wrt[c.x][c.y] = [h, vb, NC, o.buffer_address(), fs.buffer_address()]
            crt[c.x][c.y] = [NC]

        def kd(src, cfg, cta, rta):
            return ttnn.KernelDescriptor(kernel_source=inline_source(os.path.join(KDIR, src)),
                                         source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                                         core_ranges=self.crs, compile_time_args=cta, runtime_args=rta, config=cfg)  # fmt: skip

        cc_ = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True,
                                           math_approx_mode=False, dst_full_sync_en=False)  # fmt: skip
        prog = ttnn.ProgramDescriptor(
            kernels=[kd("dataflow/reader_chunk_gdn_scan.cpp", ttnn.ReaderConfigDescriptor(), rct, rrt),
                     kd("dataflow/writer_chunk_gdn_scan.cpp", ttnn.WriterConfigDescriptor(), wct, wrt),
                     kd("compute/chunk_gdn_scan.cpp", cc_, ct, crt)],
            semaphores=[],
            cbs=cbs,
        )  # fmt: skip
        ttnn.generic_op(ins + [o, fs], prog)
