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
from models.autoports.qwen_qwen4_35b_a3b.tt import pf_desc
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
        self._fgeo = {}  # NC -> fused geometry (run_fused)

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

    def run(self, q, k, v, g, beta, S0, consts, nvalid=None):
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
        ncv = NC if nvalid is None else max(1, min(NC, -(-int(nvalid) // C)))
        self._scan(ins, o, fs, NC, ncv)
        for t in (vbeta, nkd, qdecay, intra, kdec, dl, tinv):
            ttnn.deallocate(t)
        return o, ttnn.reshape(fs, (1, BH, K, V))

    def _scan(self, ins, o, fs, NC, ncv=None):
        """ncv < NC (Opts.gdn_trunc): only chunks 0 .. ncv - 1 are scanned (the later ones hold padding rows only,
        g = 0 and beta = 0: exact identity steps on the state); their output rows are written as zeros"""
        trunc = ncv is not None and ncv < NC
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
            rrt[c.x][c.y] = [h, vb, NC] + addrs + ([ncv] if trunc else [])
            wrt[c.x][c.y] = [h, vb, NC, o.buffer_address(), fs.buffer_address()] + ([ncv] if trunc else [])
            crt[c.x][c.y] = [NC] + ([ncv] if trunc else [])

        def kd(src, cfg, cta, rta):
            return ttnn.KernelDescriptor(kernel_source=inline_source(os.path.join(KDIR, src)),
                                         source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                                         core_ranges=self.crs, compile_time_args=cta, runtime_args=rta, config=cfg,
                                         defines=[("GDN_NCV", "1")] if trunc else [])  # fmt: skip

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

    # ------------------------------------------------------------------------------------------------ fused
    # The op's FUSED program (chunk_gdn_fused_program_factory.cpp create_descriptor, mirrored 1:1) with our kernels:
    # producer cores run prep and hand v_beta / nkd / q_decay / intra / k_dec_t / dl / t_inv to the receiver cores'
    # L1 (no DRAM round trip); prep packs dl - 1 (GDN_DL_MINUS_ONE) and the scan adds ((dl - 1) I) @ S + kdec^T v_new
    # onto the fp32 state in place. Geometry, placement and producer map from the op's own bound helpers.
    def _fused_geometry(self, NC):
        if NC in self._fgeo:
            return self._fgeo[NC]
        gx, gy, Vt = self.gx, self.gy, self.Vt
        nv, np_, placement, nbuf, _, _, _, pnum = _T.chunk_gdn_fused_geometry(gx, gy, BH, NC, Vt)
        if nv == 0:
            self._fgeo[NC] = None
            return None
        rcv, prod = _T.chunk_gdn_fused_placement(gx, gy, BH, nv, np_, placement)
        if placement == 2:
            nph = _T.chunk_gdn_fused_pool_home_producers(gx, gy, BH, nv, np_)
            num, den = pnum, np_
        else:
            nph, num, den = np_, 0, 1
        P = len(prod)
        nx = P - BH * nph
        if nx == 0:
            num, den = 0, 1
        items, _owner = _T.chunk_gdn_fused_item_map(BH, NC, nph, nx, num, den)
        assert sum(len(i) for i in items) == BH * NC, "fused map does not cover every (head, chunk) once"
        n_init = [0] * BH
        mask_words = (BH + 31) // 32
        head_mask = [[0] * mask_words for _ in range(P)]
        for p in range(P):
            for h in sorted({h for h, _c in items[p]}):
                head_mask[p][h // 32] |= 1 << (h % 32)
                n_init[h] += 1
        geo = dict(nv=nv, nbuf=nbuf, rcv=rcv, prod=prod, nph=nph, nx=nx, num=num, den=den, items=items,
                   n_init=n_init, head_mask=head_mask)  # fmt: skip
        self._fgeo[NC] = geo
        return geo

    def _xy(self, x, y):
        c = self.mesh.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
        assert c.x < 256 and c.y < 256
        return int(c.x) | (int(c.y) << 8)

    def run_fused(self, q, k, v, g, beta, S0, consts=None):
        """as run(), one program (the op's fused structure); falls back to run() when no fused geometry fits"""
        Sp = q.shape[-2]
        NC = Sp // C
        geo = self._fused_geometry(NC)
        if geo is None:
            return self.run(q, k, v, g, beta, S0, consts)
        s0 = ttnn.reshape(S0, (BH, K, V))
        o = ttnn.empty([BH, NC * C, V], ttnn.float32, ttnn.TILE_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG)
        fs = ttnn.empty([BH, K, V], ttnn.float32, ttnn.TILE_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG)
        ts = (q, k, v, g, beta, s0, o, fs)
        key = ("gdnf", id(self), NC, Sp) + tuple(
            (t.buffer_address(), tuple(t.shape), str(t.dtype), str(t.memory_config())) for t in ts
        )
        prog = pf_desc.get(key, lambda: self._fused_program(geo, NC, Sp, q, k, v, g, beta, s0, o, fs))
        ttnn.generic_op([q, k, v, g, beta, s0, o, fs], prog)
        return o, ttnn.reshape(fs, (1, BH, K, V))

    def _fused_program(self, geo, NC, Sp, q, k, v, g, beta, s0, o, fs):
        Ct, Kt, Vt = 1, K // 32, self.Vt
        NV, nbuf = geo["nv"], geo["nbuf"]
        Vtl = Vt // NV
        cc, ck, cv, kc = Ct * Ct, Ct * Kt, Ct * Vt, Kt * Ct
        cvl, kvl = Ct * Vtl, Kt * Vtl
        rcv = [ttnn.CoreCoord(x, y) for x, y in geo["rcv"]]
        prod = [ttnn.CoreCoord(x, y) for x, y in geo["prod"]]
        P, R = len(prod), len(rcv)
        crs = lambda cs: ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cs])  # noqa: E731
        rcv_set, prod_set, union_set = crs(rcv), crs(prod), crs(rcv + prod)
        f32, bf16 = ttnn.float32, ttnn.bfloat16
        tsz = {f32: 4096, bf16: 2048}
        cbs = []

        def add_cb(on, idx, n, nb=1, fmt=f32):
            cbs.append(ttnn.CBDescriptor(total_size=n * nb * tsz[fmt], core_ranges=on, format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=idx, data_format=fmt, page_size=tsz[fmt])]))  # fmt: skip

        # (1) the 7 hand-off CBs + u (masks + credit words) on the union: same base address on both sides
        for idx, n in ((CB_VBETA, cv), (CB_NKD, ck), (CB_QDECAY, ck), (CB_INTRA, cc), (CB_KDEC, kc), (CB_DL, 1),
                       (CB_TINV, cc)):  # fmt: skip
            add_cb(union_set, idx, n, nbuf)
        CB_U, MASK_TILES = 17, 3
        credit_off = MASK_TILES * 4096
        add_cb(union_set, CB_U, MASK_TILES + 1)
        # (2) prep CBs on the producers (the factory's sizes)
        for idx, n, nb, fmt in ((0, ck, 2, bf16), (1, ck, 2, bf16), (2, cv, 2, bf16), (3, Ct, 2, f32), (4, Ct, 2, f32),
                                (5, cc, 1, f32), (6, cc, 1, f32), (7, cc, 1, f32), (8, 1, 1, f32), (9, Ct, 1, f32),
                                (10, Ct, 1, f32), (11, Ct + 1, 1, f32), (12, cc, 1, f32), (15, ck, 1, f32),
                                (16, ck, 1, f32), (21, 1, 1, f32), (23, 1, 1, f32), (25, ck, 1, f32), (26, ck, 1, f32),
                                (27, 1, 1, f32), (28, Ct, 1, f32), (29, 1, 1, f32), (30, cc, 1, f32),
                                (31, 1, 1, f32)):  # fmt: skip
            add_cb(prod_set, idx, n, nb, fmt)
        # (3) scan CBs on the receivers at the V-slice width
        for idx, n, nb in ((CB_S, kvl, 1), (CB_VNEW, cvl, 1), (CB_OUT, cvl, 2), (CB_S2, kvl, 1), (CB_OINTER, cvl, 1),
                           (CB_FINAL, kvl, 1), (CB_EYE, 1, 1), (CB_S3, kvl, 1)):  # fmt: skip
            add_cb(rcv_set, idx, n, nb)
        SEM_READY, SEM_INIT, SEM_VALID = 0, 1, 2
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=union_set, initial_value=0)  # core_type: WORKER (default)
                for i in range(SEM_VALID + nbuf)]  # fmt: skip
        TAG = 0x47444E00 | 1
        acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
        bits = lambda f: int(torch.tensor([f], dtype=torch.float32).view(torch.int32).item()) & 0xFFFFFFFF  # noqa: E731
        prep_reader_ct = [Ct, Kt, Vt] + acc(q) + acc(k) + acc(v) + acc(g) + acc(beta) + [1, 1]
        prep_compute_ct = [Ct, Kt, Vt, 1, bits(K**-0.5), bits(1e-6)]
        fused_writer_ct = [Ct, Kt, Vt, SEM_VALID, SEM_INIT, nbuf, NV, CB_U, credit_off, 1, 0, TAG]
        ct_scan = [Ct, Kt, Vtl, Vt]
        receiver_ct = ct_scan + acc(s0) + [SEM_READY, SEM_VALID, SEM_INIT, CB_U, credit_off, nbuf, TAG]
        scan_writer_ct = ct_scan + acc(o) + acc(fs)
        # common runtime args: the producers' coords (receiver reader), per head the multicast rectangle + receivers
        # (fused writer; the writer is on NOC_1 on Blackhole: rectangle from bottom-right to top-left)
        producer_table = [0] * ((P + 1) // 2)
        for p, c in enumerate(prod):
            producer_table[p // 2] |= self._xy(c.x, c.y) << (16 * (p % 2))
        head_words = 1 + (NV + 1) // 2
        head_table = [0] * (BH * head_words)
        rr, rc, rw = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        pr, pc, pw = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        s0a, oa, fsa = s0.buffer_address(), o.buffer_address(), fs.buffer_address()
        for h in range(BH):
            cs = rcv[h * NV : (h + 1) * NV]
            tl = (min(c.x for c in cs), min(c.y for c in cs))
            br = (max(c.x for c in cs), max(c.y for c in cs))
            assert (br[0] - tl[0] + 1) * (br[1] - tl[1] + 1) == NV, "head receivers not a dense rectangle"
            head_table[h * head_words] = self._xy(*br) | (self._xy(*tl) << 16)
            for vv, c in enumerate(cs):
                head_table[h * head_words + 1 + vv // 2] |= self._xy(c.x, c.y) << (16 * (vv % 2))
                rr[c.x][c.y] = [h, vv, NC, s0a, geo["n_init"][h], 5400, BH, geo["nph"], geo["nx"], geo["num"],
                                geo["den"], 0]  # fmt: skip
                rc[c.x][c.y] = [NC]
                rw[c.x][c.y] = [h, vv, NC, oa, fsa]
        addrs = [t.buffer_address() for t in (q, k, v, g, beta)]
        for p, c in enumerate(prod):
            its = geo["items"][p]
            n = len(its)
            cfirst = its[0][1] if n else 0
            pr[c.x][c.y] = [p, n] + addrs + [NC, BH, HK, BH, cfirst * 4050, geo["nph"], geo["nx"], geo["num"],
                                             geo["den"], Sp, 4096, 4096, 0]  # fmt: skip
            pc[c.x][c.y] = [n]
            pw[c.x][c.y] = [p, n, BH, NC, geo["nph"], geo["nx"], geo["num"], geo["den"]] + geo["head_mask"][p]
        hifi4 = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True,
                                             math_approx_mode=False, dst_full_sync_en=False)  # fmt: skip
        Os = ttnn._ttnn.operations.experimental.fabric_mux.KernelBuildOptLevel.Os

        def kd(src, on, cta, rta, cfg, defines=(), crt=None, opt=None):
            kw = dict(kernel_source=inline_source(os.path.join(KDIR, src)),
                      source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE, core_ranges=on, compile_time_args=cta,
                      defines=list(defines), runtime_args=rta, config=cfg)  # fmt: skip
            if crt is not None:
                kw["common_runtime_args"] = crt
            if opt is not None:
                kw["opt_level"] = opt
            return ttnn.KernelDescriptor(**kw)

        kernels = [
            kd("dataflow/reader_chunk_gdn_prep.cpp", prod_set, prep_reader_ct, pr, ttnn.ReaderConfigDescriptor(),
               [("GDN_FUSED_PRODUCER", "1")], opt=Os),
            kd("compute/chunk_gdn_prep.cpp", prod_set, prep_compute_ct, pc, hifi4,
               [("GDN_HOIST_RECONFIG", "1"), ("GDN_DL_MINUS_ONE", "1")]),
            kd("dataflow/writer_chunk_gdn_fused.cpp", prod_set, fused_writer_ct, pw, ttnn.WriterConfigDescriptor(),
               crt=head_table),
            kd("dataflow/reader_chunk_gdn_scan.cpp", rcv_set, receiver_ct, rr, ttnn.ReaderConfigDescriptor(),
               [("GDN_FUSED_RECEIVER", "1")], crt=producer_table),
            kd("compute/chunk_gdn_scan.cpp", rcv_set, ct_scan, rc, hifi4),
            kd("dataflow/writer_chunk_gdn_scan.cpp", rcv_set, scan_writer_ct, rw, ttnn.WriterConfigDescriptor()),
        ]  # fmt: skip
        assert len(prod) == P and len(rcv) == R
        return ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)
