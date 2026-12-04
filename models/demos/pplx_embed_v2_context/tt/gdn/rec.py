# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""GDN fused recurrence as a ttnn.generic_op: a Python port of ttnn's chunk_gdn_fused program factory
(ttnn/cpp/ttnn/operations/transformer/chunk_gated_delta_rule/device/chunk_gdn_fused_program_factory.cpp) with the
kernels copied to ./kernels/rec (paths absolute from __file__), so the model can change them (o format, epilogues).
Geometry, placement and the producer map come from the op's own Python oracles (chunk_gdn_fused_geometry /
_placement / _pool_home_producers / _item_map), so the core map is exactly the prim's.

Inputs as the conv2 path calls the prim: q, k head-major [BH, NC, 32, 128] bf16 (pre-normed, qk_norm off), v flat
[B, S, HV*128] bf16, g / beta [B, S, HV] fp32, the 4 constant tiles, s0 [BH, 128, 128] fp32. Chunk 32 only.
"""

from __future__ import annotations

import os
import struct

import ttnn

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "rec")
PRIM = ttnn._ttnn.operations.transformer
F32, B16 = 4096, 2048
# CB indices (fcb:: in the factory; the 7 hand-off indices are kernels/rec/dataflow/chunk_gdn_handoff.hpp's)
CB = dict(Tinv=13, vbeta=14, nkd=18, qdecay=19, intra=20, dl=22, kdec_t=24, u=17, q=0, k=1, v=2, g=3, beta=4, eye=5,
          tril=6, ones=7, S=8, decay=9, decay_exp=10, decayfac=11, lmask=12, kbeta=15, kdec=16, vnew=11, out=16,
          s2=21, ointer=23, supd=25, stmp=26, final_s=27, scr1=28, scr2=29, scr3=30, s3=31)  # fmt: skip
MASK_TILES, SEM_READY, SEM_INIT, SEM_VALID, TAG = 3, 0, 1, 2, 0x47444E01
PROD_STAGGER, RCV_WAIT = 4050, 5400


def _bits(f):
    return struct.unpack("<I", struct.pack("<f", float(f)))[0]


class GdnRec:
    def __init__(self, device):
        self.device = device
        g = device.compute_with_storage_grid_size()
        self.gx, self.gy = g.x, g.y
        self._plans = {}
        self.prep_fid = ttnn.MathFidelity.HiFi3  # producers' prep
        self.scan_fid = ttnn.MathFidelity.HiFi3  # receivers' scan

    def fits(self, BH, NC, Vt=4):
        """True when the op's default fused geometry exists for (BH, NC) on this grid (the port's precondition)."""
        return PRIM.chunk_gdn_fused_geometry(self.gx, self.gy, BH, NC, Vt)[0] >= 1

    def _plan(self, BH, NC, Vt):
        key = (BH, NC, Vt)
        if key in self._plans:
            return self._plans[key]
        nv, np_, placement, nbuf, _, _, _, pxnum = PRIM.chunk_gdn_fused_geometry(self.gx, self.gy, BH, NC, Vt)
        assert nv >= 1, f"no fused geometry for BH={BH} NC={NC}"
        rcv, prod = PRIM.chunk_gdn_fused_placement(self.gx, self.gy, BH, nv, np_, placement)
        P = len(prod)
        if placement == 2:
            nph = PRIM.chunk_gdn_fused_pool_home_producers(self.gx, self.gy, BH, nv, np_)
            nx, num, den = P - BH * nph, (pxnum if P - BH * nph else 0), (np_ if P - BH * nph else 1)
        else:
            nph, nx, num, den = np_, 0, 0, 1
        items, _owner = PRIM.chunk_gdn_fused_item_map(BH, NC, nph, nx, num, den)
        assert sum(len(i) for i in items) == BH * NC and len(items) == P
        mask_words = (BH + 31) // 32
        n_init = [0] * BH
        head_mask = [[0] * mask_words for _ in range(P)]
        for p in range(P):
            for h, _c in items[p]:
                w = head_mask[p][h // 32]
                if not (w >> (h % 32)) & 1:
                    head_mask[p][h // 32] = w | (1 << (h % 32))
                    n_init[h] += 1
        plan = dict(nv=nv, nbuf=nbuf, rcv=[ttnn.CoreCoord(x, y) for x, y in rcv], prod=[ttnn.CoreCoord(x, y) for x, y in prod],
                    nph=nph, nx=nx, num=num, den=den, items=items, n_init=n_init, head_mask=head_mask)  # fmt: skip
        self._plans[key] = plan
        return plan

    def __call__(self, q, k, v, g, beta, eye, tril, ones, masks, s0, HV, reset_chunks=0, short=False):
        """q / k / v: bf16 or bfp8_b (one format). s0: initial state, or None for zeros formed in the scan compute (no
        s0 tensor, no s0 read). reset_chunks: chunks per original row when rows are folded; the receivers replace the
        state entering every chunk c > 0 with c % reset_chunks == 0 by exact zeros (0 = off). short: prep and scan at
        HiFi2 (rows of at most 2048 tokens) instead of HiFi3."""
        o_dtype = ttnn.bfloat8_b  # the gated norm reads o in bfp8
        dev = self.device
        BH, NC = q.padded_shape[0], q.padded_shape[1]
        Ct, Kt, Vt = 1, q.padded_shape[-1] // 32, 4
        pl = self._plan(BH, NC, Vt)
        NV, nbuf = pl["nv"], pl["nbuf"]
        Vtl = Vt // NV
        cc, ck, cv, kc = Ct * Ct, Ct * Kt, Ct * Vt, Kt * Ct
        cvl, kvl = Ct * Vtl, Kt * Vtl
        rcv, prod = pl["rcv"], pl["prod"]
        P = len(prod)
        cr = lambda cores: ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
        rcv_set, prod_set, union_set = cr(rcv), cr(prod), cr(rcv + prod)
        dram = ttnn.DRAM_MEMORY_CONFIG
        o = ttnn.empty((BH, NC, 32, Vt * 32), o_dtype, ttnn.TILE_LAYOUT, dev, dram)
        fs = ttnn.empty((BH, Kt * 32, Vt * 32), ttnn.float32, ttnn.TILE_LAYOUT, dev, dram)
        s0_t = fs if s0 is None else s0  # stands in for the s0 accessor (same shape and format; never read then)

        cbs = []

        def add_cb(on, idx, n, nb=1, fmt=ttnn.float32):
            ts = {ttnn.float32: F32, ttnn.bfloat16: B16, ttnn.bfloat8_b: 1088}[fmt]
            cbs.append(ttnn.CBDescriptor(total_size=n * nb * ts, core_ranges=on, format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=idx, data_format=fmt, page_size=ts)]))  # fmt: skip

        for name, n in (("vbeta", cv), ("nkd", ck), ("qdecay", ck), ("intra", cc), ("kdec_t", kc), ("dl", 1), ("Tinv", cc)):
            add_cb(union_set, CB[name], n, nbuf)
        add_cb(union_set, CB["u"], MASK_TILES + 1)
        b16 = ttnn.bfloat16
        # q / k / v CBs in the inputs' format (the reader pages at the CB's tile size and every prep consumer
        # reconfigures its unpacker from the CB format)
        add_cb(prod_set, CB["q"], ck, 2, q.dtype)
        add_cb(prod_set, CB["k"], ck, 2, k.dtype)
        add_cb(prod_set, CB["v"], cv, 2, v.dtype)
        assert q.dtype == k.dtype == v.dtype and q.dtype in (b16, ttnn.bfloat8_b)
        add_cb(prod_set, CB["g"], Ct, 2)
        add_cb(prod_set, CB["beta"], Ct, 2)
        for name, n in (("eye", cc), ("tril", cc), ("ones", cc), ("S", 1), ("decay", Ct), ("decay_exp", Ct),
                        ("decayfac", Ct + 1), ("lmask", cc), ("kbeta", ck), ("kdec", ck), ("s2", 1), ("ointer", 1),
                        ("supd", ck), ("stmp", ck), ("final_s", 1), ("scr1", Ct), ("scr2", 1), ("scr3", cc), ("s3", 1)):  # fmt: skip
            # s3 carries negN in bf16 to the SFPU solve (GDN_TINV_BF16)
            add_cb(prod_set, CB[name], n, 1, b16 if name == "s3" else ttnn.float32)
        add_cb(rcv_set, CB["S"], kvl)
        add_cb(rcv_set, CB["vnew"], cvl)
        add_cb(rcv_set, CB["out"], cvl, 2, o_dtype)
        for name, n in (("s2", kvl), ("ointer", cvl), ("final_s", kvl), ("eye", 1), ("s3", kvl)):
            add_cb(rcv_set, CB[name], n)
        sems = [ttnn.SemaphoreDescriptor(id=i, core_type=ttnn.CoreType.WORKER, core_ranges=union_set, initial_value=0)
                for i in range(SEM_VALID + nbuf)]  # fmt: skip

        acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        prep_reader_ct = [Ct, Kt, Vt] + acc(q) + acc(k) + acc(v) + acc(g) + acc(beta) + [1, 0]  # v_flat, qk_flat
        prep_compute_ct = [Ct, Kt, Vt, 0, _bits(1.0), _bits(1e-6)]  # qk_norm off, scale 1
        credit_off = MASK_TILES * F32
        fused_writer_ct = [Ct, Kt, Vt, SEM_VALID, SEM_INIT, nbuf, NV, CB["u"], credit_off, 1, 0, TAG]
        ct_scan = [Ct, Kt, Vtl, Vt]
        receiver_ct = ct_scan + acc(s0_t) + [SEM_READY, SEM_VALID, SEM_INIT, CB["u"], credit_off, nbuf, TAG]
        scan_writer_ct = ct_scan + acc(o) + acc(fs)

        def vxy(c):
            w = dev.worker_core_from_logical_core(c)
            return w.x | (w.y << 8)

        producer_table = [0] * ((P + 1) // 2)
        for p in range(P):
            producer_table[p // 2] |= vxy(prod[p]) << (16 * (p % 2))
        head_words = 1 + (NV + 1) // 2
        head_table = [0] * (BH * head_words)
        rr_rt, sc_rt, sw_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        nph, nx, num, den = pl["nph"], pl["nx"], pl["num"], pl["den"]
        for h in range(BH):
            cs = rcv[h * NV : (h + 1) * NV]
            tl = ttnn.CoreCoord(min(c.x for c in cs), min(c.y for c in cs))
            br = ttnn.CoreCoord(max(c.x for c in cs), max(c.y for c in cs))
            # writer on NOC_1 (Blackhole): multicast rectangle from bottom-right to top-left
            head_table[h * head_words] = vxy(br) | (vxy(tl) << 16)
            for vi in range(NV):
                c = cs[vi]
                head_table[h * head_words + 1 + vi // 2] |= vxy(c) << (16 * (vi % 2))
                rr_rt[c.x][c.y] = [h, vi, NC, s0_t.buffer_address(), pl["n_init"][h], RCV_WAIT, BH, nph, nx, num, den, 0,
                                   int(s0 is None)]
                sc_rt[c.x][c.y] = [NC, int(reset_chunks), int(s0 is None)]
                sw_rt[c.x][c.y] = [h, vi, NC, o.buffer_address(), fs.buffer_address()]
        pr_rt, pc_rt, fw_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        T = g.padded_shape[1]
        for p in range(P):
            c = prod[p]
            its = pl["items"][p]
            n_items, c_first = len(its), (its[0][1] if its else 0)
            pr_rt[c.x][c.y] = [p, n_items, q.buffer_address(), k.buffer_address(), v.buffer_address(),
                               g.buffer_address(), beta.buffer_address(), NC, HV, 0, BH, c_first * PROD_STAGGER, nph,
                               nx, num, den, T, F32, F32, 0]  # fmt: skip
            pc_rt[c.x][c.y] = [n_items]
            fw_rt[c.x][c.y] = [p, n_items, BH, NC, nph, nx, num, den] + pl["head_mask"][p]

        fast_fid = ttnn.MathFidelity.HiFi2 if short else None
        cc_cfg = lambda fid: ttnn.ComputeConfigDescriptor(math_fidelity=fid, fp32_dest_acc_en=True, math_approx_mode=False)
        K = lambda name, src, cores, ct, rt, cfg, **kw: ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, src), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores, compile_time_args=ct, runtime_args=rt, config=cfg, **kw,
        )
        os_level = getattr(ttnn, "KernelBuildOptLevel", None)
        if os_level is None:
            from ttnn._experimental.fabric_mux import KernelBuildOptLevel as os_level
        kernels = [
            K("prep_reader", "dataflow/reader_chunk_gdn_prep.cpp", prod_set, prep_reader_ct, pr_rt,
              ttnn.ReaderConfigDescriptor(), defines=[("GDN_FUSED_PRODUCER", "1")], opt_level=os_level.Os),
            K("prep_compute", "compute/chunk_gdn_prep.cpp", prod_set, prep_compute_ct, pc_rt, cc_cfg(fast_fid or self.prep_fid),
              defines=[("GDN_HOIST_RECONFIG", "1"), ("GDN_TINV_SFPU", "1"), ("GDN_TINV_BF16", "1")]),
            K("fused_writer", "dataflow/writer_chunk_gdn_fused.cpp", prod_set, fused_writer_ct, fw_rt,
              ttnn.WriterConfigDescriptor(), common_runtime_args=head_table),
            K("receiver_reader", "dataflow/reader_chunk_gdn_scan.cpp", rcv_set, receiver_ct, rr_rt,
              ttnn.ReaderConfigDescriptor(), defines=[("GDN_FUSED_RECEIVER", "1")], common_runtime_args=producer_table),
            K("scan_compute", "compute/chunk_gdn_scan.cpp", rcv_set, ct_scan, sc_rt, cc_cfg(fast_fid or self.scan_fid),
              defines=[("GDN_O_BF16", "1")]),  # packer switch to the o format at st_o
            K("scan_writer", "dataflow/writer_chunk_gdn_scan.cpp", rcv_set, scan_writer_ct, sw_rt,
              ttnn.WriterConfigDescriptor()),
        ]  # fmt: skip
        ttnn.generic_op(
            [q, k, v, g, beta, eye, tril, ones, masks] + ([] if s0 is None else [s0]) + [o, fs],
            ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs),
        )
        return o, fs
