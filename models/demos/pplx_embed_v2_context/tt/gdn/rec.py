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
from models.demos.pplx_embed_v2_context.tt import placement

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "rec")
PRIM = ttnn._ttnn.operations.transformer
F32, B16 = 4096, 2048
# CB indices (fcb:: in the factory; the 7 hand-off indices are kernels/rec/dataflow/chunk_gdn_handoff.hpp's)
CB = dict(Tinv=13, vbeta=14, nkd=18, qdecay=19, intra=20, dl=22, kdec_t=24, u=17, q=0, k=1, v=2, g=3, beta=4, eye=5,
          tril=6, ones=7, S=8, decay=9, decay_exp=10, decayfac=11, lmask=12, kbeta=15, kdec=16, vnew=11, out=16,
          s2=21, ointer=23, supd=25, stmp=26, final_s=27, scr1=28, scr2=29, scr3=30, s3=31)  # fmt: skip
MASK_TILES, SEM_READY, SEM_INIT, SEM_VALID, TAG = 3, 0, 1, 2, 0x47444E01
PROD_STAGGER, RCV_WAIT = 4050, 5400
# TIMING PROBES ONLY (wrong numerics): "skiptinv" = producers skip the T_inv solve (T_inv:= I); "skipxfer" =
# producers skip sending nkd / q_decay / k_dec_t (12 of 19 hand-off tiles; receivers read stale slots)
REC_DBG = os.environ.get("PPLX_REC_DBG", "")
# A/B: call-time override of the scan fidelity ("" = the instance's PPLX_REC_SCAN_FID)
SCAN_FID_OVR = ""
PREP_FID_OVR = ""
# receivers' scan with operand reuse (matmul_block, bit-identical; kernels/rec/compute/chunk_gdn_math.hpp
# scan_step_block). Default OFF: not validated.
SCAN_BLOCK = os.environ.get("PPLX_REC_SCAN_BLOCK", "0") == "1"
# receivers run ILV independent row chains interleaved (kernels GDN_ILV). Applies when
# the exact row reset is on, s0 is zero (in-kernel), chunk 32, and NC / ILV is a whole number of original rows.
# Default OFF: not validated. 0 / 1 = off.
ILV = int(os.environ.get("PPLX_REC_ILV", "0"))
# producers pack negN in bf16 (CB s3, unused by the SFPU-solve prep) and the SFPU solve reads L as Float16_b
# (one SFPLOADI per L element instead of two). Numerics change.
# Ct == 1 only. Default ON; revert: PPLX_REC_TINV_BF16=0.
TINV_BF16 = os.environ.get("PPLX_REC_TINV_BF16", "1") == "1"
# with ILV = 2, the receivers fuse the two chains' steps phase by phase (scan_step2); hand-off slots 4, the state
# FIFO 4 states, ointer / vnew / out pairs. Default off, do not enable: can hang with
# ILV=2 + DECAY_PRE + TINV_BF16 at B32, and no gain.
ILV_FUSE = os.environ.get("PPLX_REC_ILV_FUSE", "0") == "1"
# probe: hand-off slots override (0 = the geometry's nbuf, 2 at the bench shapes). Default 0.
# WY hand-off (u = T_inv @ v_beta, w = T_inv @ nkd formed by the producers; the receiver step is v_new = u + w@S
# in one DST pass: no diff block, no diff->vnew drain). Numerics change. Ct == 1 SFPU solve only. Default OFF.
WY = os.environ.get("PPLX_REC_WY", "0") == "1"
# build the producer / receiver core sets from maximal rectangles (x runs per row, merged down equal runs)
# instead of one single-core range per core; dispatch writes CB configs / binaries / go per range. Default ON:
# bit-identical, op traced 319 -> 273 us (32x64) and 541 -> 498 us (32x128).
RECT = os.environ.get("PPLX_REC_RECT", "1") == "1"
# bf16 hand-off for the receiver's srcB operands (T_inv, nkd, q_decay, intra, k_dec_t, dl + the receivers'
# identity). At HiFi2 / LoFi a matmul reads only the top 7 mantissa bits of srcB, so the products are the same up to
# bf16 rounding; v_beta / S / diff / v_new (srcA) stay fp32. Only when the call's scan fidelity is <= HiFi2 (which the
# model picks by row length: REC_FID_SHORT), the plain fused path (no WY / SCAN_BLOCK / ILV), Ct == 1.
# Default ON: full model, B8 11.534 -> 11.445, B16 21.033 -> 20.876 ms (RECT alone: no model gain,
# the launch is hidden behind the previous op there).
HO16 = os.environ.get("PPLX_REC_HO16", "1") == "1"
# receiver step order diff -> vnew -> snew -> o (hides the state pack->unpack drain under o; bit-identical)
# Default ON with gated_deltanet.V2_DECAY_PRE (the pair pays: B8 11.323 -> 11.252,
# B16 20.659 -> 20.484 ms; ORD alone is noise because the producers bind, DECAY_PRE alone is noise because the receivers do).
ORD = os.environ.get("PPLX_REC_ORD", "1") == "1"
# probe: allow HO16 together with WY (w in the nkd slot is a srcB operand like nkd; u stays fp32 srcA)
HO16_WY = os.environ.get("PPLX_REC_HO16_WY", "0") == "1"


# hand-off of image calls (placement.active): 0 = multicast, 1 = unicasts, 2 = posted unicasts (no ack wait: VALID is ordered
# behind the data on the same VC). All other calls use 1. Bit-identical.
TRANSPORT = int(os.environ.get("PPLX_REC_TRANSPORT", "2"))
LIGHT_ZONES = 0  # profiler probe: 1 = no zones in the prep compute kernel, 2 = only there (the binaries must fit the config buffer)
# image calls: prep outputs packed four per DST acquire. Bit-identical.
PREP_BATCH = os.environ.get("PPLX_REC_PREP_BATCH", "1") == "1"


def _rect_set(cores):
    rows = {}
    for c in cores:
        rows.setdefault(c.y, []).append(c.x)
    runs = []  # (x0, x1, y)
    for y in sorted(rows):
        xs = sorted(set(rows[y]))
        x0 = prev = xs[0]
        for x in xs[1:]:
            if x != prev + 1:
                runs.append((x0, prev, y))
                x0 = x
            prev = x
        runs.append((x0, prev, y))
    rects = []  # [x0, x1, y0, y1]
    for x0, x1, y in runs:
        for r in rects:
            if r[0] == x0 and r[1] == x1 and r[3] == y - 1:
                r[3] = y
                break
        else:
            rects.append([x0, x1, y, y])
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(a, c), ttnn.CoreCoord(b, d)) for a, b, c, d in rects])


NBUF = int(os.environ.get("PPLX_REC_NBUF", "0"))
FUSE_NBUF = int(os.environ.get("PPLX_REC_FUSE_NBUF", "4"))  # probe: hand-off slots under ILV_FUSE
_FIDS = {
    "4": ttnn.MathFidelity.HiFi4,
    "3": ttnn.MathFidelity.HiFi3,
    "2": ttnn.MathFidelity.HiFi2,
    "0": ttnn.MathFidelity.LoFi,
}


def _bits(f):
    return struct.unpack("<I", struct.pack("<f", float(f)))[0]


class GdnRec:
    def __init__(self, device, grid=None):
        self.device = device
        g = device.compute_with_storage_grid_size()
        self.gx, self.gy = g.x, g.y
        # sub-grid override (tests only): grid=(gx, gy) or PPLX_REC_GRID=GXxGY, clipped to the device
        sub = grid or tuple(int(t) for t in os.environ.get("PPLX_REC_GRID", "0x0").split("x"))
        if sub[0] and sub[1]:
            self.gx, self.gy = min(self.gx, sub[0]), min(self.gy, sub[1])
        self._plans = {}
        # A/B knobs (the prim pins HiFi4): producers' prep / receivers' scan fidelity
        fids = {
            "4": ttnn.MathFidelity.HiFi4,
            "3": ttnn.MathFidelity.HiFi3,
            "2": ttnn.MathFidelity.HiFi2,
            "0": ttnn.MathFidelity.LoFi,
        }
        self.prep_fid = fids[os.environ.get("PPLX_REC_PREP_FID", "3")]  # HiFi3 prep -1.8 % at 2x8192 (rel 5e-4)
        self.scan_fid = fids[os.environ.get("PPLX_REC_SCAN_FID", "3")]
        # A/B: SFPU approximate mode for the producers' prep (exp in decay / lmask, the T_inv solve)
        self.prep_approx = os.environ.get("PPLX_REC_PREP_APPROX", "0") == "1"
        # A/B: fidelity of the scan's st_o block alone (o is an output only): LoFi / HiFi2 / "" = scan's
        self.st_o_fid = os.environ.get("PPLX_REC_STO_FID", "")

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

    def __call__(
        self, q, k, v, g, beta, eye, tril, ones, masks, s0, HV, o_dtype=ttnn.float32, reset_chunks=0, fid="", dec=None
    ):
        # fid = call-time prep + scan fidelity ("2", "3",...; "" = the instance's);
        # gated_deltanet passes PPLX_REC_FID_SHORT for rows of S_pad <= PPLX_REC_FID_SHORT_MAX tokens.
        """reset_chunks: chunks per original row when rows are folded; the receivers replace the state
        entering every chunk c > 0 with c % reset_chunks == 0 by exact zeros (0 = off, the g-reset-only behavior)."""
        dev = self.device
        BH, NC = q.padded_shape[0], q.padded_shape[1]
        Ct, Kt, Vt = 1, q.padded_shape[-1] // 32, 4
        pl = self._plan(BH, NC, Vt)
        T = g.padded_shape[1]
        NV, nbuf = pl["nv"], pl["nbuf"]
        Vtl = Vt // NV
        cc, ck, cv, kc = Ct * Ct, Ct * Kt, Ct * Vt, Kt * Ct
        cvl, kvl = Ct * Vtl, Kt * Vtl
        rcv, prod = pl["rcv"], pl["prod"]
        P = len(prod)
        cr = _rect_set if RECT else (lambda cores: ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores]))
        rcv_set, prod_set, union_set = cr(rcv), cr(prod), cr(rcv + prod)
        dram = ttnn.DRAM_MEMORY_CONFIG
        o = ttnn.empty(
            (BH, NC, 32, Vt * 32),
            o_dtype,
            ttnn.TILE_LAYOUT,
            dev,
            placement.mem(dev, (BH, NC, 32, Vt * 32), o_dtype, "rec"),
        )
        fs = ttnn.empty((BH, Kt * 32, Vt * 32), ttnn.float32, ttnn.TILE_LAYOUT, dev, dram)
        # s0=None -> zero initial state formed in the scan compute (no s0 tensor / read); fs stands in for the
        # s0 accessor (same shape and format, never read then)
        s0_t = fs if s0 is None else s0

        cbs = []

        def add_cb(on, idx, n, nb=1, fmt=ttnn.float32):
            ts = {ttnn.float32: F32, ttnn.bfloat16: B16, ttnn.bfloat8_b: 1088}[fmt]
            cbs.append(ttnn.CBDescriptor(total_size=n * nb * ts, core_ranges=on, format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=idx, data_format=fmt, page_size=ts)]))  # fmt: skip

        # ILV_FUSE: whole pairs of hand-off items resident + the next pair in flight (decided before il below)
        fuse_pre = (
            ILV == 2
            and ILV_FUSE
            and Ct == 1
            and s0 is None
            and reset_chunks
            and NC % 2 == 0
            and (NC // 2) % reset_chunks == 0
            and not SCAN_BLOCK
        )
        if fuse_pre:
            nbuf = max(nbuf, FUSE_NBUF)  # must stay even (pairs never wrap a ring)
            assert nbuf % 2 == 0, nbuf
        if NBUF > nbuf:
            nbuf = NBUF
        scan_fid_eff = _FIDS[fid or SCAN_FID_OVR] if (fid or SCAN_FID_OVR) else self.scan_fid
        ho16 = (
            HO16
            and Ct == 1
            and (not WY or HO16_WY)
            and not self.st_o_fid
            and not SCAN_BLOCK
            and ILV <= 1
            and not fuse_pre
            and scan_fid_eff in (ttnn.MathFidelity.HiFi2, ttnn.MathFidelity.LoFi)
        )
        for name, n in (
            ("vbeta", cv),
            ("nkd", ck),
            ("qdecay", ck),
            ("intra", cc),
            ("kdec_t", kc),
            ("dl", 1),
            ("Tinv", cc),
        ):
            add_cb(union_set, CB[name], n, nbuf, ttnn.bfloat16 if (ho16 and name != "vbeta") else ttnn.float32)
        add_cb(union_set, CB["u"], MASK_TILES + 1)
        b16 = ttnn.bfloat16
        # q / k / v CBs in the inputs' format (bf16, or bfp8_b with PPLX_GDN_QKV_OUT_BFP8: the reader pages at the
        # CB's tile size and every prep consumer reconfigures its unpacker from the CB format)
        few = placement.active() and dec is not None and Ct == 1 and ILV <= 1
        rs = 2  # item slots of the producers' input CBs
        add_cb(prod_set, CB["q"], ck, rs, q.dtype)
        add_cb(prod_set, CB["k"], ck, rs, k.dtype)
        add_cb(prod_set, CB["v"], cv, rs, v.dtype)
        assert q.dtype == k.dtype == v.dtype and q.dtype in (b16, ttnn.bfloat8_b)
        add_cb(prod_set, CB["g"], Ct, 2)
        add_cb(prod_set, CB["beta"], Ct, rs)
        # dec (PPLX_GDN_DECAY_PRE): the reader produces decay / decay_exp / decayfac / scr1 (decay_row) from the
        # gates' dec tensor; double-buffered so the next item's reads overlap this item's prep
        dpre = dec is not None
        assert not dpre or Ct == 1
        il = (
            ILV
            if (
                ILV > 1
                and Ct == 1
                and s0 is None
                and reset_chunks
                and NC % ILV == 0
                and (NC // ILV) % reset_chunks == 0
                and not SCAN_BLOCK
            )
            else 0
        )
        dnb = rs if dpre else 1
        fuse = bool(il == 2 and ILV_FUSE)
        assert fuse == fuse_pre, (fuse, fuse_pre)
        tb16 = TINV_BF16 and Ct == 1 and REC_DBG != "skiptinv"
        wy = WY and tb16 and not SCAN_BLOCK and not ILV_FUSE  # the WY prep uses the bf16-negN solve branch
        for name, n in (("eye", cc), ("tril", cc), ("ones", cc), ("S", 1), ("decay", Ct), ("decay_exp", Ct),
                        ("decayfac", Ct + 1), ("lmask", cc), ("kbeta", ck), ("kdec", ck), ("s2", 1), ("ointer", 1),
                        ("supd", ck), ("stmp", ck), ("final_s", 1), ("scr1", Ct), ("scr2", 1), ("scr3", cc), ("s3", 1)):  # fmt: skip
            add_cb(
                prod_set,
                CB[name],
                n,
                dnb if name in ("decay", "decay_exp", "decayfac", "scr1") else 1,
                b16 if (name == "s3" and tb16) else ttnn.float32,
            )
        if not il:
            add_cb(rcv_set, CB["S"], kvl)
        add_cb(rcv_set, CB["vnew"], cvl * (2 if fuse else 1))
        add_cb(rcv_set, CB["out"], cvl, 4 if fuse else 2, o_dtype)
        # ILV: s2 is the state FIFO of il + 1 states (S and s3 unused: same bytes as before at il = 2)
        for name, n in (
            ("s2", kvl * (4 if fuse else (il + 1 if il else 1))),
            ("ointer", cvl * (2 if fuse else 1)),
            ("final_s", kvl),
            ("eye", 1),
        ) + ((("s3", kvl),) if not il else ()):
            add_cb(rcv_set, CB[name], n, 1, ttnn.bfloat16 if (ho16 and name == "eye") else ttnn.float32)
        sems = [ttnn.SemaphoreDescriptor(id=i, core_type=ttnn.CoreType.WORKER, core_ranges=union_set, initial_value=0)
                for i in range(SEM_VALID + nbuf)]  # fmt: skip

        acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        prep_reader_ct = (
            [Ct, Kt, Vt] + acc(q) + acc(k) + acc(v) + acc(g) + acc(beta) + [1, 0] + (acc(dec) if dpre else [])
        )  # v_flat, qk_flat
        prep_compute_ct = [Ct, Kt, Vt, 0, _bits(1.0), _bits(1e-6)]  # qk_norm off, scale 1
        credit_off = MASK_TILES * F32
        tr = TRANSPORT if placement.active() else 1
        # with several receivers per head (one image) the first chunks decide: no staggered start of the producers
        stagger = 0 if placement.active() and NV > 1 else PROD_STAGGER
        fused_writer_ct = [
            Ct,
            Kt,
            Vt,
            SEM_VALID,
            SEM_INIT,
            nbuf,
            NV,
            CB["u"],
            credit_off,
            int(tr != 0),
            int(tr == 2),
            TAG,
        ]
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
                rr_rt[c.x][c.y] = [
                    h,
                    vi,
                    NC,
                    s0_t.buffer_address(),
                    pl["n_init"][h],
                    RCV_WAIT,
                    BH,
                    nph,
                    nx,
                    num,
                    den,
                    0,
                    int(s0 is None),
                ]
                sc_rt[c.x][c.y] = [NC, int(reset_chunks), int(s0 is None)]
                sw_rt[c.x][c.y] = [h, vi, NC, o.buffer_address(), fs.buffer_address()]
        pr_rt, pc_rt, fw_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for p in range(P):
            c = prod[p]
            its = pl["items"][p]
            n_items, c_first = len(its), (its[0][1] if its else 0)
            pr_rt[c.x][c.y] = [p, n_items, q.buffer_address(), k.buffer_address(), v.buffer_address(),
                               g.buffer_address(), beta.buffer_address(), NC, HV, 0, BH, c_first * stagger, nph,
                               nx, num, den, T, F32, F32, 0] + ([dec.buffer_address()] if dpre else [])  # fmt: skip
            pc_rt[c.x][c.y] = [n_items]
            fw_rt[c.x][c.y] = [p, n_items, BH, NC, nph, nx, num, den] + pl["head_mask"][p]

        cc_cfg = lambda fid, ap=False: ttnn.ComputeConfigDescriptor(
            math_fidelity=fid, fp32_dest_acc_en=True, math_approx_mode=ap
        )
        K = lambda name, src, cores, ct, rt, cfg, **kw: ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, src),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=ct,
            runtime_args=rt,
            config=cfg,
            **kw,
        )
        os_level = getattr(ttnn, "KernelBuildOptLevel", None)
        if os_level is None:
            from ttnn._experimental.fabric_mux import KernelBuildOptLevel as os_level
        kernels = [
            K("prep_reader", "dataflow/reader_chunk_gdn_prep.cpp", prod_set, prep_reader_ct, pr_rt,
              ttnn.ReaderConfigDescriptor(), defines=[("GDN_FUSED_PRODUCER", "1")] + ([("GDN_DECAY_PRE", "1")] if dpre else [])
              + [(f"GDN_DBG_{f.upper()}", "1") for f in ("noread", "nosettle") if f in REC_DBG]
              + ([("GDN_ILV", str(il))] if il else []),
              opt_level=os_level.Os),
            K("prep_compute", "compute/chunk_gdn_prep.cpp", prod_set, prep_compute_ct, pc_rt, cc_cfg(_FIDS[fid or PREP_FID_OVR] if (fid or PREP_FID_OVR) else self.prep_fid, self.prep_approx),
              defines=[("GDN_HOIST_RECONFIG", "1"), ("GDN_TINV_SFPU", "1")] + ([("GDN_DECAY_PRE", "1")] if dpre else [])
              + ([("GDN_DBG_SKIP_TINV", "1")] if REC_DBG == "skiptinv" else [])
              + ([("GDN_DST_TILES", "4")] if few and PREP_BATCH else [])
              + ([("GDN_NO_ZONES", "1")] if LIGHT_ZONES == 1 else [])
              + ([("GDN_DBG_PREPNOP", "1")] if ("prepnop" in REC_DBG or "allnop" in REC_DBG) else []) + ([("GDN_TINV_BF16", "1")] if tb16 else []) + ([("GDN_WY", "1")] if wy else [])),
            K("fused_writer", "dataflow/writer_chunk_gdn_fused.cpp", prod_set, fused_writer_ct, fw_rt,
              ttnn.WriterConfigDescriptor(), common_runtime_args=head_table,
              defines=([("GDN_DBG_SKIP_XFER", "1")] if REC_DBG == "skipxfer" else []) + ([("GDN_HO16", "1")] if ho16 else [])),
            K("receiver_reader", "dataflow/reader_chunk_gdn_scan.cpp", rcv_set, receiver_ct, rr_rt,
              ttnn.ReaderConfigDescriptor(), defines=[("GDN_FUSED_RECEIVER", "1")] + ([("GDN_HO16", "1")] if ho16 else []), common_runtime_args=producer_table),
            K("scan_compute", "compute/chunk_gdn_scan.cpp", rcv_set, ct_scan, sc_rt, cc_cfg(_FIDS[fid or SCAN_FID_OVR] if (fid or SCAN_FID_OVR) else self.scan_fid),
              defines=([("GDN_O_BF16", "1")] if o_dtype != ttnn.float32 else [])  # bf16 or bfp8 o: packer switch at st_o
              + ([("GDN_SCAN_BLOCK", "1")] if SCAN_BLOCK and not self.st_o_fid else [])
              + ([("GDN_ST_O_FID", self.st_o_fid)] if self.st_o_fid else [])
              + ([("GDN_ILV", str(il))] if il else []) + ([("GDN_ILV_FUSE", "1")] if fuse else [])
              + ([("GDN_WY", "1")] if wy else []) + ([("GDN_HO16", "1")] if ho16 else [])
              + ([("GDN_ORD", "1")] if ORD else []) + ([("GDN_DBG_SKIP_OS", "1")] if REC_DBG == "skipos" else [])
              + ([("GDN_DBG_SCANNOP", "1")] if ("scannop" in REC_DBG or "allnop" in REC_DBG) else [])),
            K("scan_writer", "dataflow/writer_chunk_gdn_scan.cpp", rcv_set, scan_writer_ct, sw_rt,
              ttnn.WriterConfigDescriptor(), defines=[("GDN_ILV", str(il))] if il else []),
        ]  # fmt: skip
        if LIGHT_ZONES == 2:
            for i, kd in enumerate(kernels):
                if i != 1:
                    kd.defines = list(kd.defines) + [("GDN_NO_ZONES", "1")]
        ttnn.generic_op(
            [q, k, v, g, beta, eye, tril, ones, masks]
            + ([] if s0 is None else [s0])
            + ([dec] if dpre else [])
            + [o, fs],
            ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs),
        )
        return o, fs
