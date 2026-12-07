# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""QSA prefill (tt/qsa_prefill.py) on the 1x4 mesh vs the goldens / the fp32 oracle.

Run only through the board lock:
  tools/devjob.sh qsa_pf 1200 python models/autoports/qwen_qwen4_35b_a3b/tests/test_qsa_prefill.py [--layer 3]
      [--golden] [--chunked] [--time 4096 32768]
--golden: prefill_S4096 layer L one-shot (slot 0): o_proj sum over chips vs qsa.y, attention (pre-gate) vs
  qsa.attn_out; selection: (a) EXACT vs the top-512 of the device's own scores (stable sort, lower index on ties), (b)
  vs the golden selection: every differing group's golden score within tol of the golden 512th score, tol = 2 x the
  largest |device - golden| score error seen on that row (the score error comes from the bf16 x and bf16 kc);
  caches: kv / kc / tail rows vs qsa_ref.prefill_user on the device's own raw projections: placement + every value
  within 1 bf16 ulp (the fraction of bit-identical values is printed), tail exact (fp32 copy).
--chunked: the same 4096 tokens prefilled into slot 1 in chunks 1022 / 1026 / 1024 / 1024 (a group straddles the
  first boundary): output rows, selection and caches equal to the one-shot slot 0 run.
--time S..: random weights / x, one-shot prefill of S tokens, per-section device time (synchronized) vs floors.
"""

import argparse
import math
import sys
import time

import torch

from models.autoports.qwen_qwen4_35b_a3b.tt.mk import qsa_ref as R

GOLD = "/home/ubuntu/bringup/ref/goldens/prefill_S4096"


def pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    return torch.corrcoef(torch.stack([a, b]))[0, 1].item()


def ulp_bf16(x):
    """the bf16 ulp at |x| (fp32 tensor)"""
    e = torch.floor(torch.log2(x.abs().clamp_min(1e-30)))
    return torch.pow(2.0, e - 7)


def chips(ttnn, t):
    return [ttnn.to_torch(d) for d in ttnn.get_device_tensors(t)]


def top512_stable(s, cg):
    return set(s[:cg].sort(descending=True, stable=True).indices[: R.TOPK_G].tolist())


def dev_selection(ttnn, qp, S):
    """per row: (sparse, cg, selected group set) from the debug words + device scores (chip 0)"""
    rows = []
    for ci, (seld, sc) in enumerate(zip(qp.dbg["sel"], qp.dbg["scores"])):
        split = qp.dbg.get("split", [False] * (ci + 1))[ci]
        sws = [t.reshape(-1, 16).to(torch.int64) & 0xFFFFFFFF for t in chips(ttnn, seld)]
        scs = [t.float().reshape(sws[0].shape[0], -1) for t in chips(ttnn, sc)] if sc is not None else None
        nd = len(sws)
        # rows split across chips: row i was selected (and scored) on chip (i // 32) % nd only
        sw = torch.stack([sws[(i // 32) % nd if split else 0][i] for i in range(sws[0].shape[0])])
        scf = (torch.stack([scs[(i // 32) % nd if split else 0][i] for i in range(sw.shape[0])])
               if scs is not None else None)  # fmt: skip
        for i in range(sw.shape[0]):
            tau, gcut, cg, sp = (int(v) for v in sw[i, :4])
            if not sp:
                rows.append((0, cg, None, None))
                continue
            keys = scf[i, :cg].contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
            keys = torch.where(keys >= 0x80000000, torch.zeros_like(keys), keys)
            g = torch.arange(cg)
            sel = (keys > tau) | ((keys == tau) & (g <= gcut))
            rows.append((1, cg, set(torch.nonzero(sel).flatten().tolist()), scf[i, :cg]))
    return rows[:S]


# Bound on the device's k 1 / rms vs float64, derived (not fitted). Device arithmetic (qsa_pf_pro_compute.cpp): the
# squares (1 rounding each), an elementwise accumulation over the row's 8 tiles (0 + first tile is exact: 7 rounded
# adds), sfpu_reduce REDUCE_ROW over 32 columns (a 4-register tree add then 3 butterfly folds: 5 rounded adds per
# element path), * 1/256 (exact), + eps (1 rounding), the SFPU rsqrt. Every operand is positive, so the mean square's
# relative error is <= (1 + 7 + 5 + 1) eps_op = 14 eps_op; 1/sqrt halves it: 7 eps_op. eps_op = 2^-23 (one fp32 ulp:
# covers both round-to-nearest and truncating SFPU arithmetic). The rsqrt itself (_calculate_sqrt_body_ RECIPROCAL,
# constants 0x5f1110a0 / 2.2825186 / 2.2533049 + one Newton step), emulated exhaustively over x in [1, 4): max relative
# error 0.62 * 2^-23 with round-to-nearest, 1.0006 * 2^-23 with truncation. Total 7 + 1.0006 = 8.0006 fp32 ulp
# (first order; the second-order terms are ~1e-13).
RK_BOUND = (7 + 1.0006) * 2.0**-23


def xw_rk(ttnn, qp, n):
    """per chip: the device's raw projections [n, 3200] fp32, plus (prologue kernel, debug) the k unit's 1 / rms per row
    as column 3200"""
    xs = [t.float().reshape(-1, 3200)[:n] for t in chips(ttnn, qp.dbg["xw"])]
    if "rk" in qp.dbg:
        xs = [torch.cat([x, r.float().reshape(-1, 32)[:n, :1]], 1) for x, r in zip(xs, chips(ttnn, qp.dbg["rk"]))]
    return xs


def check_caches(ttnn, qp, st, slot, raw_xw, pos_end, w, label):
    """device caches of `slot` (tokens 0 .. pos_end-1) vs prefill_user on the device's raw projections.
    When the device's k 1 / rms is known (raw_xw column 3200), the oracle k rows take it in place of torch's RMSNorm
    reduction (the fp32 sum of squares is order-dependent: the device's order differs from torch's CPU order), so the
    reference reproduces the device's arithmetic and the 1-ulp check stays exact; that 1 / rms is checked separately
    against a float64 reference (RK_BOUND: derived from the device's summation depth and the SFPU rsqrt)."""
    from models.autoports.qwen_qwen4_35b_a3b.tt.qsa_prefill import C_END, C_IK, C_IQ, C_K, C_V

    bt = qp.state.bt[slot].long()
    kvd = chips(ttnn, st["kv"])
    kcd = chips(ttnn, st["kc"])
    tld = chips(ttnn, st["tail"])
    ok = True
    for c in range(len(kvd)):
        xr = raw_xw[c]
        uc = R.prefill_user(xr[:, C_K:C_V], xr[:, C_V:C_IQ], xr[:, C_IK:C_END], w)
        if xr.shape[1] > C_END:
            rk = xr[:pos_end, C_END]
            kx = xr[:pos_end, C_K:C_V]
            r64 = torch.rsqrt(kx.double().pow(2).mean(-1) + R.EPS)
            rrel = (rk.double() / r64 - 1).abs().max().item()
            r_ok = rrel <= RK_BOUND
            ok &= r_ok
            cs, sn = R.rope_cos_sin(torch.arange(pos_end))
            # information only (not a check): the end-to-end k rows vs torch's own fp32 RMSNorm order, in bf16 ulps
            t_ = torch.arange(pos_end)
            kv_dev = kvd[c].float().reshape(-1, 4, 512)[bt[t_ // 128] * 32 + (t_ % 128) // 4, t_ % 4][:, :256]
            e2e = ((kv_dev - uc.kv[:pos_end, :256]).abs() / ulp_bf16(uc.kv[:pos_end, :256])).max().item()
            print(f"  [{label}] chip {c}: (info) k rows vs torch-order RMSNorm: max {e2e:.3g} bf16 ulp")
            k_dev_order = R.rope((kx * rk[:, None]) * (1.0 + w.k_norm.float()), cs, sn)
            uc.kv[:pos_end, :256] = R.rnd(k_dev_order, torch.bfloat16)
            print(f"  [{label}] chip {c}: device k 1 / rms vs float64 max rel {rrel:.3g} (<= {RK_BOUND / 2.0**-23:.4f} fp32 ulp, derived: {r_ok}); "
                  f"oracle k rows use it")  # fmt: skip
        t = torch.arange(pos_end)
        page = bt[t // 128] * 32 + (t % 128) // 4
        dkv = kvd[c].float().reshape(-1, 4, 512)[page, t % 4]
        g = torch.arange(pos_end // 4)
        dkc = kcd[c].float()[bt[g // 32] * 32 + g % 32]
        dtl = tld[c].float().reshape(32, 4, 128)[slot, : pos_end % 4]
        r = {}
        for name, d, o in (("kv", dkv, uc.kv), ("kc", dkc, uc.kc)):
            err = (d - o).abs()
            within = (err <= ulp_bf16(o)).all().item()
            exact = (err == 0).float().mean().item()
            r[name] = (within, exact, err.max().item())
            if not within:  # diagnostics only: where the values past 1 ulp are
                bad = torch.nonzero(err > ulp_bf16(o))
                for e in bad[:4].tolist():
                    print(f"  [{label}] chip {c} {name} {e}: device {d[tuple(e)].item():.6g} oracle "
                          f"{o[tuple(e)].item():.6g} ulp {ulp_bf16(o[tuple(e)]).item():.3g} ({len(bad)} such)")  # fmt: skip
                    if name == "kv" and e[1] < 256:  # k: float64 reference of the same value (norm + RoPE)
                        t, j = e
                        x = xr[t, C_K:C_V].double()
                        nk = x * torch.rsqrt(x.pow(2).mean() + R.EPS) * (1.0 + w.k_norm.double())
                        f = (
                            torch.tensor(float(t)) * R.inv_freq()
                        ).double()  # the fp32 angle (HF), then exact cos / sin
                        c2 = torch.cat([f.cos(), f.cos()])
                        s2 = torch.cat([f.sin(), f.sin()])
                        rh = torch.cat([-nk[R.ROT // 2 : R.ROT], nk[: R.ROT // 2]])
                        ex = (nk[: R.ROT] * c2 + rh * s2)[j].item() if j < R.ROT else nk[j].item()
                        nk32 = R.rms(xr[t, C_K:C_V], w.k_norm)
                        print(f"      float64 {ex:.8g}; torch fp32 pre-bf16 {R.rope(nk32, *R.rope_cos_sin(torch.tensor(t)))[j].item():.8g}; "
                              f"norm factor fp32 vs f64 rel {((nk32.double() / nk).median() - 1).item():.3g}; "
                              f"|x c|, |y s| terms {abs((nk[: R.ROT] * c2)[j].item()) if j < R.ROT else 0:.4g}, "
                              f"{abs((rh * s2)[j].item()) if j < R.ROT else 0:.4g}")  # fmt: skip
            ok &= within
        tl_ok = torch.equal(dtl, uc.tail[: pos_end % 4])
        ok &= tl_ok
        print(f"  [{label}] chip {c}: kv within 1 ulp {r['kv'][0]} (bit-exact {r['kv'][1]:.5f}, max|d| "
              f"{r['kv'][2]:.3g}); kc within 1 ulp {r['kc'][0]} (bit-exact {r['kc'][1]:.5f}, max|d| {r['kc'][2]:.3g}); "
              f"tail exact {tl_ok}")  # fmt: skip
    return ok


def oracle_rows(raw_xw_c, w, rows, pos_base=0, use_sel=None):
    """fp32 oracle (qsa_ref math) of query rows `rows` (positions pos_base + row) of chip c from the device's raw
    projections raw_xw_c [T, 3200] (all tokens 0 .. T-1): -> attention (pre-gate) [len(rows), 4, 256], selection
    sets, oracle scores. use_sel: per row a group set (sparse rows) to attend instead of the oracle's own selection
    (the attention math checked apart from near-threshold selection flips)"""
    from models.autoports.qwen_qwen4_35b_a3b.tt.qsa_prefill import C_END, C_IK, C_IQ, C_K, C_V

    xr = raw_xw_c
    uc = R.prefill_user(xr[:, C_K:C_V], xr[:, C_V:C_IQ], xr[:, C_IK:C_END], w)
    out, sels, scs = [], [], []
    for i in rows:
        p = pos_base + i
        c, s = R.rope_cos_sin(torch.tensor(p))
        q = R.rope(R.rms(xr[p, :1024].reshape(4, 256), w.q_norm), c, s)
        qi = R.rope(R.rms(xr[p, C_IQ:C_IK].reshape(4, 128), w.iq_norm), c, s)
        cg = (p + 1) // 4
        sc = (qi @ uc.kc[:cg].T).relu().sum(0) / math.sqrt(R.IXD) if cg else torch.zeros(0)
        sel = R.select_groups(sc, cg)
        ssel = sel
        if use_sel is not None and use_sel[len(out)] is not None and cg > R.TOPK_G:
            ssel = torch.tensor(sorted(use_sel[len(out)]), dtype=torch.long)
        toks = (ssel[:, None] * 4 + torch.arange(4)).flatten()
        toks = torch.cat([toks, torch.arange(cg * 4, p + 1)]).sort().values
        kk, vv = uc.kv[toks, :256], uc.kv[toks, 256:]
        att = torch.softmax((q @ kk.T) * R.SCALE, dim=-1)
        out.append(att @ vv)
        sels.append(set(sel.tolist()) if cg > R.TOPK_G else None)
        scs.append(sc)
    return torch.stack(out), sels, scs


def check_q_mask(ttnn, qp, w, rows, pos0, S, label):
    """q16 (all chips) vs the oracle norm / RoPE on the device's raw projections (within 1 bf16 ulp + 1e-6 abs);
    the additive mask (chip 0) vs the device's selection inside the SDPA block map's visible blocks (exact)"""
    raw = [t.float().reshape(-1, 3200) for t in chips(ttnn, qp.dbg["xw"])]
    pos = pos0 + torch.arange(S)
    c, s_ = R.rope_cos_sin(pos)
    q_ok, q_worst = True, 0.0
    for ci, q16 in enumerate(chips(ttnn, qp.dbg["q16"])):
        o = R.rope(R.rms(raw[ci][:S, :1024].reshape(S, 4, 256), w.q_norm), c[:, None], s_[:, None]).permute(1, 0, 2)
        d = q16.float().reshape(4, -1, 256)[:, :S]
        err = (d - o).abs()
        q_ok &= bool((err <= ulp_bf16(o) + 1e-6).all())
        q_worst = max(q_worst, (err / (ulp_bf16(o) + 1e-6)).max().item())
    NEG = -1e29
    m_bad, m_rows, c0 = 0, 0, 0
    for m in qp.dbg["mask"]:
        md = chips(ttnn, m)[0].float().reshape(-1, m.shape[-1])
        n, Tp = md.shape
        qc = 128 if n % 128 == 0 else 32
        for i in range(n):
            if c0 + i >= S:
                break
            ib = i // qc
            pm = pos0 + c0 + min((ib + 1) * qc, S - c0) - 1
            vis = Tp  # the whole row: SDPA may ignore the block map (K/V chains) and read every block
            sp, cg, sel, _ = rows[c0 + i]
            p = pos0 + c0 + i
            exp = torch.full((vis,), NEG)
            exp[: p + 1] = 0.0
            if sp:
                allowed = torch.zeros(vis, dtype=torch.bool)
                allowed[4 * cg : p + 1] = True
                for g in sel:
                    allowed[4 * g : 4 * g + 4] = True
                exp = torch.where(allowed, 0.0, NEG)
            got = torch.where(md[i, :vis] < -1e20, NEG, md[i, :vis])
            m_rows += 1
            if not torch.equal(got, exp):
                m_bad += 1
                if m_bad <= 3:
                    j = torch.nonzero(got != exp).flatten()
                    print(f"  [{label}] mask row {c0 + i} (p {p}, cg {cg}, sparse {sp}): {len(j)} cols differ, first "
                          f"{j[:6].tolist()} got {md[i, j[:6]].tolist()}")  # fmt: skip
        c0 += n
    print(f"  [{label}] q16 within 1 ulp {q_ok} (worst {q_worst:.2f} ulp); mask rows {m_rows}, wrong {m_bad}")
    return q_ok and m_bad == 0


def decode_matvecs(ttnn, mesh, hw, wdtype="bf8"):
    """decode Matvecs (tt/mk/matvec.py, MkBuilder) of a QSA layer's qkv / o_proj as the decode layer builds them
    (layer.py QsaLayerWeights: per chip columns per head q | gate, then k, v, indexer) -> dense_src entry"""
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.builder import TILE, MkBuilder
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.matvec import Matvec, XFeed

    proj = hw["proj"].float()  # [4, 2048, 3200]: q heads | gates | k | v | indexer
    w_in = []
    for c in range(4):
        cols = sum(([proj[c, :, 256 * h : 256 * h + 256], proj[c, :, 1024 + 256 * h : 1280 + 256 * h]]
                    for h in range(4)), [])  # fmt: skip
        w_in.append(torch.cat(cols + [proj[c, :, 2048:]], 1))
    w_out = [hw["o"][c].float() for c in range(4)]
    out = {}
    for name, w in (("qsa_in", w_in), ("qsa_out", w_out)):
        b = MkBuilder(mesh, batch=1, rpb=3)
        K = w[0].shape[0]
        xd = ttnn.from_torch(torch.zeros(1, 1, b.tr, K), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                             tile=ttnn.Tile([b.tr, TILE]), device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                             mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip
        xf = b.add(XFeed("x", (4, 4), K, x_dram=xd))
        out[name] = b.add(Matvec(name, w, xf, wdtype=wdtype, out_dtype="bf16"))
        b.build()
        out[name + "_builder"] = b  # keeps the program's tensors alive
    return out


def run_golden(ttnn, mesh, args):
    from models.autoports.qwen_qwen4_35b_a3b.tt.device_state import DeviceState
    from models.autoports.qwen_qwen4_35b_a3b.tt.qsa_prefill import QsaPrefill, host_weights

    L = args.layer
    hw = host_weights(L)
    w = R.Weights(hw["q_norm"], hw["k_norm"], hw["iq_norm"], hw["ik_norm"])
    st = DeviceState(mesh, B=2, max_ctx=4096, layers=[L], qsa_weights={L: w})
    dsrc = None
    if args.decode_w:
        dsrc = {L: decode_matvecs(ttnn, mesh, hw)}
        print(f"golden L{L}: projection / o_proj weights gathered from decode bf8 Matvecs (no prefill copy)")
    qp = QsaPrefill(mesh, st, layers=[L], host_w={L: hw}, debug=True, wdtype=args.wdtype, dense_src=dsrc,
                    prologue_kernel=args.kpath[0] == "1", mask_tiles=args.kpath[1] == "1",
                    mask_bf8=args.kpath[2:] != "0")  # fmt: skip
    print(f"golden L{L}: weights {args.wdtype}, prologue kernel {args.kpath[0]}, mask tiles {args.kpath[1]}, "
          f"bf8 mask {args.kpath[2:] != '0'}")  # fmt: skip
    gd = torch.load(f"{GOLD}/layer_{L:02d}.pt", map_location="cpu", mmap=True)
    S = 4096
    x = gd["attn_gr.x"].float()
    xd = ttnn.to_device(ttnn.from_torch(x.reshape(1, 1, S, 2048), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)), mesh)  # fmt: skip
    t0 = time.time()
    y = qp(L, xd, slot=0, pos0=0, S=S)
    ttnn.synchronize_device(mesh)
    print(f"one-shot S={S}: {time.time() - t0:.2f} s (incl. compile)")
    ys = chips(ttnn, y)
    ysum = sum(t.float().reshape(S, 2048) for t in ys)
    gy = gd["qsa.y"].float()
    ok = True
    p_y = pcc(ysum, gy)
    gain = (ysum.double().flatten() @ gy.double().flatten() / (gy.double().flatten() @ gy.double().flatten())).item()
    print(f"weights {args.wdtype}: y least-squares gain {gain:.5f}")
    att_c = [torch.cat([chips(ttnn, o)[c].float().reshape(4, -1, 256) for o in qp.dbg["attn"]], 1) for c in range(4)]
    att_all = torch.cat([a.permute(1, 0, 2).reshape(S, 1024) for a in att_c], 1)
    p_a = pcc(att_all, gd["qsa.attn_out"].float())
    print(f"y pcc {p_y:.6f} max|err| {(ysum - gy).abs().max().item():.4g} (|y| max {gy.abs().max().item():.3g}); "
          f"attn_out pcc {p_a:.6f}")  # fmt: skip
    ok &= p_y > 0.995 and p_a > 0.995
    rows = dev_selection(ttnn, qp, S)
    ok &= check_q_mask(ttnn, qp, w, rows, 0, S, "one-shot")
    # selection
    gsel = gd["qsa.selected"]
    iq_g = gd["qsa.idx_q"].float()  # [S, 4, 128]
    kc_g = gd["qsa.idx_ckeys_new"].float()  # [1024, 128]
    n_sp = n_exact_self = n_eq_gold = 0
    worst = 0.0
    bad = 0
    for i, (sp, cg, sel, sdev) in enumerate(rows):
        if not sp:
            continue
        n_sp += 1
        n_exact_self += sel == top512_stable(sdev, cg)
        sg = torch.relu(iq_g[i] @ kc_g[:cg].T).sum(0) / math.sqrt(R.IXD)
        gs = gsel[i]
        gs = gs[(gs >= 0) & (gs < 4 * cg)]
        gold = set((gs // 4).unique().tolist())
        if sel == gold:
            n_eq_gold += 1
            continue
        thr = sg.sort(descending=True).values[R.TOPK_G - 1].item()
        tol = 2 * (sdev - sg).abs().max().item()
        diff = sel ^ gold
        dmax = max(abs(sg[g].item() - thr) for g in diff)
        worst = max(worst, dmax / tol)
        if dmax > tol:
            bad += 1
            if bad <= 5:
                print(f"  row {i}: {len(diff)} groups differ, max |s - s512| {dmax:.4g} > tol {tol:.4g}")
    ok &= n_exact_self == n_sp and bad == 0
    print(
        f"selection: {n_sp} sparse rows; device == exact top-512 of its own scores: {n_exact_self}/{n_sp}; "
        f"== golden: {n_eq_gold}/{n_sp}; rows with an unexplained flip: {bad} (worst flip at {worst:.2f} x tol)"
    )
    raw_xw = xw_rk(ttnn, qp, S)
    ok &= check_caches(ttnn, qp, st.qsa[L], 0, raw_xw, S, w, "one-shot")
    # golden cache values (fp32 reference from fp32 x): pcc only (bf16 x)
    kvd0 = chips(ttnn, st.qsa[L]["kv"])[0].float().reshape(-1, 4, 512)
    t = torch.arange(S)
    print(
        f"  kv k vs golden k_new pcc {pcc(kvd0[st.bt[0, t // 128].long() * 32 + (t % 128) // 4, t % 4][:, :256], gd['qsa.k_new'][:, 0]):.6f}"
    )
    if args.chunked:
        qp.dbg.clear()
        outs, sels, xws = [], [], []
        p0 = 0
        for n in (1022, 1026, 1024, 1024):
            Sp = (n + 31) // 32 * 32
            xc = torch.zeros(Sp, 2048)
            xc[:n] = x[p0 : p0 + n]
            xcd = ttnn.to_device(ttnn.from_torch(xc.reshape(1, 1, Sp, 2048), dtype=ttnn.bfloat16,
                                                 layout=ttnn.TILE_LAYOUT,
                                                 mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)), mesh)  # fmt: skip
            qp.dbg.clear()
            yc = qp(L, xcd, slot=1, pos0=p0, S=n)
            outs.append(sum(t.float().reshape(Sp, 2048) for t in chips(ttnn, yc))[:n])
            rc = dev_selection(ttnn, qp, n)
            ok &= check_q_mask(ttnn, qp, w, rc, p0, n, f"chunk at {p0}")
            sels += rc
            xws.append(xw_rk(ttnn, qp, n))
            p0 += n
        yc = torch.cat(outs)
        dsel = sum(1 for a, b in zip(sels, rows) if a[0] != b[0] or a[2] != b[2])
        raw_c = [torch.cat([xw[c] for xw in xws]) for c in range(4)]
        same_raw = all(torch.equal(raw_c[c], raw_xw[c][:S]) for c in range(4))
        print(f"chunked: y pcc vs one-shot {pcc(yc, ysum):.7f} max|d| {(yc - ysum).abs().max().item():.4g}; "
              f"selection rows differing {dsel}; raw projections identical {same_raw}")  # fmt: skip
        ok &= dsel == 0 and pcc(yc, ysum) > 0.99999
        ok &= check_caches(ttnn, qp, st.qsa[L], 1, raw_c, S, w, "chunked")
        bt = st.bt.long()
        kv = chips(ttnn, st.qsa[L]["kv"])[0].reshape(-1, 4, 512)
        tt_ = torch.arange(S)
        a0 = kv[bt[0, tt_ // 128] * 32 + (tt_ % 128) // 4, tt_ % 4]
        a1 = kv[bt[1, tt_ // 128] * 32 + (tt_ % 128) // 4, tt_ % 4]
        kc = chips(ttnn, st.qsa[L]["kc"])[0]
        g = torch.arange(S // 4)
        c0_ = kc[bt[0, g // 32] * 32 + g % 32]
        c1_ = kc[bt[1, g // 32] * 32 + g % 32]
        print(f"chunked caches == one-shot caches: kv {torch.equal(a0, a1)} kc {torch.equal(c0_, c1_)}")
        ok &= torch.equal(a0, a1) and torch.equal(c0_, c1_)
    if args.padded:
        ok &= run_padded(ttnn, mesh, args, L, hw, w, x, dsrc)
    return ok


def run_padded(ttnn, mesh, args, L, hw, w, x, dsrc):
    """bucketed lengths: N tokens in a B-row bucket (rows >= N random garbage) into slot 1 vs the unpadded run of the
    same N tokens into slot 0: output rows < N, selection rows < N, kv / kc caches of tokens < N and the tail equal"""
    from models.autoports.qwen_qwen4_35b_a3b.tt.device_state import DeviceState
    from models.autoports.qwen_qwen4_35b_a3b.tt.qsa_prefill import QsaPrefill

    ok = True
    st = DeviceState(mesh, B=2, max_ctx=4096, layers=[L], qsa_weights={L: w})
    qp = QsaPrefill(mesh, st, layers=[L], host_w={L: hw}, debug=True, wdtype=args.wdtype, dense_src=dsrc)
    g = torch.Generator().manual_seed(7)
    for N, B in ((1000, 1024), (3000, 4096)):
        ys, sels = [], []
        # the unpadded reference at rows rounded to 128: the same SDPA chunks (128 / 256) as the bucket (3008 rows fall
        # back to 32 / 128: another softmax accumulation order, 2 bf16 ulp in y)
        for slot, rows in ((0, (N + 127) // 128 * 128), (1, B)):
            xc = torch.randn(rows, 2048, generator=g) * 3.0
            xc[:N] = x[:N]
            xd = ttnn.to_device(ttnn.from_torch(xc.reshape(1, 1, rows, 2048), dtype=ttnn.bfloat16,
                                                layout=ttnn.TILE_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)),
                                mesh)  # fmt: skip
            y = qp(L, xd, slot=slot, pos0=0, S=N)
            ys.append(sum(t.float().reshape(rows, 2048) for t in chips(ttnn, y))[:N])
            sels.append(dev_selection(ttnn, qp, N))
        bt = st.bt.long()
        t = torch.arange(N)
        kv = chips(ttnn, st.qsa[L]["kv"])
        kc = chips(ttnn, st.qsa[L]["kc"])
        tl = chips(ttnn, st.qsa[L]["tail"])
        gg = torch.arange(N // 4)
        same = True
        for c in range(4):
            k4 = kv[c].reshape(-1, 4, 512)
            same &= torch.equal(
                k4[bt[0, t // 128] * 32 + (t % 128) // 4, t % 4], k4[bt[1, t // 128] * 32 + (t % 128) // 4, t % 4]
            )
            same &= torch.equal(kc[c][bt[0, gg // 32] * 32 + gg % 32], kc[c][bt[1, gg // 32] * 32 + gg % 32])
            t3 = tl[c].float().reshape(32, 4, 128)
            same &= torch.equal(t3[0, : N % 4], t3[1, : N % 4])
        dsel = sum(1 for a, b in zip(sels[0], sels[1]) if a[0] != b[0] or a[2] != b[2])
        p_y = pcc(ys[0], ys[1])
        print(f"padded N={N} in {B}: y rows < N pcc vs unpadded {p_y:.7f} max|d| {(ys[0] - ys[1]).abs().max().item():.3g}; "
              f"selection rows differing {dsel}; caches (kv, kc, tail) of tokens < N equal {same}")  # fmt: skip
        ok &= same and dsel == 0 and p_y > 0.99999
    # real-row output vs pad count: S = 200 at Sp = 256 / 512 / 1024 (pad rows zero, as the generator's input)
    N = 200
    ys = []
    for Sp in (256, 512, 1024):
        xc = torch.zeros(Sp, 2048)
        xc[:N] = x[:N]
        xd = ttnn.from_torch(xc.reshape(1, 1, Sp, 2048), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                             mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip
        y = qp(L, xd, slot=0, pos0=0, S=N)
        ys.append(sum(t.float().reshape(Sp, 2048) for t in chips(ttnn, y))[:N])
    for Sp, yv in zip((512, 1024), ys[1:]):
        d = (yv - ys[0]).abs().max().item()
        print(f"pad count: S={N} at Sp={Sp} vs Sp=256: real rows max|d| {d:.3g} (pcc {pcc(yv, ys[0]):.7f})")
        ok &= d == 0.0
    # the generator's shape: 3000 tokens as 1024-row bucket chunks 1024 / 1024 / 952 (the last padded; context buckets
    # 1024, 2048, 4096) into slot 1 vs one unpadded 3000-token call into slot 0
    N, chunks = 3000, (1024, 1024, 952)
    ys, sels = [], []
    rows0 = (N + 127) // 128 * 128  # the same SDPA chunks as the buckets (see above)
    xd = ttnn.from_torch(torch.cat([x[:N], torch.zeros(rows0 - N, 2048)]).reshape(1, 1, rows0, 2048),
                         dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                         mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip
    y = qp(L, xd, slot=0, pos0=0, S=N)
    ys.append(sum(t.float().reshape(rows0, 2048) for t in chips(ttnn, y))[:N])
    sels.append(dev_selection(ttnn, qp, N))
    yc, sc, p0 = [], [], 0
    for n in chunks:
        xc = torch.randn(1024, 2048, generator=g) * 3.0
        xc[:n] = x[p0 : p0 + n]
        xd = ttnn.from_torch(xc.reshape(1, 1, 1024, 2048), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                             device=mesh, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip
        y = qp(L, xd, slot=1, pos0=p0, S=n)
        yc.append(sum(t.float().reshape(1024, 2048) for t in chips(ttnn, y))[:n])
        sc += dev_selection(ttnn, qp, n)
        p0 += n
    ys.append(torch.cat(yc))
    sels.append(sc)
    bt = st.bt.long()
    t = torch.arange(N)
    gg = torch.arange(N // 4)
    same = True
    for c, (kv, kc, tl) in enumerate(zip(chips(ttnn, st.qsa[L]["kv"]), chips(ttnn, st.qsa[L]["kc"]),
                                         chips(ttnn, st.qsa[L]["tail"]))):  # fmt: skip
        k4 = kv.reshape(-1, 4, 512)
        same &= torch.equal(
            k4[bt[0, t // 128] * 32 + (t % 128) // 4, t % 4], k4[bt[1, t // 128] * 32 + (t % 128) // 4, t % 4]
        )
        same &= torch.equal(kc[bt[0, gg // 32] * 32 + gg % 32], kc[bt[1, gg // 32] * 32 + gg % 32])
        t3 = tl.float().reshape(32, 4, 128)
        same &= torch.equal(t3[0, : N % 4], t3[1, : N % 4])
    dsel = sum(1 for a, b in zip(sels[0], sels[1]) if a[0] != b[0] or a[2] != b[2])
    p_y = pcc(ys[0], ys[1])
    print(f"padded chunks {chunks} (1024-row buckets) vs one-shot {N}: y pcc {p_y:.7f} max|d| "
          f"{(ys[0] - ys[1]).abs().max().item():.3g}; selection rows differing {dsel} (sparse rows "
          f"{sum(r[0] for r in sels[1])}); caches equal {same}")  # fmt: skip
    ok &= same and dsel == 0 and p_y > 0.99999
    qp.release()
    return ok


def run_buckets(ttnn, mesh, args):
    """no program compiles after QsaPrefill.warm: warm (row buckets x context buckets up to max_ctx), then prompts of
    assorted chunk lengths / positions (partial chunks, positions not multiples of 4 / 128, contexts across bucket
    edges); the mesh's program-cache entry count must not change, and nothing stays allocated after release()"""
    import time

    from models.autoports.qwen_qwen4_35b_a3b.tt.device_state import DeviceState
    from models.autoports.qwen_qwen4_35b_a3b.tt.qsa_prefill import QsaPrefill, ctx_bucket, random_host_weights

    buckets, max_ctx = (128, 512, 1024, 2048), 8192
    hw = random_host_weights(0)
    w = R.Weights(hw["q_norm"], hw["k_norm"], hw["iq_norm"], hw["ik_norm"])
    st = DeviceState(mesh, B=2, max_ctx=max_ctx, layers=[3], qsa_weights={3: w})
    qp = QsaPrefill(mesh, st, layers=[3], host_w={3: hw})
    t0 = time.time()
    nw = qp.warm(3, slot=1, buckets=buckets, max_ctx=max_ctx)
    ttnn.synchronize_device(mesh)
    print(f"buckets: warm {nw} calls (row buckets {buckets}, contexts <= {max_ctx}) {time.time() - t0:.1f} s")
    n0 = mesh.num_program_cache_entries()
    g = torch.Generator().manual_seed(3)
    ok = True
    # prompts as chunk lists (slot 0): partial chunks, odd positions, a context crossing every power of two
    prompts = [[1000, 130, 3, 2000, 517, 128, 1500, 2048, 600], [127, 1], [2048, 2048, 2048, 2045], [5, 4000 - 2048, 2]]
    for pr in prompts:
        pos0 = 0
        for S in pr:
            S = min(S, 2048)
            Sp = next(b for b in buckets if b >= S)
            x = torch.randn(Sp, 2048, generator=g)
            # host tilize + upload (a device-side tilize of the test's input would itself compile per shape)
            xd = ttnn.to_device(ttnn.from_torch(x.reshape(1, 1, Sp, 2048), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)), mesh)  # fmt: skip
            n0 = mesh.num_program_cache_entries()  # only the QSA call is counted
            y = qp(3, xd, slot=0, pos0=pos0, S=S)
            ttnn.deallocate(y)
            ttnn.deallocate(xd)
            n1 = mesh.num_program_cache_entries()
            if n1 != n0:
                print(f"  buckets: chunk pos0 {pos0} S {S} (Sp {Sp}, context bucket {ctx_bucket(pos0 + S, Sp)}): "
                      f"{n1 - n0} new program(s)")  # fmt: skip
                ok = False
                n0 = n1
            pos0 += S
        qp.release()
    print(f"buckets: no program compiled after warm-up {ok} ({sum(len(p) for p in prompts)} chunks)")
    return ok


class LiteRaw:
    """--rand-lite (1M contexts on a ~25 GB host budget): one chip's raw projections kept as the k | v and indexer-k
    columns of every token (+ the k 1 / rms column) and the full rows of the checked query rows only; indexes like
    the [T, 3200 (+1)] tensor for the patterns oracle_rows / check_caches use"""

    def __init__(self, parts, full_rows):
        from models.autoports.qwen_qwen4_35b_a3b.tt.qsa_prefill import C_END, C_IK, C_IQ, C_K

        self.C_K, self.C_IQ, self.C_IK, self.C_END = C_K, C_IQ, C_IK, C_END
        nkv, nik = C_IQ - C_K, C_END - C_IK  # compact parts: k | v, indexer k, [1 / rms]
        cat = torch.cat(parts)
        self.kv, self.ik = cat[:, :nkv], cat[:, nkv : nkv + nik]
        self.rk = cat[:, nkv + nik :] if cat.shape[1] > nkv + nik else None
        self.full = full_rows  # {position: [3200 (+1)] row}
        self.shape = (self.kv.shape[0], C_END + (1 if self.rk is not None else 0))

    def __getitem__(self, key):
        r, cs = key
        if isinstance(cs, int):
            assert cs == self.C_END and self.rk is not None, cs
            return self.rk[r, 0] if not isinstance(r, int) else self.rk[r, 0].item()
        a = cs.start or 0
        b = cs.stop if cs.stop is not None else self.shape[1]
        if isinstance(r, int) and r in self.full:
            return self.full[r][a:b]
        if self.C_K <= a and b <= self.C_IQ:
            return self.kv[r, a - self.C_K : b - self.C_K]
        if self.C_IK <= a and b <= self.C_END:
            return self.ik[r, a - self.C_IK : b - self.C_IK]
        raise KeyError(f"LiteRaw: columns {a}:{b} kept only for the checked rows")


def run_rand(ttnn, mesh, args):
    """random weights / x: S tokens as `chunks` (slot 0); sampled rows (chip 0..3) vs the oracle on the device's raw
    projections: attention pcc, selection (exact vs own scores; vs oracle within tol = 2 x the row's score error)"""
    from models.autoports.qwen_qwen4_35b_a3b.tt.device_state import DeviceState
    from models.autoports.qwen_qwen4_35b_a3b.tt.qsa_prefill import C_IK, C_IQ, C_K, QsaPrefill, random_host_weights

    chunks = args.rand
    S = sum(chunks)
    hw = random_host_weights(0)
    if args.tie:  # compressed keys with zero RoPE dims (k_layernorm weight 1 + w = 0 there) and x periodic in 37 groups
        hw["ik_norm"][: R.ROT] = -1.0
    w = R.Weights(hw["q_norm"], hw["k_norm"], hw["iq_norm"], hw["ik_norm"])
    st = DeviceState(mesh, B=1, max_ctx=S, layers=[3], qsa_weights={3: w})
    qp = QsaPrefill(
        mesh,
        st,
        layers=[3],
        host_w={3: hw},
        debug=True,
        mask_tiles=bool(args.rand_mask_tiles),
        prologue_kernel=bool(args.rand_mask_tiles),
    )
    g = torch.Generator().manual_seed(1)
    if args.rand_lite:  # x per chunk (S x 2048 fp32 is 8.6 GB at 1M); tie: one period of 37 groups
        per = torch.randn(37 * 4, 2048, generator=g)

        def xrows(a, b):
            return per[torch.arange(a, b) % (37 * 4)] if args.tie else torch.randn(b - a, 2048, generator=g)

    else:
        x = torch.randn(S, 2048, generator=g)
        if args.tie:
            x = x[torch.arange(S) % (37 * 4)].clone()

        def xrows(a, b):
            return x[a:b]

    p0 = 0
    ok = True
    raw = [[] for _ in range(4)]
    full = [{} for _ in range(4)]  # --rand-lite: the checked rows' full projections per chip
    checks = []
    for ci, n in enumerate(chunks):
        Sp = (n + 31) // 32 * 32
        xc = torch.zeros(Sp, 2048)
        xc[:n] = xrows(p0, p0 + n)
        xd = ttnn.to_device(ttnn.from_torch(xc.reshape(1, 1, Sp, 2048), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)), mesh)  # fmt: skip
        qp.dbg.clear()
        qp(3, xd, slot=0, pos0=p0, S=n)
        rows = sorted(set([0, n - 1, n // 2] + torch.randint(0, n, (13,), generator=g).tolist()))
        checked = not args.rand_check_last or ci >= len(chunks) - args.rand_check_last
        for c, t in enumerate(xw_rk(ttnn, qp, n)):
            if args.rand_lite:  # k | v, indexer k, 1 / rms of every token; full rows of the checked rows only
                if checked:
                    for r in rows:
                        full[c][p0 + r] = t[r].clone()
                t = torch.cat([t[:, C_K:C_IQ], t[:, C_IK:]], 1)  # compact: k | v (512), indexer k (128), [1 / rms]
            raw[c].append(t)
        if checked:  # (long contexts: the last chunks)
            dsel = dev_selection(ttnn, qp, n)
            att = [torch.cat([chips(ttnn, o)[c].float().reshape(4, -1, 256) for o in qp.dbg["attn"]], 1)
                   for c in range(4)]  # fmt: skip
            checks.append((p0, rows, [dsel[i] for i in rows], [a[:, rows].permute(1, 0, 2) for a in att]))
        print(f"rand chunk {ci} at {p0} (n {n}) done", flush=True)
        p0 += n
    raw = [LiteRaw(r, full[c]) for c, r in enumerate(raw)] if args.rand_lite else [torch.cat(r) for r in raw]
    worst_p, worst_r, n_sel, n_self, n_eq, bad = 1.0, 0.0, 0, 0, 0, 0
    for p0, rows, dsel, att in checks:
        for c in range(4):
            o, sels, scs = oracle_rows(raw[c], w, rows, p0, use_sel=[d[2] for d in dsel])
            o_own = oracle_rows(raw[c], w, rows, p0)[0]
            worst_own = min(getattr(run_rand, "worst_own", 1.0), pcc(att[c], o_own))
            run_rand.worst_own = worst_own
            for ri, r in enumerate(rows):
                if pcc(att[c][ri], o[ri]) < 0.9999:
                    print(f"    chip {c}", end="")
                    print(f"    chunk at {p0} row {r}: pcc vs oracle (device sel) {pcc(att[c][ri], o[ri]):.5f}, "
                          f"(own sel) {pcc(att[c][ri], o_own[ri]):.5f}, sparse {dsel[ri][0]}")  # fmt: skip
            worst_p = min(worst_p, pcc(att[c], o))
            worst_r = max(worst_r, ((att[c] - o).norm() / o.norm()).item())
            if c:
                continue
            for (sp, cg, sel, sdev), osel, sc in zip(dsel, sels, scs):
                if not sp:
                    continue
                n_sel += 1
                n_self += sel == top512_stable(sdev, cg)
                if sel == osel:
                    n_eq += 1
                    continue
                thr = sc.sort(descending=True).values[R.TOPK_G - 1].item()
                tol = 2 * (sdev - sc).abs().max().item()
                if max(abs(sc[gg].item() - thr) for gg in sel ^ osel) > tol:
                    bad += 1
    print(f"rand {chunks}{' (tie case)' if args.tie else ''}: sampled rows attention pcc (worst chip/chunk) {worst_p:.6f} (vs the oracle's own selection {run_rand.worst_own:.6f}), rel err {worst_r:.2e}; selection rows {n_sel}: "
          f"exact vs own scores {n_self}, == oracle {n_eq}, unexplained flips {bad}")  # fmt: skip
    # attention vs the oracle over the DEVICE's selection (flips are checked separately above). Tie case: x periodic
    # -> the output barely varies across rows and pcc measures bf16 noise only; there the bound is the plain case's
    # relative error x 2 (same arithmetic), recorded in run_rand.plain_rel
    if args.tie:
        ok &= worst_r < 2 * getattr(run_rand, "plain_rel", 0.0)
    else:
        run_rand.plain_rel = worst_r
        ok &= worst_p > 0.999
    ok &= n_self == n_sel and bad == 0
    ok &= check_caches(ttnn, qp, st.qsa[3], 0, raw, S, w, "rand")
    return ok


def run_time(ttnn, mesh, args):
    from models.autoports.qwen_qwen4_35b_a3b.tt.device_state import DeviceState
    from models.autoports.qwen_qwen4_35b_a3b.tt.qsa_prefill import QsaPrefill, random_host_weights

    for S in args.time:
        hw = random_host_weights(0)
        w = R.Weights(hw["q_norm"], hw["k_norm"], hw["iq_norm"], hw["ik_norm"])
        st = DeviceState(mesh, B=1, max_ctx=S, layers=[3], qsa_weights={3: w})
        g = torch.Generator().manual_seed(1)
        x = torch.randn(1, 1, S, 2048, generator=g)
        xd = ttnn.to_device(ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)), mesh)  # fmt: skip
        variants = [("ttnn prologue + ttnn scores + RM mask", dict(score_kernel=False, mask_tiles=False,
                                                                   prologue_kernel=False)),
                    ("ttnn prologue + score kernel + RM mask", dict(score_kernel=True, mask_tiles=False,
                                                                    prologue_kernel=False)),
                    ("all kernels, bf16 tile mask", dict(mask_bf8=False)),
                    ("all kernels (prologue, score, bf8 tile mask)", dict()),
                    ("all kernels, rows NOT split across chips", dict(nosplit=True)),
                    ("all kernels, rows split across chips (QSA_PF_SPLIT)", dict(split=True)),
                    ("all kernels, fixed matmul config (QSA_PF_FIXED_MM)", dict(fixed_mm=True)),
                    ("all kernels, split + fixed matmul config", dict(split=True, fixed_mm=True)),
                    ("all kernels, split with fine work units (QSA_PF_FINE)", dict(split=True, fixed_mm=True,
                                                                               fine=True)),
                    ("all kernels, split, fine, fast mask (QSA_PF_FASTMASK)", dict(split=True, fixed_mm=True, fine=True,
                                                                               fastmask=True))]  # fmt: skip
        variants += [(f"all kernels, SDPA chunks {qk}", dict(sdpa_chunks=qk)) for qk in args.sdpa_chunks]
        variants += [(f"all kernels, SDPA query rows per call {c}", dict(q_chunk=c)) for c in args.sdpa_rows]
        if args.sdpa_sweep:  # SDPA knobs on the stock op: K / V / mask cut to the chunk's causal extent
            variants += [("all kernels, SDPA K/V cut to the chunk's keys (QSA_PF_KSLICE)", dict(kslice=True))]
            variants += [(f"all kernels, SDPA K/V cut, query rows per call {c}", dict(kslice=True, q_chunk=c))
                         for c in args.sdpa_rows]  # fmt: skip
            variants += [(f"all kernels, SDPA K/V cut, chunks {qk}", dict(kslice=True, sdpa_chunks=qk))
                         for qk in args.sdpa_chunks]  # fmt: skip
            # compute-limit bounds (outputs differ): which of FPU fidelity / DEST width / SFPU exp limits the stock op
            variants += [
                ("BOUND SDPA K/V cut, LoFi", dict(kslice=True, sdpa_ck=("LoFi", True))),
                ("BOUND SDPA K/V cut, bf16 DEST (no fp32 acc)", dict(kslice=True, sdpa_ck=("HiFi2", False))),
                ("BOUND SDPA K/V cut, LoFi + bf16 DEST", dict(kslice=True, sdpa_ck=("LoFi", False))),
                ("BOUND SDPA K/V cut, exp approx", dict(kslice=True, bound={"sdpa_exp_approx": True})),
                (
                    "BOUND SDPA K/V cut, bf16 DEST + exp approx",
                    dict(kslice=True, sdpa_ck=("HiFi2", False), bound={"sdpa_exp_approx": True}),
                ),
                ("BOUND SDPA, bf16 DEST (no K/V cut)", dict(sdpa_ck=("HiFi2", False))),
            ]
        if args.bounds:  # timing bounds (outputs wrong): which part of select + mask / SDPA costs what
            variants += [("BOUND selt: no selection (mask tiles only)", dict(bound={"selt_phase": 1})),
                         ("BOUND selt: selection only (no mask tiles)", dict(bound={"selt_phase": 2})),
                         ("BOUND selt: neither (launch + score reads)", dict(bound={"selt_phase": 3})),
                         ("BOUND SDPA causal, no mask", dict(bound={"sdpa": "causal"})),
                         ("BOUND SDPA full, no mask", dict(bound={"sdpa": "nomask_full"}))]  # fmt: skip
        if args.decode_w:
            variants += [("all kernels, own bf8 weights", dict(wdtype="bf8")),
                         ("all kernels, weights gathered from the decode bf8 Matvecs", dict(decode_w=True))]  # fmt: skip
        if S > 8192:  # the row-major-mask path takes > 1 s there; bf16 tile mask measured (201-203 ms at 32K)
            variants = [v for v in variants if "RM mask" not in v[0] and "bf16 tile mask" not in v[0]]
        if args.sdpa_sweep:
            variants = [v for v in variants if "SDPA" in v[0] or v[0].startswith("all kernels (")]
        elif args.bounds_only:
            variants = [v for v in variants if v[0].startswith("BOUND") or v[0].startswith("all kernels (")
                        or "split" in v[0] or "fixed matmul" in v[0] or "fine" in v[0]]  # fmt: skip
        for name, kw in variants:
            try:
                kw = dict(kw)
                nosplit, split = kw.pop("nosplit", False), kw.pop("split", False)
                fixed_mm, fine = kw.pop("fixed_mm", False), kw.pop("fine", False)
                fastmask = kw.pop("fastmask", False)
                kslice = kw.pop("kslice", False)
                sdpa_ck = kw.pop("sdpa_ck", None)
                if kw.pop("decode_w", False):
                    # built only for this variant: the decode builders hold L1 buffers (parked during prefill in the
                    # generator) that clash with the 32K selection CB; the gather cost does not depend on S
                    if S > 8192:
                        print(f"S={S} [{name}]: skipped (decode L1 not parked in this test; gather cost is per layer, "
                              f"see S <= 8192)")  # fmt: skip
                        continue
                    kw["dense_src"] = {3: decode_matvecs(ttnn, mesh, hw)}
                qp = QsaPrefill(mesh, st, layers=[3], host_w={3: hw}, **kw)
                qp.split = (qp.split or split) and not nosplit
                qp.fixed_mm = qp.fixed_mm or fixed_mm
                qp.fine = qp.fine or fine
                qp.fastmask = qp.fastmask or fastmask
                qp.kslice = qp.kslice or kslice
                if sdpa_ck is not None:
                    qp.ck_sdpa = ttnn.init_device_compute_kernel_config(
                        mesh.arch(), math_fidelity=getattr(ttnn.MathFidelity, sdpa_ck[0]), math_approx_mode=False,
                        fp32_dest_acc_en=sdpa_ck[1], packer_l1_acc=False)  # fmt: skip
                qp(3, xd, slot=0, pos0=0, S=S)  # compile / L1 fit check
            except Exception as e:  # noqa: BLE001  (a variant that does not fit is reported, the others still run)
                print(f"S={S} [{name}]: FAILED to run: {str(e).splitlines()[0][:200]}")
                continue
            for it in range(2):
                qp.prof = {} if it == 1 else None
                ttnn.synchronize_device(mesh)
                t0 = time.time()
                qp(3, xd, slot=0, pos0=0, S=S)
                ttnn.synchronize_device(mesh)
                dt = time.time() - t0
            print(f"S={S} [{name}]: {dt * 1e3:.1f} ms per QSA layer (2nd run, synchronized sections)")
            for k, v in (qp.prof or {}).items():
                print(f"   {k:28s} {v * 1e3:9.2f} ms")
            del qp
        del st


def run_long_cmp(ttnn, mesh, args):
    """QSA_PF_LONG (context-independent select / mask scratch) == the in-L1 path, bitwise: random weights / x, a
    context of S = sum of --long-cmp tokens in chunks of --long-chunk; every chunk run with qp.long off, then on (the
    cache writes do not depend on the selection): per-row selection words (tau, gcut, cg, sparse), attention output
    and 8 sampled mask tile-rows equal"""
    from models.autoports.qwen_qwen4_35b_a3b.tt.device_state import DeviceState
    from models.autoports.qwen_qwen4_35b_a3b.tt.qsa_prefill import QsaPrefill, random_host_weights

    S, n = args.long_cmp, args.long_chunk
    hw = random_host_weights(0)
    w = R.Weights(hw["q_norm"], hw["k_norm"], hw["iq_norm"], hw["ik_norm"])
    st = DeviceState(mesh, B=1, max_ctx=S, layers=[3], qsa_weights={3: w})
    qp = QsaPrefill(mesh, st, layers=[3], host_w={3: hw}, debug=True)
    g = torch.Generator().manual_seed(2)
    ok, nsparse = True, 0
    for p0 in range(0, S, n):
        x = torch.randn(n, 2048, generator=g)
        xd = ttnn.to_device(ttnn.from_torch(x.reshape(1, 1, n, 2048), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)), mesh)  # fmt: skip
        got = []
        for lng in (False, True):
            qp.long = lng
            qp.dbg.clear()
            qp(3, xd, slot=0, pos0=p0, S=n)
            # one dbg entry per query sub-chunk (Cq rows: fewer than n once Tp > 32768); compare all of them
            mk, Tp = [], qp.dbg["mask"][0].shape[-1]
            for j, m in enumerate(qp.dbg["mask"]):
                nm = m.shape[-2]
                rows = sorted(
                    set(
                        [0, nm - 32]
                        + torch.randint(0, nm // 32, (6,), generator=torch.Generator().manual_seed(p0 + j))
                        .mul(32)
                        .tolist()
                    )
                )
                mk += [chips(ttnn, ttnn.slice(m, [0, 0, r, 0], [1, 1, r + 32, Tp]))[0].float() for r in rows]
            got.append(dict(split=all(bool(v) for v in qp.dbg["split"]),
                            sel=[t.clone() for e in qp.dbg["sel"] for t in chips(ttnn, e)],
                            attn=[t.float() for e in qp.dbg["attn"] for t in chips(ttnn, e)], mask=mk))  # fmt: skip
            qp.release()
        a, b = got
        same_sel = len(a["sel"]) == len(b["sel"]) and all(torch.equal(u, v) for u, v in zip(a["sel"], b["sel"]))
        same_att = len(a["attn"]) == len(b["attn"]) and all(torch.equal(u, v) for u, v in zip(a["attn"], b["attn"]))
        same_mask = len(a["mask"]) == len(b["mask"]) and all(torch.equal(u, v) for u, v in zip(a["mask"], b["mask"]))
        sp = int(sum(t.reshape(-1, 16)[:, 3].sum() for t in a["sel"]))
        nsparse += sp
        print(f"long cmp chunk at {p0} (n {n}, Tp {Tp}, split {a['split']}/{b['split']}, sparse row words {sp}): "
              f"sel {same_sel}, attn {same_att}, mask rows {same_mask}", flush=True)  # fmt: skip
        if not same_sel:  # which of the 16 dbg words differ, rows differing per word
            nd = sum((u.reshape(-1, 16) != v.reshape(-1, 16)).sum(0) for u, v in zip(a["sel"], b["sel"]))
            print(f"  sel rows differing per word: {nd.tolist()}", flush=True)
        ok &= same_sel and same_att and same_mask and a["split"] and b["split"]
        ttnn.deallocate(xd)
    print(f"long cmp S {S}: {'equal' if ok else 'DIFFERENT'} (sparse row words {nsparse})")
    return ok and nsparse > 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=3)
    ap.add_argument("--golden", action="store_true")
    ap.add_argument("--chunked", action="store_true")
    ap.add_argument("--time", type=int, nargs="*", default=[])
    ap.add_argument(
        "--wdtypes",
        nargs="*",
        default=["bf16"],
        help="golden case per weight dtype (bf16 | bf8); " "--chunked runs with the first",
    )
    ap.add_argument("--rand", type=int, nargs="*", default=[], help="random case: chunk lengths (slot 0)")
    ap.add_argument("--sdpa-chunks", type=lambda v: tuple(int(t) for t in v.split(",")), nargs="*", default=[],
                    help="extra timing variants: SDPA q,k chunk sizes (e.g. 256,128)")  # fmt: skip
    ap.add_argument("--decode-w", action="store_true", help="golden: weights from decode Matvecs (dense_src)")
    ap.add_argument("--bounds", action="store_true", help="--time: add the timing-bound variants")
    ap.add_argument("--sdpa-rows", type=int, nargs="*", default=[],
                    help="extra timing variants: query rows per SDPA call (QsaPrefill q_chunk)")  # fmt: skip
    ap.add_argument("--sdpa-sweep", action="store_true",
                    help="--time: only the baseline and the SDPA variants (+ K/V cut variants)")  # fmt: skip
    ap.add_argument("--bounds-only", action="store_true", help="--time: only the baseline and the bound variants")
    ap.add_argument("--buckets", action="store_true", help="no program compiles after QsaPrefill.warm")
    ap.add_argument(
        "--long-cmp", type=int, default=0, help="QSA_PF_LONG == in-L1 select / mask bitwise up to this context"
    )
    ap.add_argument("--long-chunk", type=int, default=8192, help="--long-cmp chunk rows")
    ap.add_argument("--rand-lite", action="store_true",
                    help="--rand: keep only k | v / indexer-k columns of unchecked rows (1M on a ~25 GB host)")  # fmt: skip
    ap.add_argument("--rand-check-last", type=int, default=0, help="--rand: check only the last N chunks (0 = all)")
    ap.add_argument("--padded", action="store_true", help="golden: bucketed lengths (N=1000 in 1024, 3000 in 4096)")
    ap.add_argument("--tie", action="store_true", help="random case with exact score ties")
    ap.add_argument("--kpaths", nargs="*", default=["11"],
                    help="golden case per kernel path: digits prologue kernel, mask tiles[, bf8 tile mask] (11 = all kernels)")  # fmt: skip
    ap.add_argument(
        "--rand-mask-tiles",
        type=int,
        default=0,
        help="random case on the kernel path (default: ttnn prologue + RM mask)",
    )
    args = ap.parse_args()
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh

    mesh = open_mesh()
    import ttnn

    ok = True
    import traceback

    def part(fn):
        try:
            return fn(ttnn, mesh, args)
        except Exception:
            traceback.print_exc()
            return False

    try:
        if args.rand:
            tie = args.tie
            for args.tie in [False] + ([True] if tie else []):  # --tie: the exact-tie case after the plain one
                ok &= part(run_rand)
        if args.buckets:
            ok &= part(run_buckets)
        if args.long_cmp:
            ok &= part(run_long_cmp)
        if args.time:
            part(run_time)
        if args.golden or args.chunked:
            chunked = args.chunked
            for i, wd in enumerate(args.wdtypes):
                for j, kp in enumerate(args.kpaths):
                    args.wdtype, args.kpath, args.chunked = wd, kp, chunked and i == 0 and j == 0
                    ok &= part(run_golden)
    finally:
        close_mesh(mesh)
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
