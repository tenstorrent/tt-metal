"""MQA decode stage (tt/mqa/decode.py) vs torch, with real block weights and synthetic normed inputs.

Caches sharded by sequence over the mesh line (cache.py). Per case (batch, positions t per user): fill the paged
caches with the history 0..t-1 (golden projections), run one decode step at position t, then check
  - appends: cache row t (K|V) and indexer key t (gathered across the chips),
  - selection (union of the chips' sets): a valid top-2048 of the device's 16-bit order keys (no unselected key
    above the threshold, exactly 2048); past 2048 keys scored end to end vs fp32 attention over the fp8 e4m3 indexer
    selection (golden.fp8_indexer: |gain - 1| < 1e-3, also through wo; REF8 lines; the fp32-score margin printed),
  - attention output vs attention over the device's set with the device's bf16 K/V (stage arithmetic, PCC >= 0.999)
    and with fp32 Q/K/V (end-to-end, PCC >= 0.99; the set itself is checked against the fp32 scores above).
Mode "time": per-step time over context and batch (traced replay), random cache contents.
Run: python tests/test_mqa_decode.py [correct|time]  (through tools/devjob.sh)
"""
import gc
import os
import sys
import time

import torch

import ttnn
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt import ckpt
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt import common as CM
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.gdp.chunked import DECODE_L1_RESERVE
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa import cache as C
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa import decode as D
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa import golden as G
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa import fp8idx as F8

# fp8 indexer (NEMOCHONK_MQA_FP8IDX=1, cache.IDX_FP8): the history's keys go into the cache fp8-qdq'd in bf16 (as
# prefill writes them), DRAM-mode qI inputs fp8-qdq'd from fp32 (the stage quantizes again: idempotent), the stage's
# own new key / landing-mode qI quantized on device
FP8 = bool(getattr(C, "IDX_FP8", False))



def l1_top_up(mesh):
    """L1 contract (doc/DESIGN.md): the decode residents own the top 320 KB of every core. After the stage's own
    residents (landings, CCL scratch) are allocated, fill the rest of those 320 KB, so the stage's static CBs are
    checked against L1_top - 320 KB at launch (a clash fails the test). Returns the filler (free it after the case)."""
    view = ttnn.get_memory_view(mesh, ttnn.BufferType.L1)
    used = int(view.total_bytes_allocated_per_bank)
    print(f"  L1 residents {used / 1024:.0f} KB per core (contract {DECODE_L1_RESERVE // 1024} KB)", flush=True)
    rows = (DECODE_L1_RESERVE - used) // 2048
    if rows <= 0:
        return None
    g = mesh.compute_with_storage_grid_size()
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))})
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                           ttnn.ShardSpec(grid, [rows, 1024], ttnn.ShardOrientation.ROW_MAJOR))
    return ttnn.allocate_tensor_on_device(ttnn.Shape([rows * g.x * g.y, 1024]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT,
                                          mesh, mc)


def pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return float(torch.corrcoef(torch.stack([a, b]))[0, 1])


def rel(a, b):
    return float((a - b).norm() / b.norm())


def bf(x):
    return x.to(torch.bfloat16).float()


def order16(v):
    """16-bit order key of fp32 values (as the kernel: top 16 bits of the monotone uint32 key, min 1)."""
    u = v.float().contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    key = torch.where(u >= 0x80000000, (~u) & 0xFFFFFFFF, u | 0x80000000)
    k16 = key >> 16
    return torch.clamp(k16, min=1)


def key32_to_f32(k):
    """Inverse of the kernel's monotone 32-bit key (order16 before the shift): int64 keys -> fp32 values."""
    k = k.to(torch.int64) & 0xFFFFFFFF
    u = torch.where(k >= 0x80000000, k ^ 0x80000000, (~k) & 0xFFFFFFFF)
    u = torch.where(u >= 0x80000000, u - (1 << 32), u).to(torch.int32)
    return u.view(torch.float32)


def attend_set(Q, K, V, sel):
    """Q [16, 256], K/V [L, 256], sel: index tensor -> [16, 256] fp32."""
    k, v = K[sel], V[sel]
    a = (Q @ k.T) / 16.0
    return a.softmax(-1) @ v


# the fused decode program's free rows (decode_layout reserves rows 2, 5, 8 for the MQA role; its CCL core at (10, 8))
ROWS = [(x, 2) for x in range(11)] + [(x, 5) for x in range(11)] + [(x, 8) for x in range(10)]
ROWS_CCL = (10, 8)


def placement(batch, ncores):
    """MQADecode kwargs: ncores = cores of the default 8x8 area, or "rows" (the fused layout, 32 cores)."""
    if ncores == "rows":
        return dict(rects=D.line_rects(batch, ROWS, 32), ccl_core=ROWS_CCL)
    if isinstance(ncores, dict):  # explicit placement: {"rects": per-user rect lists, "ccl": (x, y)}
        return dict(rects=ncores["rects"], ccl_core=tuple(ncores["ccl"]))
    return dict(ncores=ncores)


KI_STASH = None  # tests (test_append_prefill): a dict -> run_case stores (seed, cached kI row t, h[t]) per (batch, u, t)


def e4m3_nbr_misses(dev, ref32):
    """fp8 append, per element: dev (the cached key, qdq'd) must be one of the two e4m3 values bracketing the fp32
    reference (scale: the reference's, a pow2 per 128 from bf16(ref)) -> (misses, flips vs the reference's rounding)."""
    from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.reference.model import pow2_ceil_scale

    s = pow2_ceil_scale(ref32.bfloat16().float().abs().amax(-1, keepdim=True), floor=1e-10)
    y, yd = ref32 / s, dev / s
    f8 = y.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    f, b = f8.float(), f8.view(torch.uint8).int()
    away = ((f < y) & (y > 0)) | ((f > y) & (y < 0))  # the other neighbour has the larger magnitude
    ob = torch.where(f == y, b, torch.where(away, b + 1, b - 1)).clamp(0, 255).to(torch.uint8)
    other = ob.view(torch.float8_e4m3fn).float()
    qref = F8.qdq_rows(ref32.bfloat16().float()[None])[0] / s
    return int(((yd != f) & (yd != other)).sum()), int((yd != qref).sum())


def r7(x):
    """Round to 1+6 mantissa bits, nearest (the hub's rounding of h)."""
    m, e = torch.frexp(x)
    return torch.ldexp(torch.round(m * 128) / 128, e)


def run_case(mesh, W, batch, ts, seed=0, ncores=64, land=False):
    """land: the role form (inputs in [R,32]-tile landings incl. h and the raw indexer projections; the stage runs
    the LayerNorms; output into a landing)."""
    nd = int(mesh.shape[1])
    BS = C.block_size_for(nd)
    # t < 0: inactive row (no append, zero output); it gets the first active user's page table (a stray append
    # would land in a live sequence)
    need = [(t + 1 + BS - 1) // BS if t >= 0 else 0 for t in ts]
    nb = sum(need) + 4
    cache = C.allocate(mesh, nb)
    perm = torch.randperm(nb, generator=torch.Generator().manual_seed(seed)).tolist()
    pts, o = [], 0
    for n in need:
        pts.append(perm[o : o + n])
        o += n
    act0 = next(u for u, t in enumerate(ts) if t >= 0)
    pts = [p if t >= 0 else pts[act0] for p, t in zip(pts, ts)]
    max_ctx = max(ts) + 1
    if land:
        dec = D.MQADecode(mesh, cache, batch, max_ctx, debug=True, land="self", ln=D.ln_consts(W),
                          **placement(batch, ncores))
    else:
        dec = D.MQADecode(mesh, cache, batch, max_ctx, debug=True, **placement(batch, ncores))
    filler = l1_top_up(mesh)
    wqi = W["i_wq"] * W["i_qn_w"][None, :]
    ins = dict(q=[], qi=[], wi=[], kvnew=[], kinew=[], h=[], qi_raw=[], ki_raw=[])
    hist = []
    hist_h = {}
    for u, t in enumerate(ts):
        if t < 0:
            gi = torch.Generator().manual_seed(77 + u)
            for k, n in (("q", 4096), ("qi", 512), ("wi", 4), ("kvnew", 512), ("kinew", 128), ("h", 3072),
                         ("qi_raw", 512), ("ki_raw", 128)):
                ins[k].append(torch.randn(n, generator=gi))
            hist.append(None)
            continue
        h = G.synthetic_h(W, t + 1, seed=seed * 100 + u)
        if land:
            h[t] = r7(h[t])  # the hub rounds h to 1+6 bits; every projection of position t sees that h
        hist_h[u] = h[t]
        P = G.projections(W, h)
        kv = torch.cat([P["K"], P["V"]], 1)  # [t+1, 512]
        if t > 0:
            pt_dev = C.page_table_tensor(mesh, pts[u])
            kv_dev = ttnn.from_torch(kv[:t].contiguous(), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                                     device=mesh, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
            C.fill_kv(mesh, cache, kv_dev, pt_dev, 0, t)
            tp = (t + 31) // 32 * 32
            ki = torch.zeros(1, 1, tp, 128)
            ki[0, 0, :t] = F8.qdq_rows(P["kI"][:t].bfloat16().float()) if FP8 else P["kI"][:t]
            ki_dev = ttnn.from_torch(ki, dtype=getattr(C, "IDX_DTYPE", ttnn.bfloat8_b), layout=ttnn.TILE_LAYOUT, device=mesh,
                                     mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
            C.fill_idx(mesh, cache, ki_dev, pt_dev, 0, t)
        ins["q"].append(P["Q"][t].reshape(-1))
        ins["qi"].append((F8.qdq_rows(P["qI"][t]) if FP8 else P["qI"][t]).reshape(-1))
        ins["wi"].append(P["wI"][t])
        ins["kvnew"].append(kv[t])
        ins["kinew"].append(P["kI"][t])
        ins["h"].append(h[t])
        ins["qi_raw"].append(h[t] @ wqi.T)
        ins["ki_raw"].append(P["kI_raw"][t])
        hist.append(P)
    npt = max(len(p) for p in pts)
    ptm = torch.zeros(batch, npt, dtype=torch.int32)
    for u in range(batch):
        ptm[u, : len(pts[u])] = torch.tensor(pts[u])
    if land:
        dec.write_land(h=torch.stack(ins["h"]), qi_raw=torch.stack(ins["qi_raw"]), ki_raw=torch.stack(ins["ki_raw"]),
                       wi=torch.stack(ins["wi"]), q=torch.stack(ins["q"]), kv=torch.stack(ins["kvnew"]), pos=ts, pt=ptm)
    else:
        dec.write_inputs(q=torch.stack(ins["q"]), qi=torch.stack(ins["qi"]), wi=torch.stack(ins["wi"]),
                         kvnew=torch.stack(ins["kvnew"]), kinew=torch.stack(ins["kinew"]), pos=ts, pt=ptm)
    snap = lambda: [ttnn.to_torch(x).clone() for x in ttnn.get_device_tensors(cache.kv)]  # noqa: E731
    kv_before = snap() if min(ts) < 0 else None
    t0 = time.time()
    dec.run()
    if os.environ.get("MQA_RUN2"):  # a 2nd step on the same state (speculative round 2: the hit path)
        dec.run()
    ttnn.synchronize_device(mesh)
    print(f"  first run (incl. compile) {time.time() - t0:.1f}s", flush=True)
    out = dec.read_land_out() if land else dec.read_out()
    dbgs = [dec.read_dbg(c) for c in range(nd)]
    keyss = [dec.read_keys(c) for c in range(nd)]
    keyss32 = [dec.read_keys(c, full=True) for c in range(nd)] if dec.sel24 and max(ts) + 1 > D.TOPK else None
    fails = []
    if kv_before is not None:  # exactly one appended K|V row per active user over all chips
        # bit patterns: the never-written rows of a fresh cache hold arbitrary bf16 (NaN != NaN as values)
        changed = sum(int((a.view(torch.int16) != b.view(torch.int16)).any(1).sum()) for a, b in zip(kv_before, snap()))
        nact = sum(1 for t in ts if t >= 0)
        print(f"RES b{batch} inactive rows: changed cache rows {changed} (active users {nact})", flush=True)
        if changed != nact:
            fails.append((batch, -1, -1, "inactive-append"))
    for u, t in enumerate(ts):
        P = hist[u]
        if t < 0:
            z = float(out[u].abs().max())
            print(f"RES b{batch} u{u} t={t}: inactive, out max|.|={z}", flush=True)
            if z != 0 or not torch.isfinite(out[u]).all():
                fails.append((batch, u, t, "inactive-out"))
            continue
        pt_dev = C.page_table_tensor(mesh, pts[u])
        kvd = ttnn.to_torch(ttnn.get_device_tensors(C.gather_kv(mesh, cache, pt_dev, t + 1))[0]).float()
        tp = (t + 1 + 31) // 32 * 32
        kid = ttnn.to_torch(ttnn.get_device_tensors(C.gather_idx(mesh, cache, pt_dev, tp))[0]).float()[0, 0, : t + 1]
        app_kv = float((kvd[t] - bf(ins["kvnew"][u])).abs().max())
        ki_ref = F8.qdq_rows(P["kI"][t : t + 1].bfloat16().float())[0] if FP8 else P["kI"][t]
        app_ki = rel(kid[t], ki_ref)
        if KI_STASH is not None:
            KI_STASH[(batch, u, t)] = (seed * 100 + u, kid[t].clone(), hist_h[u].clone())
        if FP8:  # per element (with the rel check): one of the two e4m3 neighbours of the fp32 reference
            nmiss, nflip = e4m3_nbr_misses(kid[t], P["kI"][t].float())
            print(f"APPEND8 b{batch} u{u} t={t}: e4m3 neighbour misses {nmiss} / 128, differs from the reference "
                  f"rounding in {nflip}", flush=True)
            if nmiss:
                fails.append((batch, u, t, "append-nbr"))
        if app_ki > 0.02:  # diagnose the appended indexer key
            kr = P["kI_raw"][t]
            ln0 = (kr - kr.mean()) / (kr.var(unbiased=False) + 1e-6).sqrt()
            print(f"    DIAG kI dev[:6]={kid[t][:6].tolist()} ref[:6]={P['kI'][t][:6].tolist()} "
                  f"pcc ref={pcc(kid[t], P['kI'][t]):.4f} pcc LN(no affine)={pcc(kid[t], ln0):.4f} "
                  f"pcc raw={pcc(kid[t], kr):.4f} |dev|={float(kid[t].norm()):.3g} |ref|={float(P['kI'][t].norm()):.3g} "
                  f"rows: " + " ".join(f"{pcc(kid[t][32*k:32*k+32], P['kI'][t][32*k:32*k+32]):.3f}" for k in range(4)),
                  flush=True)
        Kq, Vq = kvd[:, :256], kvd[:, 256:]
        qd = F8.qdq_rows(P["qI"][t : t + 1]) if FP8 else bf(P["qI"][t : t + 1])  # the stage's qI
        sc = G.index_scores(qd, bf(P["wI"][t : t + 1]), kid)[0]  # [t+1]
        sel_dev = torch.sort(torch.cat([d[u][0] for d in dbgs])).values
        info = dbgs[0][u][1]
        n_dev = len(sel_dev)
        n_chip = [len(d[u][0]) for d in dbgs]
        if t + 1 <= D.TOPK:
            sel_ref = torch.arange(t + 1)
        else:
            sel_ref = torch.sort(torch.topk(sc, D.TOPK).indices).values
        ov = len(set(sel_dev.tolist()) & set(sel_ref.tolist())) / len(sel_ref)
        valid, kinfo = True, ""
        if t + 1 > D.TOPK:
            # device keys of the scored positions vs the 16-bit keys of the fp32 scores
            kp = torch.cat([k[u][0] for k in keyss])
            kv16 = torch.cat([k[u][1] for k in keyss])
            ok = (kp <= t) & (kv16 > 0)
            dk = torch.zeros(t + 1, dtype=torch.int64)
            dk[kp[ok]] = kv16[ok]
            k16 = order16(sc)
            diff = (dk - k16).abs()
            kinfo = (f" keys: max|dev-fp32|={int(diff.max())} ulp16, >1ulp: {int((diff > 1).sum())}, "
                     f"worst pos {int(diff.argmax())}")
            m = torch.zeros(t + 1, dtype=torch.bool)
            m[sel_dev] = True
            lo = int(dk[m].min()) if m.any() else 0
            hi = int(dk[~m].max()) if (~m).any() else 0
            valid = (n_dev == D.TOPK) and hi <= lo and len(set(sel_dev.tolist())) == n_dev  # top-2048 of dev keys
            # tie-aware check against fp32: the device set is a top-2048 of the fp32 scores up to rounding
            margin = float(sc[~m].max() - sc[m].min()) if (~m).any() else 0.0
            nzero = int((sc == 0).sum())
            kinfo += f" | fp32 margin(max unsel - min sel)={margin:.2e}, exact-zero scores={nzero}"
            # past TOPK keys the selection is scored against the checkpoint config's fp8 e4m3 indexer (golden
            # .fp8_indexer, reference act_quant; lead): the end-to-end gain vs fp32 attention over the fp8 selection
            # (bound 1e-3, below); the fp32-score margin is printed alongside (it gated here before)
        Qb = bf(P["Q"][t])
        nh = out.shape[1] // 256  # heads covered by the mesh (4 per chip)
        o_dev = out[u].reshape(nh, 256)
        o_set = (attend_set(Qb, Kq, Vq, sel_dev.long()) if n_dev else torch.zeros(16, 256))[:nh]
        o_ref = attend_set(P["Q"][t], P["K"][: t + 1], P["V"][: t + 1], sel_ref)[:nh]
        # end-to-end reference: fp32 attention over the device's set, which the selection checks above accept only
        # if it is a top-2048 of the fp32 scores up to rounding. (The plain fp32 top-k is not unique when the
        # threshold falls inside a run of tied scores, e.g. exact zeros: then any choice among them is a valid
        # top-2048 and the outputs differ by the choice; o_ref is printed for information.)
        o_e2e = (attend_set(P["Q"][t], P["K"][: t + 1], P["V"][: t + 1], sel_dev.long()) if n_dev
                 else torch.zeros(16, 256))[:nh]
        p1, r1, p2, r2 = pcc(o_dev, o_set), rel(o_dev, o_set), pcc(o_dev, o_e2e), rel(o_dev, o_e2e)
        p3, r3 = pcc(o_dev, o_ref), rel(o_dev, o_ref)
        # scale bias (a gain off 1 goes straight into the residual): least-squares gain vs the bf16-K/V device-set
        # attention, bound 1e-3 as for every stage
        o64, s64 = o_dev.double(), o_set.double()
        gain = float((o64 * s64).sum() / (s64 * s64).sum()) if n_dev else 1.0
        # the same through wo (the mesh heads' columns): wo amplifies the softmax-weighted mean of V, where a bias in P
        # or l shows twice as large as on o
        wo = W["wo"].double()[:, : nh * 256]
        yd, ys = wo @ o64.reshape(-1), wo @ s64.reshape(-1)
        gain_y = float((yd * ys).sum() / (ys * ys).sum()) if n_dev else 1.0
        g8 = g8y = None
        if t + 1 > D.TOPK:
            q8, k8 = G.fp8_indexer(P["qI"][t : t + 1], P["kI"][: t + 1])
            sc8 = G.index_scores(q8, P["wI"][t : t + 1], k8)[0]
            sel8 = torch.sort(torch.topk(sc8, D.TOPK).indices).values
            ov8 = len(set(sel_dev.tolist()) & set(sel8.tolist())) / len(sel8)
            m8 = torch.zeros(t + 1, dtype=torch.bool)
            m8[sel_dev] = True
            margin8 = float(sc8[~m8].max() - sc8[m8].min()) if (~m8).any() else 0.0
            # the keys the two selections disagree on: golden score vs the golden's threshold (ties: == thr)
            thr8 = float(torch.sort(sc8, descending=True).values[D.TOPK - 1])
            g8m = torch.zeros(t + 1, dtype=torch.bool)
            g8m[sel8] = True
            d_only, g_only = (m8 & ~g8m).nonzero().flatten(), (g8m & ~m8).nonzero().flatten()
            if len(d_only) or len(g_only):
                f = lambda v: f"{float(v):.3e}"  # noqa: E731
                print(f"DIFF8 b{batch} u{u} t={t}: thr {thr8:.4e} | device-only {len(d_only)} (score == thr "
                      f"{int((sc8[d_only] == thr8).sum())}, min {f(sc8[d_only].min()) if len(d_only) else '-'}, "
                      f"pos {d_only[:12].tolist()}) | golden-only {len(g_only)} (score == thr "
                      f"{int((sc8[g_only] == thr8).sum())}, max {f(sc8[g_only].max()) if len(g_only) else '-'}, "
                      f"pos {g_only[:12].tolist()}) | keys == thr {int((sc8 == thr8).sum())}", flush=True)
            if keyss32 is not None:  # sel24: the device's fp32 scores (its 32-bit keys) vs the golden's
                kp = torch.cat([k[u][0] for k in keyss32])
                k32 = torch.cat([k[u][1] for k in keyss32])
                ok = (kp <= t) & (k32 > 0)
                ds = torch.full((t + 1,), float("nan"))
                ds[kp[ok]] = key32_to_f32(k32[ok])
                top = torch.sort(sc8, descending=True).indices[: 2 * D.TOPK]
                err = (ds[top] - sc8[top]).abs()
                rl = err / sc8[top].abs().clamp(min=1e-30)
                sw = torch.cat([d_only, g_only])[:6]
                print(f"SC8 b{batch} u{u} t={t}: device scores vs golden over the golden's top {len(top)}: scored "
                      f"{int(torch.isfinite(ds[top]).sum())}, max |d| {float(err.nan_to_num(0).max()):.3e}, median |d| "
                      f"{float(err.nanmedian()):.3e}, max rel {float(rl.nan_to_num(0).max()):.3e} | swapped (pos dev gold): "
                      + " ".join(f"{int(j)} {float(ds[j]):.5e} {float(sc8[j]):.5e}" for j in sw), flush=True)
            r8 = attend_set(P["Q"][t], P["K"][: t + 1], P["V"][: t + 1], sel8)[:nh].double()
            g8 = float((o64 * r8).sum() / (r8 * r8).sum())
            y8 = wo @ r8.reshape(-1)
            g8y = float((yd * y8).sum() / (y8 * y8).sum())
            g32 = float((o64 * o_ref.double()).sum() / (o_ref.double() ** 2).sum())
            y32 = wo @ o_ref.double().reshape(-1)
            g32y = float((yd * y32).sum() / (y32 * y32).sum())
            print(f"REF8 b{batch} u{u} t={t}: vs fp8-indexer golden: overlap={ov8:.4f} margin8={margin8:.2e} pcc="
                  f"{pcc(o_dev, r8.float()):.5f} gain {g8:.5f} wo-gain {g8y:.5f} | fp32-select: overlap={ov:.4f} "
                  f"margin={margin:.2e} gain {g32:.5f} wo-gain {g32y:.5f} | fp8 vs fp32 selection overlap "
                  f"{len(set(sel8.tolist()) & set(sel_ref.tolist())) / len(sel8):.4f}", flush=True)
        if t + 1 <= D.TOPK:
            valid = torch.equal(sel_dev, sel_ref)
        print(f"RES b{batch} u{u} t={t}: append kv maxdiff={app_kv:.3g} kI rel={app_ki:.4f} | sel n={n_dev} {n_chip} "
              f"overlap={ov:.4f} valid16={valid} | out vs devset pcc={p1:.5f} rel={r1:.4f} | vs fp32 (dev set) "
              f"pcc={p2:.5f} rel={r2:.4f} | vs fp32 top-k pcc={p3:.5f} rel={r3:.4f} | gain {gain:.5f} wo-gain {gain_y:.5f}", flush=True)
        if t + 1 > D.TOPK:
            print(f"    info(core0)={info[0]}{kinfo}", flush=True)
        if app_kv > 0 or app_ki > 0.02:
            fails.append((batch, u, t, "append"))
        if not valid:
            fails.append((batch, u, t, "select"))
        if g8 is not None and not (abs(g8 - 1) < 1e-3 and abs(g8y - 1) < 1e-3):
            fails.append((batch, u, t, f"fp8-sel gain {g8:.5f} wo-gain {g8y:.5f}"))
        if not (p1 >= 0.999 and p2 >= 0.99) or not torch.isfinite(o_dev).all():  # NaN fails too
            fails.append((batch, u, t, "out"))
        if not (abs(gain - 1) <= 1e-3 and abs(gain_y - 1) <= 1e-3):
            fails.append((batch, u, t, f"gain {gain:.5f} wo-gain {gain_y:.5f}"))
            # diagnosis: per-head gains, and the gain the 1+6-bit rounding of the output alone would give
            hg = [float((o64[h] * s64[h]).sum() / (s64[h] * s64[h]).sum()) for h in range(nh)]
            g7 = float((r7(o_set).double() * s64).sum() / (s64 * s64).sum())
            print(f"    DIAG gain per head " + " ".join(f"{x:.4f}" for x in hg) + f" | r7(o_set) gain {g7:.5f}"
                  f" | dev vs r7(o_set) maxdiff {float((o_dev - r7(o_set)).abs().max()):.3g}", flush=True)
        if "dbgo" in os.environ.get("NEMO_MQA_EXP", "") and t < int(os.environ.get("MQA_DBGO_TMAX", 512)) and n_dev:
            # (MQA_DBGO_TMAX limits the printed rows; the dump has its own area after the sel list in the dbg page,
            # so the selection checks read every row; before, the dump overwrote words 272.. of the list)
            # dbgo dump (core g = 0 of chip c): partial tiles O~_0, l~ and the combiner output o_0 (d tile 0, rows =
            # the 16 heads); per-head gains of each stage vs the chip's fp32 attention over its own keys
            full = attend_set(Qb, Kq, Vq, sel_dev.long())[:, :32].double()
            for c in range(nd):
                raw = ttnn.to_torch(ttnn.get_device_tensors(dec.dbg)[c]).to(torch.int64) & 0xFFFFFFFF
                w = raw[u * dec.G, 16 + D.SELCAP + 528:16 + D.SELCAP + 2064]
                hv = torch.stack([w & 0xFFFF, w >> 16], 1).reshape(-1).to(torch.int32) << 16
                vals = hv.view(torch.float32).double().reshape(3, 4, 16, 16)
                tiles = torch.stack([torch.cat([torch.cat([v[0], v[1]], 1), torch.cat([v[2], v[3]], 1)], 0)
                                     for v in vals])  # faces 0..3 -> [32, 32]
                Ot, lt, oc = tiles[0][:16], tiles[1][:16], tiles[2][:16]
                f32 = lambda a: a.to(torch.int32).view(torch.float32).double()  # noqa: E731
                b16 = lambda a: (torch.stack([a & 0xFFFF, a >> 16], 1).reshape(-1).to(torch.int32) << 16  # noqa: E731
                                 ).view(torch.float32).double()
                lw = raw[u * dec.G, 16 + D.SELCAP:]  # the dbgo dump area (after the sel list)
                fm = f32(lw[272:296]).reshape(3, 8)
                U = [f32(lw[296 + 64 * p_: 360 + 64 * p_]).reshape(4, 16)[:, : 4 * nd] for p_ in range(2)]
                stk = b16(lw[424:488]).reshape(8, 16)[: 4 * nd]
                ot = b16(lw[488:520]).reshape(4, 16)
                print(f"    DBGO chip {c} leader fm M_c {fm[0, :4*nd].tolist()} M {fm[1, :4*nd].tolist()} "
                      f"l_c {fm[2, :4*nd].tolist()}", flush=True)
                for p_ in range(2):
                    print(f"    DBGO chip {c} leader cb_m page {p_} rows 0..3: {U[p_].tolist()}", flush=True)
                    ex = (U[p_] @ stk) / U[p_].sum(1, keepdim=True)
                    print(f"    DBGO chip {c}   page {p_}: (U o)/(U 1) d<16 vs dev out: maxdiff "
                          f"{float((ex - ot).abs().max()):.3g}; per-head dev/expected "
                          + " ".join(f"{float((ot[h] * ex[h]).sum() / (ex[h] * ex[h]).sum()):.4f}" for h in range(4)),
                          flush=True)
                print(f"    DBGO chip {c} leader stack rows (o of rows 4c+h, d<4) {stk[:, :4].tolist()}", flush=True)
                print(f"    DBGO chip {c} leader out vs ref (d<16) per head "
                      + " ".join(f"{float((ot[h] * full[4 * c + h, :16]).sum() / (full[4 * c + h, :16] ** 2).sum()):.4f}"
                                 for h in range(4)) + f" | stack rows of chip 0 vs ref per head "
                      + " ".join(f"{float((stk[h] * full[4 * c + h, :16]).sum() / (full[4 * c + h, :16] ** 2).sum()):.4f}"
                                 for h in range(4)), flush=True)
                selc = dbgs[c][u][0]
                if len(selc) == 0:
                    print(f"    DBGO chip {c}: no keys", flush=True)
                    continue
                ref_c = attend_set(Qb, Kq, Vq, selc.long())[:, :32].double()
                gh = lambda a, b: " ".join(f"{float((a[h] * b[h]).sum() / (b[h] * b[h]).sum()):.4f}"  # noqa: E731
                                           for h in range(a.shape[0]))
                print(f"    DBGO chip {c} keys {len(selc)} l~[h] " + " ".join(f"{float(x):.4g}" for x in lt[:, 0]), flush=True)
                print(f"    DBGO chip {c} core0 O~/l~ gain/head {gh(Ot / lt[:, :1], ref_c)}", flush=True)
                print(f"    DBGO chip {c} combiner o  gain/head {gh(oc, ref_c)}", flush=True)
                print(f"    DBGO chip {c} final out (heads of chip, d<32) {gh(o_dev[:, :32].double(), full[:nh])}", flush=True)
    dec.release()  # its L1 (own landings) would lower every core's L1 top for the next cases
    if filler is not None:
        ttnn.deallocate(filler)
    ttnn.deallocate(cache.kv)
    ttnn.deallocate(cache.idx)
    return fails


def main_correct():
    blk = [b for b in ckpt.blocks() if b.mixer == "mqa"][0]
    W = G.load_weights(blk)
    mesh = CM.open_mesh()
    fails = []
    try:
        cases = [(2, [20, 40], 64), (4, [-1, 3000, -1, 40], 64), (1, [2047], 4), (1, [5000], 64), (1, [5000], 16),
                 (1, [7000], 32), (1, [9000], "rows"), (16, [i * 411 + 7 for i in range(16)], "rows"),
                 (1, [9000], "rows", "land"), (4, [-1, 3000, 40, 9001], "rows", "land"),
                 (16, [i * 523 + 11 for i in range(16)], "rows", "land"),
                 (4, [100, 3000, 70, 9001], 64), (16, [i * 613 + 5 for i in range(16)], 64),
                 # B = 8 in the fused rows (G = 4, as the b16 grid case whose t = 5 user is 0.3% low)
                 (8, [i * 977 + 5 for i in range(8)], "rows"), (8, [i * 977 + 5 for i in range(8)], "rows", "land"),
                 # CCL phase counts (hang checks): every user dense (t + 1 <= 2048, no radix rounds), none dense, and
                 # dense and radix users in one step (the dense boundary 2047 / 2048 / 2049, an inactive row, 32K)
                 (16, [i * 127 + 5 for i in range(16)], "rows", "land"),
                 (16, [i * 997 + 2048 for i in range(16)], "rows", "land"),
                 (16, [20, 1000, 2047, 2048, 2049, 5000, 32767, 7, 300, 2046, 4096, 10000, -1, 15, 2050, 9000], "rows",
                  "land")]
        if os.environ.get("MQA_CASES"):  # explicit cases (a python list literal of the tuples above)
            import ast

            cases = ast.literal_eval(os.environ["MQA_CASES"])
        if len(sys.argv) > 2:  # quick: the first n cases
            cases = cases[: int(sys.argv[2])]
        if len(sys.argv) > 1 and sys.argv[1] == "land":  # landing-mode cases only
            cases = [c for c in cases if len(c) > 3]
        for case in cases:
            batch, ts, nc = case[:3]
            land = len(case) > 3
            print(f"case b{batch} t={ts} ncores={nc}{' land' if land else ''}", flush=True)
            fails += run_case(mesh, W, batch, ts, ncores=nc, land=land)
    finally:
        CM.close_mesh(mesh)
    print("FAILS", fails, flush=True)
    # numeric failures are reported by the FAILS line; exit 0 so devjob.sh does not reset the boards for them
    sys.exit(0)


def main_time():
    mesh = CM.open_mesh()
    rows = []
    try:
        nd = int(mesh.shape[1])
        BS = C.block_size_for(nd)
        cases = ((1, 4096), (1, 32768), (16, 4096), (16, 32768), (1, 131072), (16, 131072), (1, 1048576))
        if os.environ.get("MQA_TIME_CASES"):  # explicit (batch, ctx) or (batch, ctx, [pos per user]) list literal
            import ast

            cases = ast.literal_eval(os.environ["MQA_TIME_CASES"])
        elif len(sys.argv) > 2:
            cases = [cases[int(i)] for i in sys.argv[2].split(",")]
        share = bool(os.environ.get("MQA_SHARE_PT"))  # every user reads the same blocks (long B=16 contexts in DRAM)
        for case in cases:
            batch, ctx = case[0], case[1]
            pos = list(case[2]) if len(case) > 2 else [ctx] * batch  # a mix: the program built for ctx = max(pos)
            assert len(pos) == batch and max(pos) <= ctx
            per = (ctx + 1 + BS - 1) // BS
            nb = per * (1 if share else batch) + 4
            g = torch.Generator().manual_seed(0)
            with CM.heartbeat("random caches"):  # per chip [nb*32, 512] / [nb, 1, 32, 128] (same data on every chip)
                kv = ttnn.from_torch((torch.randn(nb * 32, 512, generator=g) * 0.7).to(torch.bfloat16),
                                     dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                                     memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                     mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
                idx = ttnn.from_torch(torch.randn(nb, 1, 32, 128, generator=g).to(torch.bfloat16),
                                      dtype=getattr(C, "IDX_DTYPE", ttnn.bfloat8_b), layout=ttnn.TILE_LAYOUT, device=mesh,
                                      memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                      mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
            cache = C.MQACache(kv=kv, idx=idx, block_size=BS, num_blocks=nb, nd=nd)
            ncores = os.environ.get("MQA_NCORES", "64")  # cores for the whole batch (G = ncores / batch), or "rows"
            if ncores.startswith("{"):  # explicit placement, JSON {"rects": [...], "ccl": [x, y]}
                import json

                ncores = json.loads(ncores)
            else:
                ncores = ncores if ncores == "rows" else int(ncores)
            land = bool(os.environ.get("MQA_LAND"))  # the role form (landings, LayerNorms in the stage)
            ptm = (torch.arange(per, dtype=torch.int32).repeat(batch, 1) if share
                   else torch.arange(nb - 4, dtype=torch.int32).reshape(batch, per))
            if land:
                ln = dict(c1=torch.randn(512), c2=torch.randn(512) * 0.1, kg=torch.ones(128), kb=torch.zeros(128))
                dec = D.MQADecode(mesh, cache, batch, ctx + 1, trace=True, land="self", ln=ln,
                                  **placement(batch, ncores))
                dec.write_land(h=torch.randn(batch, 3072), qi_raw=torch.randn(batch, 512) * 10,
                               ki_raw=torch.randn(batch, 128), wi=torch.randn(batch, 4) * 0.01,
                               q=torch.randn(batch, 4096) * 0.5, kv=torch.randn(batch, 512), pos=pos, pt=ptm)
            else:
                dec = D.MQADecode(mesh, cache, batch, ctx + 1, trace=True, **placement(batch, ncores))
                dec.write_inputs(q=torch.randn(batch, 4096) * 0.5, qi=torch.randn(batch, 512),
                                 wi=torch.randn(batch, 4) * 0.01, kvnew=torch.randn(batch, 512),
                                 kinew=torch.randn(batch, 128), pos=pos, pt=ptm)
            filler = l1_top_up(mesh)
            dec.run()
            ttnn.synchronize_device(mesh)
            tid = ttnn.begin_trace_capture(mesh, cq_id=0)
            for _ in range(10):
                dec.run()
            ttnn.end_trace_capture(mesh, tid, cq_id=0)
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
            n = 5
            t0 = time.time()
            for _ in range(n):
                ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh)
            us = (time.time() - t0) / (n * 10) * 1e6
            ttnn.release_trace(mesh, tid)
            dec.run()
            ttnn.synchronize_device(mesh)
            trs = dec.prog.read_trace()
            if os.environ.get("MQA_TRACE_DETAIL"):
                # per chip (own clock): CCL core and user 0's leader / core 1, ticks since the chip's first event
                for chip, trc in sorted(trs.items()):
                    t0c = min(tt for c in trc.values() for evs in c.values() for _, tt in evs)
                    for core in sorted(trc):
                        evs_all = [e for evs in trc[core].values() for e, _ in evs]
                        # read_trace's core labels follow the role order, not the shard order: pick cores by events
                        # (CCL 0x6x; the user-0 leader marks brisc 9 and ncrisc 0x30)
                        if any(e >= 0x60 for e in evs_all) or 0x30 in evs_all:
                            for risc, evs in sorted(trc[core].items()):
                                print(f"  DETAIL chip{chip} core{core} {risc}: "
                                      + " ".join(f"{e:x}@{(tt - t0c) & 0xFFFFFFFF}" for e, tt in evs), flush=True)
            if os.environ.get("MQA_TRACE_DETAIL"):
                # chip 0: per (risc, event) min / max over cores, ticks since the chip's first event
                trc = trs[0]
                t0c = min(tt for c in trc.values() for evs in c.values() for _, tt in evs)
                dist = {}
                for c in trc.values():
                    for risc, evs in c.items():
                        for e, tt in evs:
                            dist.setdefault((risc, e), []).append((tt - t0c) & 0xFFFFFFFF)
                for (risc, e), v in sorted(dist.items(), key=lambda kv: min(kv[1])):
                    print(f"  DIST {risc} {e:x}: n={len(v)} min={min(v)} max={max(v)}", flush=True)
            tr = trs[0]
            # per (risc, event): max over cores of the time since the earliest event (wall-clock ticks)
            allt = [tt for c in tr.values() for evs in c.values() for _, tt in evs]
            stages, span = {}, 0
            if allt:
                t_start = min(allt)
                for c in tr.values():
                    for risc, evs in c.items():
                        for e, tt in evs:
                            k = f"{risc[0]}{risc[-1]}:{e}"
                            stages[k] = max(stages.get(k, 0), (tt - t_start) & 0xFFFFFFFF)
                span = max(stages.values())
            floor_b = sum(min(t + 1, 2048) * 1024 + (t + 1) * 136 for t in pos if t >= 0) / nd  # per chip (even split)
            floor_us = floor_b / 512e3
            mix = f" pos={pos}" if len(case) > 2 else ""
            print(f"TIME b{batch} ctx={ctx}{mix} G={dec.G}{' land' if land else ''}: {us:.1f} us/step (floor {floor_us:.1f} us, {floor_b / 1e6:.2f} MB/chip)",
                  flush=True)
            print(f"  stages (max over cores, ticks since first event; span {span} ticks for one untraced run):",
                  " ".join(f"{k}={v}" for k, v in sorted(stages.items())), flush=True)
            rows.append((batch, ctx, us, floor_us))
            ttnn.deallocate(kv)
            ttnn.deallocate(idx)
            dec.release()  # L1 tensors (trace, own landings) of this case's program
            if filler is not None:
                ttnn.deallocate(filler)
            del dec, cache
            gc.collect()
    finally:
        CM.close_mesh(mesh)
    for r in rows:
        print("SUMMARY b=%d ctx=%d step=%.1fus floor=%.1fus util=%.2f" % (r[0], r[1], r[2], r[3], r[3] / r[2]))


if __name__ == "__main__":
    (main_time if len(sys.argv) > 1 and sys.argv[1] == "time" else main_correct)()
