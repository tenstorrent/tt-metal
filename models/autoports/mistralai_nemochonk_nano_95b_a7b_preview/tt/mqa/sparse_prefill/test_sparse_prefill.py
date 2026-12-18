"""Sparse prefill (indexer + attention + combine) on device vs fp32, with real block weights and synthetic inputs.

The caches hold positions 0..L-1 (K|V, indexer keys from the fp32 projections); the chunk = rows from start to L-1.
Checks per valid query row:
  selection: n == min(pos + 1, 2048), all keys <= pos, unique; pos < 2048: exactly 0..pos; else the device set is a
             top-2048 of the fp32 scores (from the device's indexer keys and bf16 qI / wI) up to rounding:
             max(unselected) - min(selected) <= 1e-3 (the decode test's margin check)
  attention: combined output vs fp32 attention over the device set (bf16 Q, cache K/V): PCC >= 0.9995 and
             least-squares gain within 1e-3 (on o and through wo).
Run (card): python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa.sparse_prefill.test_sparse_prefill
"""
import functools
import operator
import os
import sys
import time

import torch

import ttnn
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt import ckpt
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt import common as CM
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.gdp.chunked import reserve_decode_l1
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa import cache as C
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa import golden as G
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa.sparse_prefill import sparse as SP


def bf(x):
    return x.bfloat16().float()


def pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return float(torch.corrcoef(torch.stack([a, b]))[0, 1])


def gain(d, r):
    d, r = d.double().flatten(), r.double().flatten()
    return float((d * r).sum() / (r * r).sum())


def rep(mesh, t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT):
    return ttnn.from_torch(t.contiguous(), dtype=dtype, layout=layout, device=mesh,
                           memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))


def okey(v):
    b = v.float().contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    h = b >> 16
    return torch.where(v < 0, 0xFFFF - h, h | 0x8000)


def records(rec, cnt, nd, B, nqt):
    """-> per query row of the chunk: sorted global positions (list of tensors)."""
    sel = [[] for _ in range(32 * nqt)]
    for c in range(nd):
        r = ttnn.to_torch(ttnn.get_device_tensors(rec)[c]).to(torch.int64) & 0xFFFFFFFF
        n = ttnn.to_torch(ttnn.get_device_tensors(cnt)[c]).to(torch.int64)[:, 0]
        for u in range(2 * nqt):
            k = int(n[u])
            if k == 0:
                continue
            L = r[u, 0:2 * k:2]
            qb = r[u, 1:2 * k:2]
            pos = (L // 32) * B + 32 * c + (L % 32)
            for q in range(16):
                m = ((qb >> q) & 1).bool()
                if m.any():
                    sel[16 * u + q].append(pos[m])
    return [torch.sort(torch.cat(s)).values if s else torch.zeros(0, dtype=torch.int64) for s in sel]


def run_case(mesh, W, name, L, start, seed):
    nd = int(mesh.shape[1])
    B = C.block_size_for(nd)
    fails = []
    h = G.synthetic_h(W, L, seed=seed).bfloat16().float()
    Pr = G.projections(W, h)
    nb = (L + B - 1) // B + 2
    cache = C.allocate(mesh, nb)
    pt_row = torch.randperm(nb, generator=torch.Generator().manual_seed(seed))[: (L + B - 1) // B].tolist()
    if os.environ.get("SP_TEST_PT") == "ident":  # debug: identity page table
        pt_row = list(range((L + B - 1) // B))
    pt = C.page_table_tensor(mesh, pt_row)
    L32 = (L + 31) // 32 * 32
    kv = torch.zeros(L32, 512)
    kv[:L, :256], kv[:L, 256:] = Pr["K"], Pr["V"]
    ki = torch.zeros(L32, 128)
    ki[:L] = Pr["kI"]
    C.fill_kv(mesh, cache, rep(mesh, kv.reshape(1, 1, L32, 512), layout=ttnn.ROW_MAJOR_LAYOUT), pt, 0, L)
    C.fill_idx(mesh, cache, rep(mesh, ki.reshape(1, 1, L32, 128), dtype=ttnn.bfloat8_b), pt, 0, L)
    kid = ttnn.to_torch(ttnn.get_device_tensors(C.gather_idx(mesh, cache, pt, L32))[0]).float()[0, 0, :L]
    kvd = ttnn.to_torch(ttnn.get_device_tensors(C.gather_kv(mesh, cache, pt, L))[0]).float()
    a = start % 32
    p0 = start - a
    nv = L - start
    Tp = (a + nv + 31) // 32 * 32
    rows = torch.arange(p0, p0 + Tp).clamp(max=L - 1)  # rows past L: copies of the last (invalid rows)
    q = bf(Pr["Q"].reshape(L, 4096)[rows])
    qI = bf(Pr["qI"].reshape(L, 512)[rows])
    wI = torch.zeros(Tp, 32)
    wI[:, :4] = bf(Pr["wI"][rows])
    keep = {"dump": True}
    t0 = time.time()
    y = SP.sparse_attention(mesh, cache, pt, rep(mesh, q.reshape(1, 1, Tp, 4096)),
                            rep(mesh, qI.reshape(1, 1, Tp, 512)), rep(mesh, wI.reshape(1, 1, Tp, 32)),
                            p0, a, nv, keep=keep)
    ttnn.synchronize_device(mesh)
    dt = time.time() - t0
    o = sum(ttnn.to_torch(x).float() for x in ttnn.get_device_tensors(y)).reshape(Tp, 16, 256)
    sel = records(keep["rec"], keep["cnt"], nd, B, Tp // 32)
    print(f"DBG {name} indexer {os.environ.get('NEMOCHONK_SP_IDX', 'v2')} v2 fail tiles {keep.get('v2_fail_tiles')}",
          flush=True)
    if "q16_after" in keep:
        qa = keep["q16_after"].reshape(Tp, 4096)
        print(f"DBG {name} q16 after attention: max|q16*16 - q| {float((qa * 16 - q).abs().max()):.3g}; "
              f"rerun identical (o, m, l per chip) {keep['rerun_same']}", flush=True)
    for c in range(nd):  # debug: finiteness of the chip partials
        fo, fm, fl = (bool(torch.isfinite(ttnn.to_torch(ttnn.get_device_tensors(keep[k])[c]).float()).all())
                      for k in ("o", "m", "l"))
        print(f"DBG {name} chip {c}: finite O {fo} m {fm} l {fl}", flush=True)
        if not (fo and fl):
            od_ = ttnn.to_torch(ttnn.get_device_tensors(keep["o"])[c]).float()[0, 0]
            md_ = ttnn.to_torch(ttnn.get_device_tensors(keep["m"])[c]).float()[0, 0, :, 0]
            ld_ = ttnn.to_torch(ttnn.get_device_tensors(keep["l"])[c]).float()[0, 0, :, 0]
            cn_ = ttnn.to_torch(ttnn.get_device_tensors(keep["cnt"])[c]).to(torch.int64)[:, 0]
            badr = torch.nonzero(~torch.isfinite(od_).all(-1) | ~torch.isfinite(ld_)).flatten()
            us = sorted(set((badr // 256).tolist()))
            print(f"   nonfinite rows {len(badr)} of {len(ld_)}; units {us[:12]} (counts {[int(cn_[u]) for u in us[:12]]});"
                  f" first rows {badr[:6].tolist()} m {md_[badr[:6]].tolist()} l {ld_[badr[:6]].tolist()};"
                  f" all-unit counts {cn_.tolist()[:16]}", flush=True)
            u0 = us[0]  # first failing unit: row tiles, queries, records
            rows_ = torch.arange(u0 * 256, u0 * 256 + 256)
            fin_ = (torch.isfinite(od_[rows_]).all(-1) & torch.isfinite(ld_[rows_]))
            rec_ = ttnn.to_torch(ttnn.get_device_tensors(keep["rec"])[c]).to(torch.int64) & 0xFFFFFFFF
            k_ = int(cn_[u0])
            Lr = rec_[u0, 0:2 * k_:2]
            qb_ = rec_[u0, 1:2 * k_:2]
            print(f"   unit {u0}: finite per row tile {[bool(fin_[32 * t:32 * t + 32].all()) for t in range(8)]} "
                  f"finite rows per query {[int(fin_[16 * qq:16 * qq + 16].sum()) for qq in range(16)]}; "
                  f"m per query {[round(float(md_[u0 * 256 + 16 * qq]), 3) for qq in range(16)]}; "
                  f"records {k_}: L {Lr[:8].tolist()}..{Lr[-8:].tolist()} sorted {bool((Lr[1:] > Lr[:-1]).all())} "
                  f"blocks {sorted(set((Lr // 32).tolist()))[:20]} pages {[pt_row[b] for b in sorted(set((Lr // 32).tolist()))][:20]} "
                  f"qmask per kt {[hex(functools.reduce(operator.or_, qb_[i:i + 32].tolist(), 0)) for i in range(0, k_, 32)][:8]} "
                  f"query bits {[int(((qb_ >> qq) & 1).sum()) for qq in range(16)]}", flush=True)
    # debug: candidate keys (v2 lists) vs the host keys of the fp32 scores, for the last row
    if "lst" in keep:
        r = a + nv - 1
        pos = p0 + r
        sc = G.index_scores(qI[r].reshape(1, 4, 128), wI[r, :4].reshape(1, 4), kid[: pos + 1])[0]
        uh = okey(sc)
        for c in range(nd):
            n = int(keep["h256"][c].reshape(-1, 256)[r].sum())
            e = keep["lst"][c][r, : 2 * min(n, SP.CAPQ)].reshape(-1, 2)
            Lp = (e[:, 0] // 32) * B + 32 * c + e[:, 0] % 32
            ok = Lp <= pos
            d = ((e[ok, 1] >> 16) - uh[Lp[ok]]).abs()  # 32-bit device keys vs the host 16-bit keys
            col = e[:, 0] % 32
            bad = d > 2
            print(f"DBG {name} row {r} chip {c}: candidates {n}, keys vs host: max|d| {int(d.max()) if len(d) else -1} "
                  f"bad {int(bad.sum())} of {int(ok.sum())}; bad cols {torch.bincount(col[ok][bad], minlength=32).tolist()}",
                  flush=True)
            if bad.any():
                i = torch.nonzero(bad).flatten()[:4]
                print(f"   e.g. pos {Lp[ok][i].tolist()} dev {(e[ok, 1][i] >> 16).tolist()} host {uh[Lp[ok][i]].tolist()} "
                      f"host score {sc[Lp[ok][i]].tolist()}", flush=True)
    # debug: per-chip attention statistics of unit 0 vs host (m, l of the rows over the chip's selected keys)
    for c in range(nd):
        md = ttnn.to_torch(ttnn.get_device_tensors(keep["m"])[c]).float()[0, 0, :256, 0]
        ld = ttnn.to_torch(ttnn.get_device_tensors(keep["l"])[c]).float()[0, 0, :256, 0]
        mh, lh = torch.full((256,), SP.NEG), torch.zeros(256)
        for qq in range(16):
            r = qq
            if not (a <= r < a + nv):
                continue
            s_ = sel[r]
            s_ = s_[((s_ % B) // 32) == c]
            if len(s_) == 0:
                continue
            att = (q[r].reshape(16, 256) @ kvd[s_, :256].T) / 16.0
            mh[qq * 16:(qq + 1) * 16] = att.max(-1).values
            lh[qq * 16:(qq + 1) * 16] = (att - att.max(-1, keepdim=True).values).exp().sum(-1)
        dm = (md - mh).abs()
        print(f"DBG {name} chip {c} unit0: m max|d| {float(dm.max()):.3g} l dev/host {ld[:4].tolist()} {lh[:4].tolist()} "
              f"m {md[:2].tolist()} {mh[:2].tolist()}", flush=True)
    # debug: per-chip flash partials (unnormalized O_c, l_c) vs host with the device's own m_c, units 0, mid, last
    nu_ = 2 * (Tp // 32)
    for c in range(nd):
        od_ = ttnn.to_torch(ttnn.get_device_tensors(keep["o"])[c]).float()[0, 0]
        md_ = ttnn.to_torch(ttnn.get_device_tensors(keep["m"])[c]).float()[0, 0, :, 0]
        ld_ = ttnn.to_torch(ttnn.get_device_tensors(keep["l"])[c]).float()[0, 0, :, 0]
        for u in sorted({0, nu_ // 2, nu_ - 1}):
            lr, lh_, orr, oh_ = [], [], [], []
            for qq in range(16):
                r = 16 * u + qq
                if not (a <= r < a + nv):
                    continue
                s_ = sel[r]
                s_ = s_[((s_ % B) // 32) == c]
                if len(s_) == 0:
                    continue
                rows_ = slice(r * 16, r * 16 + 16)
                att = (q[r].reshape(16, 256) @ kvd[s_, :256].T) / 16.0
                e = (att - md_[rows_, None]).exp()
                lh_.append(e.sum(-1))
                lr.append(ld_[rows_])
                oh_.append(e @ kvd[s_, 256:])
                orr.append(od_[rows_])
            if not lr:
                continue
            lr, lh_, orr, oh_ = torch.cat(lr), torch.cat(lh_), torch.cat(orr), torch.cat(oh_)
            print(f"DBG {name} chip {c} unit {u} partials vs host (device m): l ratio mean {float((lr / lh_).mean()):.5f} "
                  f"min {float((lr / lh_).min()):.5f} max {float((lr / lh_).max()):.5f}; O gain {gain(orr, oh_):.5f} "
                  f"pcc {pcc(orr, oh_):.6f}; O/l gain {gain(orr / lr[:, None], oh_ / lh_[:, None]):.5f}", flush=True)
    # debug: device histograms of the passes vs host histograms (fp32 scores from device keys) for a few rows
    chip_of = (torch.arange(L) % B) // 32
    hs = [ttnn.to_torch(ttnn.get_device_tensors(hh)[0]).float() for hh in keep["hists"]]  # [1, nd, Tp, 32]
    for r in [a + nv - 1, a + nv // 2] if p0 + a + nv > 2048 else []:
        pos = p0 + r
        sc = G.index_scores(qI[r].reshape(1, 4, 128), wI[r, :4].reshape(1, 4), kid[: pos + 1])[0]
        u = okey(sc)
        need, pref = 2048, 0
        for pi, hh in enumerate(hs):
            SH = 12 - 4 * pi
            msk = (u >> (SH + 4)) == pref
            host = torch.stack([torch.bincount(((u[msk & (chip_of[: pos + 1] == c)]) >> SH) & 15, minlength=16)
                                for c in range(nd)])
            dev = hh[0, :, r, :16].to(torch.int64)
            print(f"DBG {name} row {r} pass {pi + 1} pref {pref:#x}: dev {dev.tolist()} host {host.tolist()}",
                  flush=True)
            tot = dev.sum(0)
            cum, b = 0, 15
            while b > 0 and cum + int(tot[b]) < need:
                cum += int(tot[b])
                b -= 1
            need -= cum
            pref = pref * 16 + b
    # ---- selection
    bad, worst, nzero = [], -1.0, 0
    vrows = list(range(a, a + nv))
    for r in vrows:
        pos = p0 + r
        s = sel[r]
        n = len(s)
        want = min(pos + 1, SP.TOPK)
        ok = n == want and (n == 0 or int(s.max()) <= pos) and len(torch.unique(s)) == n
        if ok and pos + 1 <= SP.TOPK:
            ok = torch.equal(s, torch.arange(pos + 1))
        elif ok:
            sc = G.index_scores(qI[r].reshape(1, 4, 128), wI[r, :4].reshape(1, 4), kid[: pos + 1])[0]
            m = torch.zeros(pos + 1, dtype=torch.bool)
            m[s] = True
            margin = float(sc[~m].max() - sc[m].min())
            worst = max(worst, margin)
            nzero += int((sc == 0).sum())
            ok = margin <= 1e-3
        if not ok:
            bad.append((pos, n))
    print(f"RES {name} selection: rows {len(vrows)} bad {len(bad)} {bad[:5]} worst margin {worst:.2e} "
          f"(exact-zero scores {nzero})", flush=True)
    if bad:
        fails.append(f"{name} select {len(bad)}")
    # ---- attention vs fp32 over the device set
    Kd, Vd = kvd[:, :256], kvd[:, 256:]
    od, orf = [], []
    for r in vrows:
        s = sel[r]
        if len(s) == 0:
            continue
        att = (q[r].reshape(16, 256) @ Kd[s].T) / 16.0
        orf.append(att.softmax(-1) @ Vd[s])
        od.append(o[r])
    od, orf = torch.stack(od), torch.stack(orf)
    p_, g_ = pcc(od, orf), gain(od, orf)
    wo = W["wo"].double()
    gy = gain(od.reshape(-1, 4096).double() @ wo.T, orf.reshape(-1, 4096).double() @ wo.T)
    fin = bool(torch.isfinite(od).all())
    print(f"RES {name} attention: pcc {p_:.6f} gain {g_:.5f} wo-gain {gy:.5f} finite {fin} ({dt:.1f}s incl. compile)",
          flush=True)
    if not (p_ >= 0.9995 and abs(g_ - 1) < 1e-3 and abs(gy - 1) < 1e-3 and fin):
        fails.append(f"{name} attention pcc {p_:.6f} gain {g_:.5f} {gy:.5f}")
    for t in [keep["rec"], keep["cnt"], keep["o"], keep["m"], keep["l"], cache.kv, cache.idx] + keep["hists"]:
        ttnn.deallocate(t)
    return fails


def bench(paths=("dense", "sparse")):
    """Per-layer mqa_prefill times (synchronized, under the decode L1 reservation): fresh 8K, 32K as 4 chunks of 8K
    (time per chunk), 32K in one call; for the dense and the sparse path."""
    import os

    from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa import prefill as PF

    blk = [b for b in ckpt.blocks() if b.mixer == "mqa"][0]
    W = G.load_weights(blk)
    mesh = CM.open_mesh()
    l1_guard = reserve_decode_l1(mesh)  # noqa: F841
    nd = int(mesh.shape[1])
    try:
        w = PF.prepare_mqa_weights(mesh, blk)
        T = 32768
        caches = C.allocate(mesh, T // C.block_size_for(nd) + 8)
        pt_row = torch.randperm(caches.num_blocks, generator=torch.Generator().manual_seed(3))[: T // caches.block_size]
        pt_row = pt_row.tolist()
        h = G.synthetic_h(W, T, seed=11)
        hd = {}

        def run(p0, n, label=None):
            SP.PROF.clear()
            if n not in hd:
                hd[n] = rep(mesh, h[:n].reshape(1, 1, n, 3072))
            x = hd[n] if p0 == 0 else rep(mesh, h[p0:p0 + n].reshape(1, 1, n, 3072))
            t0 = time.time()
            y = PF.mqa_prefill(w, x, caches, pt_row, p0, n)
            ttnn.synchronize_device(mesh)
            dt = (time.time() - t0) * 1e3
            ttnn.deallocate(y)
            if label and SP.PROF:
                print(f"PROF {label}: " + " ".join(f"{k} {v * 1e3:.1f} ms" for k, v in SP.PROF.items()), flush=True)
            return dt

        for path in paths:
            os.environ["NEMOCHONK_SPARSE_PREFILL"] = "1" if path == "sparse" else "0"
            run(0, 8192)  # compile / warm-up
            ts = [run(0, 8192) for _ in range(2)]
            print(f"TIME {path} fresh 8192: {min(ts):.2f} ms per layer", flush=True)
            for p0 in range(0, T, 8192):  # compile pass (every chunk start is a new shape on the default path)
                run(p0, 8192)
            cs = [run(p0, 8192, f"{path} chunk@{p0}") for p0 in range(0, T, 8192)]
            print(f"TIME {path} 32K as 4 x 8K chunks (warm): " + " ".join(f"{c:.1f}" for c in cs) + " ms", flush=True)
            if path == "sparse" or os.environ.get("SP_BENCH_DENSE32K"):
                run(0, T)
                print(f"TIME {path} 32768 in one call: {run(0, T, f'{path} 32K'):.1f} ms per layer", flush=True)
    finally:
        CM.close_mesh(mesh)
    return 0


def main():
    if sys.argv[1:2] == ["bench"]:
        return bench(tuple(sys.argv[2:]) or ("dense", "sparse"))
    blk = [b for b in ckpt.blocks() if b.mixer == "mqa"][0]
    W = G.load_weights(blk)
    mesh = CM.open_mesh()
    l1_guard = reserve_decode_l1(mesh)  # noqa: F841
    cases = [("fresh256", 256, 0), ("fresh2560", 2560, 0), ("unaligned3037+263", 3300, 3037),
             ("cont8192+1024", 9216, 8192)]
    only = sys.argv[1:]
    fails = []
    try:
        for i, (name, L, start) in enumerate(cases):
            if only and name not in only:
                continue
            fails += run_case(mesh, W, name, L, start, seed=20 + i)
    finally:
        CM.close_mesh(mesh)
    print("FAILS", fails, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
