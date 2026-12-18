# SPDX-License-Identifier: Apache-2.0
"""Device test of the fused decode tail: final HC mixer -> LM head -> top-32 -> 2-chip exchange -> sampler.

MODE=acc   : real final hyper states (goldens short.pt), debug logits + debug top-32; logits PCC, top-32 sets, greedy
             token vs fp32 argmax, sampler bit-exactness vs a host model, same token on both chips, large seeds.
MODE=dist  : one logits row in every user row, distinct seeds, many launches: chi-square of the sampled tokens
             against softmax of the top-k / top-p filtered device candidates (T = 1.0 and 0.6).
MODE=perf  : timing (no debug outputs) with per-core timestamps.
Env: B (1..32), R (readers per DRAM bank), W (columns per block), NBUF, RNOC, NREP.
"""
import os
import sys
import time

import numpy as np
import torch

import ttnn

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(MODEL, "reference"))
sys.path.insert(0, MODEL)
from tt.fused.common import GRID_X, GRID_Y, const_tiles, crs, tile_row_tensor, ts_read, ts_tensor  # noqa: E402
from tt.fused.lmhead import (  # noqa: E402
    HUB,
    VL,
    VOCAB,
    Plan,
    build,
    cc,
    f2fix,
    f2key,
    host_sample,
    make_params,
    to_i32,
)
from tt.weights import BFP8, TP, WeightLoader, load_hc  # noqa: E402

GOLD = "/home/vkovacevic/bringup-qwen4-p300/cache/qwen4_goldens/short.pt"
TICK_HZ = 1.35e9


# ----------------------------------------------------------------------------------------------- golden
def golden_logits(L, h):
    """fp32 reference on the bf16-rounded input: hc_mix (no inject) + lm_head."""
    p = "hyper_connection_mixer."
    nw = L.raw(p + "hc_norm.weight").float()
    wd = L.raw(p + "input_mix_weight_down.weight").float()
    wu = L.raw(p + "input_mix_weight_up.weight").float()
    T = h.shape[0]
    xs = h.view(T, 4, 2048)
    xn = (xs * torch.rsqrt(xs.pow(2).mean(-1, keepdim=True) + 1e-6)).reshape(T, 8192) * (1 + nw)
    g = torch.sigmoid(torch.nn.functional.silu(xn @ wd.T / 4) @ wu.T).view(T, 4, 2048)
    hs = (g * xn.view(T, 4, 2048)).mean(1)
    lm = L.raw("lm_head.weight")
    out = torch.empty(T, VOCAB)
    for c0 in range(0, VOCAB, 16384):
        out[:, c0 : c0 + 16384] = hs @ lm[c0 : c0 + 16384].float().T
    return out, hs


def pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return torch.corrcoef(torch.stack([a, b]))[0, 1].item()


# ----------------------------------------------------------------------------------------------- main
def main():
    mode = os.environ.get("MODE", "acc")
    B = int(os.environ.get("B", "32"))
    R = int(os.environ.get("R", "8"))
    W = int(os.environ.get("W", "4"))
    NBUF = int(os.environ.get("NBUF", "2"))
    rnoc = int(os.environ.get("RNOC", "0"))
    nrep = int(os.environ.get("NREP", "20"))
    from tt.fused.common import open_q4_mesh

    md = open_q4_mesh()
    fails = []
    try:
        plan = Plan(md, R, W, NBUF, rnoc)
        print(f"plan: R={R} ({plan.L} LM cores) W={W} NBUF={NBUF} RNOC={rnoc} xc={plan.xc} leaders={plan.leaders}")
        print("LM cores (x, y, bank, c0, ncol):", plan.lm)
        Lw = WeightLoader(md)
        t0 = time.time()
        hcw = load_hc(Lw, "hyper_connection_mixer.", "final_hc", with_inject=False)

        def b_lm(ch):
            return Lw.raw("lm_head.weight")[ch * VL : (ch + 1) * VL].float().T.contiguous()

        t_lm = Lw.put("lm_head", lambda: torch.cat([b_lm(c) for c in range(TP)], 0), BFP8, True)
        print(f"weights loaded in {time.time()-t0:.1f}s; lm_head {t_lm.shape} {t_lm.dtype}")

        gold = torch.load(GOLD, map_location="cpu", weights_only=False, mmap=True)
        fh = gold["dump"]["final_hyper"]
        if mode == "dist":
            # row 9 of short.pt: broad next-token distribution (18 / 16 tokens survive top_k 20 + top_p 0.95 at T 1.0 / 0.6)
            rows = [int(os.environ.get("DIST_ROW", "9"))] * 32
        else:
            rows = list(range(fh.shape[0] - 32, fh.shape[0]))
        h = torch.zeros(32, 8192)
        h[:B] = fh[rows[:B]].float()

        t_x = tile_row_tensor(h, "fp32", md)
        t_cst = tile_row_tensor(const_tiles(), "bf16", md)
        rm = dict(layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)

        def rm_i32(t):
            x = ttnn.from_torch(t, dtype=ttnn.int32, mesh_mapper=ttnn.ReplicateTensorToMesh(md), **rm)
            return ttnn.to_device(x, md, memory_config=ttnn.DRAM_MEMORY_CONFIG)

        t_par = rm_i32(torch.zeros(32, 16, dtype=torch.int32))
        t_out = rm_i32(torch.full((1, 32), 7777, dtype=torch.int32))  # rows >= B must come back 0
        t_dbg = rm_i32(torch.zeros(32, 64, dtype=torch.int32))
        dbg_logits = mode == "acc"
        t_lg = tile_row_tensor(torch.zeros(32, VL if dbg_logits else 32), "fp32", md)
        ts = ts_tensor(md)
        gsems = [ttnn.create_global_semaphore(md, crs([cc(plan.xc)]), 0) for _ in range(2)]
        tens = (t_x, t_cst, hcw, t_lm, t_par, t_out, t_dbg, t_lg)
        mpds = build(md, plan, B, ts, tens, dbg_logits, gsems)
        io = [t_x, t_cst, hcw.nw, hcw.Wd, hcw.Wu, t_lm, t_par, t_out, t_dbg, t_lg, ts]
        launch = [0]

        def run(par_np=None):
            if par_np is not None:
                host = ttnn.from_torch(
                    to_i32(par_np),
                    dtype=ttnn.int32,
                    mesh_mapper=ttnn.ReplicateTensorToMesh(md),
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                )
                ttnn.copy_host_to_device_tensor(host, t_par)
            ttnn.generic_op(io, mpds[launch[0] % 2])
            launch[0] += 1

        def read_i32(t):
            x = ttnn.to_torch(t, mesh_composer=ttnn.ConcatMeshToTensor(md, dim=0))
            return x.view(2, -1, x.shape[-1]).to(torch.int64).numpy()

        def read_par():
            return read_i32(t_par)

        if mode == "api":  # tt.fused.lmhead.LmHead with GdnShared, sharded [64, 8192] hin as the layers write it
            from tt.fused.gdn_layer import GdnShared
            from tt.fused.lmhead import LmHead, params_tensor, tokens_tensor, write_params

            shared = GdnShared(md)
            hin = ttnn.to_device(
                ttnn.from_torch(
                    torch.cat([h, h]).float(),
                    dtype=ttnn.float32,
                    layout=ttnn.TILE_LAYOUT,
                    mesh_mapper=ttnn.ShardTensorToMesh(md, dim=0),
                ),
                md,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            t_p, t_o = params_tensor(md), tokens_tensor(md)
            head = LmHead(shared, Lw, B, hin, t_p, t_o, dbg_topk=True)
            gl, _ = golden_logits(Lw, h[:B])
            ref = gl.argmax(-1)
            top2 = gl.topk(2, dim=-1).values
            for step in range(3):
                if step == 1:
                    write_params(t_p, make_params(B, temperature=0.6, seeds=list(range(32))), md)
                head.run()
                tok = read_i32(t_o)[:, 0, :B]
                same = (tok[0] == tok[1]).all()
                if step == 0:
                    bad = [r for r in range(B) if tok[0, r] != ref[r] and top2[r, 0] - top2[r, 1] > 0.05]
                    print(f"api greedy: chips equal {same}; mismatches beyond near-tie: {bad}")
                    if bad:
                        fails.append(f"api greedy {bad}")
                else:
                    cnt = read_i32(t_p)[:, :B, 7]
                    print(
                        f"api sample step {step}: chips equal {same}; counters {cnt[0, :4].tolist()}; tok {tok[0, :8]}"
                    )
                if not same:
                    fails.append(f"api step {step}: chips differ")
            # pruning (bound board) vs no pruning: final top-32 lists (dbg) and tokens must be bit-identical
            from tt.fused.lmhead import Plan as LmPlan

            p0 = LmPlan(md, 8, 4, 2, 0)
            p0.bound = 0
            head0 = LmHead(shared, Lw, B, hin, t_p, t_o, dbg_topk=True, plan=p0)
            write_params(t_p, make_params(B, temperature=0.0), md)
            res = []
            for hd in (head, head0, head):
                hd.run()
                res.append((read_i32(hd.dbg).copy(), read_i32(t_o)[:, 0, :B].copy()))
            same_lists = all(np.array_equal(res[0][0][:, :B], r[0][:, :B]) for r in res[1:])
            same_tok = all(np.array_equal(res[0][1], r[1]) for r in res[1:])
            print(f"api pruned vs unpruned: top-32 lists identical {same_lists}; greedy tokens identical {same_tok}")
            if not (same_lists and same_tok):
                fails.append("pruned != unpruned")
            for alt in (0, 1):
                ttnn.synchronize_device(md)
                t0 = time.time()
                for i in range(nrep):
                    head.run(i % 2 if alt else 0)
                ttnn.synchronize_device(md)
                print(
                    f"api: {nrep} launches, parity {'alternating' if alt else 0}, avg wall {(time.time()-t0)/nrep*1e6:.0f} us"
                )
            report_ts(ts_read(shared.ts, md), head.plan, B)
            return
        elif mode == "acc":
            t0 = time.time()
            gl, hs = golden_logits(Lw, h[:B])
            print(f"golden {time.time()-t0:.1f}s")
            gtop_v, gtop_i = gl.topk(32, dim=-1)
            # ---- greedy + debug logits
            run(make_params(B, temperature=0.0))
            ttnn.synchronize_device(md)
            lg = ttnn.to_torch(t_lg, mesh_composer=ttnn.ConcatMeshToTensor(md, dim=0)).float()
            dev = torch.cat([lg[:32], lg[32:]], dim=1)[:B]  # chip 0 vocab first half
            p = pcc(dev, gl)
            err = (dev - gl).abs()
            print(f"logits PCC {p:.6f}  maxabs {err.max():.4f}  mean abs {err.mean():.5f}  (golden std {gl.std():.3f})")
            if p < 0.999:
                fails.append(f"logits pcc {p}")
            for c in range(2):
                pc_ = pcc(lg[32 * c : 32 * c + B], gl[:, c * VL : (c + 1) * VL])
                print(f"  chip{c} logits PCC {pc_:.6f}")
            tok = read_i32(t_out)[:, 0, :B]
            dbg = read_i32(t_dbg)[:, :B]
            print("tokens chip0", tok[0].tolist())
            if not (tok[0] == tok[1]).all():
                fails.append("greedy tokens differ between chips")
            rest = read_i32(t_out)[:, 0, B:32]
            print(f"token rows >= B all zero: {bool((rest == 0).all())}")
            if not (rest == 0).all():
                fails.append("token rows >= B not zero")
            if not (dbg[0] == dbg[1]).all():
                fails.append("debug top-32 differ between chips")
            dv = torch.from_numpy(dbg[0, :, :32].astype(np.uint32).view(np.float32).copy())
            di = torch.from_numpy(dbg[0, :, 32:].copy())
            # device candidates == top-32 of the device's own full logits (exact)
            dt_v, dt_i = dev.topk(32, dim=-1)
            own = sum(int(set(di[r].tolist()) != set(dt_i[r].tolist())) for r in range(B))
            print(
                f"device top-32 vs top-32 of device full logits: {own} rows differ (set), values equal: {torch.equal(dv.sort(-1).values, dt_v.sort(-1).values)}"
            )
            if own:
                fails.append(f"merge: {own} rows differ from device full-logit top-32")
            # vs fp32: sets equal except near-ties (ids whose fp32 logit is within tol of the 32nd)
            tol = float(os.environ.get("TIETOL", "0.05"))
            bad = 0
            nmis = 0
            for r in range(B):
                s_dev, s_ref = set(di[r].tolist()), set(gtop_i[r].tolist())
                diff = s_dev ^ s_ref
                nmis += len(diff) // 2
                kth = gtop_v[r, 31].item()
                for t in diff:
                    if abs(gl[r, t].item() - kth) > tol:
                        bad += 1
            print(f"top-32 vs fp32: {nmis} swapped pairs over {B} rows, {bad} outside near-tie tol {tol}")
            if bad:
                fails.append(f"top-32 set mismatch beyond near-ties: {bad}")
            am = gl.argmax(-1)
            gap = (gtop_v[:, 0] - gtop_v[:, 1]).numpy()
            gbad = [(r, int(tok[0][r]), int(am[r]), float(gap[r])) for r in range(B) if tok[0][r] != am[r]]
            print(f"greedy == fp32 argmax: {B-len(gbad)}/{B}; mismatches (row, dev, ref, ref top1-top2 gap): {gbad}")
            if any(g[3] > tol for g in gbad):
                fails.append("greedy token mismatch beyond near-tie")
            # ---- sampling: bit-exact vs host model, both chips, counters, large seeds, unseeded
            cases = [
                ("T1.0 k20 p0.95", dict(temperature=1.0, top_k=20, top_p=0.95), [1234 + r for r in range(32)]),
                (
                    "T0.6 k20 p0.95 seeds>2^40",
                    dict(temperature=0.6, top_k=20, top_p=0.95),
                    [2**40 + 77 * r for r in range(32)],
                ),
                (
                    "T1.0 k32 p1 min_p0.05 seed 2^63-1",
                    dict(temperature=1.0, top_k=32, top_p=1.0, min_p=0.05),
                    [2**63 - 1 - r for r in range(32)],
                ),
                ("unseeded T1.0 k20", dict(temperature=1.0, top_k=20, top_p=0.95), None),
            ]
            for name, kw, seeds in cases:
                par = make_params(B, seeds=seeds, **kw)
                ok, nstep, draws = True, 3, []
                for step in range(nstep):
                    run(par if step == 0 else None)
                    ttnn.synchronize_device(md)
                    tok = read_i32(t_out)[:, 0, :B]
                    dbg = read_i32(t_dbg)[:, :B]
                    pr = read_par()[0]
                    if not (tok[0] == tok[1]).all():
                        ok = False
                        fails.append(f"{name}: chips differ")
                    for r in range(B):
                        prow = [int(v) & 0xFFFFFFFF for v in par[r]]
                        prow[7] = step
                        bits = [int(v) & 0xFFFFFFFF for v in dbg[0, r, :32]]
                        i = host_sample(bits, prow)
                        if int(dbg[0, r, 32 + i]) != int(tok[0][r]):
                            ok = False
                        if int(pr[r, 7]) != step + 1:
                            ok = False
                    draws.append(tok[0].copy())
                distinct = len({tuple(d.tolist()) for d in draws})
                print(
                    f"sampling [{name}]: host bit-exact & chips equal & counter advanced: {ok}; distinct draws over {nstep} steps: {distinct}; tokens step0 {draws[0][:8].tolist()}"
                )
                if not ok:
                    fails.append(f"sampling {name} not bit-exact")
        elif mode == "dist":
            from scipy.stats import chisquare

            for T in (1.0, 0.6):
                seeds = [9_000_000_000 + 1000 * r for r in range(32)]
                par = make_params(32, temperature=T, top_k=20, top_p=0.95, seeds=seeds)
                counts = {}
                bits = None
                for step in range(nrep):
                    run(par if step == 0 else None)
                    if step == 0:
                        ttnn.synchronize_device(md)
                        dbg = read_i32(t_dbg)
                        bits = dbg[0, 0, :32].copy()
                        ids = dbg[0, 0, 32:].copy()
                    tok = read_i32(t_out)[:, 0, :32]
                    assert (tok[0] == tok[1]).all(), "chips differ"
                    for t in tok[0].tolist():
                        counts[t] = counts.get(t, 0) + 1
                lv = bits.astype(np.uint32).view(np.float32).astype(np.float64)[:20] / T
                pr = np.exp(lv - lv.max())
                pr /= pr.sum()
                keep = np.concatenate([[0.0], np.cumsum(pr)[:-1]]) < 0.95
                pr = np.where(keep, pr, 0)
                pr /= pr.sum()
                n = sum(counts.values())
                obs = np.array([counts.get(int(i), 0) for i in ids[:20]], dtype=np.float64)
                outside = n - obs.sum()
                m = pr > 0
                exp_ = pr[m] * n
                cs = chisquare(obs[m], exp_)
                print(
                    f"dist T={T}: {n} draws, {m.sum()} tokens in support, outside support {outside}, chi2 {cs.statistic:.1f} p {cs.pvalue:.3f}"
                )
                print("   expected", np.round(exp_[:8]).tolist(), " observed", obs[m][:8].tolist())
                if cs.pvalue < 1e-3 or outside:
                    fails.append(f"dist T={T}: chi2 p {cs.pvalue}, outside {outside}")
        else:  # perf: CONFIGS="R:W:NBUF:RNOC,..." swept in one process
            par = make_params(B, temperature=1.0, top_k=20, top_p=0.95, seeds=[r for r in range(32)])
            cfgs = os.environ.get("CONFIGS", f"{R}:{W}:{NBUF}:{rnoc}").split(",")
            for cfg in cfgs:
                parts = cfg.split("/")
                v = [int(x) for x in parts[0].split(":")]
                for kv in parts[1:]:  # per-config env overrides, e.g. /BANKROWS=0:2;4:5
                    key, val = kv.split("=", 1)
                    os.environ[key] = val.replace(";", ",")
                plan = Plan(md, *v[:4])
                if len(v) > 4:
                    plan.dfl, plan.gate, plan.kc = v[4], v[5], v[6]
                if len(v) > 7:
                    B = v[7]
                    par = make_params(B, temperature=1.0, top_k=20, top_p=0.95, seeds=[r for r in range(32)])
                print(
                    f"=== config {cfg}: R={v[0]} W={v[1]} NBUF={v[2]} RNOC={v[3]} DFL={plan.dfl} GATE={plan.gate} KC={plan.kc} B={B} ({plan.L} LM cores)"
                )
                mpds[:] = build(md, plan, B, ts, tens, dbg_logits, gsems)
                run(par)
                ttnn.synchronize_device(md)
                t0 = time.time()
                for _ in range(nrep):
                    run()
                ttnn.synchronize_device(md)
                print(f"avg wall per launch (untraced, incl. dispatch): {(time.time()-t0)/nrep*1e6:.1f} us")
                report_ts(ts_read(ts, md), plan, B)
            return
        # ---- timestamps (last launch)
        st = ts_read(ts, md)
        report_ts(st, plan, B)
    finally:
        ttnn.close_mesh_device(md)
    print("FAILS:", fails if fails else "none")
    print("PASS" if not fails else "FAIL")


def report_ts(st, plan, B):
    allc = [(x, y) for y in range(GRID_Y) for x in range(GRID_X)]
    ci = {c: i for i, c in enumerate(allc)}
    lm = [ci[(x, y)] for x, y, *_ in plan.lm]
    hc = [ci[c] for c in plan.hc]
    hub, xc = ci[HUB], ci[plan.xc]
    mg = sorted({ci[c] for c in plan.mergers[:B]})
    us = lambda v: v / TICK_HZ * 1e6  # noqa: E731
    lm_bytes = 2048 * VL // 1024 * 1088  # bfp8 tiles
    for c in range(st.shape[0]):
        s = st[c]
        t0 = s[:, 0, 0][s[:, 0, 0] > 0].min()
        rel = lambda v: us(v - t0)  # noqa: E731
        nc, br = s[:, 0, :], s[:, 1, :]
        lm_done = nc[lm, 3].max()
        t_end = br[xc, 5]
        print(f"chip{c} timeline (us from first core start):")
        print(f"  mixer inputs read (hc NCRISC) min/max {rel(nc[hc,1].min()):.1f}/{rel(nc[hc,1].max()):.1f}")
        print(
            f"  start spread {rel(nc[:, 0].max()):.1f}; mixer: hc r recv max {rel(br[hc,1].max()):.1f}, h recv max {rel(br[hc,2].max()):.1f}, bin sent max {rel(br[hc,3].max()):.1f}; hub hs gathered {rel(br[hub,3]):.1f}, hs mcast done {rel(br[hub,4]):.1f}"
        )
        print(
            f"  LM: first block in (median) {rel(np.median(nc[lm,2])):.1f}; hs at LM cores max {rel(br[lm,4].max()):.1f}; weight stream done min/med/max {rel(nc[lm,3].min()):.1f}/{rel(np.median(nc[lm,3])):.1f}/{rel(lm_done):.1f} -> {lm_bytes/us(lm_done - t0)/1e3:.0f} GB/s over [start, last read]"
        )
        print(
            f"  scan done min/med/max {rel(br[lm,5].min()):.1f}/{rel(np.median(br[lm,5])):.1f}/{rel(br[lm,5].max()):.1f}; lists sent max {rel(br[lm,6].max()):.1f}"
        )
        slow = sorted(range(len(lm)), key=lambda i: -br[lm[i], 5])[:4]
        print(
            "  slowest scans (x, y, bank: stream done / scan done): "
            + ", ".join(
                f"({plan.lm[i][0]},{plan.lm[i][1]},b{plan.lm[i][2]}: {rel(nc[lm[i],3]):.0f}/{rel(br[lm[i],5]):.0f})"
                for i in slow
            )
        )
        if getattr(plan, "bound", 0):
            bd = ci[plan.bd]
            print(
                f"  bound board {plan.bd}: cleared {rel(nc[bd,20]):.1f}, last scan in {rel(nc[bd,21]):.1f}, bound multicasts {int(nc[bd,22])}+{int(br[bd,22])}"
            )
        print(
            f"  merger: lists in {rel(br[mg,10].max()):.1f}, merged {rel(br[mg,11].max()):.1f}, sorted {rel(br[mg,7].max()):.1f}"
        )
        print(
            f"  merge done max {rel(br[mg,7].max()):.1f}; xc gathered {rel(nc[xc,4]):.1f}, fabric sent {rel(nc[xc,5]):.1f}, remote recv {rel(nc[xc,6]):.1f}; tokens sent max {rel(br[mg,9].max()):.1f}; token in DRAM {rel(t_end):.1f}"
        )
        # per-bank stream end
        by_bank = {}
        for x, y, b, c0, n in plan.lm:
            by_bank.setdefault(b, []).append(rel(nc[ci[(x, y)], 3]))
        print("  stream done per bank (max):", {b: round(max(v), 1) for b, v in sorted(by_bank.items())})
        if os.environ.get("PERCORE"):
            for b, v in sorted(by_bank.items()):
                print(
                    f"    bank {b}:", [(x, y, round(rel(nc[ci[(x, y)], 3]), 1)) for x, y, bb, *_ in plan.lm if bb == b]
                )
        floor = lm_bytes / 512e9 * 1e6
        print(
            f"  TOTAL {rel(t_end):.1f} us; LM-head DRAM floor {floor:.1f} us @512 GB/s ({lm_bytes/480e9*1e6:.1f} @480) -> {rel(t_end)/floor:.3f}x floor"
        )


if __name__ == "__main__":
    main()
