# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""QSA decode stage (tt/mk/qsa_stage.py) standalone vs the torch fp32 oracle (tt/mk/qsa_ref.py).

Run only through the board lock:
  tools/devjob.sh qsa_test 900 python models/autoports/qwen_qwen4_35b_a3b/tests/test_mk_qsa.py
      [--B 1 8] [--ctx 100 3000 33000] [--steps 6] [--tie] [--same] [--time] [--time-only] [--builder [--builder-l1] [--builder-tiny]]
      [--layer-cfg [--builder-tiny]]: the stage wired as in tt/mk/layer.py build_qsa_layer (layer_cfg_runner)
Per (B, ctx): users at different positions (ctx + 3 u), caches prefilled by the oracle's prefill writer
(qsa_ref.prefill_user) under a random block table; `steps` consecutive decode steps (crossing a group boundary), caches
carried on device and in the oracle independently. Per step: output max|err|, PCC, least-squares gain; the device
selection (debug dump of the owners' page ids) vs the oracle's top-512 as sets, mismatches explained by score ties /
near-threshold scores (|s - s_512| <= tol). At the end: the new kv rows, compressed keys and tail slots vs the oracle.
--tie: indexer keys with zero RoPE dims and a period of 37 groups -> exact score ties at the threshold: the device must
pick the LOWER group indices (= qsa_ref.select_groups = HF select_topk_indices(deterministic=True)).
--time: µs per step (the stage looped in one program: (t(N) - t(1)) / (N - 1)) at ctx 4096 / 32768 / 1M for B = 1
and 4096 / 32768 for B = 32, vs the DRAM floor (qsa_stage.floor_us). --phases: time a QSA_DEBUG_TS build instead and
print the per-phase timestamps (the debug marks are not in the plain build; the TS build may exceed the kernel config
budget).
"""

import argparse
import sys
import time

import torch

from models.autoports.qwen_qwen4_35b_a3b.tt import kvfmt
from models.autoports.qwen_qwen4_35b_a3b.tt.gen_core import KV_BFP8
from models.autoports.qwen_qwen4_35b_a3b.tt.mk import qsa_ref as R
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.qsa_stage import kv_rows

if KV_BFP8:  # the oracle attends over the bfp8_b-rounded rows the device stores (K1-3: equal to the QWEN4_KV_FQ=1 rows)
    R.KV_ROUND = lambda t: kvfmt.decode(*kvfmt.encode(t.float()))

BLOCK = 128


def metrics(dev, ref):
    dev, ref = dev.double().flatten(), ref.double().flatten()
    err = (dev - ref).abs().max().item()
    pcc = torch.corrcoef(torch.stack([dev, ref]))[0, 1].item()
    gain = (dev @ ref / (ref @ ref)).item()
    return err, pcc, gain, ref.abs().max().item()


def make_users(B, ctx, w, gen, tie=False, same=False):
    caches = []
    for u in range(B):
        if same and u > 0:  # identical users (own copies: the caches advance per user)
            c = caches[0]
            caches.append(R.UserCache(c.kv.clone(), c.kc.clone(), c.tail.clone(), c.n))
            continue
        L = ctx + 3 * u
        k_raw = torch.randn(L, R.HD, generator=gen)
        v = torch.randn(L, R.HD, generator=gen)
        kix = torch.randn(L, R.IXD, generator=gen)
        if tie:
            kix[:, : R.ROT] = 0.0  # RoPE-invariant compressed keys
            per = torch.randn(37 * 4, R.IXD, generator=gen)
            per[:, : R.ROT] = 0.0
            kix = per[torch.arange(L) % (37 * 4)].clone()
        caches.append(R.prefill_user(k_raw, v, kix, w))
    return caches


def block_table(B, max_blocks, num_blocks, ctx_max, gen):
    need = (ctx_max + 64 + BLOCK - 1) // BLOCK
    perm = torch.randperm(num_blocks, generator=gen)
    bt = torch.zeros(32, max_blocks, dtype=torch.int32)
    for u in range(B):
        bt[u, :need] = perm[u * need : (u + 1) * need].int()
    return bt, need


def check_sel(dev_pages, bt_row, ex, tol):
    """device selection (page ids) vs oracle (group ids): exact set equality, else every mismatch within tol of the
    threshold score"""
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.qsa_stage import unpage_selection

    dev = set(unpage_selection(dev_pages, bt_row).tolist())
    ref = set(ex["sel"].tolist())
    if dev == ref:
        return 0, True, 0.0
    sc = ex["scores"]
    thr = sc[ex["sel"]].min().item()
    diff = dev ^ ref
    worst = max(abs(sc[g].item() - thr) if g < len(sc) else float("inf") for g in diff)
    if worst > tol and check_sel.verbose > 0:
        check_sel.verbose -= 1
        dl = unpage_selection(dev_pages, bt_row).tolist()
        f = lambda gs: [(g, round(sc[g].item(), 5) if g < len(sc) else "OOR") for g in sorted(gs)][:12]  # noqa: E731
        print(f"   dev entries {len(dl)} unique {len(set(dl))} cg {len(sc)} thr {thr:.5f}")
        print(f"   dev-ref {len(dev - ref)}: {f(dev - ref)}")
        print(f"   ref-dev {len(ref - dev)}: {f(ref - dev)}")
        print(f"   raw pages head {dev_pages[:16].tolist()}")
    return len(dev - ref), worst <= tol, worst


check_sel.verbose = 2


def make_runner(ttnn, mesh, st, t, w, args, B, num_blocks, max_blocks, max_pos):
    """-> step(x [32, 3200]), read_out() -> [32, 1024]: the standalone program, or (--builder) the stage inside an
    MkBuilder program (--builder-l1: x from / out to L1 tiles [TR, 32] on the stage's core 0)"""
    nd = st.ndev
    if args.layer_cfg:
        return layer_cfg_runner(ttnn, mesh, st, t, w, args, B, num_blocks, max_blocks, max_pos)
    if not args.builder:

        def step(xd):
            st.write(t, "x", [xd] * nd)
            st.run(t)

        step.plan = (st.B, st.NC)  # the kernel's plan inputs (slots, QSA cores)
        return step, lambda: st.read(t, "out")[0].float()

    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.builder import MkBuilder
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.qsa_stage import XL1, QsaMk

    b = MkBuilder(mesh, batch=B, tiny=args.builder_tiny)
    gx, gy = b.grid
    cores = [(x, y) for y in range(gy) for x in range(gx) if (x, y) not in set(b.rect_cores)][: args.builder_cores]
    tr = b.tr
    xin = out = None
    if args.builder_l1:
        xbuf = b.l1_sharded([cores[0]], [tr, R.XW], "fp32", tile_rows=tr)
        obuf = b.l1_sharded([cores[0]], [tr, 1024], "bf16", tile_rows=tr)
        xin = XL1(cores[0], xbuf, tr)
        out = XL1(cores[0], obuf, tr, sem_key="qsa_out_test")
    stg = b.add(QsaMk("qsa", w, num_blocks=num_blocks, max_blocks=max_blocks, max_pos=max_pos, cores=cores, x=xin,
                      out=out, tensors=t, kc_pages=args.kc_pages))  # fmt: skip
    prog = b.build()
    print(
        f"builder: QSA on {len(cores)} cores, TR {tr}, x/out in {'L1' if args.builder_l1 else 'DRAM'}, "
        f"CB L1 per core {b.cb_bytes(cores[1])} B"
    )

    def step(xd):
        if args.builder_l1:
            h = ttnn.from_torch(xd[:tr].contiguous(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                                tile=ttnn.Tile([tr, 32]), mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip
            ttnn.copy_host_to_device_tensor(h, xbuf)
        else:
            st.write(t, "x", [xd] * nd)
        prog.run()

    def read_out():
        if args.builder_l1:
            o = ttnn.to_torch(ttnn.get_device_tensors(obuf)[0]).float().reshape(tr, 1024)
            return torch.cat([o, torch.zeros(32 - tr, 1024)])
        return st.read(t, "out")[0].float()

    step.plan = (B, len(cores))
    return step, read_out


def layer_cfg_runner(ttnn, mesh, st, t, w, args, B, num_blocks, max_blocks, max_pos):
    """--layer-cfg: the QSA stage wired exactly as in tt/mk/layer.py build_qsa_layer (tiny tiles if --builder-tiny):
    x_in [B, 2048] -> XFeed -> qkv Matvec (2048 x 3200, bf8, fp32 OutL1 -> L1 of QSA core 0, semaphore "qsa_x") ->
    QsaMk (the layer's core set: free cores column-major after the GR glue, minus 8 router cores; x waits on the
    matvec's semaphore) -> out XL1 on the producer core (semaphore "qsa_out") -> XFeed "o" -> out_proj Matvec -> DRAM.
    step() returns the QSA input the device produced (the oracle's x); after each step the out_proj result is checked
    against its reference from the device's QSA output (catches an early o feed)."""
    from models.autoports.qwen_qwen4_35b_a3b.tests.test_mk_matvec import x_tensor
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.builder import MkBuilder
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.far_stage import DEFAULT_LANES
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.gr_stage import Layout
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.layer import PRODUCER, free_cores
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.matvec import Matvec, OutL1, XFeed
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.qsa_stage import XL1, QsaMk, mc_rects

    b = MkBuilder(mesh, batch=B, tiny=args.builder_tiny)
    tr = b.tr
    lanes = [tuple(c) for c in DEFAULT_LANES]
    b.role("gr", free_cores(b, [PRODUCER] + lanes)[: Layout(B).NG])  # the GR glue cores of the layer
    avail = free_cores(b, [PRODUCER] + lanes)
    cores = avail[: min(64, len(avail) - 8)]
    if args.lcfg_cores:  # bisect: the first N non-rectangle cores, row-major (as --builder), producer / lanes excluded
        gx, gy = b.grid
        used = set(b.rect_cores) | {PRODUCER} | set(lanes)
        cores = [(x, y) for y in range(gy) for x in range(gx) if (x, y) not in used][: args.lcfg_cores]
    if args.lcfg_rect_idle:  # the reader rectangles' idle cores (x_land only; GDN's guests) join the QSA role
        extra = b.rect_idle_cores(exclude=cores)
        cores = cores + extra[: 64 - len(cores)]
        if args.lcfg_layer:  # as build_qsa_layer: the free cores less 8 router cores, then idle cores up to max(B, 23)
            n = max(0, len(avail) - 8)
            cores = avail[:n] + extra[: max(0, max(B, args.lcfg_n) - n)]
        print(f"   layer-cfg: QSA on {len(cores)} cores ({len(extra)} idle rectangle cores available)")
    gen = torch.Generator().manual_seed(77 + B)
    nd = st.ndev
    w_in = [torch.randn(2048, R.XW, generator=gen) / 2048**0.5 for _ in range(nd)]
    for c in range(1, nd):  # the indexer columns (q | k) are replicated, as in the model (the QSA split relies on it)
        w_in[c][:, 2560:] = w_in[0][:, 2560:]
    w_out = [torch.randn(1024, 2048, generator=gen) / 1024**0.5 for _ in range(nd)]
    x0 = torch.zeros(B, 2048)
    xt = x_tensor(mesh, x0, tr)
    if args.phases and "ts" not in t:  # QSA phase marks in the layer configuration (one step, AICLK-scaled)
        t["ts"] = st._put([torch.zeros(64, 64, dtype=torch.int32)] * st.ndev, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
    K = args.x_split  # x tiles split over QSA cores 0..K-1 (XL1 ncores): 1/K of the lockstep x L1
    tpc = R.XW // 32 // K
    xbuf = b.l1_sharded(cores[:K], [tr, R.XW // K], "fp32", tile_rows=tr)
    obuf = b.l1_sharded([PRODUCER], [tr, 1024], "bf16", tile_rows=tr)
    xf = b.add(XFeed("x", PRODUCER, 2048, x_dram=xt))
    dests = [(k * tpc, (k + 1) * tpc, False) for k in range(K)] if K > 1 else None
    o_in = OutL1(cores[:K], xbuf, "qsa_x", dests=dests)
    mv_in = b.add(Matvec("qkv_proj", w_in, xf, wdtype="bf8", out_dtype="fp32", out=o_in))
    stg = b.add(QsaMk("qsa", w, num_blocks=num_blocks, max_blocks=max_blocks, max_pos=max_pos, cores=cores,
                      x=XL1(cores[0], xbuf, tr, sem_key="qsa_x", target=lambda: o_in.targets[cores[0]], ncores=K),
                      out=XL1(PRODUCER, obuf, tr, sem_key="qsa_out"), tensors=t, kc_pages=args.kc_pages))  # fmt: skip
    xo = b.add(XFeed("o", PRODUCER, 1024, buf=obuf, in_key="qsa_out", in_target=stg.out_target))
    mv_out = b.add(Matvec("out_proj", w_out, xo))
    prog = b.build()
    print(
        f"layer-cfg: QSA on {len(cores)} cores (first {cores[:3]}), TR {tr}, "
        f"mc {mc_rects([tuple(b.noc_xy(c)) for c in cores])}"
    )
    state = dict(ok=True)

    def step(xd):
        xin = torch.randn(B, 2048, generator=gen).bfloat16().float()
        if args.same:
            xin = xin[:1].expand(B, -1).clone()
        xp = torch.zeros(1, 1, tr, 2048)
        xp[0, 0, :B] = xin
        h = ttnn.from_torch(xp, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, tile=ttnn.Tile([tr, 32]),
                            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip
        ttnn.copy_host_to_device_tensor(h, xt)
        prog.run()
        if args.phases:
            from models.autoports.qwen_qwen4_35b_a3b.tt.mk.qsa_stage import phase_report

            phase_report(st.read(t, "ts")[0], B)
        xs = ttnn.to_torch(ttnn.get_device_tensors(xbuf)[0]).float().reshape(K, tr, R.XW // K)  # shard k: cols k
        xq = xs.permute(1, 0, 2).reshape(tr, R.XW)[:B]
        _, ipcc, _, _ = metrics(xq, mv_in.reference(xin, 0)[:, : R.XW])
        o = ttnn.to_torch(ttnn.get_device_tensors(obuf)[0]).float().reshape(tr, 1024)[:B]
        _, opcc, _, _ = metrics(mv_out.result(0, B), mv_out.reference(o.bfloat16().float(), 0))
        if ipcc < 0.9999 or opcc < 0.9999:
            state["ok"] = False
        print(f"   layer-cfg: qkv_proj pcc {ipcc:.6f}, out_proj (from the QSA output) pcc {opcc:.6f}")
        return xq

    def read_out():
        o = ttnn.to_torch(ttnn.get_device_tensors(obuf)[0]).float().reshape(tr, 1024)
        return torch.cat([o, torch.zeros(32 - tr, 1024)])

    step.state = state
    step.l1 = [xbuf, obuf, xt]
    step.plan = (B, len(cores))
    return step, read_out


def run_case(ttnn, mesh, st_cls, args, B, ctx, tie=False):
    gen = torch.Generator().manual_seed(1234 + B * 7 + ctx)
    w = R.Weights.random(seed=5)
    steps = args.steps
    max_pos = ctx + 3 * B + steps + 64
    need = (max_pos + 64 + BLOCK - 1) // BLOCK  # block_table's blocks per user
    max_blocks = (need + 15) // 16 * 16
    num_blocks = B * need + 16
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.qsa_stage import paged_caches, qsa_step_fits, qsa_tile_rows

    caches = make_users(B, ctx, w, gen, tie, args.same)
    bt, _ = block_table(B, max_blocks, num_blocks, max_pos, gen)
    kv, kc, tail = paged_caches(caches + [None] * (32 - B), bt, num_blocks, stale=args.stale, seed=ctx)
    st = st_cls(mesh, num_blocks=num_blocks, max_blocks=max_blocks, max_pos=max_pos + 8, grid=(8, 8), B=32)
    nd = st.ndev
    # the selection dump (QSA_DEBUG_SEL) exists only in the standalone program
    t = st.alloc(
        w, kv=[kv] * nd, kc=[kc] * nd, tail=[tail] * nd, bt=[bt] * nd, debug_sel=not args.builder
    )  # fmt: skip (--layer-cfg: QsaMk with the selection dump)
    step, read_out = make_runner(ttnn, mesh, st, t, w, args, B, num_blocks, max_blocks, max_pos + 8)
    ok = True
    worst = dict(err=0.0, pcc=1.0, gain=0.0)
    for s in range(steps):
        x = R.make_inputs(B, seed=99 + 31 * s + ctx)
        if args.same:
            x = x[:1].expand(B, -1).clone()
        xd = torch.zeros(32, R.XW)
        xd[:B] = x
        pos = torch.full((1, 32), -1, dtype=torch.int32)
        for u in range(B):
            pos[0, u] = caches[u].n
        st.write(t, "pos", [pos] * nd)
        xs = step(xd)
        if args.layer_cfg:  # the device's own qkv projection is the QSA input
            x = xs
        o_dev = read_out()[:B]
        kb, knc = step.plan
        if not qsa_step_fits(pos[0, :kb].tolist(), kb, knc):  # over MAXTR per score core: the guard's NaN rows
            nan = bool(torch.isnan(o_dev).all().item())
            print(f"B={B} ctx={ctx} step {s}: tile-row overflow (slots {kb}, {knc} cores, "
                  f"{sum(qsa_tile_rows(int(p) + 1) for p in pos[0, :kb] if p >= 0)} rows): "
                  f"guard {'NaN rows -> PASS' if nan else 'MISSING -> FAIL'}")  # fmt: skip
            for v in list(t.values()) + list(getattr(step, "l1", [])):
                ttnn.deallocate(v)
            return nan
        if args.same and B > 1:  # batch invariance: identical rows -> bitwise identical outputs
            rv = (o_dev - o_dev[:1]).abs().amax(dim=1)
            if rv.max().item() != 0.0:
                ok = False
                bad = [u for u in range(B) if rv[u].item() != 0.0]
                print(f"   ROWS DIFFER (identical users): max|row - row 0| {rv.max().item():.3g} rows {bad}")
            else:
                print(f"   identical users: all {B} rows bitwise equal")
        if args.same and B > 1:  # every chip: the cache row / tail each user wrote this step equal user 0's
            tok = caches[0].n  # (the row of position n, written by this step; identical users share positions)
            kv_all, tl_all = st.read(t, "kv"), st.read(t, "tail")
            for d in range(nd):
                kvd = kv_rows(kv_all[d])
                tld = tl_all[d].float().reshape(32, 4, 128)
                rows = torch.stack(
                    [kvd[bt[u, tok // BLOCK].long() * 32 + (tok % BLOCK) // 4, tok % 4] for u in range(B)]
                )
                dkv = (rows - rows[:1]).abs().amax(dim=1)
                nt = tok % 4 + 1  # the slots written so far in the open group (others: don't care, --stale)
                dtl = (tld[:B, :nt] - tld[:1, :nt]).abs().flatten(1).amax(dim=1)
                if dkv.max().item() != 0.0 or dtl.max().item() != 0.0:
                    ok = False
                    print(f"   CACHE ROWS DIFFER chip {d} step {s} pos {tok}: kv users "
                          f"{[u for u in range(B) if dkv[u] != 0]} (max {dkv.max().item():.3g}), tail users "
                          f"{[u for u in range(B) if dtl[u] != 0]} (max {dtl.max().item():.3g})")  # fmt: skip
            if args.layer_cfg:  # every chip's QSA output rows (read_out: chip 0)
                for d, ob in enumerate(ttnn.get_device_tensors(step.l1[1])):
                    o = ttnn.to_torch(ob).float().reshape(-1, 1024)[:B]
                    rv = (o - o[:1]).abs().amax(dim=1)
                    if rv.max().item() != 0.0:
                        ok = False
                        print(f"   ROWS DIFFER chip {d} step {s}: users {[u for u in range(B) if rv[u] != 0]} "
                              f"max {rv.max().item():.3g}")  # fmt: skip
        pre = [R.UserCache(c.kv, c.kc, c.tail.clone(), c.n) for c in caches]  # (a re-run with the device selection)
        o_ref, extras = R.decode_step(x, caches, w)
        err, pcc, gain, mx = metrics(o_dev, o_ref)
        if pcc < 0.999:
            per = []
            for u in range(B):
                e_u, p_u, g_u, _ = metrics(o_dev[u], o_ref[u])
                hs = [round(metrics(o_dev[u, 256 * h : 256 * h + 256], o_ref[u, 256 * h : 256 * h + 256])[1], 3)
                      for h in range(4)]  # fmt: skip
                per.append(f"u{u}(n={extras[u]['pos'] + 1}) pcc {p_u:.4f} heads {hs}")
            print("   per user: " + "; ".join(per))
        sel_note = ""
        if "sel" in t and any(e["sel"].numel() > 0 and (e["pos"] + 1) // 4 > R.TOPK_G for e in extras):
            seld = st.read(t, "sel")[0].reshape(32, 512).to(torch.int64) & 0xFFFFFFFF
            nmis, nmis_ok, wgap = 0, True, 0.0
            for u in range(B):
                e = extras[u]
                if (e["pos"] + 1) // 4 <= R.TOPK_G:
                    continue
                m, good, gap = check_sel(seld[u], bt[u], e, args.sel_tol)
                nmis += m
                nmis_ok &= good
                wgap = max(wgap, gap)
                if m and not good:
                    print(f"   user {u}: {m} selection mismatches, worst |s - thr| {gap:.3g}")
            sel_note = f" sel mismatches {nmis} (max |s-thr| {wgap:.2g}){'' if nmis_ok else ' FAIL'}"
            if nmis and nmis_ok:  # every mismatch a near-tie: check the output against the device's own selection
                from models.autoports.qwen_qwen4_35b_a3b.tt.mk.qsa_stage import unpage_selection

                ov = [unpage_selection(seld[u], bt[u]) if (extras[u]["pos"] + 1) // 4 > R.TOPK_G else None
                      for u in range(B)]  # fmt: skip
                o_ref, _ = R.decode_step(x, pre, w, sel_override=ov)
                err, pcc, gain, mx = metrics(o_dev, o_ref)
                sel_note += f"; out vs the device selection: max|err| {err:.3g} pcc {pcc:.6f} gain {gain:.5f}"
            ok &= nmis_ok
            if tie and nmis:
                ok = False
                sel_note += " (tie case must match exactly)"
        worst["err"] = max(worst["err"], err)
        worst["pcc"] = min(worst["pcc"], pcc)
        worst["gain"] = max(worst["gain"], abs(gain - 1))
        print(f"B={B} ctx={ctx}{' tie' if tie else ''} step {s} pos {caches[0].n - 1}: out max|err| {err:.3g} "
              f"(max|ref| {mx:.3g}) pcc {pcc:.6f} gain {gain:.5f}{sel_note}")  # fmt: skip
    # caches: the rows written by the decode steps
    kv_d = kv_rows(st.read(t, "kv")[0])
    kc_d = st.read(t, "kc")[0].float()
    tail_d = st.read(t, "tail")[0].float().reshape(32, 4, 128)
    ekv = ekc = etl = 0.0
    nkc = 0
    for u in range(B):
        uc = caches[u]
        n = uc.n
        tok = torch.arange(n - steps, n)
        page = bt[u, tok // BLOCK].long() * 32 + (tok % BLOCK) // 4
        rkv = uc.kv[tok]
        if KV_BFP8:  # K1-3: the device stores the bfp8_b rounding of the row (exact: compare to it)
            rkv = kvfmt.decode(*kvfmt.encode(rkv.float()))
        ekv = max(ekv, (kv_d[page, tok % 4] - rkv).abs().max().item())
        g0 = (n - steps) // 4
        g = torch.arange(g0, n // 4)
        if g.numel():
            nkc += g.numel()
            ekc = max(ekc, (kc_d[bt[u, g // 32].long() * 32 + g % 32] - uc.kc[g]).abs().max().item())
        nt = n % 4
        if nt:
            etl = max(etl, (tail_d[u, :nt] - uc.tail[:nt]).abs().max().item())
    print(f"B={B} ctx={ctx} caches: kv rows max|err| {ekv:.3g}; kc rows ({nkc}) max|err| {ekc:.3g}; tail {etl:.3g}")
    if args.layer_cfg and not step.state["ok"]:
        ok = False
    good = worst["pcc"] > 0.999 and worst["gain"] < 5e-3 and ekv <= 0.0625 and ekc <= 0.0625 and etl < 1e-5
    print(f"B={B} ctx={ctx} worst: max|err| {worst['err']:.3g} pcc {worst['pcc']:.6f} |gain-1| {worst['gain']:.2e} "
          f"-> {'PASS' if good and ok else 'FAIL'}")  # fmt: skip
    for v in t.values():
        ttnn.deallocate(v)
    for v in getattr(step, "l1", []):  # --layer-cfg: its L1 buffers (lockstep allocations would pile up)
        ttnn.deallocate(v)
    return good and ok


def time_case(ttnn, mesh, st_cls, B, ctx, loops, phases=False, grid=(8, 8), kc_common=0.0):
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.qsa_stage import floor_us

    gen = torch.Generator().manual_seed(7)
    w = R.Weights.random(seed=5)
    max_pos = ctx + 64
    nb_u = (max_pos + BLOCK - 1) // BLOCK
    max_blocks = (nb_u + 15) // 16 * 16
    num_blocks = B * nb_u + 16
    bt = torch.zeros(32, max_blocks, dtype=torch.int32)
    perm = torch.randperm(num_blocks, generator=gen)
    for u in range(B):
        bt[u, :nb_u] = perm[u * nb_u : (u + 1) * nb_u].int()
    st = st_cls(
        mesh,
        num_blocks=num_blocks,
        max_blocks=max_blocks,
        max_pos=max_pos + 8,
        grid=grid,
        B=32 if grid[0] * grid[1] >= 32 else B,
    )  # fmt: skip  (< 32 cores: B slots, as the stack's batch-B build)
    nd = st.ndev
    kc = torch.randn(num_blocks * 32, 128, generator=gen)  # random compressed keys (scores)
    if kc_common:  # + a shared direction: scores cluster (same exponents: big top-k candidate sets, as real data)
        kc = kc + kc_common * torch.randn(1, 128, generator=gen)
    kc = kc.bfloat16().float()
    t = st.alloc(w, kc=[kc] * nd, bt=[bt] * nd, debug_sel=False, debug_ts=phases)
    pos = torch.full((1, 32), -1, dtype=torch.int32)
    pos[0, :B] = ctx
    st.write(t, "pos", [pos] * nd)
    st.write(t, "x", [torch.cat([R.make_inputs(B, 3), torch.zeros(32 - B, R.XW)])] * nd)
    res = {}
    for n in (1, loops):
        st.run(t, loops=n)
        ttnn.synchronize_device(mesh)
        best = float("inf")
        for _ in range(3):
            t0 = time.perf_counter()
            st.run(t, loops=n)
            ttnn.synchronize_device(mesh)
            best = min(best, time.perf_counter() - t0)
        res[n] = best
    us = (res[loops] - res[1]) / (loops - 1) * 1e6
    fl = floor_us(B, ctx)
    print(f"TIME B={B} ctx={ctx}: {us:.1f} us/step (single launch {res[1] * 1e6:.0f} us) floor {fl:.1f} us "
          f"-> {fl / us:.2f} of floor")  # fmt: skip
    print(f"   multicast rectangles {[hex(v) for v in st.last_mc]}")
    if phases:
        from models.autoports.qwen_qwen4_35b_a3b.tt.mk.qsa_stage import phase_report

        phase_report(st.read(t, "ts")[0], B, us)
    for v in t.values():
        ttnn.deallocate(v)
    return us, fl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, nargs="+", default=[1, 8])
    ap.add_argument("--ctx", type=int, nargs="+", default=[100, 3000, 33000])
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--tie", action="store_true")
    ap.add_argument(
        "--same", action="store_true", help="identical users (inputs, caches, positions): rows bitwise equal"
    )
    ap.add_argument("--tie-ctx", type=int, nargs="+", default=[3000], help="--tie: contexts")
    ap.add_argument("--tie-B", type=int, nargs="+", default=[1, 8], help="--tie: batch sizes")
    ap.add_argument("--time", action="store_true")
    ap.add_argument("--time-only", action="store_true")
    ap.add_argument("--time-ctx", type=int, nargs="+", default=[4096, 32768, 1 << 20])
    ap.add_argument("--time-B", type=int, nargs="+", default=[1, 32])
    ap.add_argument("--loops", type=int, default=21)
    ap.add_argument(
        "--time-grid", type=int, nargs=2, default=[8, 8], help="timing: QSA core grid (e.g. 8 3 ~ the layer's 23)"
    )
    ap.add_argument("--time-kc-common", type=float, default=0.0, help="timing: + c x a shared key direction")
    ap.add_argument("--phases", action="store_true", help="--time with the debug timestamps (+ per-phase report)")
    ap.add_argument("--sel-tol", type=float, default=2e-3)
    ap.add_argument("--builder", action="store_true", help="run the stage inside an MkBuilder program")
    ap.add_argument("--builder-l1", action="store_true", help="builder: x / out as L1 tiles on the stage's core 0")
    ap.add_argument("--builder-cores", type=int, default=48)
    ap.add_argument(
        "--builder-tiny", action="store_true", help="builder: MkBuilder(tiny=True) (x / out tiles of < 16 rows)"
    )
    ap.add_argument(
        "--layer-cfg",
        action="store_true",
        help="the stage wired as in layer.py build_qsa_layer (1x4 mesh, qkv matvec -> x, out -> o feed)",
    )
    ap.add_argument("--lcfg-cores", type=int, default=0, help="--layer-cfg: QSA on the first N row-major cores instead")
    ap.add_argument("--lcfg-rect-idle", action="store_true", help="--layer-cfg: + the rectangles' idle cores")
    ap.add_argument(
        "--lcfg-layer",
        action="store_true",
        help="--layer-cfg --lcfg-rect-idle: build_qsa_layer's core list (free less 8, idle up to max(B, 23))",
    )
    ap.add_argument("--stale", type=float, default=0.0,
                    help="unwritten cache entries (kv rows >= n, kc groups >= cg, tail rows >= n %% 4) random of this "
                         "scale instead of zeros: a reused slot must give the same output")  # fmt: skip
    ap.add_argument("--lcfg-n", type=int, default=23, help="--lcfg-layer: QMK_QSA_MIN_CORES (cores up to max(B, N))")
    ap.add_argument("--x-split", type=int, default=1, help="--layer-cfg: x over the first N QSA cores (XL1 ncores)")
    ap.add_argument(
        "--kc-pages", type=int, default=None, help="builder: QsaMk CB_KC ring pages (default 32 at B=1, else 16)"
    )
    ap.add_argument("--mesh4", action="store_true", help="open the 1x4 mesh as the layer does (fabric, 96 KB window)")
    args = ap.parse_args()
    import ttnn
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.qsa_stage import QsaStage

    if args.layer_cfg or args.mesh4:
        from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import open_mesh

        mesh = open_mesh("torus")
    else:
        from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import KERNEL_CONFIG_KB, worker_l1_size

        # the decode programs' kernel config window (tt/mk/mesh.py, 96 KB): the stage's text is sized for it
        mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1), worker_l1_size=worker_l1_size(KERNEL_CONFIG_KB))
    ok = True
    try:
        if not args.time_only:
            for ctx in args.ctx:
                for B in args.B:
                    ok &= run_case(ttnn, mesh, QsaStage, args, B, ctx)
            if args.tie:
                for tctx in args.tie_ctx:
                    for tb in args.tie_B:
                        ok &= run_case(ttnn, mesh, QsaStage, args, tb, tctx, tie=True)
        if args.time or args.time_only:
            for B in args.time_B:
                for ctx in args.time_ctx:
                    if B * ctx * 1024 > 8 << 30:
                        print(f"TIME B={B} ctx={ctx}: skipped (KV {B * ctx * 1024 / 2**30:.0f} GiB per chip)")
                        continue
                    time_case(
                        ttnn,
                        mesh,
                        QsaStage,
                        B,
                        ctx,
                        args.loops,
                        args.phases,
                        tuple(args.time_grid),
                        args.time_kc_common,
                    )
    finally:
        if args.layer_cfg or args.mesh4:
            from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh

            close_mesh(mesh)
        else:
            ttnn.close_mesh_device(mesh)
    print("ALL PASS" if ok else "SOME FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
