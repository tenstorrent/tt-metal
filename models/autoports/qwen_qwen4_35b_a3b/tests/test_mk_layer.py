# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""A whole GDN decode layer as ONE fused program per chip (tt/mk/layer.py build_gdn_layer) vs the fp32 per-layer
goldens (decode_P200_T8): per step t the stream is set to stream_in[t] (B users = the golden user replicated), the
GDN state starts from cache_after_prefill and is carried on device over the 8 steps. Checks per step: stream_mid
(after the attention half), the MoE top-k (vs moe.topk_ids), stream_out; GDN state after the last step. Timing: stage
end times from the probe marks (chip 0), per-stage µs.

  tools/devjob.sh mk_layer 1800 python models/autoports/qwen_qwen4_35b_a3b/tests/test_mk_layer.py --layer 0 2 --B 1 8
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys

import torch

import ttnn
from models.autoports.qwen_qwen4_35b_a3b.reference.weights import Checkpoint
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.builder import MkBuilder
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.far_stage import DEFAULT_LANES
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.gr_stage import GrStream, Layout
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.layer import (
    PRODUCER,
    GdnLayerState,
    GdnLayerWeights,
    build_gdn_layer,
    build_ple_program,
    build_programs,
    free_cores,
)
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.moe_stage import topk_result

GROOT = "/home/ubuntu/bringup/ref/goldens"
AICLK = 1350.0


def _stage_rows(h, qsa: bool, B: int, ncores: int) -> dict:
    """row 0 of each intermediate a layer program leaves in L1 (chip 0): x = the attention input projection (QSA xbuf /
    GDN in_buf), o = the attention output (obuf / out_buf), lg = the router logits, tk = top-8 weights + sg, y = the
    MoE all-reduce result (the shared y buffer); for the bitwise stage-by-stage comparison of two runs (--stages0)"""
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.moe_stage import unpack_topk

    d = {}
    dev0 = lambda t: ttnn.to_torch(ttnn.get_device_tensors(t)[0])  # noqa: E731
    if qsa:
        K_ = getattr(h, "x_split", 1)
        xs = dev0(h.xbuf).float()
        tr_ = xs.numel() // 3200
        d["x"] = xs.reshape(K_, tr_, 3200 // K_).permute(1, 0, 2).reshape(tr_, 3200)[0]
        d["o"] = dev0(h.obuf).float().reshape(-1, 1024)[0]
    else:
        ib_ = dev0(h.in_buf).float()
        tr_ = int(h.in_buf.memory_config().shard_spec.shape[0])
        d["x"] = ib_.reshape(-1, tr_, ib_.shape[-1]).permute(1, 0, 2).reshape(tr_, -1)[0]
        d["o"] = dev0(h.out_buf).float().reshape(-1, 1024)[0]
    m_ = h.moe
    lb = dev0(m_.lbuf).float()
    d["lg"] = lb[0, :257].clone()
    i0, w0, sg0 = unpack_topk(dev0(m_.tbuf).reshape(len(m_.cores), -1)[0], B)
    d["tk"] = torch.cat([i0[0].float(), w0[0], sg0[:1]])
    w = dev0(h.ybuf_m).reshape(ncores, -1)
    ar = m_.ar
    if ar.out.slice_t:
        n = w.shape[1] // ncores
        w = torch.cat([w[k, k * n : (k + 1) * n] for k in range(ncores)])
    else:
        w = w[0]
    d["y"] = ar.unpack(w, B)[0]
    return d


def _rowdiff(x):
    """per row: max |row - row 0| (identical inputs: all 0)"""
    x = x.float()
    return [round((x[r] - x[0]).abs().max().item(), 6) for r in range(x.shape[0])]


def metrics(dev, ref):
    dev, ref = dev.double().flatten(), ref.double().flatten()
    err = (dev - ref).abs().max().item()
    pcc = torch.corrcoef(torch.stack([dev, ref]))[0, 1].item()
    gain = (dev @ ref / (ref @ ref)).item()
    return err, pcc, gain


# Router near-ties (tie-aware top-8 check): a device top-8 that differs from the golden one is accepted only when every
# swapped pair is a near-tie in the golden router logits (gap < TIE_BOUND = 2 x the largest router-logit error measured
# by tests/test_mk_moe.py, logs/moe_block.json: 0.0095), and then that step's stream is compared (same pcc gate) with
# an fp32 reference recomputed with the DEVICE's experts. Any other mismatch fails.
TIE_BOUND = 2 * 0.0095


class ForcedMoe:
    """fp32 reference of one layer's MoE with forced expert ids (reference/model.py moe; experts read one at a time)"""

    def __init__(self, ck, L: int):
        from models.autoports.qwen_qwen4_35b_a3b.reference.weights import PREFIX

        self.ck, self.names = ck, {k: f"{PREFIX}layers.{L}.mlp.experts.{k}" for k in ("gate_up_proj", "down_proj")}
        self.cache = {}

    def expert(self, e: int):
        if e not in self.cache:
            ws = []
            for k in ("gate_up_proj", "down_proj"):
                n = self.names[k]
                ws.append(self.ck._open(self.ck.weight_map[n]).get_slice(n)[e].float())
            self.cache[e] = ws
        return self.cache[e]

    def routed(self, x, logits, ids):
        """x [2048], logits [256] (golden fp32), ids: the 8 expert ids -> the routed sum [2048]"""
        probs = torch.softmax(logits.float(), -1)
        w = probs[ids]
        w = w / w.sum()
        out = torch.zeros_like(x)
        for e, we in zip(ids.tolist(), w):
            gu, dn = self.expert(e)
            g_, u_ = (gu @ x).chunk(2)
            out += (dn @ (torch.nn.functional.silu(g_) * u_)) * we
        return out


def tie_check(gold, t: int, ids_dev, fm: ForcedMoe):
    """-> (stream_out reference [B, 8192] with near-tie rows recomputed with the device's experts, accepted flips,
    rejected flips)"""
    g_ids = gold["moe.topk_ids"][t]
    lg = gold["moe.router_logits"][t].double()
    ref = gold["stream_out"][t : t + 1].expand(ids_dev.shape[0], -1).clone()
    acc_n = rej_n = 0
    for r in range(ids_dev.shape[0]):
        G = set(g_ids.tolist()) - set(ids_dev[r].tolist())
        D = set(ids_dev[r].tolist()) - set(g_ids.tolist())
        if not G:
            continue
        gap = max(float(lg[g]) for g in G) - min(float(lg[d]) for d in D)
        if gap >= TIE_BOUND:
            rej_n += 1
            continue
        acc_n += 1
        x = gold["mlp_gr.x"][t].float()
        y_g = gold["moe.y"][t].float()
        y_f = y_g - gold["moe.routed"][t].float() + fm.routed(x, gold["moe.router_logits"][t], ids_dev[r].long())
        c = gold["mlp_gr.c"][t].float()
        ref[r] = gold["stream_out"][t].float() + ((y_f - y_g)[None, :] * c[:, None]).flatten()
        print(f"   router near-tie accepted: row {r} golden-only {sorted(G)} device-only {sorted(D)} gap {gap:.4g} "
              f"< {TIE_BOUND:.4g}", flush=True)  # fmt: skip
    return ref, acc_n, rej_n


def fmt(name, m):
    return f"{name}: err {m[0]:.4g} pcc {m[1]:.6f} gain {m[2]:.5f}"


def stage_times(h):
    """[(stage name, end µs from the first mark, µs after the previous end)] on chip 0"""
    m = h.prog.marks()[0]
    rows = []
    for s in h.b.stages:
        if s.index not in h.mark_slot:
            continue
        k = h.mark_slot[s.index]
        # data-movement RISC marks only (the TRISC wall clock is not comparable on every core)
        ends = [int(v[o + k]) for v in m.values() for o in (0, 32) if int(v[o + k]) > 0]
        if ends:
            rows.append((s.name, min(ends), max(ends)))
    # t0: the earliest kernel start (words 96 / 97 = BRISC / NCRISC start) over all cores
    t0 = min(int(v[w]) for v in m.values() for w in (96, 97) if int(v[w]) > 0)
    if os.environ.get("QMK_LAYER_DBG"):
        st = sorted((min(int(v[w]) for w in (96, 97) if int(v[w]) > 0), xy) for xy, v in m.items()
                    if any(int(v[w]) > 0 for w in (96, 97)))  # fmt: skip
        print(f"   kernel start spread {(st[-1][0] - t0) / AICLK:.1f} us; latest: " +
              ", ".join(f"{xy}@{(c - t0) / AICLK:.1f}" for c, xy in st[-6:]), flush=True)  # fmt: skip
        for s in h.b.stages:
            if s.index not in h.mark_slot:
                continue
            k = h.mark_slot[s.index]
            e = [(int(v[o + k]), xy) for xy, v in m.items() for o in (0, 32) if int(v[o + k]) > 0]
            if e:
                lo, hi = min(e), max(e)
                print(f"   {s.name}: first end {(lo[0] - t0) / AICLK:.1f} {lo[1]} last end {(hi[0] - t0) / AICLK:.1f}"
                      f" {hi[1]}", flush=True)  # fmt: skip
    out, prev = [], t0
    for n, _, e in rows:
        out.append((n, (e - t0) / AICLK, (e - prev) / AICLK))
        prev = max(prev, e)
    return out


def _bad_cols(h, y, ref, tag):
    """QMK_LAYER_DBG: the column tiles of the first projection that differ from the reference (> 5% of max |ref|)
    and the reader cores whose stream-K units touch them"""
    mv = h.mv_in
    d = (y.float() - ref.float()).abs().nan_to_num(1e30).amax(0)
    d = torch.nn.functional.pad(d, (0, (-d.numel()) % 32)).reshape(-1, 32).amax(1)
    bad = [i for i, v in enumerate(d.tolist()) if v > 0.05 * float(ref.abs().max())]
    rd = h.b.readers
    who = {}
    for n in bad[:12]:
        g = n // mv.nc
        who[n] = [rd.cores[r] for r, (u0, u1) in enumerate(mv.ranges) if u0 < (g + 1) * mv.kt and u1 > g * mv.kt]
    print(
        f"   {tag}: bad column tiles {bad[:48]} (n {len(bad)} of {d.numel()}); readers of the first: {who}", flush=True
    )


def qsa_tensors(mesh, lw, cache: dict, B: int, steps: int):
    """QsaStage tensors of one QSA layer from cache_after_prefill (qsa.k / qsa.v [2, n, 256] post norm + rope,
    qsa.idx_ckeys [n // 4, 128], qsa.idx_tail_raw [n % 4, 128]) of one user, replicated to B users (own pages each)"""
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk import qsa_ref as Q
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.qsa_stage import BLOCK_TOK, QsaStage, paged_caches

    n = cache["qsa.k"].shape[1]
    max_pos = n + steps + 64
    need = (max_pos + BLOCK_TOK - 1) // BLOCK_TOK
    max_blocks = (need + 15) // 16 * 16
    num_blocks = B * need + 16
    gen = torch.Generator().manual_seed(7)
    perm = torch.randperm(num_blocks, generator=gen)
    bt = torch.zeros(32, max_blocks, dtype=torch.int32)
    for u in range(B):
        bt[u, :need] = perm[u * need : (u + 1) * need].int()
    tail = torch.zeros(4, 128)
    r = cache["qsa.idx_tail_raw"]
    tail[: r.shape[0]] = r
    kc = cache["qsa.idx_ckeys"].bfloat16().float()
    kv, kcs, tails = [], [], []
    for c in range(4):
        h = c // 2
        uc = Q.UserCache(torch.cat([cache["qsa.k"][h], cache["qsa.v"][h]], -1).bfloat16().float(), kc, tail, n)
        a, bb, t_ = paged_caches([uc] * B + [None] * (32 - B), bt, num_blocks)
        kv.append(a), kcs.append(bb), tails.append(t_)
    st = QsaStage(mesh, num_blocks=num_blocks, max_blocks=max_blocks, max_pos=max_pos + 8, grid=(8, 8), B=32)
    t = st.alloc(lw.norms, kv=kv, kc=kcs, tail=tails, bt=[bt] * 4, debug_sel=False)
    return st, t, dict(num_blocks=num_blocks, max_blocks=max_blocks, max_pos=max_pos + 8), n


def run(args):
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk import head_stage as HS
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk import ple_stage as PS
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.layer import QsaLayerWeights, build_qsa_layer

    ck = Checkpoint()
    mesh = open_mesh("torus")
    ok, report = True, []
    table = None
    try:
        for L in args.layer:
            lw = None
            for gname in args.gold:
                gdir = f"{GROOT}/decode_{gname}_T8"
                gold = torch.load(f"{gdir}/layer_{L:02d}.pt")
                gold = gold.get("decode", gold)
                cache = torch.load(f"{gdir}/cache_after_prefill/layer_{L:02d}.pt")
                qsa = "qsa.y" in gold
                if lw is None:
                    lw = (QsaLayerWeights if qsa else GdnLayerWeights).load(ck, L)
                    fm = ForcedMoe(ck, L)
                ids = sorted(set(torch.topk(gold["moe.router_logits"], 12, -1).indices.reshape(-1).tolist()))
                if args.all_experts:  # every routed expert stored (as the decode stack does)
                    ids = None
                for B in args.B:
                    probe = MkBuilder(mesh, batch=B)
                    glue = free_cores(probe, [PRODUCER] + [tuple(c) for c in DEFAULT_LANES])
                    stream = GrStream(mesh, B, glue[: Layout(B).NG])
                    if qsa:
                        qst, qt, geo, npos = qsa_tensors(mesh, lw, cache, B, args.steps + args.rows_steps)
                        if args.stale_tail:  # a slot's previous occupant: garbage in the tail rows past the count
                            g_ = torch.Generator().manual_seed(77)
                            tls = []
                            for c_ in range(4):
                                tl_ = qst.read(qt, "tail")[c_].float().reshape(32, 4, 128)
                                tl_[:, npos % 4 :] = torch.randn(32, 4 - npos % 4, 128, generator=g_) * 3
                                tls.append(tl_.reshape(32, 512))
                            qst.write(qt, "tail", tls)
                            print(f"stale tail: rows {npos % 4}..3 of every slot's tail = garbage (n = {npos})",
                                  flush=True)  # fmt: skip
                        h = build_qsa_layer(mesh, lw, B, stream, qt, **geo, wdtype=args.wdtype,
                                            xp_wdtype=args.xp_wdtype, moe_ids=ids, tiny=args.tiny)  # fmt: skip
                        st = None
                    else:
                        st = GdnLayerState.from_cache(mesh, lw.params, cache, B)
                        ple = hp = None
                        if "ple.conv_state" in cache:  # layer 1: PLE first
                            if table is None:
                                table = PS.PleTable(mesh)
                                print(f"PLE table upload {sum(table.upload_s):.0f} s", flush=True)
                            ple = dict(table=table, state=HS.DecodeState(mesh), w=PS.PleWeights(ck))
                        pools = ({}, {})
                        gpos = None
                        if args.idle:  # GDN reads the slot positions: idle slots (-1) keep their state
                            gpos = ttnn.from_torch(torch.full((1, 32), -1, dtype=torch.int32), dtype=ttnn.int32,
                                                   layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                                                   memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                                   mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip
                        mk = lambda ex: build_gdn_layer(mesh, lw, B, stream, st, wdtype=args.wdtype,  # noqa: E731
                                                        xp_wdtype=args.xp_wdtype, moe_ids=ids, tiny=args.tiny,
                                                        l1_pool=pools[1], l1_extra=ex, pos_t=gpos)  # fmt: skip
                        if ple is None:
                            h = mk(None)
                        else:  # two programs alive together: build_programs fits both below each other's L1
                            hp, h = build_programs(
                                [
                                    lambda ex: build_ple_program(
                                        mesh, B, stream, ple, tiny=args.tiny, l1_pool=pools[0], l1_extra=ex
                                    ),
                                    mk,
                                ]
                            )
                            h.ple, h.pre = hp.ple, hp.prog
                            P = json.load(open(f"{gdir}/index.json"))["P"]
                            tok_ids = json.load(open(f"{gdir}/index.json"))["token_ids"]
                            PS.set_ring(h.ple, [PS.ring_rows(cache["ple.conv_state"], P)] * B, pos=P)
                    worst = {}

                    def acc(k, mtr):
                        w = worst.setdefault(k, [0.0, 1.0, 0.0])
                        if any(math.isnan(v) for v in mtr):  # NaN fails (max / min would skip it)
                            w[:] = [float("inf"), float("-inf"), float("inf")]
                        w[0], w[1], w[2] = max(w[0], mtr[0]), min(w[1], mtr[1]), max(w[2], abs(mtr[2] - 1))
                        return mtr

                    times = []
                    agree = []
                    flips = [0, 0]  # router near-tie flips accepted / mismatches rejected
                    # --idle: only row 0 decodes; rows 1.. are idle slots (NaN stream, QSA pos -1): row 0 must match the
                    # golden (same gates), and an idle slot's GDN state must survive the step
                    act = 1 if args.idle else B
                    # --neighbors: every row decodes, row 0 the golden token, rows 1.. different (random) contents:
                    # only row 0 is checked (vs the golden, and bitwise vs --row0-ref: the same run with identical rows)
                    chk = 1 if args.neighbors else act
                    row0 = []
                    st0 = []  # --stages0: row 0 of each intermediate per step
                    s0 = None
                    if args.idle and st is not None:
                        s0 = [st.gdn.read_state(st.rec_t, st.s_t, B, dev=c)[1] for c in range(4)]
                    tag = f"L{L} {gname} B={B}"
                    rows_ok = True  # identical rows bitwise equal at every step (batch invariance)
                    # --rows-steps N: N more steps after the golden ones, inputs = the golden step t % steps (identical
                    # rows), positions / state keep advancing; checked: rows bitwise equal, chips equal (no golden)
                    for t in range(args.steps + args.rows_steps):
                        tg = t % args.steps
                        rep = lambda v: v[tg : tg + 1].expand(B, *v.shape[1:])  # noqa: E731
                        xin = rep(gold["stream_in"]).clone()
                        if args.idle:
                            # idle rows hold finite garbage (on device: the embedding of the row's pending token);
                            # --idle-nan: NaN (stricter, checks that no op mixes rows, e.g. a 0 * NaN mask product)
                            g = torch.Generator().manual_seed(1000 + t)
                            xin[1:] = float("nan") if args.idle_nan else torch.randn(xin[1:].shape, generator=g) * 3
                        if args.neighbors:  # active neighbours with other contents (the stream's scale)
                            g = torch.Generator().manual_seed(2000 + t)
                            xin[1:] = torch.randn(xin[1:].shape, generator=g) * xin[0].float().std()
                        stream.set(xin)
                        if not qsa and gpos is not None:
                            pv = torch.full((1, 32), -1, dtype=torch.int32)
                            pv[0, 0] = json.load(open(f"{gdir}/index.json"))["P"] + t
                            ttnn.copy_host_to_device_tensor(
                                ttnn.from_torch(pv, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT,
                                                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)), gpos)  # fmt: skip
                        if h.ple is not None:
                            p_ = P + tg
                            ple["state"].set(HS.DecodeState.rows([tok_ids[p_]] * B, [p_] * B,
                                                                 [(tok_ids[p_ - 2], tok_ids[p_ - 1])] * B, [0] * B,
                                                                 [0.0] * B, [32] * B, [1.0] * B))  # fmt: skip
                        if qsa:
                            pos = torch.full((1, 32), -1, dtype=torch.int32)
                            pos[0, :act] = npos + t
                            qst.write(qt, "pos", [pos] * 4)
                        if getattr(h, "pre", None) is not None:
                            h.pre.run()
                        h.prog.run()
                        ttnn.synchronize_device(mesh)
                        out = stream.get(0)
                        row0.append(out[0].clone())
                        if args.stages0:
                            st0.append(_stage_rows(h, qsa, B, len(stream.cores)))
                        ids_d, _, _ = topk_result(h.moe, B, 0)
                        if t >= args.steps:  # --rows-steps: batch invariance and chip agreement only
                            o_ = out[:chk]
                            rv = (o_ - o_[:1]).abs().max().item() if act > 1 else 0.0
                            iv = any(set(ids_d[r].tolist()) != set(ids_d[0].tolist()) for r in range(chk))
                            dm = max((stream.get(c)[:chk] - o_).abs().max().item() for c in range(1, 4))
                            fin = bool(torch.isfinite(o_).all())
                            if rv != 0 or iv or dm != 0 or not fin or t == args.steps + args.rows_steps - 1:
                                rr = [r for r in range(1, o_.shape[0]) if not torch.equal(o_[r], o_[0])]
                                cr = {c: [r for r in range(o_.shape[0]) if not torch.equal(stream.get(c)[r], o_[r])]
                                      for c in range(1, 4)}  # fmt: skip
                                cr = {c: v for c, v in cr.items() if v}
                                print(f"{tag} t={t} (rows): max|row - row 0| {rv:.3g} top-8 sets differ {iv} chips "
                                      f"differ {dm:.3g} finite {fin}; rows unlike row 0 {rr} (0-15: "
                                      f"{sum(r < 16 for r in rr)}, 16-31: {sum(r >= 16 for r in rr)}); rows unlike "
                                      f"chip 0 per chip {cr}", flush=True)  # fmt: skip
                            if rv != 0 or iv:
                                ok = rows_ok = False
                            if dm != 0 or not fin:
                                ok = rows_ok = False
                            continue
                        sref, n_acc, n_rej = tie_check(gold, t, torch.as_tensor(ids_d)[:chk], fm)
                        if args.idle and not args.idle_nan and not bool(torch.isfinite(out).all()):
                            print(f"{tag} t={t}: non-finite values in the stream rows (idle rows included)", flush=True)
                            ok = False
                        out = out[:chk]
                        flips[0] += n_acc
                        flips[1] += n_rej
                        mo = acc("stream_out", metrics(out, sref))
                        dm = max((stream.get(c)[:chk] - out).abs().max().item() for c in range(1, 4))
                        a = sum(len(set(ids_d[r].tolist()) & set(gold["moe.topk_ids"][t].tolist())) for r in range(chk))
                        agree.append(a / (8 * chk))
                        times.append(stage_times(h))
                        print(f"{tag} t={t}: {fmt('stream_out', mo)} | top8 agree {agree[-1]:.3f} | chips differ "
                              f"{dm:.3g}", flush=True)  # fmt: skip
                        if not dm == 0:
                            ok = False
                        # batch invariance: every row has the same input, so every row's output must be bitwise equal
                        rv = (out - out[:1]).abs().max().item() if chk > 1 else 0.0
                        iv = any(set(ids_d[r].tolist()) != set(ids_d[0].tolist()) for r in range(chk))
                        if rv != 0 or iv:
                            print(f"{tag} t={t}: ROWS DIFFER (identical inputs): stream_out max|row - row 0| {rv:.3g} "
                                  f"per row {[(out[r] - out[0]).abs().max().item() for r in range(chk)]}; top-8 sets "
                                  f"differ {iv}", flush=True)  # fmt: skip
                            ok = rows_ok = False
                        if os.environ.get("QMK_LAYER_DBG"):  # the two all-reduce results vs the goldens' y
                            ys = (("attn y", h.ar_a, h.ybuf_a, "qsa.y" if qsa else "gdn.y"),
                                  ("moe y", h.moe.ar, h.ybuf_m, "moe.y"))  # fmt: skip
                            # one shared buffer (layer.py): it holds the MoE result after the program
                            for nm, ar, buf, gk in ys[1:] if h.ybuf_m is h.ybuf_a else ys:
                                w = ttnn.to_torch(ttnn.get_device_tensors(buf)[0]).reshape(len(stream.cores), -1)
                                if ar.out.slice_t:  # core k holds only its tiles (far_stage.py ArOut.slice_t)
                                    n = w.shape[1] // len(stream.cores)
                                    w = torch.cat([w[k, k * n : (k + 1) * n] for k in range(len(stream.cores))])
                                else:
                                    w = w[0]
                                y = ar.unpack(w, B)
                                print(f"   {fmt(nm, metrics(y, rep(gold[gk])))} rows {_rowdiff(y)}", flush=True)
                        if os.environ.get("QMK_LAYER_DBG") and B > 1:  # the router: logits per core / row, top-8 rows
                            try:
                                m_ = h.moe
                                lb = ttnn.to_torch(ttnn.get_device_tensors(m_.lbuf)[0]).float()
                                ntr = lb.shape[0] // len(m_.cores)
                                lgs = [lb[k * ntr : k * ntr + B, :257] for k in range(len(m_.cores))]
                                lref = gold["moe.router_logits"][t].float().reshape(1, -1)[:, :257]
                                print(f"   router: {len(m_.cores)} cores {m_.cores} P={m_.select.P}; logits core k vs core 0 "
                                      f"{[round((g_ - lgs[0]).abs().max().item(), 6) for g_ in lgs]}; core 0 rows "
                                      f"{_rowdiff(lgs[0])}; vs golden {(lgs[0][:1, :256] - lref[:, :256]).abs().max().item():.4g}",
                                      flush=True)  # fmt: skip
                                tw = ttnn.to_torch(ttnn.get_device_tensors(m_.tbuf)[0]).reshape(len(m_.cores), -1)
                                from models.autoports.qwen_qwen4_35b_a3b.tt.mk.moe_stage import unpack_topk

                                i0, w0, sg0 = unpack_topk(tw[0], B)
                                bad = [r for r in range(B) if not (torch.equal(i0[r], i0[0]) and torch.equal(w0[r], w0[0])
                                                                    and sg0[r].item() == sg0[0].item())]  # fmt: skip
                                print(f"   router top-8 (leader): rows unlike row 0 {bad}; row 0 ids {i0[0].tolist()}; "
                                      f"first bad {[(r, i0[r].tolist(), w0[r].tolist(), sg0[r].item()) for r in bad[:2]]}",
                                      flush=True)  # fmt: skip
                                if t == 0:
                                    for c_ in m_.cores:
                                        print(f"   {h.b.core_report(c_)}", flush=True)
                            except Exception as ex:  # debug only
                                print(f"   router dbg failed: {ex!r}", flush=True)
                        if not qsa and os.environ.get("QMK_LAYER_DBG"):  # GDN in / out buffers (chip 0)
                            ib_ = ttnn.to_torch(
                                ttnn.get_device_tensors(h.in_buf)[0]
                            ).float()  # holders' shards side by side
                            tr_ = int(h.in_buf.memory_config().shard_spec.shape[0])
                            ib = ib_.reshape(-1, tr_, ib_.shape[-1]).permute(1, 0, 2).reshape(tr_, -1)[:B]
                            iref = rep(gold["attn_gr.x"]) @ lw.w_in[0]
                            print(f"   {fmt('in_proj (in_buf)', metrics(ib[:, :3088], iref))} rows {_rowdiff(ib)}",
                                  flush=True)  # fmt: skip
                            _bad_cols(h, ib[:, :3088], iref, "in_proj")
                            ob = ttnn.to_torch(ttnn.get_device_tensors(h.out_buf)[0]).float().reshape(-1, 1024)[:B]
                            co = rep(gold["gdn.core_out"])[:, :1024].reshape(B, 8, 128)
                            zz = rep(gold["gdn.z"])[:, :1024].reshape(B, 8, 128)
                            oref = co * torch.rsqrt(co.pow(2).mean(-1, keepdim=True) + 1e-6) * lw.params[0]["norm_w"]
                            oref = (oref * torch.sigmoid(zz)).reshape(B, 1024)
                            print(f"   {fmt('gdn o (out_buf)', metrics(ob, oref))} rows {_rowdiff(ob)}", flush=True)
                        if qsa and os.environ.get("QMK_LAYER_DBG"):
                            # the cache rows this step wrote (token npos + t): identical inputs -> every user's row
                            # bitwise equal to user 0's, per chip (kv: k | v of the chip's KV head; kc: the compressed
                            # key once a group of 4 completes; tail: the open group's raw index keys)
                            from models.autoports.qwen_qwen4_35b_a3b.tt.mk.qsa_stage import BLOCK_TOK, PAGES_PER_BLOCK

                            tok, msgs = npos + t, []
                            for c in range(4):
                                bt_ = qst.read(qt, "bt")[c].long()
                                kv_d = qst.read(qt, "kv")[c].float().reshape(-1, 4, 512)
                                rows = torch.stack([kv_d[bt_[u, tok // BLOCK_TOK] * PAGES_PER_BLOCK
                                                         + (tok % BLOCK_TOK) // 4, tok % 4] for u in range(B)])  # fmt: skip
                                tl = qst.read(qt, "tail")[c].float().reshape(32, 4, 128)[:B]
                                kvb = [u for u in range(B) if not torch.equal(rows[u], rows[0])]
                                tlb = [u for u in range(B) if not torch.equal(tl[u], tl[0])]
                                m = (f"chip {c}: kv users unlike user 0 {kvb} (max {(rows - rows[:1]).abs().max().item():.3g}, "
                                     f"finite {bool(torch.isfinite(rows).all())}); tail unlike {tlb}")  # fmt: skip
                                if tok % 4 == 3:  # the group of 4 completed: its compressed key
                                    g = tok // 4
                                    kc_d = qst.read(qt, "kc")[c].float()
                                    kr = torch.stack([kc_d[bt_[u, g // 32] * 32 + g % 32] for u in range(B)])
                                    m += f"; kc unlike {[u for u in range(B) if not torch.equal(kr[u], kr[0])]}"
                                msgs.append(m)
                            print(f"   cache rows written at t={t} (pos {tok}): " + " | ".join(msgs), flush=True)
                            for nm, buf in (("qsa x", h.xbuf), ("qsa out", h.obuf)):
                                v = ttnn.to_torch(ttnn.get_device_tensors(buf)[0]).float()
                                print(f"   {nm}: nan {int(v.isnan().sum())} max|v| {float(v.nan_to_num().abs().max()):.4g} "
                                      f"row0[:4] {v.reshape(-1)[:4].tolist()}", flush=True)  # fmt: skip
                            del buf, v  # buf would keep h.obuf (L1) alive into the next case -> static CB clash
                            K_ = getattr(h, "x_split", 1)  # shards [K tr, 3200 / K]: shard k holds tiles k
                            xs = ttnn.to_torch(ttnn.get_device_tensors(h.xbuf)[0]).float()
                            tr_ = xs.numel() // 3200
                            xb = xs.reshape(K_, tr_, 3200 // K_).permute(1, 0, 2).reshape(tr_, 3200)
                            xref = rep(gold["attn_gr.x"]) @ lw.w_in[0].float()
                            print(f"   {fmt('qkv_proj (xbuf)', metrics(xb[:B, : xref.shape[1]], xref))} rows "
                                  f"{_rowdiff(xb[:B])}", flush=True)  # fmt: skip
                            _bad_cols(h, xb[:B, : xref.shape[1]], xref, "qkv_proj")
                            ob = ttnn.to_torch(ttnn.get_device_tensors(h.obuf)[0]).float().reshape(-1, 1024)[:B]
                            oref_ = rep(gold["qsa.attn_out"])[:, :1024] * torch.sigmoid(rep(gold["qsa.gate"])[:, :1024])
                            print(f"   {fmt('qsa out (obuf)', metrics(ob, oref_))} rows {_rowdiff(ob)}", flush=True)
                            for ci_, (xt_, ot_) in enumerate(
                                zip(ttnn.get_device_tensors(h.xbuf), ttnn.get_device_tensors(h.obuf))
                            ):  # every chip
                                xc_ = ttnn.to_torch(xt_).float().reshape(K_, tr_, 3200 // K_).permute(1, 0, 2)
                                xc_ = xc_.reshape(tr_, 3200)[:B]
                                oc_ = ttnn.to_torch(ot_).float().reshape(-1, 1024)[:B]
                                print(
                                    f"   chip {ci_}: xbuf rows {_rowdiff(xc_)} finite {bool(xc_.isfinite().all())}; "
                                    f"obuf rows {_rowdiff(oc_)} finite {bool(oc_.isfinite().all())}",
                                    flush=True,
                                )
                                if B > 16 and not torch.equal(xc_[16], xc_[0]):  # which 32-column tiles differ
                                    dt_ = (xc_[16] - xc_[0]).abs().reshape(100, 32).amax(-1)
                                    bad_ = [i for i in range(100) if dt_[i] > 0]
                                    print(f"   chip {ci_}: xbuf row 16 vs 0 differs in tiles {bad_}", flush=True)
                                del xt_, ot_
                    if st is not None and not args.rows_steps:  # (the golden state is after step steps - 1)
                        for c in range(4):
                            _, S_d = st.gdn.read_state(st.rec_t, st.s_t, B, dev=c)
                            acc("state", metrics(S_d[0], gold["gdn.rec_after"][args.steps - 1, 8 * c : 8 * c + 8]))
                    if args.row0_out:  # row 0's stream rows per step, keyed by layer / gold / B
                        r0 = torch.load(args.row0_out) if os.path.exists(args.row0_out) else {}
                        r0[tag] = torch.stack(row0)
                        if st0:
                            r0[tag + "/stages"] = st0
                        torch.save(r0, args.row0_out)
                    if args.row0_ref:  # bitwise: row 0 must not depend on its neighbours' contents
                        ref0 = torch.load(args.row0_ref)[tag]
                        d0 = [(a_ - b_).abs().max().item() for a_, b_ in zip(torch.stack(row0), ref0)]
                        same0 = all(v == 0 for v in d0) and len(d0) == ref0.shape[0]
                        print(f"{tag} row 0 vs {args.row0_ref}: {'bitwise equal' if same0 else 'DIFFERS'} at "
                              f"{len(d0)} steps; per step max|diff| {[round(v, 6) for v in d0]}", flush=True)  # fmt: skip
                        rst = torch.load(args.row0_ref).get(tag + "/stages")
                        if st0 and rst:  # the first stage (program order) whose row 0 differs, per step
                            order = ["x", "o", "lg", "tk", "y"]
                            for t_, (a_, b_) in enumerate(zip(st0, rst)):
                                bad_ = [k for k in order if not torch.equal(a_[k], b_[k])]
                                if bad_ or d0[t_] != 0:
                                    print(f"{tag} t={t_}: stages differing (program order) {bad_} "
                                          f"{[(k, (a_[k] - b_[k]).abs().max().item()) for k in bad_]}; stream "
                                          f"{d0[t_]:.3g}", flush=True)  # fmt: skip
                        rows_ok &= same0
                        ok &= same0
                    for k, v in worst.items():
                        print(f"{tag} WORST {k}: max|err| {v[0]:.4g} pcc {v[1]:.7f} |gain-1| {v[2]:.2e}", flush=True)
                    good = (
                        rows_ok
                        and worst["stream_out"][1] > 0.9999
                        and ("state" not in worst or worst["state"][1] > 0.999)
                    )
                    if s0 is not None:  # idle slots' GDN state must be unchanged (bitwise)
                        kept = all(torch.equal(st.gdn.read_state(st.rec_t, st.s_t, B, dev=c)[1][1:], s0[c][1:])
                                   for c in range(4))  # fmt: skip
                        print(f"{tag} idle slots' GDN state {'kept' if kept else 'CHANGED'}", flush=True)
                        good &= kept
                    good &= flips[1] == 0
                    print(f"{tag} router top-8 flips: {flips[0]} accepted near-ties, {flips[1]} rejected", flush=True)
                    ok &= good
                    # per stage: median over steps 1.. (step 0 includes the first-launch skew)
                    tt = times[1:] or times
                    names = [n for n, _, _ in tt[0]]
                    med = {n: sorted(s[i][2] for s in tt)[len(tt) // 2] for i, n in enumerate(names)}
                    end = {n: sorted(s[i][1] for s in tt)[len(tt) // 2] for i, n in enumerate(names)}
                    tot = sorted(max(e for _, e, _ in s) for s in tt)[len(tt) // 2]
                    print(f"{tag}: {'PASS' if good else 'FAIL'}; layer program {tot:.1f} us (chip 0, kernel start "
                          f"-> last stage end); stage last ends (us, median over steps): " +
                          "; ".join(f"{n} {v:.1f}" for n, v in end.items()), flush=True)  # fmt: skip
                    report.append(dict(layer=L, gold=gname, B=B, ok=good, worst=worst, top8_agree=min(agree),
                                       total_us=tot, stage_end_us=end, stage_delta_us=med, tie_flips=flips[0],
                                       rejected_flips=flips[1]))  # fmt: skip
                    h = st = stream = hp = ple = None  # free the L1 of this B (incl. the PLE program)
                    if qsa:
                        del qst, qt
                    gc.collect()
            del lw
            gc.collect()
    finally:
        close_mesh(mesh)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(report, f, indent=1)
    return ok


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--layer", type=int, nargs="+", default=[0, 2])
    p.add_argument("--B", type=int, nargs="+", default=[1, 8])
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--rows-steps", type=int, default=0, help="extra steps after the golden ones: identical-rows check")
    p.add_argument("--stale-tail", action="store_true", help="QSA: tail rows past the count hold garbage (slot reuse)")
    p.add_argument("--stages0", action="store_true", help="--row0-out/-ref: also row 0 of every intermediate")
    p.add_argument("--neighbors", action="store_true", help="rows 1.. active with random contents; only row 0 checked")
    p.add_argument("--row0-out", default=None, help="save row 0's stream rows per step (torch file, keyed by case)")
    p.add_argument("--row0-ref", default=None, help="compare row 0 bitwise with a --row0-out file of another run")
    p.add_argument("--gold", nargs="+", default=["P200"], help="golden sets decode_<name>_T8 (P200, P3000)")
    p.add_argument("--wdtype", default="bf8", help="projection weights (GR weights stay bf16)")
    p.add_argument("--xp-wdtype", default="bf8")
    p.add_argument("--json", default=None)
    p.add_argument("--tiny", action="store_true", help="tiny activation tiles (TR = batch rounded up to 2^k)")
    p.add_argument("--all-experts", action="store_true", help="store all 256 routed experts (default: the golden's)")
    p.add_argument(
        "--idle", action="store_true", help="only row 0 active; rows 1.. idle slots (garbage stream, pos -1)"
    )
    p.add_argument("--idle-nan", action="store_true", help="with --idle: idle rows' stream NaN instead of finite")
    ok = run(p.parse_args())
    print("ALL PASS" if ok else "SOME FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
