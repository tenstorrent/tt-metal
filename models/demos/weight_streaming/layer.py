# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""One weight-streaming MoE layer: three programs a chip, each chip on its own T tokens; only the expert stream
crosses chips.

1. head (head.py): router logits, top K and gate weights w, and per expert its token list, result-row list and count.
2. stream (stream.py): every routed expert computed on the chip's tokens while the experts' weights stream around the
   mesh; each expert's down rows written straight to their result rows: row t S + k holds token t's k-th routed
   expert's output (S = K).
3. fold (fold.py): the shared expert and y[t] = sum over k of w[t, k] row t S + k + shared(x[t]).

The phases meet in DRAM: the head's lists and w, the row-major result buffer [T S + FENCE_ROWS, H] bf16, y [T, H].

Each phase builds its program, runs it and frees its L1 state, so the phases' L1 tensors sit where they were tuned
(the stream's leave it little slack: nothing may stay in L1 across phases). In a trace the programs' state words are
zeroed on device (common.DEVICE_ZERO): the head and the fold clear their own; the stream is built once to zero its
state, the chips pass a device barrier (no stream's fabric writes may land on a chip before that chip's zeros), and it
is built again - at the same addresses - and run."""

import json
import os
import statistics
import time

import torch
import ttnn
from loguru import logger

from models.demos.weight_streaming import common
from models.demos.weight_streaming.common import aiclk_mhz, crs, first_visible, kernel, pcc, quantize, sharded_l1
from models.demos.weight_streaming.config import FENCE_ROWS, LayerConfig, StreamConfig, fit_l1, group_config
from models.demos.weight_streaming.fold import SharedConfig, build_fold, fold_span_us, shared_weights
from models.demos.weight_streaming.head import (
    build_head,
    dm,
    head_outputs,
    head_span_us,
    mesh_program,
    router_inputs,
    top_from_lists,
)
from models.demos.weight_streaming.schedule import make_tables, tables_tensor
from models.demos.weight_streaming.stream import (
    build_stream,
    east_lanes,
    fit_mux_rows,
    lane_placement,
    rowts_spikes,
    stream_profile,
    stream_rowts,
    stream_span_us,
)
from models.demos.weight_streaming.weights import chunk_base, slice_packets

PHASES = ("head", "stream", "fold")
TRACED_PHASES = ("head", "stream:zero", "barrier", "stream:run", "fold")


def result_buffer(mesh, lc: LayerConfig):
    """The row-major result buffer [T S + FENCE_ROWS, H] bf16, zeroed (rows nobody writes stay finite)."""
    return ttnn.zeros(
        [lc.T * lc.S + FENCE_ROWS, lc.H],
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


# The routed experts' weights: every value k / 8 * W_SCALE (k in -7..7), exact in bfp4 (bfp8 weights: k / 128 *
# W_SCALE, k in -127..127, exact in bfp8), so the device holds exactly the host's values (the reference needs no
# quantization). Each chip's slices tensor (weights.slice_layout's layout) is a pool of POOL_TILES random tiles repeated
# on the device: tile p of chip X's slices is pools[X][p % POOL_TILES] - a prime count, so no two experts hold the same
# tiles in the same places; the host draws ~8 MB, not 4.7 G values.
POOL_TILES = 7919
W_SCALE = 2.0**-6


def exact_weights(*shape, gen, bits=4):
    """Random weights exact in bfp4 (bits 4: k / 8 * W_SCALE) or bfp8 (bits 8: k / 128 * W_SCALE) as bf16."""
    m = 1 << (bits - 1)
    return torch.randint(1 - m, m, shape, generator=gen, dtype=torch.int8).to(torch.bfloat16) * (W_SCALE / m)


def expert_pages(rcfg, sc: StreamConfig, n_own):
    """Pages (tiles) of a chip's slices tensor holding n_own experts (weights.slice_layout: chunks padded to 8)."""
    _, pke = chunk_base(rcfg, sc.CHT)
    return -(-n_own * pke // 8) * 8 * sc.CHT


def expert_slices(mesh, pools, pages, w_dt):
    """Each chip's slices tensor [pages * 32, 32] (w_dt) on device: its pool [POOL_TILES * 32, 32] repeated."""
    pool_t = ttnn.from_torch(
        pools.reshape(-1, 32),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
    )
    rep = ttnn.repeat(pool_t, ttnn.Shape([-(-pages // POOL_TILES), 1]))
    ttnn.deallocate(pool_t)
    cut = ttnn.slice(rep, [0, 0], [pages * 32, 32])
    ttnn.deallocate(rep)
    out = ttnn.typecast(cut, w_dt)
    ttnn.deallocate(cut)
    return out


def expert_weights(rcfg, sc: StreamConfig, pools, chip, i):
    """(wg [H, I], wu [H, I], wd [I, H]) fp32 of chip's own expert i (its local index), read back from its pool:
    weights.slice_layout inverted."""
    KT, KTD, HT, P = rcfg.KT, rcfg.PAIRS, rcfg.HT, rcfg.PAIRS
    ch0, pke = chunk_base(rcfg, sc.CHT)
    pool = pools[chip].view(POOL_TILES, 32, 32)
    gu = torch.empty(KT, 2 * P, 32, 32, dtype=torch.bfloat16)
    dn = torch.empty(KTD, HT, 32, 32, dtype=torch.bfloat16)
    for j in range(rcfg.GC):
        c, _, k0, ksl, ds, dc, _ = rcfg.core_geom(j)
        q = i * pke + ch0[j] + torch.arange(slice_packets(rcfg, sc.CHT, j)[1])  # the core's chunks
        pages = ((q // 8) * sc.CHT * 8 + q % 8).unsqueeze(1) + 8 * torch.arange(sc.CHT).unsqueeze(0)
        tiles = pool[pages.flatten() % POOL_TILES]
        g0, ng = rcfg.gu_cols(j)
        ngu, ngu_p, ndn, _ = rcfg.slice_tiles(j, sc.CHT)
        gu[k0 : k0 + ksl, g0 : g0 + ng] = tiles[:ngu].reshape(ksl, ng, 32, 32)
        dn[:, ds : ds + dc] = tiles[ngu_p : ngu_p + ndn].reshape(KTD, dc, 32, 32)
    gu = gu.permute(0, 2, 1, 3).reshape(KT * 32, P, 2, 32)  # (common.interleave_gu: 32-column tiles g0 u0 g1 u1 ..)
    wd = dn.permute(0, 2, 1, 3).reshape(KTD * 32, HT * 32)
    return gu[:, :, 0].reshape(KT * 32, -1).float(), gu[:, :, 1].reshape(KT * 32, -1).float(), wd.float()


def hot_experts(spec, wr, x, lc, k=10.0):
    """(scratch) Hot experts: expert e gets a random unit direction u_e, W_r[:, e] += u_e / k, and the tokens of each
    chip listed with (e, m) get x += m k u_e, so e's logit there rises by m (elsewhere it gains only ~N(0, 1 / k^2)).
    Logs each chip's top-12 load of the hot experts on a token sample (the average expert takes K / nexp)."""
    gen = torch.Generator().manual_seed(4321)
    H, wr, U = lc.H, wr.float(), {}
    for lst in spec:
        for e, _ in lst:
            if e not in U:
                u = torch.randn(H, generator=gen)
                U[e] = u / u.norm()
    Q, _ = torch.linalg.qr(torch.stack([U[e] for e in sorted(U)], 1))  # (the hot directions, orthonormal)
    wr -= Q @ (Q.T @ wr)  # (no expert's logit moves with the shifts but its own)
    U = {e: Q[:, i] for i, e in enumerate(sorted(U))}
    for e, u in U.items():
        wr[:, e] += u / k
    for c, lst in enumerate(spec):
        for e, m in lst:
            x[c, : lc.T] = (x[c, : lc.T].float() + m * k * U[e]).to(torch.bfloat16)
    wr = wr.to(torch.bfloat16)
    for c in range(len(spec)):
        top = torch.topk(x[c, :4096].float() @ wr.float(), lc.K, dim=1).indices
        cnt = torch.bincount(top.flatten(), minlength=lc.nexp).float() / 4096
        hot = sorted(U)
        logger.info(
            f"WSY hot chip {c}: "
            + ", ".join(f"e{e} {cnt[e]:.3f}" for e in hot)
            + f"; max other {max(cnt[e] for e in range(lc.nexp) if e not in U):.3f}, average {lc.K / lc.nexp:.4f}"
        )
    return wr, x


def route_bias(spec, E, N, G, seed=99):
    """(scratch) Router logit biases for a routing spec, "kind:args" joined by "+" (summed): per expert b [E] on every
    chip, and per chip d [N, E].
      lognorm:s       b_e ~ N(0, s) (expert popularity, the same on every chip)
      chip:s          d_ce ~ N(0, s) (chips disagree on popularity)
      hot:n:m         n random experts + m
      zipf:a:p        a rank^-p over a random order of the experts
      lane:g:m        every expert of lane g (e % G == g) + m
      sorted:s        b_e ~ N(0, s) sorted by schedule index i = e // G, heaviest first in every lane"""
    gen = torch.Generator().manual_seed(seed)
    b, d = torch.zeros(E), torch.zeros(N, E)
    for term in spec.split("+"):
        kind, *a = term.split(":")
        a = [float(v) for v in a]
        if kind == "lognorm":
            b += torch.randn(E, generator=gen) * a[0]
        elif kind == "chip":
            d += torch.randn(N, E, generator=gen) * a[0]
        elif kind == "hot":
            b[torch.randperm(E, generator=gen)[: int(a[0])]] += a[1]
        elif kind == "zipf":
            rank = torch.empty(E)
            rank[torch.randperm(E, generator=gen)] = torch.arange(1, E + 1, dtype=torch.float32)
            b += a[0] * rank ** -a[1]
        elif kind == "lane":
            b[int(a[0]) :: G] += a[1]
        elif kind == "sorted":
            v = (torch.randn(E, generator=gen) * a[0]).sort(descending=True).values
            b += v.view(E // G, G).flatten()  # (e = i G + g: experts i of every lane in descending order)
        else:
            raise ValueError(term)
    return b, d


def skewed_router(wr, x, lc, b, d, k=4.0, seed=99):
    """(scratch) Router logit biases b [E] (every chip) and d [N, E] (chip c alone), built like hot_experts: unit
    directions u (shared) and u_c (chip c) out of W_r's columns, W_r[:, e] += (b_e u + d_ce u_c) / k and chip c's
    tokens x += k (u + u_c)."""
    gen = torch.Generator().manual_seed(seed)
    H, N = lc.H, x.shape[0]
    Q, _ = torch.linalg.qr(torch.randn(H, 1 + N, generator=gen))
    wr = wr.float()
    wr -= Q @ (Q.T @ wr)
    wr += torch.outer(Q[:, 0], b) / k
    for c in range(N):
        wr += torch.outer(Q[:, 1 + c], d[c]) / k
        x[c, : lc.T] = (x[c, : lc.T].float() + k * (Q[:, 0] + Q[:, 1 + c])).to(torch.bfloat16)
    return wr.to(torch.bfloat16), x


def make_layer(mesh, lc: LayerConfig, sc: StreamConfig, seed=0):
    """The layer's device state and the host's view of its inputs (for the reference): the tokens (each chip its own)
    and the router's and the shared expert's weights drawn on the host, the routed experts' weights built on the device
    from small per-chip pools (expert_slices). Returns (state, host)."""
    N = mesh.get_num_devices()
    sc = fit_mux_rows(mesh, sc)  # (the muxes off the DRAM NOC1 endpoint rows of the table the chips run)
    gen = torch.Generator().manual_seed(seed)
    H, E = lc.H, lc.nexp
    dram, rm = ttnn.DRAM_MEMORY_CONFIG, ttnn.ROW_MAJOR_LAYOUT
    wr = (torch.randn(H, E, generator=gen) / H**0.5).to(torch.bfloat16)
    bits = 8 if lc.matched and lc.w_dt == ttnn.bfloat8_b else 4
    w1, w3, w2 = (exact_weights(*shape, gen=gen, bits=bits) for shape in [(H, lc.IS), (H, lc.IS), (lc.IS, H)])
    pools = exact_weights(N, POOL_TILES * 32, 32, gen=gen, bits=8 if lc.w_dt == ttnn.bfloat8_b else 4)
    stationary = getattr(lc, "C", 1) in (4, 8)
    if sc.replicas:
        if stationary:
            rank = [i % 4 if lc.C == 4 else i // 4 for i in range(N)]
            pools = pools[rank]
        else:
            ring = 1 if sc.replicas == "chip" else tuple(mesh.shape)[1]
            pools = pools[:ring].repeat(N // ring, 1, 1)
    # (the shared x ring: 9 blocks at H 3840, fewer for bigger H; past 4608 one tilized x row at the hub - its x
    # staging, CB 7 / 8, grows with H)
    # (and the clusters: GC the largest divisor of the shared pairs <= 46 - IS 2944: 46, IS 768: 24; x blocks of 24 K tiles,
    # else 16 / 12 / 8 - H 2048: 16, its ring <= 2 NB - 1 blocks)
    sp = lc.IS // 32
    sgc = max(d for d in range(1, 47) if sp % d == 0)
    sbk = next(b for b in (24, 16, 12, 8) if (H // 32) % b == 0)
    snx = min(max(3, min(9, 9 * 3840 // H)), 2 * (H // 32 // sbk) - 1)
    scfg = SharedConfig(T=lc.T, H=H, IS=lc.IS, S=lc.S, KSH=lc.K, GC=sgc, BK=sbk, NX=snx, XST=2 if H <= 4608 else 1)
    rcfg = group_config(E, lc.G, lc.T, lc.w_dt, lc.fidelity, H=H, I=lc.I)
    if lc.matched:
        scfg.w_dt = rcfg.w_dt
        scfg.fidelity = rcfg.math_fidelity
        if bits == 8:
            scfg.x_dt = scfg.h_dt = rcfg.x_dt = rcfg.h_dt = ttnn.bfloat16
    if stationary:
        assert sc.replicas == "chip"
        rcfg.nexp = lc.EPC
        rcfg.T = rcfg.MMAX = lc.C * lc.TX
        scfg.S, scfg.KSH = lc.C + 1, lc.C
    sc = fit_l1(rcfg, sc)  # (bigger experts: fewer x ring rows / weight slots)
    rtb = make_tables(tuple(mesh.shape), rcfg, sc)
    n_own = {len(o) for o in rtb["own"]}
    assert len(n_own) == 1, "every chip owns as many experts"
    x = torch.zeros(N, lc.TX, H, dtype=torch.bfloat16)  # (rows past T zero: the lists' pad row)
    for c in range(N):
        x[c, : lc.T] = torch.randn(lc.T, H, generator=gen).to(torch.bfloat16)
    if os.environ.get("WS_HOT"):  # (scratch: hot experts - JSON, per chip [[expert, logit shift m], ...])
        wr, x = hot_experts(json.loads(os.environ["WS_HOT"]), wr, x, lc)
    if os.environ.get("WS_ROUTE"):  # (scratch: uneven routing, route_bias's spec)
        wr, x = skewed_router(wr, x, lc, *route_bias(os.environ["WS_ROUTE"], E, N, lc.G))
    shard = ttnn.ShardTensorToMesh(mesh, dim=0)
    # (x arrives row-major, as the previous layer's fold writes it)
    st = dict(x_rm=ttnn.from_torch(x.reshape(-1, H), dtype=ttnn.bfloat16, layout=rm, device=mesh, mesh_mapper=shard))
    st.update(rcfg=rcfg, rlc=sc, rtb=rtb, tab_t=tables_tensor(mesh, rtb["tabs"]))
    st["ws_t"] = expert_slices(mesh, pools, expert_pages(rcfg, sc, n_own.pop()), rcfg.w_dt)
    if not stationary:
        st["res_t"] = result_buffer(mesh, lc)
    st["y_t"] = ttnn.empty([lc.T, H], dtype=ttnn.bfloat16, layout=rm, device=mesh, memory_config=dram)
    st["scfg"] = scfg
    st["w13_t"], st["w2s_t"] = shared_weights(mesh, scfg, w1, w3, w2)
    if (
        N > 1 and sc.replicas != "chip"
    ):  # (the device barrier's tensor: a tiny tensor a chip, gathered along each torus axis)
        st["bar_t"] = ttnn.zeros([1, 1, 32, 32], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh)
        device_barrier(st)  # (its semaphores in place before any stream is built)
    st["hout"] = head_outputs(mesh, lc)
    st["wrT_t"], st["ids_t"] = router_inputs(mesh, wr)
    owner = {e: (X, i) for X, own in enumerate(rtb["own"]) for i, e in enumerate(own)}
    if stationary:
        owner = {rank[X] * lc.EPC + e: (X, i) for X, own in enumerate(rtb["own"]) for i, e in enumerate(own)}
    return st, dict(x=x, wr=wr, w1=w1, w3=w3, w2=w2, pools=pools, owner=owner)


def head_program(mesh, lc, st):
    east = None
    if lc.side_rows:  # (the stream's lane placement: each chip's east-half lanes)
        if "perm" not in st:
            st["perm"] = lane_placement(mesh, st["rcfg"], st["rlc"])
        east = {rc: east_lanes(st["rlc"], pm) for rc, pm in st["perm"].items()}
    return build_head(mesh, lc, st["x_rm"], st["wrT_t"], st["ids_t"], st["hout"], east)


def stream_program(mesh, lc, st, hd):
    """The stream's program (mesh program, io, stamps) on the head's outputs hd, into the result buffer."""
    return build_stream(
        mesh,
        st["rcfg"],
        st["rlc"],
        hd["x_rm"],
        hd["idx_t"],
        hd["counts_t"],
        st["ws_t"],
        st["res_t"],
        st["tab_t"],
        st["rtb"],
        hd["dest_t"],
        lc.T * lc.S,
    )


def fold_program(mesh, lc, st, hd):
    return build_fold(
        mesh,
        st["scfg"],
        lc.K,
        hd["x_rm"],
        st["w13_t"],
        st["w2s_t"],
        st["res_t"],
        hd["w"],
        st["y_t"],
        st["hout"]["fence_t"],
        nbuf=int(os.environ.get("WS_FOLD_NBUF", "4")),  # (scratch sweep: tokens of routed-row reads in flight)
    )


def head_results(st):
    """The head's outputs the later phases read."""
    return dict(x_rm=st["x_rm"], **{k: st["hout"][k] for k in ("idx_t", "dest_t", "counts_t", "w")})


def check_counts(hd):
    """An owner core with more than its record capacity writes counts 0xFFFFFFFF: the stream must not run on them."""
    for d in ttnn.get_device_tensors(hd["counts_t"]):
        if bool((ttnn.to_torch(d).to(torch.int64) & 0xFFFFFFFF == 0xFFFFFFFF).any()):
            raise RuntimeError("head: an owner core's records overflowed its capacity")


def free_l1(io):
    """Free a program's L1 tensors: the next phase's program places its tensors and CBs where they were."""
    for t in io:
        if t.memory_config().buffer_type == ttnn.BufferType.L1:
            common.l1_log(f"free {t.buffer_address()}")
            ttnn.deallocate(t)


def layer_step(mesh, lc: LayerConfig, st, clk, span_chips=(), trace=False):
    """One layer eagerly, each phase synchronized apart: (head outputs, {phase: wall ms}, {phase: [device ms of
    span_chips]}); trace: log each phase's launch and end."""
    sync = lambda: ttnn.synchronize_device(mesh)
    ph, dev = {}, {}
    sync()
    hd = head_results(st)
    spans = dict(head=lambda s, ci: head_span_us(s, ci, clk)["end"], stream=lambda s, ci: stream_span_us(s, ci, clk))
    spans["fold"] = lambda s, ci: fold_span_us(s, ci, clk)
    builds = dict(
        head=lambda: head_program(mesh, lc, st),
        stream=lambda: stream_program(mesh, lc, st, hd),
        fold=lambda: fold_program(mesh, lc, st, hd),
    )
    for name in PHASES:
        mpd, io, stamps = builds[name]()
        sync()
        if trace:
            logger.info(f"WSY phase {name}: launch")
        t0 = time.perf_counter()
        ttnn.generic_op(io, mpd)
        sync()
        if trace:
            logger.info(f"WSY phase {name}: done")
        ph[name] = (time.perf_counter() - t0) * 1e3
        if name == "stream" and os.environ.get("WS_DBG_PROBE") and not getattr(layer_step, "probed", False):
            # (scratch: a command run once right after the first stream phase, its L1 state still allocated - checks
            # the WS_DBG hang dump against a finished stream)
            import subprocess

            layer_step.probed = True
            subprocess.run(os.environ["WS_DBG_PROBE"], shell=True)
        if span_chips:
            dev[name] = [spans[name](stamps, ci) / 1e3 for ci in span_chips]
            if name == "fold" and os.environ.get("WS_FOLDPROF") == "1":  # (scratch: the fold's breakdown, us)
                get = lambda t: (
                    ttnn.to_torch(ttnn.get_device_tensors(t)[span_chips[0]]).to(torch.int64) & 0xFFFFFFFF
                ).reshape(-1, 512)
                sh, hb, en = (get(t) for t in stamps)
                b = int(sh[:, 0].min())
                us = lambda v: v.double() / clk
                mm = lambda v: f"{float(us(v).max()):.0f}/{float(us(v).mean()):.0f}"
                logger.info(
                    f"WSY FOLDPROF shared: compute end {mm(sh[:, 63] - b)} x_wait {mm(sh[:, 41])} h_wait {mm(sh[:, 42])}; "
                    f"hub: read {mm(hb[:, 1])} space {mm(hb[:, 2])} tilize in {mm(hb[:, 9])} out {mm(hb[:, 10])} "
                    f"x_mcast {mm(hb[:, 17])} h_mcast {mm(hb[:, 18])} credit {mm(hb[:, 19])} arrival {mm(hb[:, 20])}; "
                    f"end: compute end {mm(en[:, 63] - b)} in {mm(en[:, 1])} out {mm(en[:, 2])} read_wait {mm(en[:, 3])} "
                    f"space {mm(en[:, 4])} flag {mm(en[:, 7])} writer wait {mm(en[:, 5])} flush {mm(en[:, 6])} (max/mean us)"
                )
            if name == "stream" and os.environ.get(
                "WS_STAMPS_DUMP"
            ):  # (scratch: chip 0's raw stamps; .all every chip's)
                dts = ttnn.get_device_tensors(stamps)
                torch.save(ttnn.to_torch(dts[span_chips[0]]), os.environ["WS_STAMPS_DUMP"])
                torch.save([ttnn.to_torch(t) for t in dts], os.environ["WS_STAMPS_DUMP"] + ".all")
            if name == "stream" and os.environ.get("WS_ROWTS") and not os.environ.get("WS_FK"):  # (the per-row chain)
                for ci in span_chips:
                    logger.info(f"WSY ROWTS chip {ci}:\n  {stream_rowts(stamps, ci, clk)}")
                    logger.info(f"WSY SPIKES chip {ci}:\n  {rowts_spikes(stamps, ci, clk)}")
            if name == "stream" and os.environ.get("WS_FEEDPROF") == "1":  # (scratch: fk_feed's feeders, us)
                from models.demos.weight_streaming import stream as _stream

                for ci in span_chips:
                    f = ttnn.to_torch(ttnn.get_device_tensors(_stream.FEED_ST[-1])[ci]).to(torch.int64) & 0xFFFFFFFF
                    f = f.reshape(-1, 512).double()
                    rows = []
                    for r in f:
                        sp = (r[63] - r[0]) / clk
                        rows.append(
                            f"span {sp:.0f} x_mc {r[1] / clk:.0f} h_mc {r[2] / clk:.0f} credit {r[3] / clk:.0f} "
                            f"rows {int(r[4])}/{int(r[5])} tilize in {r[9] / clk:.0f} out {r[10] / clk:.0f}"
                        )
                    logger.info(f"WSY FEEDPROF chip {ci}: " + " | ".join(rows))
            if name == "stream" and os.environ.get("WS_PROF") == "1":  # (the stream's per-queue breakdown)
                for ci in span_chips:
                    logger.info(f"WSY STREAMPROF chip {ci}: {stream_profile(stamps, ci, clk)}")
            if name == "head" and os.environ.get("WS_HEADPROF") == "1":  # (scratch: the head's breakdown, us)
                logger.info(
                    f"WSY HEADPROF {dict((k, round(v, 1)) for k, v in head_span_us(stamps, span_chips[0], clk).items())}"
                )
        free_l1(io)
        del mpd, io, stamps
        if name == "head":
            check_counts(hd)
    return hd, ph, dev


def device_barrier(st):
    """Every chip past this point: an all-gather of a tiny DRAM tensor along each torus axis of more than one chip, the
    second on the first's output. Their first build allocates their global semaphores in L1 (kept with the cached
    programs): make_layer runs it once, so no stream is built before and after that allocation."""
    t = st["bar_t"]
    for ax in (0, 1):
        if tuple(t.device().shape)[ax] > 1:
            g = ttnn.all_gather(t, 3, cluster_axis=ax, num_links=1, topology=ttnn.Topology.Ring)
            if t is not st["bar_t"]:
                ttnn.deallocate(t)
            t = g
    if t is not st["bar_t"]:
        ttnn.deallocate(t)


def layer_programs(mesh, lc: LayerConfig, st, phases=TRACED_PHASES, diag=None, clk=None, clocks=None):
    """One layer's programs (`phases` of them, in layer order) back to back, with no syncs and no host reads
    (capturable in a trace; common.DEVICE_ZERO set, so the L1 state's zeros come from a device program): each phase
    builds its program, zeroes its new state, runs and frees its L1 tensors. "stream:zero": the stream built and its
    state zeroed, not run - those few KB stay allocated, so nothing the barrier places in L1 lands on them; "barrier":
    every chip past that point (device_barrier), then the state freed; "stream:run": built again - the same addresses
    - and run without zeros. Returns the head's outputs. diag (a dict, untraced only): each phase synchronized apart -
    wall ms, the bytes a core zeroes, the phase's device ms (chip 0). clocks ((programs, io), dram_clocks): a clock
    program before the first phase and after each (the phases' times inside a replay, dispatch included)."""
    ticks = iter(clocks[0]) if clocks else None
    tick = (lambda: ttnn.generic_op(clocks[1], next(ticks))) if clocks else (lambda: None)
    tick()
    spans = dict(head=lambda t: head_span_us(t, 0, clk)["end"], stream=lambda t: stream_span_us(t, 0, clk))
    spans["fold"] = lambda t: fold_span_us(t, 0, clk)
    held = []  # (the stream's state tensors, kept across the barrier)
    zeroed = []  # (their addresses: the rebuilt stream's state words must be exactly these)
    is_state = lambda t: t.memory_config().buffer_type == ttnn.BufferType.L1 and t.dtype == ttnn.uint32

    def run(name, mpd, io, stamps, zero=True, launch=True):
        if name == "stream" and not zero and zeroed:  # ("stream:run" after "stream:zero")
            addrs = [t.buffer_address() for t in io if is_state(t)]
            assert addrs == zeroed, f"the rebuilt stream's state words moved: zeroed at {zeroed}, built at {addrs}"
        common.l1_log(f"run {name} (traced layer)")
        if diag is not None:
            ttnn.synchronize_device(mesh)
            t0 = time.perf_counter()
        nz = common.zero_pending() if zero else common.drop_pending()
        if diag is not None:
            ttnn.synchronize_device(mesh)
            t1 = time.perf_counter()
            diag[f"zero_{name}"] = dict(ms=round((t1 - t0) * 1e3, 3), bytes=nz)
        if launch:
            ttnn.generic_op(io, mpd)
        if diag is not None and launch:
            ttnn.synchronize_device(mesh)
            diag[name] = dict(wall=round((time.perf_counter() - t1) * 1e3, 3), dev=round(spans[name](stamps) / 1e3, 3))
        if launch:
            tick()
        for t in io:
            if not launch and is_state(t):
                held.append(t)  # (the zeroed state words stay allocated until after the barrier)
                zeroed.append(t.buffer_address())
                continue
            if t.memory_config().buffer_type == ttnn.BufferType.L1:
                common.l1_log(f"free {t.buffer_address()}")
                ttnn.deallocate(t)

    hd = head_results(st)
    for p in phases:
        if p == "head":
            with common.self_zeroing():  # (the head clears its own state words)
                built = head_program(mesh, lc, st)
            run("head", *built)
        elif p == "barrier":
            if "bar_t" in st:
                device_barrier(st)
            for t in held:
                ttnn.deallocate(t)
            held.clear()
        elif p.startswith("stream"):
            run("stream", *stream_program(mesh, lc, st, hd), zero=p != "stream:run", launch=p != "stream:zero")
        elif p == "fold":
            with common.self_zeroing():  # (the fold clears its own state words)
                built = fold_program(mesh, lc, st, hd)
            run("fold", *built)
    for t in held:  # (no barrier followed: freed at the end)
        ttnn.deallocate(t)
    return hd


def dram_clocks(mesh, n):
    """n one-core programs, program i writing the chip's wall clock into page i of a DRAM tensor through a 64-B L1
    scratch on core (0, 0) (allocate it before anything else: it stays); returns (programs, io, the DRAM tensor)."""
    core = (0, 0)
    scr = sharded_l1(mesh, [core], [1, 16], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, torch.int32)
    clk = ttnn.empty(
        [n, 16], dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    progs = []
    for i in range(n):
        rt = ttnn.RuntimeArgs()
        rt[core[0]][core[1]] = [clk.buffer_address(), i, scr.buffer_address()]
        k = ttnn.KernelDescriptor(
            kernel_source=kernel("clock_dram.cpp"),
            core_ranges=crs([core]),
            compile_time_args=list(ttnn.TensorAccessorArgs(clk).get_compile_time_args()),
            runtime_args=rt,
            config=dm(0),
        )
        progs.append(mesh_program(mesh, ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[])))
    return progs, [scr, clk], clk


def dram_clock_ticks(clk, ci, n):
    """The n clocks of chip ci (64-bit wall-clock cycles)."""
    v = ttnn.to_torch(ttnn.get_device_tensors(clk)[ci]).to(torch.int64) & 0xFFFFFFFF
    return [int(v[i, 0]) | int(v[i, 1]) << 32 for i in range(n)]


# ---------------------------------------------------------------- checks against torch


def windows(T, ntok, nwin):
    """ntok of T tokens as nwin windows of contiguous tokens spread over [0, T): [(first, count)]."""
    n = max(1, min(T, ntok) // nwin)
    starts = torch.linspace(0, T - n, nwin).round().long().unique().tolist()
    return [(t0, n) for t0 in starts]


def window_rows(t, c, wins, per=1):
    """Chip c's rows [t0 per, (t0 + n) per) of a row-major [rows, W] device tensor for each window, read back (only
    those rows: the device slices them)."""
    d = ttnn.get_device_tensors(t)[c]
    W = d.shape[-1]
    return torch.cat([ttnn.to_torch(ttnn.slice(d, [t0 * per, 0], [(t0 + n) * per, W])) for t0, n in wins])


class Ref:
    """torch reference on the device's routing. The weights are exact in the device's formats (make_layer), so only
    the activations are quantized as the device sees them (bfp8 x rows, the experts' h formats)."""

    def __init__(self, lc: LayerConfig, st, host):
        self.lc, self.st, self.h, self.cache = lc, st, host, {}
        self.cfg, self.scfg = st["rcfg"], st["scfg"]
        self.shw = (host["w1"].float(), host["w3"].float(), host["w2"].float())

    def shared(self, X):
        """The shared expert's rows [n, H] of token rows X."""
        X = quantize(X, self.scfg.x_dt)
        a, b, d = self.shw
        return quantize(torch.nn.functional.silu(X @ a) * (X @ b), self.scfg.h_dt) @ d

    def expert(self, e):
        if e not in self.cache:
            self.cache[e] = expert_weights(self.cfg, self.st["rlc"], self.h["pools"], *self.h["owner"][e])
        return self.cache[e]

    def routed(self, X, top):
        """Expert outputs [n, K, H] of token rows X with their top-K ([n, K])."""
        X = quantize(X, self.cfg.x_dt)
        out = torch.zeros(len(X), self.lc.K, self.lc.H)
        for e in top.unique().tolist():
            j, k = torch.nonzero(top == e, as_tuple=True)
            a, b, d = self.expert(e)
            out[j, k] = quantize(torch.nn.functional.silu(X[j] @ a) * (X[j] @ b), self.cfg.h_dt) @ d
        return out


def check_chip(lc: LayerConfig, ref: Ref, c, hd, st, ntok, tag, full=False):
    """On chip c: the head's destination lists (every (token, slot) exactly once) and counts, its routing against
    torch, the routed rows and y on ntok tokens (4 windows of contiguous tokens spread over the chip's T; only their
    rows are read back). full: also the token lists against the destination lists, entry by entry."""
    T, E, K, S = lc.T, lc.nexp, lc.K, lc.S
    get = lambda t: ttnn.to_torch(ttnn.get_device_tensors(t)[c])
    counts = get(hd["counts_t"]).long().reshape(-1)
    dest = get(hd["dest_t"]).long().reshape(E, lc.RS)
    top = top_from_lists(lc, None, dest, counts.clamp(max=lc.RS))
    assert top is not None, "the destination lists do not hold every (token, slot) exactly once"
    ok_cnt = bool((counts == torch.bincount(top.flatten(), minlength=E)).all())
    ok_idx = None  # (not checked)
    if full:
        idx = get(hd["idx_t"]).long().reshape(E, lc.RS)
        ok_idx = True
        for e in range(E):  # (each entry's token is its result row's; the rest of the read row tiles pad with T)
            n = int(counts[e])
            mp = -(-n // 32) * 32
            ok_idx &= bool((idx[e, :n] == dest[e, :n] // S).all()) and bool((idx[e, n:mp] == T).all())
    wins = windows(T, ntok, 4)
    toks = torch.cat([torch.arange(t0, t0 + n) for t0, n in wins])
    X = ref.h["x"][c, toks].float()
    w = window_rows(hd["w"], c, wins).float()[:, :K]
    lg_ref = X @ ref.h["wr"].float()
    sc_ref = torch.softmax(lg_ref, -1) if lc.score == "softmax" else torch.sigmoid(lg_ref)
    ranked = sc_ref
    if lc.lingbot_groups:
        allowed = sc_ref.reshape(-1, 4, 32).topk(2).values.sum(2).topk(2).indices
        mask = torch.zeros(len(toks), 4, dtype=torch.bool).scatter_(1, allowed, True)
        ranked = sc_ref.masked_fill(~mask.repeat_interleave(32, 1), -torch.inf)
        assert (torch.nn.functional.one_hot(top // 32, 4).sum(1).gt(0).sum(1) <= 2).all()
        assert (top.sort(1).values.diff(dim=1) > 0).all()
    kth = ranked.topk(K, -1).values[:, -1:]
    picked = sc_ref.gather(1, top[toks])
    same = int((torch.sort(top[toks], 1).values == torch.sort(ranked.topk(K, -1).indices, 1).values).all(1).sum())
    if lc.lingbot_groups:
        assert same >= 0.90 * len(toks), same
    worst_pick = float((picked - kth).min() / kth.mean())  # < 0: a pick below torch's K-th score (near ties)
    w_ref = picked / picked.sum(1, keepdim=True) * lc.route_scale
    eo = ref.routed(X, top[toks])  # [n, K, H]
    res = window_rows(st["res_t"], c, wins, S).float().reshape(len(toks), S, lc.H)
    yd = window_rows(st["y_t"], c, wins).float()
    yr = (w.unsqueeze(2) * eo).sum(1) + ref.shared(X)
    out = dict(
        counts=ok_cnt,
        lists=ok_idx,
        dests=True,
        w_pcc=pcc(w, w_ref),
        w_max_rel=float(((w - w_ref).abs() / w_ref.abs().clamp(min=1e-30)).max()),
        same_topk=f"{same}/{len(toks)}",
        worst_pick=round(worst_pick, 5),
        rows_pcc=pcc(res[:, :K], eo),
        y_pcc=pcc(yd, yr),
        y_max_rel=float((yd - yr).abs().max() / yr.abs().max()),
    )
    if os.environ.get("WS_YDIAG"):  # (scratch: y's bad columns / tokens, and y less the routed part vs the shared)
        bad = ~torch.isfinite(yd) | ((yd - yr).abs() > 0.05 * yr.abs().max())
        cols = bad.any(0).nonzero().flatten()
        logger.info(
            f"WSY ydiag: bad tokens {int(bad.any(1).sum())}/{len(toks)}, cols {len(cols)}: "
            f"{cols[:8].tolist()} .. {cols[-8:].tolist()}; nan {int((~torch.isfinite(yd)).sum())}; "
            f"shared pcc {pcc(yd - (w.unsqueeze(2) * eo).sum(1), ref.shared(X))}"
        )
    logger.info(f"WSY {tag} chip {c} check ({len(toks)} tokens): {out}")
    return out, counts


def hash_outputs(lc, st, hd, tag, full=False):
    """sha256 (16 hex digits) on every chip of its counts and of y's and the routed rows' rows of 128 tokens (8
    windows; full: all of y and the routed rows - the result buffer's first T S rows, 2.9 GB a chip), logged:
    bit-for-bit comparisons between runs."""
    import hashlib

    sha = lambda x: hashlib.sha256(x.contiguous().view(torch.int16).numpy().tobytes()).hexdigest()[:16]
    wins = [(0, lc.T)] if full else windows(lc.T, 128, 8)
    for c in range(st["y_t"].device().get_num_devices()):
        cnt = ttnn.to_torch(ttnn.get_device_tensors(hd["counts_t"])[c])
        logger.info(f"WSY {tag} HASH counts chip {c} {sha(cnt.view(torch.int32).view(torch.int16))}")
        logger.info(f"WSY {tag} HASH y_t chip {c} {sha(window_rows(st['y_t'], c, wins))}")
        logger.info(f"WSY {tag} HASH res_t chip {c} {sha(window_rows(st['res_t'], c, wins, lc.S))}")


# ---------------------------------------------------------------- runs


def run_layer(mesh, lc: LayerConfig, sc: StreamConfig, tag, chips, ntok, warm, meas, hashes=False, full=False):
    """warm + meas eager layers: wall and device ms per phase (device: max over the first and last chip), the checks on
    `chips` (none: timing only); hashes: the outputs' hashes logged (hash_outputs); full: the checks' and hashes' full
    versions (every list entry, every output row)."""
    N = mesh.get_num_devices()
    st, host = make_layer(mesh, lc, sc)
    clk_dev = first_visible()
    clk = aiclk_mhz(clk_dev)
    logger.info(f"WSY {tag}: {N} chips, {lc}, stream {sc}, aiclk {clk} MHz")
    span_chips = sorted({0, N - 1})
    rows = []
    import time

    t_run = time.time()
    for i in range(warm + meas):
        hd, ph, dev = layer_step(mesh, lc, st, clk, span_chips if i >= warm else (), trace=i < 2)
        if i < warm and (i + 1) % 200 == 0:  # (soaks: progress)
            logger.info(f"WSY {tag} warm-up layer {i + 1}/{warm}, {time.time() - t_run:.0f} s")
        if i >= warm:
            rows.append((ph, dev))
            logger.info(f"WSY {tag} layer {i - warm + 1}/{meas}: wall ms {ph}, device ms {dev}")
        if i < warm + meas - 1:
            del hd
    ref = Ref(lc, st, host) if chips else None  # (no chips: timing only)
    res = [check_chip(lc, ref, c, hd, st, ntok, tag, full)[0] for c in chips]
    M = torch.stack([ttnn.to_torch(ttnn.get_device_tensors(hd["counts_t"])[c]).long().reshape(-1) for c in range(N)])
    logger.info(
        f"WSY {tag} routed M over {N} chip(s) x {lc.nexp} experts: min {int(M.min())}, median "
        f"{float(M.float().median()):.0f}, max {int(M.max())}, mean {float(M.float().mean()):.1f}"
    )
    Mf = M.float()
    logger.info(
        f"WSY {tag} LOAD per chip (max / mean, cv, top 64 experts' share): "
        + "; ".join(
            f"{c}: {float(m.max() / m.mean()):.2f}, {float(m.std() / m.mean()):.2f}, "
            f"{float(m.sort(descending=True).values[:64].sum() / m.sum()) * 100:.1f}%"
            for c, m in enumerate(Mf)
        )
        + f"; across chips, an expert's max / mean M {float((Mf.max(0).values / Mf.mean(0).clamp(min=1)).mean()):.2f}"
        + "; lanes' rows / mean lane (lane = e % G): "
        + "; ".join(" ".join(f"{float(v):.2f}" for v in m.view(-1, lc.G).sum(0) / (m.sum() / lc.G)) for m in Mf)
    )
    if meas:
        med = {k: statistics.median(r[0][k] for r in rows) for k in rows[0][0]}
        devm = {k: statistics.median(max(r[1][k]) for r in rows) for k in rows[0][1]}
        out_gb = lc.T * lc.K * lc.H * 2 / 1e9
        logger.info(
            f"WSY {tag} SUMMARY: {warm} warm-up + {meas} measured layers, aiclk {clk} MHz (chip {clk_dev}, "
            f"{aiclk_mhz(clk_dev)} at the end); wall ms median {', '.join(f'{k} {v:.2f}' for k, v in med.items())}, "
            f"total {sum(med.values()):.2f}; device ms (max over chips {span_chips}, median) "
            f"{', '.join(f'{k} {v:.2f}' for k, v in devm.items())}; stream output writes {out_gb:.2f} GB a chip, "
            f"{out_gb / devm['stream'] * 1e3:.0f} GB/s"
        )
    if hashes:
        hash_outputs(lc, st, hd, tag, full)
    if res:
        ok = all(r["counts"] and r["lists"] is not False and r["dests"] for r in res)
        logger.info(
            f"WSY {tag} RESULT: min y pcc {min(r['y_pcc'] for r in res):.5f}, min rows pcc "
            f"{min(r['rows_pcc'] for r in res):.5f}, head exact {ok}"
        )
    return res


def run_trace(mesh, lc: LayerConfig, sc: StreamConfig, tag, chips, ntok, warm, meas):
    """The layer eagerly (the reference: checks, per-phase wall and device ms), then the traced layer (TRACED_PHASES,
    one trace, DRAM clocks between its programs) replayed warm + meas times: wall per layer (replay to synchronize, and
    replays back to back) against the eager device sum, the head's outputs and y against the eager layer's
    (bit-exact), the checks again."""
    N = mesh.get_num_devices()
    st, host = make_layer(mesh, lc, sc)
    cprogs, cio, cdram = dram_clocks(mesh, len(PHASES) + 1)  # (first: its L1 scratch stays at the top)
    clk_dev = first_visible()
    clk = aiclk_mhz(clk_dev)
    span_chips = sorted({0, N - 1})
    logger.info(f"WSY {tag}: {N} chips, {lc}, stream {sc}, aiclk {clk} MHz")
    for _ in range(2):
        hd, ph, dev = layer_step(mesh, lc, st, clk, span_chips)
    eager_dev = {k: max(v) for k, v in dev.items()}
    ref = Ref(lc, st, host)
    for c in chips:
        check_chip(lc, ref, c, hd, st, ntok, f"{tag} eager")
    names = ("y", "counts", "idx", "dest", "w")
    snap = lambda h: {
        k: [ttnn.to_torch(ttnn.get_device_tensors(t)[c]) for c in chips]
        for k, t in zip(names, (st["y_t"], h["counts_t"], h["idx_t"], h["dest_t"], h["w"]))
    }
    s0 = snap(hd)
    common.DEVICE_ZERO = True
    try:
        # (warm-ups with the very phases the trace captures: every op - the barrier's all-gathers too - built and run
        # once before the capture, which takes no host writes)
        for _ in range(2):
            layer_programs(mesh, lc, st, clocks=(cprogs, cio))
        ttnn.synchronize_device(mesh)
        diag = {}
        layer_programs(mesh, lc, st, PHASES, diag=diag, clk=clk)
        logger.info(f"WSY {tag} SUMMARY device-zero layer, phases synchronized apart: {diag}")
        for _ in range(2):
            layer_programs(mesh, lc, st, clocks=(cprogs, cio))
        ttnn.synchronize_device(mesh)
        tid = ttnn.begin_trace_capture(mesh, cq_id=0)
        hd = layer_programs(mesh, lc, st, clocks=(cprogs, cio))
        ttnn.end_trace_capture(mesh, tid, cq_id=0)
        walls = []
        for _ in range(warm + meas):
            t0 = time.perf_counter()
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh)
            walls.append((time.perf_counter() - t0) * 1e3)
        t0 = time.perf_counter()
        for _ in range(meas):
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        b2b = (time.perf_counter() - t0) * 1e3 / max(meas, 1)
        ticks = dram_clock_ticks(cdram, 0, len(PHASES) + 1)
        seg = {p: round((ticks[i + 1] - ticks[i]) / clk / 1e3, 3) for i, p in enumerate(PHASES)}
        logger.info(
            f"WSY {tag} SUMMARY inside a replay (chip 0, the last; DRAM clocks between the programs): ms {seg}, "
            f"first clock to last {(ticks[-1] - ticks[0]) / clk / 1e3:.2f}"
        )
        s1 = snap(hd)
        same = {k: all(torch.equal(a, b) for a, b in zip(s0[k], s1[k])) for k in names}
        check_counts(hd)
        res = [check_chip(lc, ref, c, hd, st, ntok, f"{tag} trace", full=True)[0] for c in chips]
        ttnn.release_trace(mesh, tid)
    finally:
        common.DEVICE_ZERO = False
    med = statistics.median(walls[warm:])
    logger.info(
        f"WSY {tag} SUMMARY trace: {warm} warm-up + {meas} measured replays; wall ms a layer (replay to synchronize, "
        f"median) {med:.2f}, back to back {b2b:.2f}; eager wall ms {', '.join(f'{k} {v:.2f}' for k, v in ph.items())}, "
        f"total {sum(ph.values()):.2f}; device ms eager {', '.join(f'{k} {v:.2f}' for k, v in eager_dev.items())}, "
        f"sum {sum(eager_dev.values()):.2f}; equal to the eager layer's: {same}"
    )
    assert all(same.values()), f"the traced layer's outputs differ from the eager layer's: {same}"
    assert all(r["counts"] and r["lists"] and r["dests"] for r in res)
    assert min(r["y_pcc"] for r in res) > 0.999
    return res


def chip_aiclks():
    """Every chip's AICLK from sysfs (MHz)."""
    import glob

    out = []
    for f in sorted(glob.glob("/sys/class/tenstorrent/tenstorrent!*/tt_aiclk")):
        try:
            out.append(int(open(f).read().strip()))
        except (OSError, ValueError):
            pass
    return out


def run_soak(mesh, lc: LayerConfig, sc: StreamConfig, tag, chips, iters, every, warm):
    """`iters` traced layers (TRACED_PHASES, one trace); every `every` layers y and the head's outputs on `chips`
    against the first eager layer's (bit-exact, else the y PCC), the wall per layer over the stretch and the chips'
    AICLK."""
    st, _ = make_layer(mesh, lc, sc)
    clk = aiclk_mhz(first_visible())
    hd, _, _ = layer_step(mesh, lc, st, clk)
    names = ("y", "counts", "idx", "dest", "w")
    snap = lambda: {
        k: [ttnn.to_torch(ttnn.get_device_tensors(t)[c]) for c in chips]
        for k, t in zip(names, (st["y_t"], hd["counts_t"], hd["idx_t"], hd["dest_t"], hd["w"]))
    }
    s0 = snap()
    common.DEVICE_ZERO = True
    tid, bad, done = None, [], 0
    try:
        for _ in range(warm):
            layer_programs(mesh, lc, st)
        ttnn.synchronize_device(mesh)
        tid = ttnn.begin_trace_capture(mesh, cq_id=0)
        layer_programs(mesh, lc, st)
        ttnn.end_trace_capture(mesh, tid, cq_id=0)
        t0 = time.perf_counter()
        while done < iters:
            n = min(every, iters - done)
            for _ in range(n):
                ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh)
            done += n
            t1 = time.perf_counter()
            s1 = snap()
            same = {k: all(torch.equal(a, b) for a, b in zip(s0[k], s1[k])) for k in names}
            ypcc = min(pcc(b.float(), a.float()) for a, b in zip(s0["y"], s1["y"]))
            if not all(same.values()):
                bad.append((done, same, ypcc))
            ck = chip_aiclks()
            logger.info(
                f"WSY {tag} soak: {done}/{iters} layers, wall ms a layer {(t1 - t0) * 1e3 / n:.2f} over the last {n}; "
                f"equal to the first layer's {same}, y pcc {ypcc:.6f}; AICLK {len(ck)} chips median "
                f"{statistics.median(ck) if ck else -1:.0f} min {min(ck) if ck else -1} MHz"
            )
            t0 = time.perf_counter()
    finally:
        if tid is not None:
            ttnn.release_trace(mesh, tid)
        common.DEVICE_ZERO = False
    logger.info(f"WSY {tag} SUMMARY soak: {done} layers, {len(bad)} checks off the first layer's: {bad[:5]}")
    assert not bad, f"{len(bad)} soak checks differ from the first layer's"
