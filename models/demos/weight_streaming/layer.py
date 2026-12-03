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

import statistics
import time

import torch
from loguru import logger

import ttnn
from models.demos.weight_streaming import common
from models.demos.weight_streaming.common import aiclk_mhz, crs, first_visible, kernel, pcc, quantize, sharded_l1
from models.demos.weight_streaming.config import FENCE_ROWS, LayerConfig, StreamConfig, group_config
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
from models.demos.weight_streaming.stream import build_stream, stream_span_us
from models.demos.weight_streaming.weights import slice_layout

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


def _parity_unused_dram(mesh, lc: LayerConfig, wr):
    """(TEMPORARY, port check only) The DRAM tensors the old harness allocated for its ttnn head (never read by the
    router head), in its order: they keep every later DRAM address - runtime args - equal to the old layer's."""
    TX = lc.TX
    t = lambda shape, lay=ttnn.TILE_LAYOUT: ttnn.from_torch(
        torch.zeros(shape), dtype=ttnn.float32, layout=lay, device=mesh
    )
    rm = ttnn.ROW_MAJOR_LAYOUT
    u = lambda shape: ttnn.from_torch(torch.zeros(shape, dtype=torch.int32), dtype=ttnn.uint32, layout=rm, device=mesh)
    out = [ttnn.from_torch(wr, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh)]
    out += [t([1, 1, TX, lc.K], rm), t([1, 1, TX, 1]), t([1, 1, TX, lc.nexp], rm)]
    out += [u([lc.nexp, lc.RS]), u([lc.nexp, lc.RS])]
    out += [t([1, 1, TX, lc.K], rm), t([1, 1, 1, TX]), t([1, 1, TX, 16 - lc.K])]
    return out


def randn_bf16(*shape, chunk=32):
    """torch.randn(*shape) / ... as bf16, drawn in fp32 chunks along dim 0 and cast (a bf16 draw is ~13x slower on the
    host: 640 experts took ~54 s)."""
    out = torch.empty(*shape, dtype=torch.bfloat16)
    for i in range(0, shape[0], chunk):
        out[i : i + chunk] = torch.randn(min(chunk, shape[0] - i), *shape[1:])
    return out


def make_layer(mesh, lc: LayerConfig, sc: StreamConfig, seed=0):
    """Weights (bf16 draws) and per-chip tokens; the layer's device state. Returns (state, host tensors)."""
    N = mesh.get_num_devices()
    shape = tuple(mesh.shape)
    torch.manual_seed(seed)
    H, I, E = lc.H, lc.I, lc.nexp
    wr = (torch.randn(H, E) / H**0.5).to(torch.bfloat16)
    wg = randn_bf16(E, H, I) / H**0.5
    wu = randn_bf16(E, H, I) / H**0.5
    wd = randn_bf16(E, I, H) / I**0.5
    w1 = (torch.randn(H, lc.IS) / H**0.5).to(torch.bfloat16)
    w3 = (torch.randn(H, lc.IS) / H**0.5).to(torch.bfloat16)
    w2 = (torch.randn(lc.IS, H) / lc.IS**0.5).to(torch.bfloat16)
    scfg = SharedConfig(T=lc.T, H=H, IS=lc.IS, S=lc.S, KSH=lc.K)
    x = torch.zeros(N, lc.TX, H, dtype=torch.bfloat16)
    for c in range(N):
        x[c, : lc.T] = torch.randn(lc.T, H).to(torch.bfloat16)
    rcfg = group_config(E, lc.G, lc.T)
    rtb = make_tables(shape, rcfg, sc)
    per_chip = [slice_layout(rcfg, sc.CHT, wg[o].float(), wu[o].float(), wd[o].float()) for o in rtb["own"]]
    shard = ttnn.ShardTensorToMesh(mesh, dim=0)
    dram = ttnn.DRAM_MEMORY_CONFIG
    st = dict(
        x_t=ttnn.from_torch(
            x.reshape(N * lc.TX, H), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=shard
        )
    )
    st["parity"] = _parity_unused_dram(mesh, lc, wr)
    st.update(
        rcfg=rcfg,
        rlc=sc,
        rtb=rtb,
        tab_t=tables_tensor(mesh, rtb["tabs"]),
        ws_t=ttnn.from_torch(
            torch.cat(per_chip, 0),
            dtype=rcfg.w_dt,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=dram,
            mesh_mapper=shard,
        ),
        res_t=result_buffer(mesh, lc),
        y_t=ttnn.empty([lc.T, H], dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=dram),
    )
    del per_chip
    st["scfg"] = scfg
    st["w13_t"], st["w2s_t"] = shared_weights(mesh, scfg, w1, w3, w2)
    if N > 1:  # (the device barrier's tensor: a tiny tensor a chip, gathered along each torus axis)
        st["bar_t"] = ttnn.from_torch(
            torch.zeros(N, 1, 32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=shard
        )
        device_barrier(st)  # (its semaphores in place before any stream is built)
    st["hout"] = head_outputs(mesh, lc)
    # (x arrives row-major, as the previous layer's fold writes it)
    st["x_rm"] = ttnn.from_torch(
        x.reshape(N * lc.TX, H), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, mesh_mapper=shard
    )
    st["wrT_t"], st["ids_t"] = router_inputs(mesh, wr)
    return st, dict(x=x, wr=wr, wg=wg, wu=wu, wd=wd, w1=w1, w3=w3, w2=w2)


def head_program(mesh, lc, st):
    return build_head(mesh, lc, st["x_rm"], st["wrT_t"], st["ids_t"], st["hout"])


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
        if span_chips:
            dev[name] = [spans[name](stamps, ci) / 1e3 for ci in span_chips]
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


class Ref:
    """torch reference on the device's routing, quantized as the device sees the operands (bfp4 weights, bfp8 x rows,
    the routed experts' and the shared expert's h formats)."""

    def __init__(self, lc: LayerConfig, host, cfg, scfg):
        self.lc, self.h, self.cfg, self.scfg, self.cache = lc, host, cfg, scfg, {}
        q = lambda w: quantize(w.float(), scfg.w_dt)
        self.shw = (q(host["w1"]), q(host["w3"]), q(host["w2"]))

    def shared(self, c, toks):
        """The shared expert's rows [n, H] of chip c's tokens toks."""
        X = quantize(self.h["x"][c, toks].float(), self.scfg.x_dt)
        a, b, d = self.shw
        return quantize(torch.nn.functional.silu(X @ a) * (X @ b), self.scfg.h_dt) @ d

    def expert(self, e):
        if e not in self.cache:
            h, dt = self.h, self.cfg.w_dt
            self.cache[e] = (
                quantize(h["wg"][e].float(), dt),
                quantize(h["wu"][e].float(), dt),
                quantize(h["wd"][e].float(), dt),
            )
        return self.cache[e]

    def swiglu(self, X, a, b, d):
        return quantize(torch.nn.functional.silu(X @ a) * (X @ b), self.cfg.h_dt) @ d

    def routed(self, c, toks, top):
        """Expert outputs [n, K, H] of chip c's tokens toks with the device's top-K of those tokens ([n, K])."""
        X = quantize(self.h["x"][c, toks].float(), self.cfg.x_dt)
        out = torch.zeros(len(toks), self.lc.K, self.lc.H)
        for e in top.unique().tolist():
            j, k = torch.nonzero(top == e, as_tuple=True)
            out[j, k] = self.swiglu(X[j], *self.expert(e))
        return out


def check_chip(lc: LayerConfig, ref: Ref, c, hd, st, ntok, tag):
    """The head's lists exact (counts, token lists, result-row lists), its routing against torch, the routed rows and
    y on chip c (ntok tokens spread over the chip's T; <= 0: all)."""
    T, E, K, S = lc.T, lc.nexp, lc.K, lc.S
    get = lambda t: ttnn.to_torch(ttnn.get_device_tensors(t)[c])
    w = get(hd["w"]).float().reshape(-1, 16)[:T, :K]
    counts = get(hd["counts_t"]).long().reshape(-1)
    idx = get(hd["idx_t"]).long().reshape(E, lc.RS)
    dest = get(hd["dest_t"]).long().reshape(E, lc.RS)
    top = top_from_lists(lc, idx, dest, counts.clamp(max=lc.RS))
    assert top is not None, "the destination lists do not hold every (token, slot) exactly once"
    cnt_ref = torch.bincount(top.flatten(), minlength=E)
    ok_cnt = bool((counts == cnt_ref).all())
    tk = torch.arange(T).repeat_interleave(K)
    order = torch.argsort(top.flatten() * T + tk, stable=True)
    off = torch.cumsum(cnt_ref, 0) - cnt_ref
    ok_idx = ok_dest = True
    for e in range(E):
        # (an expert's entries as a set: the head's sources hold interleaved row tiles; each entry's token matches its
        # result row)
        n = int(cnt_ref[e])
        sel = order[off[e] : off[e] + n]
        mp = -(-n // 32) * 32  # (the entries the stream reads: whole row tiles, padded with T)
        d = dest[e, :n]
        ok_idx &= bool((idx[e, :n] == d // S).all()) and bool((idx[e, n:mp] == T).all())
        ok_dest &= bool((torch.sort(d).values == torch.sort(tk[sel] * S + sel % K).values).all())
    toks = torch.arange(T) if ntok <= 0 or ntok >= T else torch.linspace(0, T - 1, ntok).round().long()
    lg_ref = ref.h["x"][c, toks].float() @ ref.h["wr"].float()
    sc_ref = torch.softmax(lg_ref, -1) if lc.score == "softmax" else torch.sigmoid(lg_ref)
    kth = sc_ref.topk(K, -1).values[:, -1:]
    picked = sc_ref.gather(1, top[toks])
    same = int((torch.sort(top[toks], 1).values == torch.sort(sc_ref.topk(K, -1).indices, 1).values).all(1).sum())
    worst_pick = float((picked - kth).min() / kth.mean())  # < 0: a pick below torch's K-th score (near ties)
    w_ref = picked / picked.sum(1, keepdim=True)
    eo = ref.routed(c, toks, top[toks])  # [n, K, H]
    res = get(st["res_t"]).float()[: T * S].reshape(T, S, lc.H)[toks]
    yd = get(st["y_t"]).float().reshape(T, lc.H)[toks]
    sh = ref.shared(c, toks)
    yr = (w[toks].unsqueeze(2) * eo).sum(1) + sh
    out = dict(
        counts=ok_cnt,
        lists=ok_idx,
        dests=ok_dest,
        w_pcc=pcc(w[toks], w_ref),
        same_topk=f"{same}/{len(toks)}",
        worst_pick=round(worst_pick, 5),
        rows_pcc=pcc(res[:, :K], eo),
        y_pcc=pcc(yd, yr),
        y_max_rel=float((yd - yr).abs().max() / yr.abs().max()),
    )
    logger.info(f"WSY {tag} chip {c} check ({len(toks)} tokens): {out}")
    return out, counts


def hash_outputs(lc, st, chips, tag):
    """sha256 (16 hex digits) of y on every chip and of the routed rows (the result buffer's first T S rows, not the
    fence rows past them) on `chips`, logged: bit-for-bit comparisons between runs."""
    import hashlib

    sha = lambda x: hashlib.sha256(x.contiguous().view(torch.int16).numpy().tobytes()).hexdigest()[:16]
    for c, t in enumerate(ttnn.get_device_tensors(st["y_t"])):
        logger.info(f"WSY {tag} HASH y_t chip {c} {sha(ttnn.to_torch(t))}")
    for c in chips:
        rows = ttnn.to_torch(ttnn.get_device_tensors(st["res_t"])[c])[: lc.T * lc.S]
        logger.info(f"WSY {tag} HASH res_t chip {c} {sha(rows)}")


# ---------------------------------------------------------------- runs


def run_layer(mesh, lc: LayerConfig, sc: StreamConfig, tag, chips, ntok, warm, meas, hashes=False):
    """warm + meas eager layers: wall and device ms per phase (device: max over the first and last chip), the checks on
    `chips` (none: timing only); hashes: the outputs' hashes logged (hash_outputs)."""
    N = mesh.get_num_devices()
    st, host = make_layer(mesh, lc, sc)
    clk_dev = first_visible()
    clk = aiclk_mhz(clk_dev)
    logger.info(f"WSY {tag}: {N} chips, {lc}, stream {sc}, aiclk {clk} MHz")
    span_chips = sorted({0, N - 1})
    rows = []
    for i in range(warm + meas):
        hd, ph, dev = layer_step(mesh, lc, st, clk, span_chips if i >= warm else (), trace=i < 2)
        if i >= warm:
            rows.append((ph, dev))
            logger.info(f"WSY {tag} layer {i - warm + 1}/{meas}: wall ms {ph}, device ms {dev}")
        if i < warm + meas - 1:
            del hd
    ref = Ref(lc, host, st["rcfg"], st["scfg"]) if chips else None  # (no chips: timing only)
    res = [check_chip(lc, ref, c, hd, st, ntok, tag)[0] for c in chips]
    M = torch.stack([ttnn.to_torch(ttnn.get_device_tensors(hd["counts_t"])[c]).long().reshape(-1) for c in range(N)])
    logger.info(
        f"WSY {tag} routed M over {N} chip(s) x {lc.nexp} experts: min {int(M.min())}, median "
        f"{float(M.float().median()):.0f}, max {int(M.max())}, mean {float(M.float().mean()):.1f}"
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
        hash_outputs(lc, st, chips, tag)
    if res:
        ok = all(r["counts"] and r["lists"] and r["dests"] for r in res)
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
    ref = Ref(lc, host, st["rcfg"], st["scfg"])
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
        res = [check_chip(lc, ref, c, hd, st, ntok, f"{tag} trace")[0] for c in chips]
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
