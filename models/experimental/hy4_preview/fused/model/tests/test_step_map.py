# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Where a decode pass of DecodeModel goes on the device, program by program and stage by stage, from the stamps of a
timing build (Stack(timing=True): both halves' HY4L_TIMING kernels) and from traces of the step's prefixes.

    HY4_MOCK=1 HY4_DM_LAYERS=6 HY4_DM_SPLIT=tp8g4 pytest <this file>
    HY4_DM_LAYERS=6 HY4_DM_SPLIT=tp8g4 pytest <this file> -x          (78: the totals and the live-row masks only)

8 rows of different texts are fed HY4_MAP_FEED positions (default 2,100: every row's context is above the top-k, so
the attention reads 2,048 rows a row as at the AgentX contexts; the scan's context is 2,100, NOT AgentX's), then:
  totals    the step's trace (IN | layers | HEAD) replayed 20 times behind one synchronize, with 8, 6 and 4 live rows
            (the other rows idle as DecodeModel idles them: position 0xFFFFFFFF, context 0, the MLP half's mask);
  prefixes  (HY4_MAP_PREFIXES, default every layer at 6 layers, none at 78) a trace IN | layers 0..k-1 for each k:
            its time (the difference of two prefixes is a layer with its launch gaps) and, after its replays, the
            ROOT's stamps of layer k-1's programs on the root's clock: P2's start (the merge core (5, 0)'s first
            stamp) and its F written (the attention's reduce core), the MLP program's start (site core 0), its site
            pass, x at the hub, the release, the chip's partial, F written (the MLP's reduce core); every chip's hub
            stamps (router phase, expert phase); the expert union. P1's stamps do not survive P2 (the same cores'
            words), so P1 with the selection chain of a full layer is what is left of the layer.
  bounds    (HY4_MAP_BOUNDS=0: without) per mapped layer two more traces, one that ends with its P1 and one with
            its P2: the root's clock from the F of the MLP program before to P1's first instruction, through P1's
            stages to P2's first instruction: every program boundary of the layer.
  HEAD      the hubs' stamps of the step's trace; IN alone as a trace.

Lines start with HY4_MAP.
"""

import os
import statistics
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.layer_attn import program as A
from models.experimental.hy4_preview.fused.layer_common import transport as tp
from models.experimental.hy4_preview.fused.model import decode_model as DM
from models.experimental.hy4_preview.fused.model.program import ROWS, Stack, is_mock
from models.experimental.hy4_preview.fused.model.tests import test_decode_model as TD

FEED = int(os.environ.get("HY4_MAP_FEED", "2100"))
CYCLE_US = 1.0 / 1350
_default = ",".join(str(k) for k in range(1, TD.LAYERS + 1)) if TD.LAYERS <= 8 else ""
PREFIXES = [int(v) for v in os.environ.get("HY4_MAP_PREFIXES", _default).split(",") if v]
BOUNDS = os.environ.get("HY4_MAP_BOUNDS", "1") != "0"
# HY4_MAP_CONTEXTS ("agentx": test_shape_cost.py's eight contexts; or eight numbers): nothing is fed: the model is
# built at 786,432 positions a row with frame tables, the key store is filled with random keys and the rows are bound
# at these contexts (test_shape_cost.py's form): the scan then reads what a conversation of that length holds
_ctx = os.environ.get("HY4_MAP_CONTEXTS", "")
CONTEXTS = (
    [92682, 115666, 71284, 144011, 45609, 175480, 215110, 535958] if _ctx == "agentx" else [int(v) for v in _ctx.split(",") if v]
)
assert len(CONTEXTS) in (0, 8), CONTEXTS
CHIPS_LINE = os.environ.get("HY4_MAP_CHIPS", "0") == "1"  # a line per mapped MoE layer: every chip's expert phase


def us(a, b):
    """b - a on a core's wall clock, signed (a stamp of a stage that did not run is 0 or stale)."""
    d = (int(b) - int(a)) & 0xFFFFFFFF
    return (d - (1 << 32) if d >= 1 << 31 else d) * CYCLE_US


class TimedStack(Stack):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **dict(kwargs, timing=True))


def five(t, words, coord, core):
    row = t.core_words(words[coord], core)
    return [int(row[i]) for i in (8, 9, 10, 11, 15)]


def replays(mesh, trace, rounds=3, n=20):
    out = []
    for _ in range(rounds):
        ttnn.synchronize_device(mesh)
        t0 = time.perf_counter()
        for _ in range(n):
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        out.append(1e3 * (time.perf_counter() - t0) / n)
    return out


HOLD = "generated/hy4_preview/map_hold"  # (relative to the tree the job runs in)


@pytest.mark.timeout(0)
def test_step_map(monkeypatch):
    # a queued job is withdrawn without killing anything: while this file exists the test skips before it opens
    # the mesh (a job that waits for the board's lock reads this file only when its turn comes)
    if os.path.exists(HOLD):
        pytest.skip(f"{HOLD} exists: this map job was withdrawn")
    monkeypatch.setattr(DM, "Stack", TimedStack)
    # (the pass's inputs written by the host, as in every map so far: the test sets them with _inputs and replays the
    # pass's trace; DecodeModel's device-held inputs would make every replay the NEXT pass)
    monkeypatch.setenv("HY4_DM_FEED", "0")
    from models.experimental.hy4_preview.fused.model.tests.test_launch_ring import ring_extra

    extra = ring_extra(monkeypatch)  # (HY4_RING_EXTRA: a longer kernel config ring)
    text = [int(t) for t in TD.golden_of(3000)["input_ids"]]
    feed = FEED if not is_mock() else 2
    assert len(text) >= feed + 7 * 37 + 1
    feeds = [text[37 * r :] for r in range(ROWS)]
    label = (
        f"step map [{TD.LAYERS} layers, experts {TD.SPLIT}, "
        f"{'contexts ' + str(CONTEXTS) if CONTEXTS else str(feed) + ' positions fed'}{f', ring + {extra} B' if extra else ''}]"
    )
    model = DM.DecodeModel.open(
        layers=TD.LAYERS,
        max_positions=786_432 if CONTEXTS else 16_384,
        check_every=0,
        mlp_split=TD.SPLIT,
        **({"tables": True} if CONTEXTS else {}),
    )
    st, mesh = model.st, model.mesh
    try:
        t0 = time.perf_counter()
        if CONTEXTS:
            from models.experimental.hy4_preview.fused.model.tests.test_shape_cost import random_keys

            if not is_mock():
                random_keys(model)
            for k in range(2):
                for r in range(ROWS):
                    model.bind_row(r, CONTEXTS[r] + k)
                model.step([feeds[r][k] for r in range(ROWS)], [CONTEXTS[r] + k for r in range(ROWS)])
        for s in range(0 if CONTEXTS else feed):
            model.step([feeds[r][s] for r in range(ROWS)], [s] * ROWS)
        if is_mock():
            logger.info(f"HY4_MAP {label}: the timing build compiled and stepped on the mock")
            return
        logger.info(f"HY4_MAP {label}: fed in {time.perf_counter() - t0:.0f} s; status {model.status() or 'at rest'}")
        root = st.topo.root
        tokens = [feeds[r][feed] for r in range(ROWS)]
        positions = [feed] * ROWS
        if CONTEXTS:
            tokens, positions = [feeds[r][2] for r in range(ROWS)], [c + 2 for c in CONTEXTS]
            for r in range(ROWS):
                model.bind_row(r, positions[r])

        # ---- totals with 8, 6, 4 live rows (the step's own trace)
        totals = {}
        for live in (8, 6, 4):
            model._inputs([tokens[r] if r < live else None for r in range(ROWS)], positions)
            totals[live] = replays(mesh, model.trace_id)
        status = model.status()
        logger.info(
            f"HY4_MAP {label} TOTALS, the step's trace alone (20 replays behind one synchronize, three times), ms: "
            + "; ".join(f"{k} live rows {[round(v, 3) for v in t]}" for k, t in totals.items())
            + f"; a row that idles saves {1e3 * (min(totals[8]) - min(totals[4])) / 4 / max(TD.LAYERS, 1):.1f} us a "
            f"layer (8 -> 4 rows); status {status or 'at rest'}"
        )
        assert not status, status
        # (HY4_MAP_LIVE=<n>: the map itself with the first n rows live, the others idle as DecodeModel idles them)
        live_rows = int(os.environ.get("HY4_MAP_LIVE", str(ROWS)))
        tokens = [tokens[r] if r < live_rows else None for r in range(ROWS)]
        model._inputs(tokens, positions)

        # ---- HEAD: the hubs' stamps of the step's trace; the gap from the last MLP program's F to HEAD's start
        ttnn.execute_trace(mesh, model.trace_id, cq_id=0, blocking=True)
        ttnn.synchronize_device(mesh)
        mt = st.mt
        words = mt.read_words()
        hub = tuple(st.hub)
        heads = {c: five(mt, words, c, hub) for c in st.topo.chips}
        red0 = mt.reduce_cores(root)[0]
        f_last = five(mt, words, root, red0)[3]
        h = heads[root]
        med = lambda xs: statistics.median(xs)
        logger.info(
            f"HY4_MAP {label} HEAD (us; the root's hub from its start): x arrived {us(h[0], h[1]):.1f}, units "
            f"released {us(h[0], h[2]):.1f}, every list in {us(h[0], h[3]):.1f}, ids written {us(h[0], h[4]):.1f}; "
            f"over the 32 chips: x arrived median {med([us(v[0], v[1]) for v in heads.values()]):.1f}, release to "
            f"lists median {med([us(v[2], v[3]) for v in heads.values()]):.1f} max "
            f"{max(us(v[2], v[3]) for v in heads.values()):.1f}, handed on median "
            f"{med([us(v[0], v[4]) for v in heads.values()]):.1f}; the gap from the last MLP program's F written to "
            f"HEAD's start on the root {us(f_last, h[0]):.1f}"
        )

        # ---- IN alone, and the prefixes
        def capture(launch):
            trace = ttnn.begin_trace_capture(mesh, cq_id=0)
            launch()
            ttnn.end_trace_capture(mesh, trace, cq_id=0)
            return trace

        t_in = capture(lambda: model.ein.launch(model.ids_in))
        in_ms = replays(mesh, t_in)
        ttnn.release_trace(mesh, t_in)
        by_layer = {}
        for name, io, desc in model.programs:
            by_layer.setdefault(int(name.split("[")[1][:-1]), []).append((name, io, desc))
        order = [state.key for state in st.layers]
        rows, times = [], {0: in_ms}
        for k in sorted(set(PREFIXES) | {p - 1 for p in PREFIXES if p > 1}):
            programs = [p for n in order[:k] for p in by_layer[n]]

            def launch():
                model.ein.launch(model.ids_in)
                Stack.launch(programs)

            trace = capture(launch)
            times[k] = replays(mesh, trace)
            ttnn.release_trace(mesh, trace)
            if k not in PREFIXES:
                continue
            state = st.layers[k - 1]
            a = st._set_of(state)
            aw, mw = a.t.read_words(), mt.read_words()
            p2_start = five(a.t, aw, root, A.MERGE[0])[0]
            ared = five(a.t, aw, root, a.t.reduce_cores(root)[0])
            site = five(mt, mw, root, (st.site.cores[0].x, st.site.cores[0].y))
            hubs = {c: five(mt, mw, c, hub) for c in st.topo.chips}
            mred = five(mt, mw, root, red0)
            hr = hubs[root]
            # (the relay of the MLP program's resident site: its four stamps in the attention transport's words of the
            # root's reduce cores, fused/layer_mlp site_fetch.cpp: start, hold over, [a wait's end], last write out)
            # (the tail's end on every site core: word 10 of the MLP transport's words there, ihc_site HY4_IHC_TAIL_STAMP)
            tails = [us(site[0], five(mt, mw, root, (c.x, c.y))[2]) for c in st.site.cores]
            relay = None
            if getattr(state.mlp, "site_resident", False):
                # (the Stack's first attention set's words: a full-indexer layer's own set has its own)
                rw = aw if a is st.a else st.a.t.read_words()
                rel = [five(st.a.t, rw, root, c) for c in state.mlp.root_reduce]
                relay = [
                    (min(us(site[0], v[i]) for v in rel), max(us(site[0], v[i]) for v in rel)) for i in (0, 1, 2, 3)
                ]
            union = None
            if not state.mlp.dense:
                picks = ttnn.to_torch(ttnn.get_device_tensors(state.mlp.op.picks)[st.topo.chip(root)])
                union = len(set((picks.to(torch.int32) & 0xFFFF)[:ROWS, :8].flatten().tolist()))
            x2p = {c: us(v[1], v[3]) for c, v in hubs.items()}
            slow = max(x2p, key=x2p.get)
            if CHIPS_LINE and union is not None:
                # (HY4_MAP_CHIPS=1) every chip's release -> partial and x -> partial by mesh column (= expert group
                # of tp8g4, chips in mesh-row order) with the group's number of picked experts: which chip binds
                ids = {int(v) for v in (picks.to(torch.int32) & 0xFFFF)[:ROWS, :8].flatten().tolist()} - {0xFFFF}
                cols = sorted({c[1] for c in hubs})
                logger.info(
                    f"HY4_MAP {label} CHIPS layer {state.key} (root {root}): "
                    + "; ".join(
                        f"column {g} ({sum(1 for e in ids if e * len(cols) // 256 == g)} picked): release -> partial "
                        + " ".join(f"{us(hubs[c][2], hubs[c][3]):.0f}" for c in sorted(hubs) if c[1] == g)
                        + " | x -> partial "
                        + " ".join(f"{x2p[c]:.0f}" for c in sorted(hubs) if c[1] == g)
                        for g in cols
                    )
                )
            rows.append(
                dict(
                    layer=state.key,
                    kind=("full" if state.full else "shared") + (" dense" if state.mlp.dense else " MoE"),
                    union=union,
                    p2=us(p2_start, ared[3]),
                    x5=us(ared[0], ared[3]),
                    gap1=us(ared[3], site[0]),
                    site=us(site[0], site[1]),
                    x1=us(site[1], hr[1]),
                    router=us(hr[1], hr[2]),
                    router_max=max(us(v[1], v[2]) for v in hubs.values()),
                    experts=statistics.median(us(v[2], v[3]) for v in hubs.values()),
                    experts_max=max(us(v[2], v[3]) for v in hubs.values()),
                    x2p_slow=(slow, x2p[slow]),
                    x2p_med=statistics.median(x2p.values()),
                    feed=max(us(v[3], v[4]) for v in hubs.values()),
                    red_start=us(site[0], mred[0]),
                    s1=us(site[0], mred[1]),
                    s2=us(site[0], mred[2]),
                    mlp=us(site[0], mred[3]),
                    p2_to_f=us(p2_start, mred[3]),
                    site0=site[0],
                    tails=tails,
                    hub0=hr[0],
                    # (the MLP transport's root sender: the collective's five stamps, Transport.sender_stamps; with the
                    # broadcast on two links both senders write the same words: the one that closed last is read)
                    xsend=mt.sender_stamps(root, hub, tp.W_X) if getattr(mt, "word_rows", 1) == 4 else None,
                    x_grid={c: (us(v[0], v[1]), us(v[1], v[3])) for c, v in hubs.items()},
                    relay=relay,
                    root_experts=us(hr[2], hr[3]),
                    # (x at every chip's hub from that chip's own hub start: each on its own clock; the chips' hubs
                    # start within the launch's skew of each other, the same in every build)
                    x_at=(
                        us(hr[0], hr[1]),
                        sorted(us(v[0], v[1]) for c, v in hubs.items() if c != root),
                    ),
                )
            )
        ms = lambda k: min(times[k])
        for r in rows:
            k = order.index(r["layer"]) + 1
            layer_us = 1e3 * (ms(k) - ms(k - 1))
            r["layer_us"], r["p1"] = layer_us, layer_us - r["p2_to_f"]
            logger.info(
                f"HY4_MAP {label} LAYER {r['layer']} ({r['kind']}, union {r['union']}): the layer in the chain "
                f"{layer_us:.1f} us (prefix {k} {ms(k):.3f} ms - prefix {k - 1} {ms(k - 1):.3f} ms) = P1"
                f"{' + scan + merge + cut' if 'full' in r['kind'] else ''} with its launch and the MLP program's "
                f"trailing gap {r['p1']:.1f} | P2 from its start to F written {r['p2']:.1f} (its X5 from the reduce "
                f"core's start {r['x5']:.1f}) | gap to the MLP program's start {r['gap1']:.1f} | MLP program to F "
                f"written {r['mlp']:.1f}: site {r['site']:.1f}, X1' (site done to x at the root's hub) {r['x1']:.1f}, "
                f"router phase root {r['router']:.1f} max {r['router_max']:.1f}, experts median {r['experts']:.1f} "
                f"max {r['experts_max']:.1f}, x to partial median {r['x2p_med']:.1f} slowest {r['x2p_slow'][1]:.1f} "
                f"(chip {r['x2p_slow'][0]}), hand-over max {r['feed']:.1f}; the root's reduce core from the "
                f"program's start: started {r['red_start']:.1f}, stage 1 {r['s1']:.1f}, stage 2 {r['s2']:.1f}, F "
                f"written {r['mlp']:.1f} (X6 behind the slowest chip's partial about "
                f"{r['mlp'] - r['site'] - r['x1'] - r['x2p_slow'][1]:.1f}); the root's own experts "
                f"{r['root_experts']:.1f}; the site cores' tails ended (first .. last) {min(r['tails']):.1f} .. "
                f"{max(r['tails']):.1f}; x at a hub from that hub's own start: the root's {r['x_at'][0]:.1f}, the other "
                f"{len(r['x_at'][1])} chips' min {r['x_at'][1][0]:.1f} median "
                f"{r['x_at'][1][len(r['x_at'][1]) // 2]:.1f} max {r['x_at'][1][-1]:.1f}; the root's site core 0 start "
                f"behind its hub's {us(r['hub0'], r['site0']):.1f}"
                + (
                    ""
                    if r["relay"] is None
                    else "; the site relay on the root's reduce cores, from the program's start (first .. last core): "
                    f"started {r['relay'][0][0]:.1f} .. {r['relay'][0][1]:.1f}, hold over {r['relay'][1][0]:.1f} .. "
                    f"{r['relay'][1][1]:.1f}, stamp 2 {r['relay'][2][0]:.1f} .. {r['relay'][2][1]:.1f}, last write out "
                    f"{r['relay'][3][0]:.1f} .. {r['relay'][3][1]:.1f}"
                )
            )
        for r in rows:
            if r.get("xsend") is not None:
                s = r["xsend"]
                logger.info(
                    f"HY4_MAP {label} XSEND layer {r['layer']}: the MLP program's root sender, us from the root's site "
                    f"core 0 start (the root's clock): started {us(r['site0'], s[0]):.1f}, connections open "
                    f"{us(r['site0'], s[1]):.1f}, first op seen ready {us(r['site0'], s[2]):.1f}, last op sent and its "
                    f"own slot counted {us(r['site0'], s[3]):.1f}, closed {us(r['site0'], s[4]):.1f}; the site's op "
                    f"ready {r['site']:.1f}, x at the root's hub {r['site'] + r['x1']:.1f}"
                )
            if CHIPS_LINE:
                grid = r["x_grid"]
                mesh_rows = sorted({c[0] for c in grid})
                logger.info(
                    f"HY4_MAP {label} XGRID layer {r['layer']}: x at each chip's hub from that hub's OWN start | that "
                    f"chip's x -> partial (us; mesh rows top to bottom, columns left to right; each chip its own "
                    f"clock): "
                    + " / ".join(
                        " ".join(f"{grid[c][0]:.0f}|{grid[c][1]:.0f}" for c in sorted(grid) if c[0] == m)
                        for m in mesh_rows
                    )
                )
        logger.info(
            f"HY4_MAP {label} PREFIXES (IN | layers 0..k-1, ms, min of three rounds of 20): IN alone "
            f"{min(in_ms):.3f}; " + "; ".join(f"k={k} {ms(k):.3f}" for k in sorted(times) if k)
            + f"; the step's trace {min(totals[8]):.3f}"
            + (
                f" (HEAD with its launch {1e3 * (min(totals[8]) - ms(len(order))):.1f} us)"
                if len(order) in times
                else ""
            )
        )
        status = model.status()
        assert not status, status
        # ---- the program boundaries of each mapped layer on the ROOT's clock (HY4_MAP_BOUNDS=0: without): a trace
        # IN | the layers before | P1 and one through the layer's P2. The MLP program of the layer before leaves its
        # F-written stamps on the root's reduce cores (the MLP transport's words: P1 and P2 do not touch them), P1
        # its site's and its hubs' stamps (the attention transport's words: P2 overwrites them, so P1 is read from the
        # trace that ends with it), P2 its first stamp on the merge core (5, 0). A trace is a prefix of the step's
        # trace, so a launch the host recorded with a stall (test_launch_ring.py) has it in each of them.
        if BOUNDS and rows:
            by_key = {r["layer"]: r for r in rows}
            for k in PREFIXES:
                state = st.layers[k - 1]
                a = st._set_of(state)
                before = [p for n in order[: k - 1] for p in by_layer[n]]
                mine = by_layer[state.key]
                # (the trace through P2 first; the one that ends with P1 last and ONCE: its X3 arrivals are taken by
                # nobody, so the attention set's words are zeroed behind it, as its own P1 tests do)
                cut_at = {"p2": len(mine) - 1, "p1": 1}
                got = {}
                for upto, count in cut_at.items():
                    programs = before + mine[:count]

                    def launch():
                        model.ein.launch(model.ids_in)
                        Stack.launch(programs)

                    trace = capture(launch)
                    ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
                    ttnn.synchronize_device(mesh)
                    ttnn.release_trace(mesh, trace)
                    aw, mw = a.t.read_words(), mt.read_words()
                    if upto == "p1":
                        a.reset_words()
                    sel = None
                    if upto == "p2" and state.full and getattr(st, "sel_stamps", None) is not None:
                        # (the selection chain of a full layer: the scan's and the cut's stamps on the root's cores,
                        # the merge's own state: the trace through P2 has run all three)
                        sw = ttnn.to_torch(ttnn.get_device_tensors(st.sel_stamps)[st.topo.chip(root)])
                        sel = (sw.to(torch.int64).reshape(-1, 16) & 0xFFFFFFFF, st.merge.read())
                    got[upto] = dict(
                        # (P1's root sender: the collective's five stamps; read from the trace that ends with P1)
                        send=a.t.sender_stamps(root, a.t.hub_core, tp.W_X) if getattr(a.t, "word_rows", 1) == 4 else None,
                        f_prev=[five(mt, mw, root, c)[3] for c in mt.reduce_cores(root)],
                        site=five(a.t, aw, root, (st.site.cores[0].x, st.site.cores[0].y)),
                        pre=five(a.t, aw, root, A.PRE_HUB),
                        qry=five(a.t, aw, root, A.QUERY_HUB),
                        sel=sel,
                    )
                g1, g2 = got["p1"], got["p2"]
                f0 = g1["f_prev"][0]
                if g2["sel"] is not None:
                    # ---- SELECT: where the full-indexer front's time goes, us BEFORE P2's first instruction on the
                    # root's clock (the scan's 64 cores and the users' 8 root cores of the root chip; the merge's
                    # hub and user cores of the root chip; the cut's 8 cores)
                    sw, mr = g2["sel"]
                    T = g2["site"][0]
                    b = lambda v: -us(int(v), T)  # (a stamp's place: negative = before P2's start)
                    sc = sw[sw[:, 2] != 0]  # (cores the scan's writer ran on)
                    rootc = sc[sc[:, 6] != 0]  # (the users' root cores: they wrote a survivor to DRAM)
                    cutc = sw[sw[:, 8] != 0]
                    m = st.merge.coords.index(tuple(root)) if tuple(root) in [tuple(c) for c in st.merge.coords] else 0
                    hub, usr = mr["hub_stamps"][m], mr["stamps"][m]
                    rng = lambda col, rows=sc: f"{min(b(v) for v in rows[:, col]):.1f} .. {max(b(v) for v in rows[:, col]):.1f}"
                    logger.info(
                        f"HY4_MAP {label} SELECT layer {state.key}, the root chip, us from P2's first instruction (negative: "
                        f"before it): SCAN ({len(sc)} cores) reader starts {rng(0)}, its last key block pushed {rng(1)}, "
                        f"writer starts {rng(2)}, a leaf's survivor sent {rng(4, sc[sc[:, 4] != 0]) if (sc[:, 4] != 0).any() else '-'}, "
                        f"the {len(rootc)} users' survivors at their root cores {rng(5, rootc)}, written to DRAM {rng(6, rootc)}; "
                        f"MERGE hub start {b(hub[0]):.1f}, round 0 ready raised / landed / decided "
                        f"{b(hub[1]):.1f} / {b(hub[2]):.1f} / {b(hub[3]):.1f}, round 1 {b(hub[4]):.1f} / {b(hub[5]):.1f} / "
                        f"{b(hub[6]):.1f}, hub end {b(hub[7]):.1f}; its user cores: start {rng(0, usr)}, survivor loaded "
                        f"{rng(1, usr)}, round 0 vector ready {rng(2, usr)}, round 1 {rng(3, usr)}, result {rng(5, usr)}; "
                        f"CUT ({len(cutc)} cores) start {rng(8, cutc)}, survivor and cut word read {rng(9, cutc)}, "
                        f"end {rng(10, cutc)}"
                    )
                spread = max(us(f0, v) for v in g1["f_prev"]) if k > 1 else 0.0
                r = by_key[state.key]
                logger.info(
                    f"HY4_MAP {label} BOUNDS layer {state.key} ({r['kind']}), the root's clock, us: "
                    + (
                        f"the MLP program before: F written on reduce core 0 -> on the last of the 8 {spread:.1f} -> "
                        f"P1's first instruction (site core 0) {us(f0, g1['site'][0]):.1f}; "
                        if k > 1
                        else "the first layer (IN before it); "
                    )
                    + f"P1: site start -> x staged, the broadcast's op ready {us(g1['site'][0], g1['site'][1]):.1f} "
                    f"-> x in the root's pre hub {us(g1['site'][0], g1['pre'][1]):.1f} -> Xa handed "
                    f"{us(g1['site'][0], g1['pre'][4]):.1f} -> Xa complete {us(g1['site'][0], g1['qry'][1]):.1f} -> "
                    f"X3 handed {us(g1['site'][0], g1['qry'][4]):.1f}; "
                    + (
                        ""
                        if g1["send"] is None
                        else "P1's root sender from the site's start: started "
                        f"{us(g1['site'][0], g1['send'][0]):.1f}, connections open {us(g1['site'][0], g1['send'][1]):.1f}, "
                        f"first op seen ready {us(g1['site'][0], g1['send'][2]):.1f}, last op sent "
                        f"{us(g1['site'][0], g1['send'][3]):.1f}, closed {us(g1['site'][0], g1['send'][4]):.1f}; "
                    )
                    + f""
                    + (
                        f"the MLP program before's F -> P2's first instruction (merge core (5, 0)) "
                        f"{us(g2['f_prev'][0], g2['site'][0]):.1f}, so P1's start -> P2's start "
                        f"{us(g2['f_prev'][0], g2['site'][0]) - us(f0, g1['site'][0]):.1f} and X3 handed on the root "
                        f"-> P2's start "
                        f"{us(g2['f_prev'][0], g2['site'][0]) - us(f0, g1['site'][0]) - us(g1['site'][0], g1['qry'][4]):.1f}"
                        f"{' (the scan, the merge and the cut in it)' if state.full else ''}; "
                        if k > 1
                        else ""
                    )
                    + f"P2's F written -> the MLP program's first instruction {r['gap1']:.1f}; the layer on the root's "
                    f"clock, F to F: "
                    + (
                        f"{us(g2['f_prev'][0], g2['site'][0]) + r['p2'] + r['gap1'] + r['mlp']:.1f} (the prefixes' "
                        f"difference {r['layer_us']:.1f})"
                        if k > 1
                        else "-"
                    )
                )
            status = model.status()
            assert not status, status
        # ---- the attention half's own stage table for the last prefix's set (its test's reader; its owner's lines)
        if rows:
            try:
                from types import SimpleNamespace

                from models.experimental.hy4_preview.fused.layer_attn.tests import test_p2 as TP2

                TP2.stage_times(SimpleNamespace(a=st._set_of(st.layers[max(PREFIXES) - 1])), f"step map layer {rows[-1]['layer']}")
            except Exception as e:  # (another piece's reader: its lines are a courtesy)
                logger.info(f"HY4_MAP {label}: the attention half's stage reader did not run: {type(e).__name__}: {e}")
    finally:
        model.close()
