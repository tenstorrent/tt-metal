# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The attention half's READ TIMELINE inside a decode pass of DecodeModel: per stage of P1 and P2, when its input
lands, when its DRAM reads are issued and when they are complete, when its compute starts and ends; on the median
chip and on the root, each on its own clock.

    HY4_MOCK=1 HY4_DM_LAYERS=6 HY4_DM_SPLIT=tp8g4 pytest <this file>
    HY4_DM_LAYERS=6 HY4_DM_SPLIT=tp8g4 HY4_SM_STAMP_LAST_GO=1 pytest <this file> -x

The model as fused/model/tests/test_step_map.py builds it (a timing build of both halves, 8 rows of different texts
fed HY4_MAP_FEED positions: every row above the top-k), then per layer of HY4_RT_LAYERS (default 2,3,5 at 6 layers:
two shared-indexer layers and a full-indexer one) two traces, IN | the layers before | P1 and the same through the
layer's P2, each run once; after each the stamp words of EVERY core of every chip are read (the attention transport's
words 8..11 and 15):
  P1   the pre and query hubs (start, input landed, units released, units done, handed to the sender), every
       projection unit (proj_reader.cpp / proj_writer.cpp HY4_RD_STAMP: stream's first read issued, stream complete,
       release seen, output handed), the append core, the root's site.
  P2   the reader cores (sm_reader.cpp / sm_mcast.cpp SM_STAMP_R: start, count row read, rows landed, first slab
       converted, K landed on the attention cores), the attention cores (start, the queries' go, pages assembled,
       final partial, K published), the merge cores, the post hub and the post units.
"stream complete after the release" > 0 means the unit was released before its weights were all in L1 (an upper
bound of what it waited for DRAM). Lines start with HY4_RT.
"""

import os
import statistics

import pytest
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.layer_attn import program as A
from models.experimental.hy4_preview.fused.model import decode_model as DM
from models.experimental.hy4_preview.fused.model.program import ROWS, Stack, is_mock
from models.experimental.hy4_preview.fused.model.tests import test_decode_model as TD
from models.experimental.hy4_preview.fused.model.tests.test_step_map import FEED, TimedStack, us

_default = "2,3,5" if TD.LAYERS == 6 else ",".join(str(k) for k in range(1, min(TD.LAYERS, 3)))
LAYERS = [int(v) for v in os.environ.get("HY4_RT_LAYERS", _default).split(",") if v]


def five(t, words, coord, core):
    row = t.core_words(words[coord], tuple(core))
    return [int(row[i]) for i in (8, 9, 10, 11, 15)]


def mx(values):
    values = list(values)
    return max(values) if values else None


def mn(values):
    values = list(values)
    return min(values) if values else None


def later(w):
    """The later of an attention core's pages (stamp 2) and its K (word 15; 0: no row on the chip)."""
    return w[2] if w[4] == 0 or us(w[4], w[2]) >= 0 else w[4]


def kind_of(name):
    return name.split(".")[-1].rstrip("0123456789")


class Table:
    """Rows of (stage, event) -> {chip: us}; printed as median / min / max over the other chips and the root's."""

    def __init__(self, label, root):
        self.label, self.root, self.rows = label, root, {}

    def add(self, name, chip, value):
        if value is not None:
            self.rows.setdefault(name, {})[chip] = value

    def log(self):
        for name, v in self.rows.items():
            others = [x for c, x in v.items() if c != self.root]
            line = f"HY4_RT {self.label}: {name}:"
            if others:
                line += (
                    f" chips median {statistics.median(others):.1f} min {min(others):.1f} max {max(others):.1f}"
                    f" ({len(others)})"
                )
            if self.root in v:
                line += f"; root {v[self.root]:.1f}"
            logger.info(line)


def units_rows(tab, a, words, chip, group, prog, t_ref, ref_name):
    """The units' stamps of one chip: per kind the slowest unit's (0 issue, 1 stream complete, 2 release, 3 handed)."""
    by_kind = {}
    for unit, core in zip(prog.units, prog.core_of):
        w = five(a.t, words, chip, (core.x, core.y))
        if w[2] == 0 or w[3] == 0:
            continue
        by_kind.setdefault(kind_of(unit.name), []).append(w)
    for kind, ws in by_kind.items():
        n = f"{group} units '{kind}' ({len(ws)})"
        tab.add(
            f"{n}: stream's first read issued, us after {ref_name} (earliest)", chip, mn(us(t_ref, w[0]) for w in ws)
        )
        tab.add(f"{n}: stream complete, us after {ref_name} (latest)", chip, mx(us(t_ref, w[1]) for w in ws))
        tab.add(f"{n}: stream's first read to complete (longest)", chip, mx(us(w[0], w[1]) for w in ws))
        tab.add(f"{n}: release seen, us after {ref_name} (latest)", chip, mx(us(t_ref, w[2]) for w in ws))
        tab.add(
            f"{n}: STREAM COMPLETE AFTER THE RELEASE (largest; < 0: before it)", chip, mx(us(w[2], w[1]) for w in ws)
        )
        tab.add(f"{n}: release to output handed (longest)", chip, mx(us(w[2], w[3]) for w in ws))


def p1_rows(label, a, words, root, site_core):
    tab = Table(label + " P1", root)
    for c in a.topo.chips:
        ph, qh = five(a.t, words, c, A.PRE_HUB), five(a.t, words, c, A.QUERY_HUB)
        x = ph[1]
        tab.add("pre hub: its start to x landed (how long the streams had)", c, us(ph[0], x))
        tab.add("pre hub: x landed to units released", c, us(x, ph[2]))
        tab.add("pre hub: x landed to units done", c, us(x, ph[3]))
        tab.add("pre hub: x landed to Xa handed", c, us(x, ph[4]))
        units_rows(tab, a, words, c, "pre", a.pre, x, "x landed")
        tab.add("query hub: x landed to Xa complete (its input landed)", c, us(x, qh[1]))
        tab.add("query hub: Xa complete to units released (lane sum)", c, us(qh[1], qh[2]))
        tab.add("query hub: Xa complete to units done", c, us(qh[1], qh[3]))
        tab.add("query hub: Xa complete to X3 handed", c, us(qh[1], qh[4]))
        tab.add("query hub: x landed to X3 handed", c, us(x, qh[4]))
        units_rows(tab, a, words, c, "query", a.query, qh[1], "Xa complete")
        if a.append is not None:
            ap = five(a.t, words, c, A.APPEND)
            if ap[1] != 0:
                tab.add("append core: start to its weight reads landed", c, us(ap[0], ap[1]))
                tab.add("append core: weight reads landed, us after x landed (< 0: before)", c, us(x, ap[1]))
                tab.add("append core: pool tiles landed (its input), us after x landed", c, us(x, ap[2]))
                tab.add("append core: pool tiles landed to rows written to DRAM", c, us(ap[2], ap[4]))
                tab.add("append core: rows written, us after X3 handed (> 0: P1's tail)", c, us(qh[4], ap[4]))
        if a.full:
            ky = five(a.t, words, c, A.KEY)
            if ky[0] != 0:
                for i, n in ((1, "stamp 1"), (2, "stamp 2"), (3, "stamp 3"), (4, "key blocks written")):
                    tab.add(f"key core: {n}, us after x landed", c, us(x, ky[i]))
            for j, core in enumerate(A.IDX_CORES[:2]):
                ix = five(a.t, words, c, core)
                if ix[0] != 0:
                    for i in (0, 1, 2, 3, 4):
                        tab.add(f"idx core {j}: stamp {i}, us after x landed", c, us(x, ix[i]))
    site = five(a.t, words, root, site_core)
    ph = five(a.t, words, root, A.PRE_HUB)
    tab.add("site: its start to x staged, the broadcast's op ready", root, us(site[0], site[1]))
    tab.add("site: x staged to x landed in the root's own pre hub", root, us(site[1], ph[1]))
    tab.log()


def p2_rows(label, a, words, root):
    tab = Table(label + " P2", root)
    for c in a.topo.chips:
        hub = five(a.t, words, c, A.POST_HUB)
        t0 = hub[0]
        rd = [five(a.t, words, c, core) for blk in a.sm.blocks for core in blk.readers]
        rd = [w for w in rd if w[1] != 0 and w[2] != 0]
        if rd:
            tab.add(
                "reader cores: kernel start, us after the post hub's start (latest)", c, mx(us(t0, w[0]) for w in rd)
            )
            tab.add(
                "reader cores: count row read (rows' addresses known on the core), us after start (latest)",
                c,
                mx(us(w[0], w[1]) for w in rd),
            )
            tab.add("reader cores: rows landed from DRAM, us after start (latest)", c, mx(us(w[0], w[2]) for w in rd))
            tab.add("reader cores: count row read to rows landed (longest)", c, mx(us(w[1], w[2]) for w in rd))
            cv = [w for w in rd if w[3] != 0 and w[4] != 0]
            if cv:
                tab.add(
                    "reader cores: first slab converted, us after start (latest)", c, mx(us(w[0], w[3]) for w in cv)
                )
                tab.add(
                    "reader cores: K landed on the attention cores, us after start (latest)",
                    c,
                    mx(us(w[0], w[4]) for w in cv),
                )
        at = [five(a.t, words, c, core) for blk in a.sm.blocks for core in blk.attention]
        at = [w for w in at if w[3] != 0]
        if at:
            tab.add(
                "attention cores: K published, us after start (latest)", c, mx(us(w[0], w[4]) for w in at if w[4] != 0)
            )
            tab.add(
                "attention cores: the queries' go (stamp 1), us after start (latest)", c, mx(us(w[0], w[1]) for w in at)
            )
            tab.add(
                "attention cores: query pages assembled, us after start (latest)", c, mx(us(w[0], w[2]) for w in at)
            )
            tab.add("attention cores: go to pages assembled (longest)", c, mx(us(w[1], w[2]) for w in at))
            tab.add(
                "attention cores: K PUBLISHED AFTER THE PAGES (largest; < 0: the rows were there first)",
                c,
                mx(us(w[2], w[4]) for w in at if w[4] != 0),
            )
            tab.add(
                "attention cores: later of pages and K to the final partial (longest)",
                c,
                mx(us(later(w), w[3]) for w in at),
            )
            tab.add("attention cores: final partial, us after start (latest)", c, mx(us(w[0], w[3]) for w in at))
        mg = [five(a.t, words, c, m) for m in A.MERGE]
        tab.add(
            "merge cores: local partial in, us after the post hub's start (latest)", c, mx(us(t0, m[1]) for m in mg)
        )
        tab.add("merge cores: column partials merged in", c, mx(us(t0, m[2]) for m in mg))
        tab.add("merge cores: row partials merged in", c, mx(us(t0, m[3]) for m in mg))
        tab.add("merge cores: ctx written", c, mx(us(t0, m[4]) for m in mg))
        tab.add("post hub: ctx complete (its input landed), us after its start", c, us(t0, hub[1]))
        tab.add("post hub: ctx complete to units released", c, us(hub[1], hub[2]))
        tab.add("post hub: ctx complete to units done", c, us(hub[1], hub[3]))
        tab.add("post hub: ctx complete to partial handed", c, us(hub[1], hub[4]))
        units_rows(tab, a, words, c, "post", a.post, hub[1], "ctx complete")
    tab.log()
    from models.experimental.hy4_preview.fused.layer_attn.tests.test_p2 import reader_slab_times

    reader_slab_times(a, f"HY4_RT {label} P2")
    tab = Table(label + " P2", root)
    red = five(a.t, words, root, a.t.reduce_cores(root)[0])
    tab.add("reduce core: its start to stage 1 landed", root, us(red[0], red[1]))
    tab.add("reduce core: its start to stage 2 landed", root, us(red[0], red[2]))
    tab.add("reduce core: its start to F written", root, us(red[0], red[3]))
    tab.log()


def boundary_rows(label, a, st, words1, mlp1, words2, mlp2, root):
    """P1's end and P2's start on each chip's own clock. The two traces are the same programs up to P1, and the MLP
    program of the layer before leaves its hub's "partial handed on" stamp in the MLP transport's words, which
    neither P1 nor P2 touches: an event of the trace that ends with P1 and one of the trace through P2 are each
    taken against that stamp of their own run (two runs: about a microsecond of jitter between them)."""
    tab = Table(label + " P1 -> P2", root)
    hub = tuple(st.hub)
    for c in a.topo.chips:
        ref1 = five(st.mt, mlp1, c, hub)[4]
        ref2 = five(st.mt, mlp2, c, hub)[4]
        ph, qh = five(a.t, words1, c, A.PRE_HUB), five(a.t, words1, c, A.QUERY_HUB)
        p2 = five(a.t, words2, c, A.POST_HUB)[0]
        at = [five(a.t, words2, c, core) for blk in a.sm.blocks for core in blk.attention]
        at = [w for w in at if w[3] != 0]
        t_p2 = us(ref2, p2)
        tab.add("the MLP program before: its hub's partial handed on to P1's start (pre hub)", c, us(ref1, ph[0]))
        tab.add("P1's start (pre hub) to P2's start (post hub)", c, t_p2 - us(ref1, ph[0]))
        tab.add("x landed to P2's start", c, t_p2 - us(ref1, ph[1]))
        tab.add(
            "X3 HANDED TO THE SENDER to P2's start (the sender's service and close, the append, the launch)",
            c,
            t_p2 - us(ref1, qh[4]),
        )
        if a.append is not None:
            ap = five(a.t, words1, c, A.APPEND)
            if ap[4] != 0:
                tab.add(
                    "the append's rows written to P2's start (near 0: the append is P1's last kernel)",
                    c,
                    t_p2 - us(ref1, ap[4]),
                )
        if at:
            tab.add(
                "X3 handed to the sender (this chip) to the last source's go on its attention cores",
                c,
                mx(us(ref2, w[1]) for w in at) - us(ref1, qh[4]),
            )
            tab.add(
                "X3 handed to the sender (this chip) to its final partial (latest core)",
                c,
                mx(us(ref2, w[3]) for w in at) - us(ref1, qh[4]),
            )
    tab.log()


# HY4_RT_VARIANTS: the builds measured one after the other in ONE job, ';' between them, each a ',' list of
# environment assignments on top of the job's own ("base": none). Each is a model of its own (opened, fed, measured,
# closed); its step's trace alone (20 replays, three times) is reported next to its tables, so that two variants are
# a like-for-like pair of one sitting. Example: "base;HY4_ATTN_APPEND_KEEP=0".
STAGGER = int(os.environ.get("HY4_RT_STAGGER", "0"))
VARIANTS = [v for v in os.environ.get("HY4_RT_VARIANTS", "base").split(";") if v]


@pytest.mark.timeout(0)
@pytest.mark.parametrize("variant", VARIANTS)
def test_read_timeline(monkeypatch, variant):
    for item in [] if variant == "base" else variant.split(","):
        name, value = item.split("=", 1)
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(DM, "Stack", TimedStack)
    monkeypatch.setenv("HY4_DM_FEED", "0")  # (the pass's inputs written by the host, as test_step_map.py)
    from models.experimental.hy4_preview.fused.model.tests.test_launch_ring import ring_extra

    extra = ring_extra(monkeypatch)
    text = [int(t) for t in TD.golden_of(3000)["input_ids"]]
    feed = FEED if not is_mock() else 2
    feeds = [text[37 * r :] for r in range(ROWS)]
    label = f"read timeline [{TD.LAYERS} layers, {feed} positions fed{f' + {STAGGER} a row' if STAGGER else ''}{f', ring + {extra} B' if extra else ''}] <{variant}>"
    model = DM.DecodeModel.open(layers=TD.LAYERS, max_positions=16_384, check_every=0, mlp_split=TD.SPLIT)
    st, mesh = model.st, model.mesh
    try:
        tok = lambda r, s: feeds[r][s % len(feeds[r])]  # (the text repeats past its end: only its length matters)
        for s in range(feed):
            model.step([tok(r, s) for r in range(ROWS)], [s] * ROWS)
        # HY4_RT_STAGGER=n: row r is fed n * r positions more than row 0 (the rows below it idle meanwhile), so the
        # measured pass has its 8 rows at 8 different positions: with n = 128 on 8 different owner chips, as 8
        # conversations of different lengths have them (with every row at ONE position one chip owns all 8 new rows)
        at = [feed] * ROWS
        for r in range(1, ROWS if not is_mock() else 1):
            for _ in range(STAGGER):
                model.step([tok(q, at[q]) if q >= r else None for q in range(ROWS)], list(at))
                at = [p + 1 if q >= r else p for q, p in enumerate(at)]
        if is_mock():
            logger.info(f"HY4_RT {label}: the timing build compiled and stepped on the mock")
            return
        status = model.status()
        logger.info(f"HY4_RT {label}: fed; status {status or 'at rest'}")
        assert not status, status
        root = st.topo.root
        model._inputs([tok(r, at[r]) for r in range(ROWS)], list(at))
        from models.experimental.hy4_preview.fused.model.tests.test_step_map import replays

        total = replays(mesh, model.trace_id)
        # the rows a token row has on each chip (the count row of the shared set's selection table)
        logger.info(
            f"HY4_RT {label}: THE STEP's trace alone (20 replays behind one synchronize, three times), ms: "
            f"{[round(v, 3) for v in total]}; status {model.status() or 'at rest'}"
        )
        by_layer = {}
        for name, io, desc in model.programs:
            by_layer.setdefault(int(name.split("[")[1][:-1]), []).append((name, io, desc))
        order = [state.key for state in st.layers]
        site_core = (st.site.cores[0].x, st.site.cores[0].y)

        def run(programs):
            trace = ttnn.begin_trace_capture(mesh, cq_id=0)
            model.ein.launch(model.ids_in)
            Stack.launch(programs)
            ttnn.end_trace_capture(mesh, trace, cq_id=0)
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
            ttnn.synchronize_device(mesh)
            ttnn.release_trace(mesh, trace)

        for k in LAYERS:
            state = st.layers[k]
            a = st._set_of(state)
            before = [p for n in order[:k] for p in by_layer[n]]
            mine = by_layer[state.key]
            lab = f"{label} layer {state.key} ({'full' if state.full else 'shared'}-indexer)"
            # (through P2 first; the trace that ends with P1 last: its X3 arrivals are taken by nobody, so the
            # attention set's words are zeroed behind it, as test_step_map.py does)
            run(before + mine[: len(mine) - 1])
            words2, mlp2 = a.t.read_words(), st.mt.read_words()
            p2_rows(lab, a, words2, root)
            status = model.status()
            assert not status, status
            run(before + mine[:1])
            words, mlp1 = a.t.read_words(), st.mt.read_words()
            a.reset_words()
            p1_rows(lab, a, words, root, site_core)
            if k >= 1:
                boundary_rows(lab, a, st, words, mlp1, words2, mlp2, root)
        status = model.status()
        assert not status, status
    finally:
        model.close()
