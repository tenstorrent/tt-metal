# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""PK.2 (OWNER 2026-12-03, investigation, no model change): how much of a packed chunk's per-segment owned history /
key sends is EXPOSED at short histories, by device-clock stamps (GZ.1 / GE.1's method), per packing.

One load (the serving runtime's slots, as test_packed_walls' ladder; layers 0-20 under DECODER_SKIP=decode, PL.3's
packed switches). For each PK2_POS history (51,200 / 131,072 / 262,144: below GATHER_ENGINE_MIN_HIST, so GH.1's plan:
gather_hide.Split regions on the gather column), each PK2_KINDS kind (steady: write_start = start; resumed: start +
128) and each PK2_CASES case (ladder_common.CASES: 1x8k, 2x4k, 4x2k, 4x1792s, 8x1k):
- walls: PK2_WALLS timed chunks after warm-up (the real previous chunk untimed before each), median; host enqueue ms;
- stamps: PK2_STAMPED runs with gather_hide's device-clock stamps (history_gather.TRACE on). Per region: the compute
  launch stalls before each further gather (charged to the gather BEFORE it: its launch waits for that one on the
  gather column) and the last gather's end past the compute's end (charged to the last gather), on the run's worst
  chip; each gather named by the sends it enqueued (owned_range -> hist:<source>, owned_tails_send -> tail:<source>,
  Keys._send -> keys:<source>, _owned_one -> one:<source>; matched by device-operation ids). Serial sends (outside a
  region: Hide.flush, Keys.finish, Hide.before_keys) stamped around, every ms exposed, with the sends inside named.
  The region switch: a stamp before load_sub_device_manager and after clear_loaded_sub_device_manager (the join): the
  device time a region adds outside its own start..max(compute end, gather end) span (load + clear);
- rt profile (K-83: a diagnostic; sends under sub-devices mis-book): PK2_RUNS runs with every call
  (test_pk1_single_vs_packed._digest), per-op sums on the slowest chip;
- optional sides (PK2_SIDES "name:KEY=v&KEY=v@case/case"): walls + rt profile only (e.g. PACKED_GATHER_HIDE=off:
  every send serial, i.e. its full cost on the critical path).
Writes PK2_OUT (json, default /scratch/$USER/pk2/exposure.json); the analysis is offline (results/PK2_report.md).

    BRINGUP_CHUNK=8192 <PL.3's packed switches> PK2_POS=51200,131072,262144 \\
        scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_pk2_send_exposure.py
"""

from __future__ import annotations

import contextlib
import importlib
import json
import os
import statistics
import time
from collections import defaultdict

import pytest

from models.demos.common.bringup.core import metrics
from models.demos.common.bringup.testing import batch, profiler
from models.demos.common.bringup.testing.harness import spec
from models.demos.common.bringup.testing.profile import PositionGolden, cache_entries, warm_up
from models.demos.deepseek_v41_flash_d_p.tests.packed import packed_common as _pc

_pc = importlib.reload(_pc)
CHUNK, packed = _pc.CHUNK, _pc.packed

S = spec()
BATCH_SHARED = True
BATCH_ITEM_VARS = (
    "PK2_POS",
    "PK2_CASES",
    "PK2_KINDS",
    "PK2_WALLS",
    "PK2_STAMPED",
    "PK2_RUNS",
    "PK2_OUT",
    "PK2_SIDES",
)
BATCH_POS_VARS = ("PK2_POS",)
BATCH_LAYERS = "executed"
SHIFT = 4096
REPLAY = 128


def _env_list(name, default):
    v = os.environ.get(name, "").strip()
    return [x.strip() for x in v.split(",") if x.strip()] if v else default


def _sides() -> list:
    out = []
    for part in _env_list("PK2_SIDES", []):
        name, _, rest = part.partition(":")
        kvs, _, cs = rest.partition("@")
        sw = [tuple(x.split("=", 1)) for x in kvs.split("&") if x]
        out.append((name, sw, set(cs.split("/")) if cs else None))
    return out


def _opid() -> int:
    import ttnn

    return int(ttnn._ttnn.get_device_operation_id())


class Probe:
    """The wrappers (installed once; active while ``on``): named sends, serial stamps, region keys and switch stamps."""

    def __init__(self, monkeypatch):
        from models.demos.deepseek_v41_flash_d_p.tt import gather_hide, history_gather, owned_keys

        self.on = False
        self.sends = []  # (name, rows, op id before, op id after)
        self.serial = []  # (name, slot before, slot after, op id before, op id after)
        self.keys = []  # region key a region (launch order)
        self.outer = []  # (slot before load, slot after clear) a stamped region (aligned with gather_hide.LOG)
        self.inner = []  # (serial window index, slot before the send, slot after it): sends inside a serial window
        self.in_serial = None  # (the open serial window's stamps, or None)
        me = self
        cur = {"k": None}

        def stamps(mesh):
            return gather_hide.stamps(mesh) if (me.on and history_gather.TRACE is not None) else None

        def wrap_send(mod, name, kind, src, rows):
            orig = getattr(mod, name)

            def fn(*a, **k):
                if not me.on:
                    return orig(*a, **k)
                a0 = _opid()
                try:
                    return orig(*a, **k)
                finally:
                    try:
                        me.sends.append((f"{kind}:{src(*a)}", rows(*a), a0, _opid()))
                    except Exception as e:  # noqa: BLE001 (a probe never breaks the chunk)
                        me.sends.append((f"{kind}:?", 0, a0, _opid(), str(e)))

            monkeypatch.setattr(mod, name, fn)

        def hist_rows(plan, a=0, b=None, sub=None):
            b = plan.h if b is None else b
            return sum(max(0, min(b, h) - min(a, h)) for _, _, h, _ in plan.entries) * int(plan.owners)

        def tail_rows(plan, sub=None):
            group, buf, ents = plan
            return sum(lr - h for _, _, h, lr, _ in ents) * int(group.owners)

        wrap_send(history_gather, "owned_range", "hist", lambda plan, *a, **k: plan.group.s, hist_rows)
        wrap_send(history_gather, "owned_tails_send", "tail", lambda plan, *a, **k: plan[0].s, tail_rows)
        wrap_send(history_gather, "_owned_one", "one", lambda ckv, *a, **k: ckv.history_key, lambda *a, **k: 0)
        o_ksend = owned_keys.Keys._send

        def ksend(self_, s, ents, ranges):
            if not me.on:
                return o_ksend(self_, s, ents, ranges)
            a0 = _opid()
            st = stamps(self_.mesh) if me.in_serial is not None else None
            t0 = st("compute") if st is not None else None
            try:
                return o_ksend(self_, s, ents, ranges)
            finally:
                me.sends.append((f"keys:{s}", sum(b - a for a, b in ranges), a0, _opid()))
                if st is not None:
                    me.inner.append((len(me.serial), t0, st("compute")))

        monkeypatch.setattr(owned_keys.Keys, "_send", ksend)

        def wrap_serial(cls, name):
            orig = getattr(cls, name)

            def fn(self_, s, *a, **k):
                st = stamps(self_.mesh)
                t0, a0 = (st("compute"), _opid()) if st is not None else (None, None)
                me.in_serial = st
                try:
                    return orig(self_, s, *a, **k)
                finally:
                    me.in_serial = None
                    if st is not None:
                        me.serial.append((f"{name}:{s}", t0, st("compute"), a0, _opid()))

            monkeypatch.setattr(cls, name, fn)

        wrap_serial(gather_hide.Hide, "flush")
        wrap_serial(gather_hide.Hide, "before_keys")
        wrap_serial(owned_keys.Keys, "finish")

        o_att, o_tails, o_topk = gather_hide.Hide.attention, gather_hide.Hide.tails, gather_hide.Hide.topk

        def attention(self_, i, steps, key=None):
            cur["k"] = ("attn", i) if key is None else key
            return o_att(self_, i, steps, key=key)

        def tails(self_, block, steps):
            cur["k"] = ("tails", block.layer)
            return o_tails(self_, block, steps)

        def topk(self_, i, steps):
            cur["k"] = ("topk", i)
            return o_topk(self_, i, steps)

        monkeypatch.setattr(gather_hide.Hide, "attention", attention)
        monkeypatch.setattr(gather_hide.Hide, "tails", tails)
        monkeypatch.setattr(gather_hide.Hide, "topk", topk)
        o_region = gather_hide.Split.region

        def region(self_, gathers, steps, section, **kw):
            st = stamps(self_.mesh)
            if st is None:
                return o_region(self_, gathers, steps, section, **kw)
            n0 = len(gather_hide.LOG)
            me.keys.append(str(cur["k"]))
            t0 = st("compute")
            out = o_region(self_, gathers, steps, section, **kw)
            t1 = st("compute")
            if len(gather_hide.LOG) == n0 + 1:
                me.outer.append((t0, t1))
            else:  # (no region log: keep the alignment honest)
                me.outer.append(None)
            return out

        monkeypatch.setattr(gather_hide.Split, "region", region)

    def clear(self):
        self.sends.clear()
        self.serial.clear()
        self.keys.clear()
        self.outer.clear()
        self.inner.clear()
        self.in_serial = None


def _name_of(sends: list, a: int, b: int) -> str:
    names = [s[0] for s in sends if a <= s[2] < b or (s[2] == a == b)]
    return "+".join(names) if names else "?"


def _analyse(
    log: list, outer: list, keys: list, sends: list, serial: list, clocks: list, ghz: float, inner: list = ()
) -> dict:
    """One stamped run -> exposure per (region, gather name), serial per name, switch overhead; worst chip."""
    ms = lambda t, a, b: max(0, int(t[b]) - int(t[a])) / ghz / 1e6  # noqa: E731
    nch = len(clocks)
    regions = []
    for r_i, reg in enumerate(log):
        start = next(v for k, _, v in reg if k == "start")
        endc = next(v for k, _, v in reg if k == "end_compute")
        endg = next(v for k, _, v in reg if k == "end_gather")
        gnames, blame = [], defaultdict(lambda: [0.0] * nch)
        before = None
        for k, lane, v in reg:
            if k == "before":
                before = v
            elif k == "after":
                # (the 'ids' of the gather launched between before / after are logged already: the stall is the
                # launch waiting for the gather BEFORE it on the gather column)
                who = gnames[-2] if len(gnames) >= 2 else "launch(first)"
                for c, t in enumerate(clocks):
                    blame[f"stall<-{who}"][c] += ms(t, before, v)
            elif k == "ids":
                gnames.append(_name_of(sends, v[0], v[1]))
        last = gnames[-1] if gnames else "?"
        for c, t in enumerate(clocks):
            blame[f"past<-{last}"][c] += ms(t, endc, endg)
        o = outer[r_i] if r_i < len(outer) else None
        sw = [0.0] * nch
        if o is not None:
            for c, t in enumerate(clocks):
                inner_end = max(int(t[endc]), int(t[endg]))
                load = max(0, int(t[start]) - int(t[o[0]])) / ghz / 1e6
                clr = max(0, int(t[o[1]]) - inner_end) / ghz / 1e6
                sw[c] = load + clr
        regions.append(
            dict(
                key=keys[r_i] if r_i < len(keys) else "?",
                gathers=gnames,
                blame={k: v for k, v in blame.items()},
                compute=[ms(t, start, endc) for t in clocks],
                gcol=[ms(t, start, endg) for t in clocks],
                switch=sw,
            )
        )
    ser = []
    for i_s, (name, a, b, oa, ob) in enumerate(serial):
        mine = [(x, y) for j, x, y in inner if j == i_s]
        # (inside the window: the time before its first send starts, the sends' own spans)
        pre = [ms(t, a, mine[0][0]) for t in clocks] if mine else None
        snd = [sum(ms(t, x, y) for x, y in mine) for t in clocks] if mine else None
        ser.append(dict(name=name, sends=_name_of(sends, oa, ob), ms=[ms(t, a, b) for t in clocks], pre=pre, snd=snd))
    per_chip = []
    for c in range(nch):
        exp = sum(sum(v[c] for v in r["blame"].values()) for r in regions)
        per_chip.append(exp + sum(s["ms"][c] for s in ser))
    w = max(range(nch), key=lambda c: per_chip[c]) if nch else 0
    by_send, by_region = defaultdict(float), []
    for r in regions:
        tot = sum(v[w] for v in r["blame"].values())
        by_region.append(
            (
                r["key"],
                r["gathers"],
                round(tot, 4),
                round(r["compute"][w], 4),
                round(r["gcol"][w], 4),
                round(r["switch"][w], 4),
                {k: round(v[w], 4) for k, v in r["blame"].items() if v[w] > 0},
                # (chip skew: the region's exposure on the least / median chip)
                round(min(sum(v[c] for v in r["blame"].values()) for c in range(nch)), 4),
                round(statistics.median(sum(v[c] for v in r["blame"].values()) for c in range(nch)), 4),
            )
        )
        for k, v in r["blame"].items():
            nm = k.split("<-", 1)[1]
            by_send[nm] += v[w]
    for s in ser:
        by_send[f"serial[{s['name']}]:{s['sends']}"] += s["ms"][w]
    return dict(
        worst=w,
        exposed=per_chip[w] if nch else 0.0,
        regions_exposed=sum(x[2] for x in by_region),
        serial=sum(s["ms"][w] for s in ser),
        switch=sum(x[5] for x in by_region),
        compute=sum(x[3] for x in by_region),
        n_regions=len(regions),
        by_region=by_region,
        by_send={k: round(v, 4) for k, v in by_send.items()},
        serial_list=[
            (
                s["name"],
                s["sends"],
                round(s["ms"][w], 4),
                None if s["pre"] is None else round(s["pre"][w], 4),
                None if s["snd"] is None else round(s["snd"][w], 4),
                None if s["snd"] is None else round(min(s["snd"]), 4),  # (the send's span: least chip)
                None if s["snd"] is None else round(statistics.median(s["snd"]), 4),  # (median chip)
                None if s["pre"] is None else int(min(range(nch), key=lambda c: s["snd"][c])),  # (that chip)
            )
            for s in ser
        ],
        sends=[(s[0], s[1]) for s in sends],
        exposed_chips=[round(x, 4) for x in per_chip],
    )


class Cell:
    def __init__(self, runtime, kv, mesh, layers, case, lens, h, text, resumed):
        from models.demos.deepseek_v41_flash_d_p.tt.packed import ChunkDescriptor, GluedChunk

        self.runtime, self.mesh, self.layers, self.h, self.text = runtime, mesh, layers, h, text
        self.case, self.lens, self.resumed = case, lens, resumed
        self.make = (
            (lambda segs: ChunkDescriptor.packed(CHUNK, segs))
            if case == "4x2k"
            else (lambda segs: GluedChunk(CHUNK, tuple(segs)))
        )
        self.states = [runtime.state(kv, k) for k in range(len(lens))]
        self.it = 0
        self.ghz = None


def _run(cell, prev: bool, mode: str = "wall", probe: Probe | None = None) -> dict:
    """One chunk. mode wall | stamps | prof."""
    import ttnn
    from models.demos.deepseek_v41_flash_d_p.tt import gather_hide, history_gather
    from models.demos.deepseek_v41_flash_d_p.tt import packed_device as PD
    from models.demos.deepseek_v41_flash_d_p.tt.packed import Segment

    model, lens, n = cell.runtime.model, cell.lens, len(cell.lens)
    order = [(k + cell.it) % n for k in range(n)]
    segs, ids, sts = [], [], []
    for k in order:
        s = cell.h - (lens[k] if prev else 0)
        w = s + REPLAY if (cell.resumed and not prev) else None
        segs.append(Segment(k, s, s + lens[k], w))
        ids.append(cell.text[k * SHIFT + s : k * SHIFT + s + lens[k]].long())
        sts.append(cell.states[k])
    desc = cell.make(segs)
    inp = PD.make_input(cell.mesh, desc, ids)
    model.sync()
    st = None
    if mode == "stamps":
        st = gather_hide.stamps(cell.mesh)
        if cell.ghz is None:
            from models.demos.deepseek_v41_flash_d_p.tests.packed.test_packed_walls import _ghz

            gather_hide.warm_stamps(cell.mesh)
            cell.ghz = _ghz(cell.mesh, st)
        gather_hide.LOG.clear()
        history_gather.TRACE = []
        probe.clear()
        probe.on = True
    if mode == "prof":
        profiler.enable(cell.mesh, rt=True, calls=True)
        profiler.set_layer(None)
        profiler.signpost("chunk_input")
    out = {}
    t0 = time.time()
    try:
        nat = PD.ids_from_input(cell.mesh, inp, desc)
        PD.run_chunk(model, desc, nat, sts, cell.layers, last=False, inp=inp)
        out["host"] = (time.time() - t0) * 1e3
        model.sync()
        out["wall"] = (time.time() - t0) * 1e3
        if mode == "stamps":
            probe.on = False
            clocks = st.read()
            out.update(
                _analyse(
                    list(gather_hide.LOG),
                    list(probe.outer),
                    list(probe.keys),
                    list(probe.sends),
                    list(probe.serial),
                    clocks,
                    cell.ghz,
                    list(probe.inner),
                )
            )
        if mode == "prof":
            from models.demos.deepseek_v41_flash_d_p.tests.perf.test_pk1_single_vs_packed import _digest

            profiler.signpost("end")
            profiler.finish_rt()
            d = _digest(profiler.result(), keep_calls=False)
            ops = defaultdict(lambda: [0, 0.0])
            for k, v in d["agg"].items():
                op = k.split("|")[1]
                ops[op][0] += v[0]
                ops[op][1] += v[1]
            out.update(device=d["device_ms"], ops={k: (v[0], round(v[1], 4)) for k, v in ops.items()})
            out["sections"] = d["sections"]
            out["ncalls"] = d["ncalls"]
    finally:
        if mode == "stamps":
            probe.on = False
            history_gather.TRACE = None
        if mode == "prof":
            profiler.disable()
        ttnn.deallocate(inp)
    if not prev:
        cell.it += 1
    return out


def _med(xs):
    return statistics.median(xs) if xs else 0.0


def _measure(cell, mesh, probe, walls_n: int, n_st: int, n_prof: int, stamps: bool = True) -> dict:
    def one():
        _run(cell, True)
        return round(_run(cell, False)["wall"], 1)

    wu = warm_up(mesh, one)
    if stamps:
        _run(cell, True)
        _run(cell, False, "stamps", probe)  # (the stamps' programs once)
    e0 = cache_entries(mesh)
    res = {"warm": wu.get("warm"), "walls": [], "host": [], "stamped": [], "prof": []}
    for _ in range(walls_n):
        _run(cell, True)
        r = _run(cell, False)
        res["walls"].append(round(r["wall"], 2))
        res["host"].append(round(r["host"], 2))
    for _ in range(n_st if stamps else 0):
        _run(cell, True)
        res["stamped"].append(_run(cell, False, "stamps", probe))
    e1 = cache_entries(mesh)
    for _ in range(n_prof):
        _run(cell, True)
        res["prof"].append(_run(cell, False, "prof"))
    res["builds"] = -1 if e0 is None or e1 is None else e1 - e0
    stp = res["stamped"]
    send_keys = sorted({k for x in stp for k in x["by_send"]})
    res["summary"] = dict(
        wall=_med(res["walls"]),
        host=_med(res["host"]),
        exposed=_med([x["exposed"] for x in stp]),
        regions_exposed=_med([x["regions_exposed"] for x in stp]),
        serial=_med([x["serial"] for x in stp]),
        switch=_med([x["switch"] for x in stp]),
        compute=_med([x["compute"] for x in stp]),
        n_regions=_med([x["n_regions"] for x in stp]),
        by_send={k: round(_med([x["by_send"].get(k, 0.0) for x in stp]), 4) for k in send_keys},
        device=_med([x["device"] for x in res["prof"]]),
        ncalls=_med([x["ncalls"] for x in res["prof"]]),
    )
    return res


@pytest.mark.timeout(4 * 3600)
def test_pk2_send_exposure(mesh_device, monkeypatch):
    if mesh_device is None:
        pytest.skip("device test")
    from models.demos.deepseek_v41_flash_d_p.tests import test_skip_positions as SP
    from models.demos.deepseek_v41_flash_d_p.tests.packed import ladder_common as L
    from models.demos.deepseek_v41_flash_d_p.tests.packed import test_packed_walls as W
    from models.demos.deepseek_v41_flash_d_p.tests.perf import test_section_jitter as SJ

    L = importlib.reload(L)
    assert int(S.data["target"]["chunk"]) == CHUNK, "run with BRINGUP_CHUNK=8192"
    layers = batch.run_layers(S, list(S.layers()), last_chunk=False)
    cases = _env_list("PK2_CASES", ["1x8k", "2x4k", "4x2k", "4x1792s", "8x1k"])
    kinds = _env_list("PK2_KINDS", ["steady", "resumed"])
    pos = [int(x) for x in _env_list("PK2_POS", ["51200", "131072", "262144"])]
    walls_n = int(os.environ.get("PK2_WALLS", "8"))
    n_st = int(os.environ.get("PK2_STAMPED", "8"))
    n_prof = int(os.environ.get("PK2_RUNS", "2"))
    deploy = int(S.get("deploy.seq") or S.get("target.seq"))
    want = max(W._cap(deploy), int(S.data["target"]["seq"]))
    monkeypatch.setitem(S.data["target"], "seq", want)
    nmax = max(len(L.CASES[c]) for c in cases)
    monkeypatch.setenv("WALLS_FRESH_SLOTS", str(nmax))
    runtime, adapter, hf, params = SP._runtime(mesh_device, layers, CHUNK, want)
    model = runtime.model
    loaded = model.skip_mode
    if loaded != "decode":
        model.use_decoder_skip("decode")
    text = PositionGolden(S, (nmax - 1) * SHIFT + max(pos) + 2048 + CHUNK, CHUNK).tokens()
    probe = Probe(monkeypatch)
    kv = adapter.allocate_kv_cache(mesh_device=mesh_device, hf_config=hf, params=params)
    out = os.environ.get("PK2_OUT", "").strip() or f"/scratch/{os.environ.get('USER', 'x')}/pk2/exposure.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    report = {
        "meta": {
            "layers": list(layers),
            "chunk": CHUNK,
            "walls": walls_n,
            "stamped": n_st,
            "runs": n_prof,
            "blame": "previous",  # (a stall charged to the gather before the launched one)
        }
    }

    def dump():
        with open(out, "w") as f:
            json.dump(report, f, default=str)

    t_all = time.time()
    try:
        for h in pos:
            for case in cases:
                for kind in kinds:
                    cell = Cell(runtime, kv, mesh_device, layers, case, L.CASES[case], h, text, kind == "resumed")
                    with packed("on"), _pc.switch("PACKED_GLUED", "on"):
                        res = _measure(cell, mesh_device, probe, walls_n, n_st, n_prof)
                        key = f"{case}|{kind}|{h}"
                        report[key] = res
                        sm = res["summary"]
                        print(
                            f"PK2 {key}: wall {sm['wall']:.1f} host {sm['host']:.1f} device {sm['device']:.2f} "
                            f"exposed {sm['exposed']:.3f} (regions {sm['regions_exposed']:.3f} serial "
                            f"{sm['serial']:.3f}) switch {sm['switch']:.3f} regions {sm['n_regions']} builds "
                            f"{res['builds']} by_send {sm['by_send']}",
                            flush=True,
                        )
                        dump()
                        for side, sw, cs in _sides():
                            if cs is not None and case not in cs:
                                continue
                            try:
                                with contextlib.ExitStack() as es:
                                    for k_, v_ in sw:
                                        es.enter_context(_pc.switch(k_, v_))
                                    rs = _measure(cell, mesh_device, probe, walls_n, 0, n_prof, stamps=False)
                                report[f"{key}|{side}"] = rs
                                print(
                                    f"PK2 {key}|{side}: wall {rs['summary']['wall']:.1f} device "
                                    f"{rs['summary']['device']:.2f} builds {rs['builds']}",
                                    flush=True,
                                )
                            except Exception as e:  # noqa: BLE001 (a side that cannot run is reported, not fatal)
                                report[f"{key}|{side}"] = {"error": repr(e)[:500]}
                                print(f"PK2 {key}|{side}: ERROR {e!r}"[:600], flush=True)
                            dump()
    finally:
        SJ._free_kv(runtime, kv)
        if loaded != "decode":
            model.use_decoder_skip(loaded)
        dump()
    print(f"PK2 report -> {out} ({time.time() - t_all:.0f} s)", flush=True)
    metrics.record("pk2_exposure_out", out)
