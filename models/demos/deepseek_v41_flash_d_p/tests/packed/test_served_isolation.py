# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""IT.1 (overseer 2026-12-05, HS.3 gate, F339): SLOT ISOLATION / PROMPT LEAKAGE THROUGH BOTH SERVED ENTRIES with the
engine's device input and HS.3's ids readback, on BOTH IDS_READ_ASYNC sides (IT.2): on (the shipped default: the ids
read enqueued without a wait, the slots' id history, engram tails and the first engram layer's rows made by the C++
chain) and off (the blocking fallbacks: packed_device.ids_from_input, adapter._host_ids, note_tokens), call-time, one
load. IT.2: an executed-layers test (BATCH_LAYERS = "executed": layers 0-20 under DECODER_SKIP=decode) run with
DS41_ENGRAM_TABLE=resident, where HS.3's staged chain (model._chain_job, TtEngramRows.chain_stage / upload) runs.
Each side runs the three worlds below against its own alone references; the alone references of the two sides must
also be equal (the same ids, history, tails and rows either way).

The entries: ``runtime.prefill_packed`` (packed chunks of several requests; the engine input of the run layout,
runtime.make_packed_input) and ``runtime.prefill_chunk`` with ``prev_token_ids`` (one request; tt-d-gen's
prefill_token_window: the prompt's 3 ids before the chunk, PAD_ID below 0; the engine's H2D payload in the server's
order, server_rules.server_payload). The isolation contract of tests/packed/isolation_common.py (bit-exact, no
tolerance): each segment's outputs (the captured computed layers' rows), served records [0, cap(end)) of its slot
(window / snapshot, compressed KV, index keys, every layer), its host state (engram tails; a packed segment's slot id
history [0, cap)) and acks equal those of THE SAME REQUEST ALONE (its chunks through the same entry, in a slot of its
own, synced after every call).

Worlds (the same seven calls, the requests' chunks in the same order):
    alone      every request alone (references; captured, synced, host ack sink)
    synced     the mixed calls with a sync after each (captured from the layers, served read after each call, acks)
    b2b        the same calls in the same (now reused) slots BACK TO BACK: no sync, no ack sink (no per-layer device
               sync either: as the engine's D2H acks run), no host read between them; each captured layer's rows
               cloned on the device inside the call and read after the series; each request's served records and host
               state read after the series against its last chunk alone

    call 0  packed  A[0,2048) | B[0,512) | C[0,256) 1 chip                       (fresh, lanes 0-2)
    call 1  single  E[0,1024)                                                   (prev = PAD x 3)
    call 2  packed  B[512,1536) | A[2048,4096) lane 1 | D[0,1) 1 token (acks only)
    call 3  single  E[1024,2048)                                                (prev = E's ids 1021..1023)
    call 4  packed  C[256,1280) | B[1536,2048) | A[4096,4352) lane 2 (history 4096)
    call 5  single  F[0,800)                                                    (padded, cap 768)
    call 6  single  E[1920,3072) global_write_start 2048                        (resumed: the window replayed)

Slots: the mixed requests take slots 0-5 (the engine's warm-up, runtime.compile, filled them with junk); b2b and the
second side reuse them; the alone references take 6-11 (the second side's reused); a canary slot nothing uses (12) is
byte-identical (whole slabs) from before the first side to after each side's b2b. Path checks: on: the runtime took
it (one tt/ids_read.PendingIds a call, its chain started); off: none made; every packed chunk ran the one call
(packed_device.STATS fallback 0). Builds: program-cache entries added inside every serving call of both sides after
runtime.compile (the test's device clones excluded) == 0.

    BRINGUP_CHUNK=8192 DS41_PACKED=on ... DS41_ENGRAM_TABLE=resident DS41_DECODER_SKIP=decode (the gate's IT.2
    switches) scripts/run_safe_pytest.sh --run-all \\
        --no-precompile models/demos/deepseek_v41_flash_d_p/tests/packed/test_served_isolation.py
"""

from __future__ import annotations

import importlib
import sys
import time

import pytest
import torch

import ttnn
from models.demos.common.bringup.core import metrics
from models.demos.common.bringup.reference.golden import Golden
from models.demos.common.bringup.testing.harness import device_timeout, mesh_parametrize, spec
from models.demos.deepseek_v41_flash_d_p.tests.packed import isolation_common as _ic


def _fresh(mod):
    """The helper module as this file sees it now (the resident runner keeps helper modules of an earlier request;
    test_packed_fast_tier's FIX.46 pattern)."""
    if sys.modules.get(mod.__name__) is mod:
        return importlib.reload(mod)
    return importlib.import_module(mod.__name__)


_ic = _fresh(_ic)

S = spec()
pytestmark = device_timeout(S)
BATCH_SHARED = True  # (the gate's load, shared with its neighbours)
# IT.2: the layers a decode chunk executes (0-20 under DECODER_SKIP=decode, batch.run_layers), as test_packed_walls /
# test_no_rebuild: a full 40-layer model plus the ~189 GiB resident engram table does not fit host RAM
BATCH_LAYERS = "executed"
ISOLATION_TEST = True  # F339: slot isolation through the served entries; reaches HS.3's adapter / model / chain code
CHUNK = 8192
MAX_SEQ = 147456  # (runtime.compile's warm-up kinds need it: test_packed_fast_tier's MAX_SEQ)
BATCH_MAX_SEQ = 147456
PAD_ID = 0xFFFFFFFF
WINDOW = 3  # tt-d-gen's prefill_token_window
CANARY = 12
SIDES = ("on", "off")  # IT.2: IDS_READ_ASYNC, call-time, one load (on: HS.3's chain; off: the blocking fallbacks)
SLOTS = 13
REQS = {  # name: (text offset, mixed slot, alone slot)
    "A": (0, 0, 6),
    "B": (13000, 1, 7),
    "C": (17000, 2, 8),
    "D": (21000, 3, 9),
    "E": (25000, 4, 10),
    "F": (30000, 5, 11),
}
CALLS = [  # ("packed", [(name, start, end, write_start)]) | ("single", (name, start, end, write_start))
    ("packed", [("A", 0, 2048, None), ("B", 0, 512, None), ("C", 0, 256, None)]),
    ("single", ("E", 0, 1024, None)),
    ("packed", [("B", 512, 1536, None), ("A", 2048, 4096, None), ("D", 0, 1, None)]),
    ("single", ("E", 1024, 2048, None)),
    ("packed", [("C", 256, 1280, None), ("B", 1536, 2048, None), ("A", 4096, 4352, None)]),
    ("single", ("F", 0, 800, None)),
    ("single", ("E", 1920, 3072, 2048)),
]


class Count:
    """While installed: tt/ids_read.PendingIds made and chains started (HS.3's path taken)."""

    def __enter__(self):
        from models.demos.deepseek_v41_flash_d_p.tt import ids_read

        self.made = self.started = 0
        me, cls = self, ids_read.PendingIds
        init, start = cls.__init__, cls.start

        def _init(self, *a, **k):
            me.made += 1
            return init(self, *a, **k)

        def _start(self, *a, **k):
            me.started += 1
            return start(self, *a, **k)

        cls.__init__, cls.start = _init, _start
        self.undo = (cls, init, start)
        return self

    def __exit__(self, *exc):
        cls, init, start = self.undo
        cls.__init__, cls.start = init, start
        return False


class Served:
    """The two served entries over isolation_common.Bench (its runtime, the engine's KV cache, the ack sink)."""

    def __init__(self, bench, text):
        from models.demos.deepseek_v41_flash_d_p.tt.layout import HC

        self.b, self.text, self.hc = bench, text, HC
        self.builds = 0
        self.calls = 0
        self.notes = []
        self.sp = int(tuple(bench.mesh.shape)[0])

    def ids(self, name, s, e) -> torch.Tensor:
        off = REQS[name][0]
        return self.text[off + int(s) : off + int(e)].long()

    def window(self, name, s) -> list:
        off = REQS[name][0]
        return [int(self.text[off + p]) if p >= 0 else PAD_ID for p in range(int(s) - WINDOW, int(s))]

    def prepare(self, kind, item, alone: bool):
        """The engine's device input and the call (made before any clock / series): (segments, call, input)."""
        from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract import caches as C
        from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract import server_rules as R
        from models.demos.deepseek_v41_flash_d_p.tt.packed import GluedChunk, Segment

        rt, kv = self.b.runtime, self.b.kv
        slot_of = (lambda n: REQS[n][2]) if alone else (lambda n: REQS[n][1])
        if kind == "single":
            n, s, e, ws = item
            seg = Segment(slot_of(n), int(s), int(e), None if ws is None else int(ws))
            pay = R.server_payload(self.ids(n, s, e).tolist(), int(s), int(e), chunk=CHUNK, sp=self.sp)
            inp = C.payload_tensor(self.b.mesh, pay)
            prev = self.window(n, s)

            def call():
                rt.prefill_chunk(
                    inp,
                    kv,
                    slot_id=seg.slot,
                    actual_start=seg.start,
                    actual_end=seg.end,
                    global_write_start=seg.write_start,
                    prev_token_ids=prev,
                )

            return [seg], call, inp, None
        segs = [Segment(slot_of(n), int(s), int(e), None if ws is None else int(ws)) for n, s, e, ws in item]
        desc = GluedChunk(CHUNK, tuple(segs))
        inp = rt.make_packed_input(desc, [self.ids(n, s, e) for n, s, e, _ in item])

        def call():
            rt.prefill_packed(inp, kv, desc)

        return segs, call, inp, desc

    def rows_of(self, kind, segs, desc) -> list:
        """(offset, rows) of each segment in the chip-linear concatenation of a layer's output rows."""
        from models.demos.deepseek_v41_flash_d_p.tt.attention import prefill_end
        from models.demos.deepseek_v41_flash_d_p.tt.packed_device import as_run_desc

        if kind == "single":
            s = segs[0]
            return [(0, max(0, int(prefill_end(s.end)) - int(s.start)))]
        rd = as_run_desc(desc, self.b.mesh)
        assert getattr(rd, "align", 0), "PACKED_CHIPS=on: chip-aligned lanes"
        return [(rd.lane_off(k), rd.rows(k)) for k in range(len(segs))]

    def run(self, kind, segs, call, desc, sync: bool, on_device: bool):
        """One serving call with the captured layers' outputs: ``on_device`` False reads them inside the call (host
        reads, as Bench.run), True clones them on the device (no host read; ``digest_clones`` reads them later).
        ``sync``: a model.sync() after the call. -> (recs, clones, acks slice start)."""
        from models.demos.common.bringup.testing.profile import cache_entries
        from models.demos.deepseek_v41_flash_d_p.tests import fresh_common as F

        b, model, mesh = self.b, self.b.model, self.b.mesh
        want = set(b.capture_layers)
        layer = model.layer
        held = []  # (layer, streams, pre) host tensors or device clones
        mine = [0]

        def wrapped(i, h, *a, **k):
            out = layer(i, h, *a, **k)
            if int(i) in want and out is not h and getattr(out, "streams", None) is not None:
                if on_device:
                    e0 = cache_entries(mesh)
                    held.append((int(i), ttnn.clone(out.streams), ttnn.clone(out.pre)))
                    mine[0] += cache_entries(mesh) - e0  # (the test's clone programs: not the model's builds)
                else:
                    st = torch.cat([p.reshape(-1, out.streams.shape[-1]) for p in _ic.chips(out.streams)], dim=0)
                    pr = torch.cat([p.reshape(-1, out.pre.shape[-1]) for p in _ic.chips(out.pre)], dim=0)
                    held.append((int(i), st, pr))
            return out

        n0 = len(b.sink.acks)
        e0 = cache_entries(mesh)
        model.layer = wrapped
        try:
            with b.pc, F.BuildProbe(mesh) as pb:
                call()
                if sync:
                    model.sync()
        finally:
            del model.layer
        built = cache_entries(mesh) - e0 - mine[0]
        if built:
            self.notes.append(
                f"{kind} {[(s.slot, s.start, s.end, s.write_start) for s in segs]}: {built} {pb.summary(6)}"
            )
            print(f"SERVED-ISO BUILD {self.notes[-1]}", flush=True)
        self.builds += built
        self.calls += 1
        return held, n0

    def records(self, kind, segs, desc, held, n0) -> list:
        """The segments' SegRecs from ``held`` (host rows or device clones, read now) and the acks since ``n0``."""
        recs = [_ic.SegRec() for _ in segs]
        rows = self.rows_of(kind, segs, desc)
        for i, st, pr in held:
            if not isinstance(st, torch.Tensor):
                d_st, d_pr = st, pr
                st = torch.cat([p.reshape(-1, d_st.shape[-1]) for p in _ic.chips(d_st)], dim=0)
                pr = torch.cat([p.reshape(-1, d_pr.shape[-1]) for p in _ic.chips(d_pr)], dim=0)
                ttnn.deallocate(d_st)
                ttnn.deallocate(d_pr)
            assert st.shape[0] == CHUNK and pr.shape[0] == CHUNK, (
                "OWN_ROWS: the chip-linear rows are the chunk's",
                tuple(st.shape),
                tuple(pr.shape),
            )
            for (o, n), rec in zip(rows, recs):
                if n > 0:
                    r = torch.cat([st[o : o + n], pr[o : o + n, : self.hc]], dim=-1).float()
                    rec.out[i] = _ic.digest(r)
                    rec.smp[i] = r[_ic._sample_idx(r.shape[0])].to(torch.bfloat16)
        acks = self.b.sink.acks[n0:]
        slots = [int(s.slot) for s in segs]
        stray = [a for a in acks if a[2] not in slots]
        assert not stray, f"acks for slots not in the call: {stray[:4]}"
        for s, rec in zip(segs, recs):
            rec.acks = [(g0, g1, a, z) for g0, g1, sl, a, z in acks if sl == int(s.slot)]
        return recs

    def served(self, kind, seg) -> dict:
        """Bench.served (every served record [0, cap), the engram tails) after the engram chain (HS.3: the tails and
        the id history are the chain's), with a packed segment's slot id history [0, cap)."""
        from models.demos.deepseek_v41_flash_d_p.tt.attention import prefill_end

        self.b.model.wait_engram()
        out = self.b.served(seg)
        if kind == "packed":
            st = self.b.runtime.state(self.b.kv, int(seg.slot))
            cap = int(prefill_end(int(seg.end)))
            if st.history is not None and cap > 0:
                out[(-1, "id_history")] = _ic.digest(st.history[:cap].clone())
        return out


def _items(kind, item):
    return [item] if kind == "single" else list(item)


class Side:
    """One IDS_READ_ASYNC side (IT.2): the call-time switch set for the side's calls (the environment and, when the
    load froze the settings, only this switch in the snapshot: DS41-314), restored after."""

    def __init__(self, value: str, monkeypatch):
        from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

        self.value, self.mp, self.settings = value, monkeypatch, settings

    def __enter__(self):
        st = self.settings
        self.env0 = st.get("IDS_READ_ASYNC")
        self.mp.setenv(st.env_name("IDS_READ_ASYNC"), self.value)
        if st.snap is not None:
            st.snap["IDS_READ_ASYNC"] = self.value
        assert st.get("IDS_READ_ASYNC") == self.value
        return self

    def __exit__(self, *exc):
        st = self.settings
        self.mp.setenv(st.env_name("IDS_READ_ASYNC"), str(self.env0))
        if st.snap is not None:
            st.snap["IDS_READ_ASYNC"] = self.env0
        return False


def _worlds(bench, srv, side: str, canary0: dict) -> dict:
    """The three worlds (module docstring) with IDS_READ_ASYNC=``side``: alone references, the synced mixed world and
    the back-to-back world, each mixed segment against its request alone (this side's references), the canary after
    the series. -> {"ref", "sync", "b2b", "calls", "made", "started", "fallback"}."""
    from models.demos.deepseek_v41_flash_d_p.tt import packed_device as PD

    v_sync, v_b2b = _ic.Verdict(), _ic.Verdict()
    calls0 = srv.calls
    fb0 = int(PD.STATS["fallback"])
    count = Count().__enter__()
    try:
        assert bench.runtime._ids_async() == (side == "on"), f"IDS_READ_ASYNC={side}: the runtime's _ids_async"
        # ---------------------------------------------------------------- alone (references)
        t0 = time.time()
        ref = {}  # (name, start) -> SegRec
        last = {}  # name -> start of its last chunk
        for kind, item in CALLS:
            for x in _items(kind, item):
                one = x if kind == "single" else [x]
                segs, call, inp, desc = srv.prepare(kind, one, alone=True)
                held, n0 = srv.run(kind, segs, call, desc, sync=True, on_device=False)
                rec = srv.records(kind, segs, desc, held, n0)[0]
                rec.served = srv.served(kind, segs[0])
                ref[(x[0], int(x[1]))] = rec
                last[x[0]] = int(x[1])
                ttnn.deallocate(inp)
        print(f"SERVED-ISO [{side}] alone world: {srv.calls - calls0} calls in {time.time() - t0:.1f} s", flush=True)
        _ic.live_check(ref, ("A", 0), ("B", 0))
        _ic.live_check(ref, ("E", 0), ("F", 0))

        # ---------------------------------------------------------------- synced mixed world
        t0 = time.time()
        for ci, (kind, item) in enumerate(CALLS):
            segs, call, inp, desc = srv.prepare(kind, item, alone=False)
            held, n0 = srv.run(kind, segs, call, desc, sync=True, on_device=False)
            recs = srv.records(kind, segs, desc, held, n0)
            for x, seg, rec in zip(_items(kind, item), segs, recs):
                rec.served = srv.served(kind, seg)
                want = ref[(x[0], int(x[1]))]
                tag = f"[{side}] synced call {ci} {kind} {x} slot {seg.slot}"
                v_sync.compare(tag, rec, want, REQS[x[0]][2], seg.slot)
                bad = {i: rec.smp[i] for i in rec.out if rec.out.get(i) != want.out.get(i)}
                if bad or set(rec.out) != set(want.out):
                    v_sync.out_diff_of(bad, want)
            ttnn.deallocate(inp)
        print(f"SERVED-ISO [{side}] synced world: {len(CALLS)} calls in {time.time() - t0:.1f} s", flush=True)

        # ---------------------------------------------------------------- back-to-back world (reused slots)
        prepared = [(kind, item, *srv.prepare(kind, item, alone=False)) for kind, item in CALLS]
        bench.model.wait_engram()
        bench.model.sync()
        bench.runtime.set_layer_completion_sink(None)  # (no ack sink: no per-layer device sync, as D2H acks)
        t0 = time.time()
        outs = []
        try:
            for kind, item, segs, call, inp, desc in prepared:
                outs.append(srv.run(kind, segs, call, desc, sync=False, on_device=True))
            bench.model.sync()
            bench.model.wait_engram()
        finally:
            bench.runtime.set_layer_completion_sink(bench.sink)
        b2b_s = time.time() - t0
        for ci, ((kind, item, segs, _, inp, desc), (held, n0)) in enumerate(zip(prepared, outs)):
            recs = srv.records(kind, segs, desc, held, n0)
            for x, seg, rec in zip(_items(kind, item), segs, recs):
                want = ref[(x[0], int(x[1]))]
                rec.acks = want.acks  # (no ack sink in this world: the synced world checks the acks)
                if last[x[0]] == int(x[1]):  # (the slot's records after the series: its last chunk's)
                    rec.served = srv.served(kind, seg)
                else:
                    rec.served = want.served
                tag = f"[{side}] b2b call {ci} {kind} {x} slot {seg.slot}"
                v_b2b.compare(tag, rec, want, REQS[x[0]][2], seg.slot)
                bad = {i: rec.smp[i] for i in rec.out if rec.out.get(i) != want.out.get(i)}
                if bad or set(rec.out) != set(want.out):
                    v_b2b.out_diff_of(bad, want)
            ttnn.deallocate(inp)
        print(f"SERVED-ISO [{side}] b2b world: {len(CALLS)} calls back to back in {b2b_s:.1f} s", flush=True)
        v_b2b.bystander(f"[{side}] canary slot {CANARY}", canary0, bench.slab_digest(CANARY))
    finally:
        count.__exit__(None, None, None)
    return {
        "ref": ref,
        "sync": v_sync,
        "b2b": v_b2b,
        "calls": srv.calls - calls0,
        "made": count.made,
        "started": count.started,
        "fallback": int(PD.STATS["fallback"]) - fb0,
    }


@mesh_parametrize(timeout_s=1800)
def test_served_isolation(mesh_device, monkeypatch):
    if mesh_device is None:
        pytest.skip("device test")
    from models.demos.common.bringup.testing import batch
    from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

    t_start = time.time()
    assert int(S.data["target"]["chunk"]) == CHUNK, "run with BRINGUP_CHUNK=8192 (the gate's packed load)"
    for k in ("PACKED", "PACKED_GLUED", "PACKED_GLUED_DYNAMIC", "POS_DYNAMIC"):
        assert settings.get(k) == "on", f"{k}={settings.get(k)}: the shipped served path needs it on"
    assert settings.get("DECODER_SKIP") == "decode", "run with DS41_DECODER_SKIP=decode (layers 0-20 executed)"
    # IT.2: HS.3's staged C++ chain (_chain_job, chain_stage, upload) runs only with the resident table; the gate sets
    # it (DS41-245 / DS41-325: unset, a test process reads F222's test value mmap). Not set here (OV-61: a load switch).
    assert settings.get("ENGRAM_TABLE") == "resident", "run with DS41_ENGRAM_TABLE=resident (HS.3's chain)"
    layers = batch.run_layers(S, list(S.layers()), last_chunk=False)
    text = Golden.for_rung(S, "s56320").tokens().reshape(-1).long()
    bench = _ic.Bench(mesh_device, S, MAX_SEQ, SLOTS, layers=layers)
    srv = Served(bench, text)
    res = {}
    cross = _ic.Verdict()  # the alone references of the two sides (the same ids, history, tails and rows either way)
    try:
        assert bench.runtime.layer_ids == list(layers), (bench.runtime.layer_ids, list(layers))
        assert bench.model._engram_pool is not None, "no engram pool: IDS_READ_ASYNC=on would not take the chain"
        bench.hold(range(SLOTS))
        canary0 = bench.slab_digest(CANARY)
        for side in SIDES:  # (on first: the shipped default runtime.compile warmed; then the blocking fallbacks)
            with Side(side, monkeypatch):
                res[side] = _worlds(bench, srv, side, canary0)
        a, b = res[SIDES[0]]["ref"], res[SIDES[1]]["ref"]
        assert set(a) == set(b)
        for key in sorted(a):
            name = key[0]
            cross.compare(f"alone {key} {SIDES[1]} vs {SIDES[0]}", b[key], a[key], REQS[name][2], REQS[name][2])
            bad = {i: b[key].smp[i] for i in b[key].out if b[key].out.get(i) != a[key].out.get(i)}
            if bad:
                cross.out_diff_of(bad, a[key])
    finally:
        bench.close()
    wall = time.time() - t_start
    notes = list(cross.notes)
    for side in SIDES:
        r = res[side]
        v_sync, v_b2b = r["sync"], r["b2b"]
        out_mm, served_mm = v_sync.out_mm + v_b2b.out_mm, v_sync.served_mm + v_b2b.served_mm
        diff = max(v_sync.out_diff, v_b2b.out_diff)
        metrics.record(f"served_iso_{side}_output_mismatches", int(out_mm))
        metrics.record(f"served_iso_{side}_output_max_abs_diff", float(diff))
        metrics.record(f"served_iso_{side}_served_mismatches", int(served_mm))
        metrics.record(f"served_iso_{side}_ack_mismatches", int(v_sync.ack_mm + v_b2b.ack_mm))
        metrics.record(f"served_iso_{side}_bystander_mismatches", int(v_sync.bystander_mm + v_b2b.bystander_mm))
        metrics.record(f"served_iso_{side}_b2b_output_mismatches", int(v_b2b.out_mm))
        metrics.record(f"served_iso_{side}_b2b_served_mismatches", int(v_b2b.served_mm))
        metrics.record(f"served_iso_{side}_fallback_chunks", int(r["fallback"]))
        metrics.record(f"served_iso_{side}_serving_calls", int(r["calls"]))
        metrics.record(f"served_iso_{side}_pending_ids", int(r["made"]))
        metrics.record(f"served_iso_{side}_chains_started", int(r["started"]))
        metrics.record(f"served_iso_{side}_segments", int(v_sync.segments + v_b2b.segments))
        print(
            f"SERVED-ISO [IDS_READ_ASYNC={side}]: synced {v_sync.segments} segments: outputs {v_sync.out_mm} (max "
            f"|diff| {v_sync.out_diff}), served {v_sync.served_mm}, acks {v_sync.ack_mm}; b2b {v_b2b.segments} "
            f"segments: outputs {v_b2b.out_mm} (max |diff| {v_b2b.out_diff}), served {v_b2b.served_mm}, canary "
            f"{v_b2b.bystander_mm}; PendingIds {r['made']} / chains {r['started']} in {r['calls']} serving calls; "
            f"fallback {r['fallback']}",
            flush=True,
        )
        notes += v_sync.notes + v_b2b.notes
    metrics.record("served_iso_sides_alone_mismatches", int(cross.out_mm + cross.served_mm + cross.ack_mm))
    metrics.record("served_iso_program_builds_after_warmup", int(srv.builds))
    metrics.record("served_iso_serving_calls", int(srv.calls))
    metrics.record("served_iso_layers", f"{layers[0]}-{layers[-1]}")
    metrics.record("served_iso_compile_s", round(bench.compile_s, 1))
    metrics.record("served_iso_s", round(wall, 1))
    print(
        f"SERVED-ISO: layers {layers[0]}-{layers[-1]}, ENGRAM_TABLE={settings.get('ENGRAM_TABLE')}; alone references "
        f"on vs off: outputs {cross.out_mm} (max |diff| {cross.out_diff}), served {cross.served_mm}, acks "
        f"{cross.ack_mm}; builds after warm-up {srv.builds} in {srv.calls} calls; wall {wall:.1f} s (compile "
        f"{bench.compile_s:.1f} s)",
        flush=True,
    )
    for n in (notes + srv.notes)[:40]:
        print("  " + n)
    for side in SIDES:
        r = res[side]
        v_sync, v_b2b = r["sync"], r["b2b"]
        want = r["calls"] if side == "on" else 0
        assert r["made"] == want, f"IDS_READ_ASYNC={side}: {r['made']} PendingIds in {r['calls']} serving calls"
        assert r["started"] == want, f"IDS_READ_ASYNC={side}: {r['started']} chains started in {r['calls']} calls"
        assert (
            v_sync.out_mm + v_b2b.out_mm == 0 and v_sync.served_mm + v_b2b.served_mm == 0
        ), f"IDS_READ_ASYNC={side}: slot isolation broken through the served entries"
        assert v_sync.ack_mm == 0 and v_b2b.ack_mm == 0, f"IDS_READ_ASYNC={side}: acks differ"
        assert v_b2b.bystander_mm == 0, f"IDS_READ_ASYNC={side}: the canary slot changed"
        assert max(v_sync.out_diff, v_b2b.out_diff) == 0, (side, v_sync.out_diff, v_b2b.out_diff)
        assert r["fallback"] == 0, f"IDS_READ_ASYNC={side}: {r['fallback']} packed chunks did not run the one call"
    assert cross.out_mm + cross.served_mm + cross.ack_mm == 0, "the alone references differ between the two sides"
    assert srv.builds == 0, f"{srv.builds} programs built after runtime.compile"
