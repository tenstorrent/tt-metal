# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""CPU (no ttnn: a fake stands in): pone perf-trace's chunk trace set (tt/p_trace_set.py): the keys, the capture / replay
order, the kept-buffer check, freeze."""

import importlib.util
import os
import sys
import types

_P = os.path.join(os.path.dirname(__file__), "..", "tt", "p_trace_set.py")
_spec = importlib.util.spec_from_file_location("p_trace_set", _P)
PT = importlib.util.module_from_spec(_spec)
sys.modules["p_trace_set"] = PT  # (dataclasses resolve their module through sys.modules)
_spec.loader.exec_module(PT)


def test_keys():
    # 5120 on 4x8: 160 rows a chip (fused ring write: no ring bucket); 1024: 32 rows a chip (bucket by start mod 192)
    assert PT.key_of(0, 5120, 5120, 32, False) == PT.TraceKey(5120, "cold", False, -1)
    assert PT.key_of(10240, 15360, 5120, 32, True) == PT.TraceKey(5120, "cont", True, -1)
    assert PT.key_of(2048, 3072, 1024, 32, False) == PT.TraceKey(1024, "cont", False, 2048 % 192)
    assert PT.key_of(131072, 132096, 1024, 32, False).ring == 131072 % 192
    assert len({PT.key_of(s, s + 1024, 1024, 32, False).ring for s in range(1024, 20 * 1024, 1024)}) == 3
    # 3072: 96 rows a chip (bucketed), and 3072 is a multiple of 192: one class
    assert {PT.key_of(s, s + 3072, 3072, 32, False).ring for s in range(3072, 20 * 3072, 3072)} == {0}
    assert PT.key_of(1024, 6144, 5120, 32, False) is None  # (a resume at a non-chunk start: eager)
    assert PT.key_of(5120, 9000, 5120, 32, False) is None  # (partial)
    assert PT.key_of(5120, 10240, 5120, 32, True, last=True) is None  # (the tail zone: trace B)
    assert PT.key_of(5120, 10240, 5120, 32, False, last=None) is None  # (not told: eager)


class _T:
    def __init__(self, a):
        self.a = a

    def buffer_address(self):
        return self.a


def _fake(log, graph):
    m = types.ModuleType("ttnn")
    m.graph = types.SimpleNamespace(
        RunMode=types.SimpleNamespace(NORMAL="normal"),
        begin_graph_capture=lambda mode: log.append("graph_begin"),
        end_graph_capture=lambda: (log.append("graph_end"), graph)[1],
    )
    m.begin_trace_capture = lambda mesh, cq_id: (log.append("begin"), 7)[1]
    m.end_trace_capture = lambda mesh, tid, cq_id: log.append(("end", tid))
    m.execute_trace = lambda mesh, tid, cq_id, blocking: log.append(("exec", tid, blocking))
    m.release_trace = lambda mesh, tid: log.append(("release", tid))
    return m


def _node(kind, a, n=0):
    return dict(node_type=kind, params=dict(device_id=0, address=a, size=n, type="DRAM"))


def test_capture_replay_kept_and_freeze(expect_error):
    log = []
    graph = [
        _node("buffer_allocate", 100, 64),
        _node("buffer_allocate", 200, 32),
        _node("buffer_deallocate", 100),
        _node("buffer_allocate", 300, 8),
    ]
    cs = types.SimpleNamespace(frozen=False)
    ts = PT.PTraceSet("mesh", ttnn=_fake(log, graph), cs=cs, log=lambda *_: None)
    k = PT.TraceKey(1024, "cont", False, 64)
    rec = ts.capture(k, lambda: log.append("prepare"), lambda: _T(300))
    assert log[:3] == ["prepare", "graph_begin", "begin"] and ("end", 7) in log
    assert rec.kept == [("DRAM", 200, 32)]  # (300 is the output: allowed)
    log.clear()
    assert ts.run(k, lambda: log.append("prepare")) is True
    assert log == ["prepare", ("exec", 7, False)]
    assert ts.run(PT.TraceKey(5120, "cont", False, -1), lambda: None) is False
    assert ts.run(None, lambda: None) is False and ts.stats == {"captured": 1, "replayed": 1, "eager": 2}
    with expect_error(ValueError, "captured twice"):
        ts.capture(k, lambda: None, lambda: None)
    ts.freeze()
    assert cs.frozen
    with expect_error(RuntimeError, "after freeze"):
        ts.capture(PT.TraceKey(2048, "cold", False, 0), lambda: None, lambda: None)
    ts.release_all()
    assert ("release", 7) in log and not ts.traces


def test_chunk_key_reasons():
    ok = dict(
        acks=False,
        vis=False,
        gap_feed=False,
        keep_last_out=False,
        first_layer=0,
        host_ids=True,
        dev_ids=False,
        trace_safe=True,
        engram_ok=True,
    )
    assert PT.chunk_key(5120, 32, 10240, 15360, False, False, **ok) == (PT.TraceKey(5120, "cont", False, -1), None)
    assert PT.chunk_key(5120, 32, 0, 5120, False, True, **ok)[0] == PT.TraceKey(5120, "cold", True, -1)
    for name, val, why in (
        ("acks", True, "acks"),
        ("vis", True, "vision"),
        ("keep_last_out", True, "keep_last_out"),
        ("first_layer", 20, "layer 0"),
        ("host_ids", False, "host ids"),
        ("dev_ids", True, "POS_DYNAMIC"),
        ("trace_safe", False, "TRACE_SAFE"),
        ("engram_ok", False, "Engram"),
    ):
        key, r = PT.chunk_key(5120, 32, 10240, 15360, False, False, **dict(ok, **{name: val}))
        assert key is None and why in r, (name, r)
    assert PT.chunk_key(5120, 32, 10240, 15360, False, None, **ok) == (None, "block-select undecided")
    # §11: the store's write plan is part of the key (no replay across a plan change); None = not traceable
    plan = (5120, (2, (True, True, "k_head")), (1, (True, False, None)))
    key, r = PT.chunk_key(5120, 32, 10240, 15360, False, False, store_plan=plan, **ok)
    assert r is None and key == PT.TraceKey(5120, "cont", False, -1, plan)
    assert (
        key
        != PT.chunk_key(
            5120, 32, 15360, 20480, False, False, store_plan=plan[:2] + ((1, (True, True, "k_head")),), **ok
        )[0]
    )
    key, r = PT.chunk_key(5120, 32, 10240, 15360, False, False, store_plan=None, **ok)
    assert key is None and "store writes not trace-ready" in r
    assert PT.chunk_key(5120, 32, 0, 5120, False, False, store_plan=("paused",), **ok)[0].store == ("paused",)
    assert PT.chunk_key(5120, 32, 10240, 12000, False, False, **ok)[0] is None  # (partial)
    assert PT.chunk_key(5120, 32, 10240, 15360, None, False, **ok)[0] is None  # (the tail zone: not told / every layer)


def test_host_book_keeps_its_slot_state():
    """the runtime's slot guard (adapter._ptrace_chunk: a trace replays only on the slot state it was captured on) reads
    _HostBook.slot_state, which must survive stop() (stop drops its working reference; device gate 03b25629cb0 [M]: every
    replay refused as 'trace of another slot' when the guard read that one)"""
    import types

    from models.demos.deepseek_v41_flash_d_p.tt.runners import adapter as AD

    st = types.SimpleNamespace(window={}, compress={})
    book = AD._HostBook(st, [], 5120, 10240)
    book.stop()
    assert book.slot_state is st


def test_vis_rows_only_image_chunks():
    """P_VIS: an installed VisionP alone no longer makes a chunk eager (the 12-03 vm1 mock: capture_traces got
    {'vision chunk': 14}, no trace); only a chunk whose begin set up image rows (cur: host or device path) is eager"""
    V = types.SimpleNamespace(cur=None)
    assert PT.vis_rows(None) is False and PT.vis_rows(V) is False
    assert PT.vis_rows(types.SimpleNamespace(cur=("dev", 160, [])))
    assert PT.vis_rows(types.SimpleNamespace(cur=(160, object(), object())))
    assert PT.vis_rows(object()) is False  # (no ``cur``: not a VisionP)


def test_window_carry_pattern_in_the_key():
    """§11 (a resume at h): the window caches' carry pattern (masked / kept layers at the chunk's start) is part of the key, so
    a resumed chunk replays only on a trace captured with the same pattern; a cache without the predicates is not traceable
    """
    import types

    from models.demos.deepseek_v41_flash_d_p.tt import p_trace_set as PT
    from models.demos.deepseek_v41_flash_d_p.tt.runners import adapter as AD

    def cache(masked, kept):
        return types.SimpleNamespace(carry_masked=lambda s: masked, _kept=lambda s: kept)

    normal = types.SimpleNamespace(window={0: cache(False, True), 20: cache(True, False), 21: cache(True, False)})
    resumed = types.SimpleNamespace(window={0: cache(False, False), 20: cache(False, False), 21: cache(False, False)})
    a, b = AD._win_sig(normal, 10240), AD._win_sig(resumed, 10240)
    assert a == ((20, 21), (0,)) and b == ((), ())
    assert AD._win_sig(types.SimpleNamespace(window={0: object()}), 10240) is None
    ok = dict(
        acks=False,
        vis=False,
        gap_feed=False,
        keep_last_out=False,
        first_layer=0,
        host_ids=True,
        dev_ids=False,
        trace_safe=True,
        engram_ok=True,
    )
    ka = PT.chunk_key(5120, 32, 10240, 15360, False, False, win_sig=a, **ok)[0]
    kb = PT.chunk_key(5120, 32, 10240, 15360, False, False, win_sig=b, **ok)[0]
    assert ka.win == a and kb.win == b and ka != kb
    key, why = PT.chunk_key(5120, 32, 10240, 15360, False, False, win_sig=None, **ok)
    assert key is None and why == "window cache state unknown"


def test_ring_carry_chunk_not_captured(monkeypatch):
    """§14.2 [M .46 ra_dev 12-04]: a chunk whose window carry comes from the ring (not masked, not a kept tail; e.g. the full chunk
    after a partial non-final one, or the chunk at a resume h) is eager while F-S10's fixed eager read is on: the capture's
    page-copy path has no built programs ('Cannot load new binaries during trace capture')"""
    import types

    from models.demos.deepseek_v41_flash_d_p.tt import p_trace_set as PT
    from models.demos.deepseek_v41_flash_d_p.tt.runners import adapter as AD

    def cache(masked, kept, ring=True):
        return types.SimpleNamespace(
            carry_masked=lambda s: masked, _kept=lambda s: kept, ring=object() if ring else None
        )

    after_whole = types.SimpleNamespace(window={0: cache(False, True), 20: cache(True, False)})
    after_partial = types.SimpleNamespace(
        window={0: cache(False, False), 1: cache(False, True), 20: cache(True, False)}
    )
    no_ring = types.SimpleNamespace(window={0: cache(False, False, ring=False)})
    assert AD._ring_reads(after_whole, 15360) == () and AD._ring_reads(after_partial, 15360) == (0,)
    assert AD._ring_reads(after_partial, 0) == () and AD._ring_reads(no_ring, 15360) == ()
    assert AD._ring_reads(types.SimpleNamespace(window={0: types.SimpleNamespace(ring=1)}), 15360) == ()
    for k in ("PONE_P_TRACE_RING_CARRY", "DS41_RING_CARRY_FIXED"):
        monkeypatch.delenv(k, raising=False)
    assert AD._ring_carry_blocked()
    monkeypatch.setenv("DS41_RING_CARRY_FIXED", "0")  # (eager reads take the capture's path: its programs exist)
    assert not AD._ring_carry_blocked()
    monkeypatch.setenv("DS41_RING_CARRY_FIXED", "1")
    monkeypatch.setenv("PONE_P_TRACE_RING_CARRY", "1")  # (TEST ONLY)
    assert not AD._ring_carry_blocked()
    ok = dict(
        acks=False,
        vis=False,
        gap_feed=False,
        keep_last_out=False,
        first_layer=0,
        host_ids=True,
        dev_ids=False,
        trace_safe=True,
        engram_ok=True,
    )
    key, why = PT.chunk_key(5120, 32, 15360, 20480, False, False, win_sig=((), ()), ring_carry=True, **ok)
    assert key is None and why.startswith("window carry read from the ring")
    assert PT.chunk_key(5120, 32, 15360, 20480, False, False, win_sig=((), (0,)), ring_carry=False, **ok)[0] is not None


def test_runtime_size_lanes_swap_and_restore(expect_error):
    """pone M1: DS41PrefillRuntime.as_size swaps the per-size members (model, geometry, run params, gap feed, slot states, the
    pinned ids input) for the body and restores the main ones; what the body made (a slot state) stays the lane's; the main
    size or None swaps nothing; an unknown size refuses; lanes do not nest"""
    import types

    from models.demos.deepseek_v41_flash_d_p.tt.runners import adapter as AD

    rt = object.__new__(AD.DS41PrefillRuntime)
    main = dict(
        model="m5120",
        geo="g5120",
        config=types.SimpleNamespace(chunk_size=5120),
        gap_feed=None,
        _states={},
        _ptrace_ids="i5120",
    )
    for k, v in main.items():
        setattr(rt, k, v)
    rt._lane, rt._lanes = None, {}
    rt._lanes[1024] = dict(
        model="m1024",
        geo="g1024",
        config=types.SimpleNamespace(chunk_size=1024),
        gap_feed=None,
        _states={},
        _ptrace_ids="i1024",
    )
    assert rt.sizes() == [5120, 1024]
    with rt.as_size(1024):
        assert (rt.model, rt.geo, rt.config.chunk_size, rt._ptrace_ids, rt._lane) == (
            "m1024",
            "g1024",
            1024,
            "i1024",
            1024,
        )
        rt._states[("kv", 0)] = "state1024"
        with rt.as_size(1024):  # (the lane already in: no swap)
            assert rt.model == "m1024" and rt._lane == 1024
        with expect_error(AssertionError, "inside as_size"):
            with rt.as_size(2048):
                pass
    assert (rt.model, rt.geo, rt.config.chunk_size, rt._ptrace_ids, rt._lane) == ("m5120", "g5120", 5120, "i5120", None)
    assert rt._states == {} and rt._lanes[1024]["_states"] == {("kv", 0): "state1024"}
    with rt.as_size(5120):
        assert rt.model == "m5120"
    with rt.as_size(None):
        assert rt.model == "m5120"
    with expect_error(ValueError, "not served"):
        with rt.as_size(3072):
            pass
    assert rt._lane is None and rt.model == "m5120"


def test_host_book_rekeys_kept_tails():
    """§11 (chain_m1_46b st_lsave1024 [M .46]: at 1024 a cont chunk after a replay saw its kept tail at the capture's position, so
    _win_sig gave a new key whose 'carry from the cache' programs were never warmed: TT_FATAL in the capture). The host book
    re-keys TtWindowCache._tail_blocks / _tail (persistent buffers only) to the replay's chunk end; a chunk-allocated tail is
    dropped (the next chunk reads its carry from the cache)"""
    import types

    from models.demos.deepseek_v41_flash_d_p.tt.runners import adapter as AD

    tb, kb, tmp = object(), object(), object()

    def cache():
        return types.SimpleNamespace(
            skip=lambda *a: None,
            computed=lambda *a: None,
            _after_ring_write=lambda *a: None,
            ring=None,
            pin=None,
            rtail_end=None,
            snap_cap=None,
            _tail_blocks=None,
            _tail=None,
            _tail_buf=tb,
            _keep_buf=kb,
        )

    st = types.SimpleNamespace(window={0: cache(), 1: cache()}, compress={})
    book = AD._HostBook(st, [0, 1], 5120, 10240)
    st.window[0]._tail_blocks, st.window[0]._tail = (10240, tb), (10240, kb)  # (the captured chunk keeps its tails)
    st.window[1]._tail = (10240, tmp)  # (not a persistent buffer)
    book.stop()
    model = types.SimpleNamespace(_kpf_start=1, _engram_dev=None, _engram_share=None)
    st2 = types.SimpleNamespace(window={0: cache(), 1: cache()}, compress={})
    st2.window[1]._tail = (5120, tmp)
    book.apply(model, st2, 20480, 25600)
    assert st2.window[0]._tail_blocks == (25600, tb) and st2.window[0]._tail == (25600, kb)
    assert st2.window[1]._tail is None and st2.window[1]._tail_blocks is None


def test_trace_b_zone_keys(monkeypatch):
    """§15.3: PONE_P_TRACE_B=1 keys zone / final chunks at chunk-aligned starts (full "zone", partial "zone_p", "_cold" at 0); off-grid
    starts and flag off stay eager; non-last chunks keep trace A's keys"""
    from models.demos.deepseek_v41_flash_d_p.tt import p_trace_set as PT

    monkeypatch.delenv("PONE_P_TRACE_B", raising=False)
    assert PT.key_of(5120, 10240, 5120, 32, False, last=None) is None
    assert PT.key_of(5120, 10240, 5120, 32, False, last=False).kind == "cont"
    monkeypatch.setenv("PONE_P_TRACE_B", "1")
    assert PT.key_of(5120, 10240, 5120, 32, False, last=None).kind == "zone"
    assert PT.key_of(5120, 8520, 5120, 32, False, last=True).kind == "zone_p"
    assert PT.key_of(0, 724, 1024, 32, False, last=None).kind == "zone_p_cold"
    assert PT.key_of(0, 1024, 1024, 32, False, last=None).kind == "zone_cold"
    assert PT.key_of(5632, 9032, 5120, 32, False, last=None) is None  # (off the grid: step 4)
    assert PT.key_of(5120, 8520, 5120, 32, False, last=False) is None  # (a partial non-last chunk: eager as before)
    a, b = PT.key_of(5120, 8520, 5120, 32, False, last=None), PT.key_of(10240, 13900, 5120, 32, False, last=None)
    assert a == b  # (one trace for every end of the class)


def test_cut_piece_keys(monkeypatch):
    """DSV41_PFINT_CUTTRACE=1 (trace B): the partial chunk in front of the zone gets "cont_p" / "cold_p" (one key for every end of its
    class); off, or without trace B, it stays eager; full and zone chunks keep their keys"""
    from models.demos.deepseek_v41_flash_d_p.tt import p_trace_set as PT

    monkeypatch.setenv("PONE_P_TRACE_B", "1")
    monkeypatch.delenv("DSV41_PFINT_CUTTRACE", raising=False)
    assert PT.key_of(25600, 29696, 5120, 32, False, last=False) is None
    monkeypatch.setenv("DSV41_PFINT_CUTTRACE", "1")
    a = PT.key_of(25600, 29696, 5120, 32, False, last=False)
    assert a.kind == "cont_p" and a == PT.key_of(15360, 15872, 5120, 32, False, last=False)
    assert PT.key_of(0, 3584, 5120, 32, False, last=False).kind == "cold_p"
    assert PT.key_of(5120, 10240, 5120, 32, False, last=False).kind == "cont"
    assert PT.key_of(5120, 8520, 5120, 32, False, last=None).kind == "zone_p"
    monkeypatch.setenv("PONE_P_TRACE_B", "0")
    assert PT.key_of(25600, 29696, 5120, 32, False, last=False) is None


def test_cut_piece_live_switch(monkeypatch, tmp_path):
    """DSV41_PFINT_CUTTRACE_FILE: the file (0 / 1) wins over the environment while it is readable; unreadable or any other content falls back to the
    environment; unset = the plain environment flag"""
    from models.demos.deepseek_v41_flash_d_p.tt import p_trace_set as PT

    monkeypatch.setenv("PONE_P_TRACE_B", "1")
    monkeypatch.delenv("DSV41_PFINT_CUTTRACE_FILE", raising=False)
    monkeypatch.setenv("DSV41_PFINT_CUTTRACE", "1")
    assert PT.cut_trace_on()
    f = tmp_path / "cuttrace"
    monkeypatch.setenv("DSV41_PFINT_CUTTRACE_FILE", str(f))
    assert PT.cut_trace_on()  # (no file yet: the environment)
    f.write_text("0\n")
    assert not PT.cut_trace_on()
    assert PT.key_of(25600, 29696, 5120, 32, False, last=False) is None  # (switched off: eager)
    f.write_text("1")
    assert PT.key_of(25600, 29696, 5120, 32, False, last=False).kind == "cont_p"
    f.write_text("junk")
    assert PT.cut_trace_on()
    monkeypatch.setenv("DSV41_PFINT_CUTTRACE", "0")
    assert not PT.cut_trace_on()
    f.write_text("1")
    assert (
        PT.cut_trace_on()
    )  # (the file turns it on while the environment is off; the keys then do not exist unless captured at boot)


class _Ring:
    def __init__(self):
        self.planned = {}

    def plan(self, row0, p0, n, valid, owner):
        for q in range(p0, p0 + n, 32):
            self.planned[(q // 32) % 6] = (q, min(q + 32, valid), owner)
        return []


class _Win:
    """a window cache stand-in: book_own_write plans [max(start, ceil32(end) - 192), ceil32(end)) on owner 0, as the real one does for
    a one-chip geometry; book_snapshot: cap = end // 64 * 64"""

    def __init__(self):
        self.ring, self.pin = _Ring(), None
        self.end = self.snap_cap = self.snap_missing = self.rtail_end = None
        self._tail_blocks = self._tail = None

    def skip(self, a, b):
        pass

    def computed(self, a, b):
        self.done = (a, b)

    def _after_ring_write(self, end):
        self.end = end

    def book_own_write(self, start, end):
        b = -(-end // 32) * 32
        lo = max(start, b - 192)
        args = (lo - start, lo, b - lo, end, 0)
        self.ring.plan(*args)
        self._after_ring_write(end)
        return [("ring", args)]

    def book_snapshot(self, end):
        self.snap_cap, self.snap_missing = end // 64 * 64, None

    def eager(self, start, end):  # (what a chunk's Python does)
        b = -(-end // 32) * 32
        lo = max(start, b - 192)
        self.ring.plan(lo - start, lo, b - lo, end, 0)
        self._after_ring_write(end)
        self.computed(start, start + 5120)
        self.snap_cap = end // 64 * 64


def test_host_book_partial_recomputes_at_the_replay_end():
    from models.demos.deepseek_v41_flash_d_p.tt.runners import adapter as AD

    w = _Win()
    st = types.SimpleNamespace(window={0: w}, compress={})
    book = AD._HostBook(st, [0], 10240, 13640, partial=True)
    w.eager(10240, 13640)  # (the capture runs the Python once)
    book.stop()
    assert book.ok and book.booked == [0] and book.snapped == [0]
    ref = _Win()
    ref.eager(20480, 24100)  # (an eager chunk at another start and end)
    w2 = _Win()
    book.apply(types.SimpleNamespace(_kpf_start=1), types.SimpleNamespace(window={0: w2}, compress={}), 20480, 24100)
    assert w2.ring.planned == ref.ring.planned and w2.end == ref.end == 24100
    assert w2.snap_cap == ref.snap_cap and w2.done == ref.done


def test_host_book_partial_refuses_a_recompute_mismatch():
    from models.demos.deepseek_v41_flash_d_p.tt.runners import adapter as AD

    w = _Win()
    st = types.SimpleNamespace(window={0: w}, compress={})
    book = AD._HostBook(st, [0], 10240, 13640, partial=True)
    w.ring.plan(0, 13440, 64, 13640, 1)  # (a plan call the recompute does not make: another owner)
    w._after_ring_write(13640)
    book.stop()
    assert not book.ok and "plan calls" in book.why


def test_ring_carry_ids_prewritten_before_a_traced_chunk(monkeypatch):
    """§15.4 (trace B step 3, PONE_P_TRACE_RING_CARRY=1): a ring-carry chunk's carry ids go to F-S10's table(s) before its capture /
    replay (one write per table); layers sharing a table with other ids refuse (the eager path rewrites the table between them)
    """
    import torch

    from models.demos.deepseek_v41_flash_d_p.tt.runners import adapter as AD

    class Tb:
        def __init__(self):
            self.wrote = []

        def write_carry_ids(self, ids):
            self.wrote.append(tuple(ids.tolist()))

    t1, t2 = Tb(), Tb()

    def cache(tb, ids):
        return types.SimpleNamespace(tables=tb, carry_ids_at=lambda s, v=ids: torch.tensor(v))

    st = types.SimpleNamespace(window={0: cache(t1, [1, 2]), 1: cache(t1, [1, 2]), 2: cache(t2, [7, 8])})
    assert AD._prewrite_carry_ids(st, 15360, (0, 1, 2)) is None
    assert t1.wrote == [(1, 2)] and t2.wrote == [(7, 8)]
    st.window[1] = cache(t1, [1, 3])
    assert "differ" in AD._prewrite_carry_ids(st, 15360, (0, 1))
    for k in ("PONE_P_TRACE_RING_CARRY", "DS41_RING_CARRY_FIXED"):
        monkeypatch.delenv(k, raising=False)
    assert not AD._ring_carry_traced() and AD._ring_carry_blocked()
    monkeypatch.setenv("PONE_P_TRACE_RING_CARRY", "1")
    assert AD._ring_carry_traced() and not AD._ring_carry_blocked()
    monkeypatch.setenv(
        "DS41_RING_CARRY_FIXED", "0"
    )  # (no fixed read: the capture path is the eager one, nothing to pre-write)
    assert not AD._ring_carry_traced() and not AD._ring_carry_blocked()


def test_trace_b_final_chunk_keeps_its_last_output(monkeypatch):
    """§15.5: under PONE_P_TRACE_B a final / zone chunk with keep_last_out is traceable on its own key (kind "+out": the capture keeps
    the last layer's output); a non-last chunk with keep_last_out and the flag off stay refused"""
    from models.demos.deepseek_v41_flash_d_p.tt import p_trace_set as PT

    ok = dict(
        acks=False,
        vis=False,
        gap_feed=False,
        first_layer=0,
        host_ids=True,
        dev_ids=False,
        trace_safe=True,
        engram_ok=True,
    )
    monkeypatch.delenv("PONE_P_TRACE_B", raising=False)
    key, why = PT.chunk_key(5120, 32, 10240, 13640, None, False, keep_last_out=True, win_sig=((), (0,)), **ok)
    assert key is None and why.startswith("keep_last_out")
    monkeypatch.setenv("PONE_P_TRACE_B", "1")
    key, why = PT.chunk_key(5120, 32, 10240, 13640, None, False, keep_last_out=True, win_sig=((), (0,)), **ok)
    assert why is None and key.kind == "zone_p+out"
    assert (
        PT.chunk_key(5120, 32, 10240, 13640, None, False, keep_last_out=False, win_sig=((), (0,)), **ok)[0].kind
        == "zone_p"
    )
    key, why = PT.chunk_key(5120, 32, 10240, 15360, False, False, keep_last_out=True, win_sig=((), (0,)), **ok)
    assert key is None and why.startswith("keep_last_out")  # (a non-last chunk: the caller never takes its output)


def test_start_class_keys(monkeypatch):
    """§15.6: PONE_P_TRACE_START_CLASS=1 (with PONE_P_TRACE_B) keys off-grid starts on the 512 grid per (start mod chunk, start mod 192);
    without it, or off the 512 grid, they stay eager; on-grid keys are unchanged"""
    from models.demos.deepseek_v41_flash_d_p.tt import p_trace_set as PT

    monkeypatch.setenv("PONE_P_TRACE_B", "1")
    monkeypatch.delenv("PONE_P_TRACE_START_CLASS", raising=False)
    assert PT.key_of(1536, 2236, 1024, 32, False, last=None) is None
    monkeypatch.setenv("PONE_P_TRACE_START_CLASS", "1")
    a = PT.key_of(1536, 2236, 1024, 32, False, last=None)
    assert a.kind == "zone_p@512" and a.ring == 1536 % 192
    b = PT.key_of(
        1536 + 3 * 1024, 1536 + 3 * 1024 + 300, 1024, 32, False, last=None
    )  # (+3072: same class, same mod 192)
    assert b == a
    c = PT.key_of(2560, 3000, 1024, 32, False, last=None)  # (same class, another ring bucket)
    assert c.kind == a.kind and c.ring != a.ring and c != a
    assert PT.key_of(1536, 2560, 1024, 32, False, last=False).kind == "cont@512"
    assert PT.key_of(1600, 2300, 1024, 32, False, last=None) is None  # (off the 512 grid)
    on = PT.key_of(5120, 10240, 5120, 32, False, last=False)
    assert on.kind == "cont" and on.ring == -1  # (on the grid: as before)


def test_pin_and_snapshot_guards(monkeypatch):
    """§15.8: a chunk that writes a window cache's snapshot pin (near max_seq - chunk; host-baked copies) and a partial chunk whose served
    snapshot starts before it (host-baked snapshot codes) are not traced, at 5120 and 1024, incl. a request ending near 1M
    """
    import types

    from models.demos.deepseek_v41_flash_d_p.tt import p_trace_set as PT
    from models.demos.deepseek_v41_flash_d_p.tt.runners import adapter as AD

    monkeypatch.delenv("DS41_KV_BLOCK_SIZE", raising=False)
    M = 1 << 20  # (max_seq 1M)

    def st(chunk, pin=True):
        c = types.SimpleNamespace(pin=object() if pin else None, pin_at=M - chunk if pin else None)
        return types.SimpleNamespace(window={0: c, 20: types.SimpleNamespace(pin=None, pin_at=None)})

    s5, s1 = st(5120), st(1024)
    pa5, pa1 = M - 5120, M - 1024
    # 5120: the pin is [pa5 - 128, pa5)
    assert AD._pin_writes(s5, pa5 - 5120, pa5 - 64, 5120)  # (a partial final chunk reaching into the pin span)
    assert AD._pin_writes(s5, pa5 - 5120, pa5, 5120)  # (the full chunk ending at pin_at)
    assert not AD._pin_writes(
        s5, pa5, M, 5120
    )  # (the chunk at pin_at: its rows are at or past pin_at; it reads the pin, writes none)
    assert AD._pin_writes(s5, pa5 - 2048, pa5 - 100, 5120)  # (a partial final chunk at an off-grid start)
    assert not AD._pin_writes(s5, pa5 - 5120, pa5 - 128, 5120)  # (ends exactly where the pin span starts)
    assert not AD._pin_writes(s5, pa5 - 10240, pa5 - 5120, 5120)
    assert not AD._pin_writes(s5, 0, 3000, 5120) and not AD._pin_writes(st(5120, pin=False), pa5 - 5120, pa5, 5120)
    # 1024: the pin is [pa1 - 128, pa1)
    assert AD._pin_writes(s1, pa1 - 1024, pa1 - 100, 1024)
    assert not AD._pin_writes(s1, pa1 - 2048, pa1 - 1024, 1024) and not AD._pin_writes(s1, 4096, 4600, 1024)
    # the served snapshot [cap - 128, cap), cap = run_end // 64 x 64, of a PARTIAL chunk
    assert AD._snap_outside(10240, 10340, 5120)  # (cap 10304: [10176, 10304) starts before 10240)
    assert not AD._snap_outside(10240, 10240 + 191, 5120)  # (cap 10368: [10240, 10368) is the chunk's own)
    assert not AD._snap_outside(10240, 15360, 5120)  # (full)
    assert AD._snap_outside(0, 100, 5120) and not AD._snap_outside(0, 2000, 5120)  # (zone_p_cold of a tiny request)
    assert AD._snap_outside(4096, 4096 + 100, 1024) and not AD._snap_outside(
        4096, 4096 + 150, 1024
    )  # (cap 4160 / 4224)
    assert AD._snap_outside(pa5 - 5120, pa5 - 5120 + 64, 5120)
    ok = dict(
        acks=False,
        vis=False,
        gap_feed=False,
        keep_last_out=False,
        first_layer=0,
        host_ids=True,
        dev_ids=False,
        trace_safe=True,
        engram_ok=True,
        win_sig=((), (0,)),
    )
    monkeypatch.setenv("PONE_P_TRACE_B", "1")
    monkeypatch.delenv("PONE_P_TRACE_PIN", raising=False)
    s0 = (pa5 - 128) // 5120 * 5120  # (the on-grid chunk holding the pin span)
    assert AD._pin_writes(s5, s0, pa5 - 64, 5120)
    base, why = PT.chunk_key(5120, 32, s0, pa5 - 64, None, False, **ok)
    assert base is not None and base.kind == "zone_p", (base, why)
    key, why = PT.chunk_key(5120, 32, s0, pa5 - 64, None, False, pin_write=True, **ok)
    assert key is None and why.startswith("writes the snapshot pin")
    key, why = PT.chunk_key(5120, 32, 10240, 10340, None, False, snap_outside=True, **ok)
    assert key is None and why.startswith("partial chunk whose snapshot starts before it")
    key, why = PT.chunk_key(5120, 32, 10240, 15360, False, False, pin_write=True, **ok)  # (full chunks too)
    assert key is None


def test_start_class_sizes_scope(monkeypatch):
    """c8 (coordinator 12-04): PONE_P_TRACE_START_CLASS_SIZES=1024 keys off-grid starts at 1024 only (the lane's APC hits); a 5120 chunk at an
    off-grid start stays eager; empty = every size (the default, as before)"""
    from models.demos.deepseek_v41_flash_d_p.tt import p_trace_set as PT

    monkeypatch.setenv("PONE_P_TRACE_B", "1")
    monkeypatch.setenv("PONE_P_TRACE_START_CLASS", "1")
    monkeypatch.delenv("PONE_P_TRACE_START_CLASS_SIZES", raising=False)
    assert PT.key_of(1536, 2236, 1024, 32, False, last=None).kind == "zone_p@512"
    assert PT.key_of(12800, 15000, 5120, 32, False, last=None).kind == "zone_p@2560"
    monkeypatch.setenv("PONE_P_TRACE_START_CLASS_SIZES", "1024")
    assert PT.key_of(1536, 2236, 1024, 32, False, last=None).kind == "zone_p@512"
    assert PT.key_of(12800, 15000, 5120, 32, False, last=None) is None
    assert PT.key_of(10240, 15360, 5120, 32, False, last=False).kind == "cont"  # (on-grid keys unchanged)
    monkeypatch.setenv("PONE_P_TRACE_START_CLASS", "0")
    assert PT.key_of(1536, 2236, 1024, 32, False, last=None) is None


def test_kept_output_kind_with_pin():
    """[M .46 c9 10:30Z]: 'zone_p@2048+out+pin' (PONE_P_TRACE_PIN after '+out') must keep the last output; endswith('+out') missed it"""
    from models.demos.deepseek_v41_flash_d_p.tt.runners import adapter as AD

    for kind in ("zone_p+out", "zone_p+out+pin", "zone_p@2048+out+pin", "zone_cold+out", "zone_p_cold+out+pin"):
        assert AD._keeps_out(kind), kind
    for kind in ("zone_p", "zone_p+pin", "cont+pin", "zone_cold", "cold", "zone_p@512+pin"):
        assert not AD._keeps_out(kind), kind


def test_win_sig_marks_a_pin_sourced_carry():
    """c9 review (coordinator 12-04): a layer whose carry at ``start`` comes from the PIN (attention._carry_ring: start == pin_at, the
    ring not holding the rows) gets a third win-sig part, so such a chunk never replays a trace whose fixed read baked the ring's buffer
    (or the reverse); without a pin-sourced carry the win sig is unchanged (old keys stay valid)"""
    import types

    from models.demos.deepseek_v41_flash_d_p.tt.runners import adapter as AD

    ring, pin = object(), object()

    def cache(masked=False, kept=False, pin_at=None):
        return types.SimpleNamespace(
            carry_masked=lambda s: masked,
            _kept=lambda s: kept,
            ring=ring,
            pin=pin,
            pin_at=pin_at,
            _carry_ring=lambda s, pa=pin_at: pin if s == pa else ring,
        )

    st = types.SimpleNamespace(window={0: cache(), 1: cache(), 20: cache(masked=True)})
    assert AD._win_sig(st, 15360) == ((20,), ())  # (ring carries: unchanged form)
    st_p = types.SimpleNamespace(
        window={0: cache(pin_at=15360), 1: cache(pin_at=15360), 20: cache(masked=True, pin_at=15360)}
    )
    assert AD._win_sig(st_p, 15360) == ((20,), (), (0, 1))  # (layers 0 / 1 read the pin; 20 masked: no read)
    assert AD._win_sig(st_p, 10240) == ((20,), ())
    assert AD._win_sig(st_p, 0) == ((20,), ())  # (start 0: no carry)
    kept_ = types.SimpleNamespace(window={0: cache(kept=True, pin_at=15360)})
    assert AD._win_sig(kept_, 15360) == ((), (0,))  # (a kept tail is the carry, not the pin)


class _Dev:
    """a fake device allocator for the kept-output tests: tensors with addresses; buffer nodes while a graph capture is open"""

    def __init__(self):
        self.next, self.live, self.graph, self.log = 0x1000, {}, None, []

    def new(self, shape, dtype="bf16", layout="TILE"):
        t = _DT(self, self.next, tuple(shape), dtype, layout)
        self.next += 0x100
        self.live[t.a] = t
        if self.graph is not None:
            self.graph.append(_node("buffer_allocate", t.a, 64))
        return t

    def free(self, t):
        if self.live.pop(t.a, None) is not None and self.graph is not None:
            self.graph.append(_node("buffer_deallocate", t.a))


class _DT:
    def __init__(self, dev, a, shape, dtype, layout):
        self.dev, self.a, self.shape, self.dtype, self.layout, self.v = dev, a, shape, dtype, layout, None

    def memory_config(self):
        return "DRAM"

    def buffer_address(self):
        return self.a

    def is_allocated(self):
        return self.a in self.dev.live


class _H:
    def __init__(self, streams, pre, stats=None):
        self.streams, self.pre, self.stats = streams, pre, stats


def _kept_rig(monkeypatch, rows=4):
    """a DS41PrefillRuntime with a fake ttnn / model / device: P traces on, nothing captured (the boot warm)"""
    from models.demos.deepseek_v41_flash_d_p.tt import p_trace_set as PTP
    from models.demos.deepseek_v41_flash_d_p.tt.runners import adapter as AD

    monkeypatch.delenv("PONE_P_TRACE_RING_CARRY", raising=False)
    dev = _Dev()
    m = types.ModuleType("ttnn")

    def begin_graph(mode):
        dev.graph = []

    def end_graph():
        g, dev.graph = dev.graph, None
        return g

    m.graph = types.SimpleNamespace(
        RunMode=types.SimpleNamespace(NORMAL="normal"), begin_graph_capture=begin_graph, end_graph_capture=end_graph
    )
    m.begin_trace_capture = lambda mesh, cq_id: (dev.log.append("begin"), 7)[1]
    m.end_trace_capture = lambda mesh, tid, cq_id: dev.log.append("end")
    m.execute_trace = lambda mesh, tid, cq_id, blocking: dev.log.append(("exec", tid))
    m.release_trace = lambda mesh, tid: None
    m.Shape = tuple
    m.uint32, m.ROW_MAJOR_LAYOUT = "u32", "RM"
    m.ShardTensor2dMesh = lambda *a, **k: None
    m.from_torch = lambda *a, **k: "host"
    m.copy_host_to_device_tensor = lambda h, t: None
    m.allocate_tensor_on_device = lambda shape, dtype, layout, d, mc: dev.new(shape, dtype, layout)

    def copy(src, dst):
        assert src.is_allocated() and dst.is_allocated() and src.shape == dst.shape and src.dtype == dst.dtype
        dst.v = src.v
        dev.log.append(("copy", src.a, dst.a))

    m.copy = copy

    class Model:
        vocab, sp, chunk = 100, 2, 8

        def embed(self, _, start, dev_ids=None):
            return _H(dev.new((1, 1, rows, 16)), dev.new((1, 1, rows, 24), "f32"))

        def layer(self, i, h, start, st, end=None):
            o = _H(dev.new((1, 1, rows, 16)), dev.new((1, 1, rows, 24), "f32"))
            o.streams.v = (h.streams.v or 0) + 1
            return o

        def free(self, h):
            dev.free(h.streams)
            dev.free(h.pre)

        def end_chunk(self, st):
            pass

    rt = object.__new__(AD.DS41PrefillRuntime)
    rt._ttnn, rt.model, rt.mesh_device = m, Model(), types.SimpleNamespace(shape=(2, 4))
    rt.config, rt.layer_ids = types.SimpleNamespace(chunk_size=8), [0, 1]
    rt.ptraces = PTP.PTraceSet("mesh", ttnn=m, cs=None, log=lambda *_: None)
    rt.ptraces.graph_check = True
    rt.ptrace_capture, rt._ptrace_books, rt.ptrace_why = False, {}, {}
    rt._kept, rt._kept_bad = {}, set()
    rt.last_out, rt.last_out_traced, rt.last_out_key = None, False, None
    rt._ptrace_ids = dev.new((2, 4), "u32", "RM")
    return rt, dev, PTP


def _final_h(rt, dev, v=5):
    h = _H(dev.new((1, 1, 4, 16)), dev.new((1, 1, 4, 24), "f32"))
    h.streams.v = v
    return h


def test_kept_output_buffer_allocated_in_the_warm_only(monkeypatch, expect_error):
    """c9z trackgate [M .46 g4k2]: the kept output's persistent DevH per size is allocated by the size's first eager final in the boot
    warm (P traces on, nothing captured): its copy program built there, last_out = the buffer (never freed by the caller); a later eager
    final hands over its own output as before; no allocation after a capture or inside one (eager finals then keep their own output)
    """
    rt, dev, PTP = _kept_rig(monkeypatch)
    h = _final_h(rt, dev, 5)
    rt._keep_eager(h)
    kb = rt._kept[8]
    assert rt.last_out is kb and rt.last_out_traced and rt.last_out_key is None
    assert not h.streams.is_allocated() and not h.pre.is_allocated() and kb.streams.v == 5
    assert [x[0] for x in dev.log if isinstance(x, tuple)] == ["copy", "copy"]
    h2 = _final_h(rt, dev, 6)
    rt._keep_eager(h2)  # (the buffer exists: the eager final's own output, the caller's to free)
    assert rt.last_out is h2 and not rt.last_out_traced and rt._kept[8] is kb and kb.streams.v == 5 and not rt._kept_bad
    rt.config.chunk_size = 16  # (another size's first final AFTER a capture: no persistent allocation)
    rt.ptraces.traces[PTP.TraceKey(8, "cold", False, -1)] = object()
    n_live = len(dev.live)
    h3 = _final_h(rt, dev, 7)
    rt._keep_eager(h3)
    assert rt.last_out is h3 and not rt.last_out_traced and 16 not in rt._kept and len(dev.live) == n_live + 2
    rt.ptraces.traces.clear()
    PTP.CAPTURING[0] = True
    try:
        with expect_error(RuntimeError, "boot warm"):
            rt._kept_into(_final_h(rt, dev))
    finally:
        PTP.CAPTURING[0] = False
    rt.ptraces = None  # (P traces off: the default path, unchanged)
    h4 = _final_h(rt, dev, 8)
    rt._keep_eager(h4)
    assert rt.last_out is h4 and not rt.last_out_traced and 16 not in rt._kept


def test_kept_output_spec_mismatch_keeps_the_size_eager(monkeypatch):
    """a second warm final of the size whose output has other specs: the size is marked and its final keys run eager (a trace cannot
    copy into a buffer of another shape)"""
    rt, dev, PTP = _kept_rig(monkeypatch)
    rt._keep_eager(_final_h(rt, dev))
    odd = _H(dev.new((1, 1, 2, 16)), dev.new((1, 1, 2, 24), "f32"))
    rt._keep_eager(odd)
    assert rt.last_out is odd and not rt.last_out_traced and rt._kept_bad == {8}
    rt.ptrace_capture = True
    key = PTP.TraceKey(8, "zone_p+out", False, -1)
    st = types.SimpleNamespace(window={}, compress={})
    assert rt._ptrace_chunk(key, st, 16, 20, torch_ids()) is False
    assert rt.ptrace_why == {"kept output specs differ across finals": 1} and not rt.ptraces.traces


def torch_ids():
    import torch

    return torch.zeros(8, dtype=torch.int64)


def test_no_capture_leaves_a_live_allocation(monkeypatch):
    """c9z trackgate [M .46 g4k2]: a final '+out' key's capture copies the last layer's output into the size's persistent kept DevH and
    frees it inside the trace: every buffer allocated in the capture is freed in it (the graph check finds none kept, and the device
    allocator holds the same buffers before and after); after the replay last_out is the kept DevH with last_out_key = the key (the wire's
    +fin lookup). A size with no kept buffer (no warm final): its final key runs eager, nothing captured"""
    rt, dev, PTP = _kept_rig(monkeypatch)
    st = types.SimpleNamespace(window={}, compress={})
    key = PTP.TraceKey(8, "zone_p+out+pin", False, -1)
    rt.ptrace_capture = True
    assert rt._ptrace_chunk(key, st, 16, 20, torch_ids()) is False  # (no warm final yet: refused before any write)
    assert rt.ptrace_why == {"kept output not preallocated": 1} and not rt.ptraces.traces
    rt._keep_eager(_final_h(rt, dev))  # (the boot warm's eager final)
    kb = rt._kept[8]
    live0 = set(dev.live)
    for k in (key, PTP.TraceKey(8, "cont", False, -1)):  # (a final key and a plain one)
        dev.log.clear()
        assert rt._ptrace_chunk(k, st, 16, 20, torch_ids()) is True
        rec = rt.ptraces.traces[k]
        assert (
            rec.out is None and rec.kept == []
        ), rec.kept  # (graph check: nothing allocated in the capture outlives it)
        assert set(dev.live) == live0, sorted(set(dev.live) ^ live0)
        assert dev.log[0] == "begin" and ("exec", 7) in dev.log
        copies = [x for x in dev.log[: dev.log.index("end")] if isinstance(x, tuple) and x[0] == "copy"]
        assert [c[2] for c in copies] == (
            [kb.streams.a, kb.pre.a] if k is key else []
        )  # (inside the capture, into the buffer)
    assert kb.streams.v == 2  # (embed -> 2 layers: the capture's copy wrote the persistent buffer)
    rt.last_out = None
    assert rt._ptrace_chunk(key, st, 21 * 8, 21 * 8 + 4, torch_ids()) is True  # (a replay)
    assert rt.last_out is kb and rt.last_out_traced and rt.last_out_key == key
    assert rt._ptrace_chunk(PTP.TraceKey(8, "cont", False, -1), st, 32, 40, torch_ids()) is True
    assert rt.last_out_key == key  # (a non-final chunk leaves the final's key alone)
