# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host-only tests of (M1) vllm_rows RESIDENT_STORE_CAPTURE: a prompt whose last cache boundary H is new stores it on
the way — one pass to the end with the boundary captured (PPPrefill capture_at), that state handed into the slot
(handoff captured=True, no KV) and snapshotted, the final handoff, then the entry built from the snapshot and the
pool's KV below H (model.entry_from) — instead of draining at H, storing and reloading (load_prefix). On the fakes of
test_answer_cache_fake (each slot's "state" is the tokens it consumed: a boundary state taken at the wrong length, an
entry whose KV is not its tokens', a final handoff that claims KV the pool does not hold, all fail their checks)."""
import pytest

pytest.importorskip("vllm_tt_plugin.spec_decode")

import qwen36_resident.tests.test_adaptive_fake as AF
import qwen36_resident.tests.test_answer_cache_fake as AC
import qwen36_resident.tests.test_vllm_rows_fake as F
from qwen36_resident import vllm_adaptive as A
from qwen36_resident import vllm_rows as VR

V = F.V
BLK = AC.BLK


class CapturePP(AC.PrefixPP):
    """PrefixPP + PPPrefill's capture: run / run_from / run_span(capture_at=H) keep the state at H (the first H tokens),
    handoff(captured=True) hands that state (no KV) into the slot. Records every call"""

    can_capture = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.cap, self.calls = None, []

    def reset(self):
        super().reset()
        self.cap = None

    def _take(self, capture_at):
        self.cap = None
        if capture_at is not None:
            assert 0 < capture_at < len(self.ids) and capture_at % BLK == 0, (capture_at, len(self.ids))
            self.cap = list(self.ids[:capture_at])

    def run(self, ids, chunk=None, capture_at=None):
        super().run(ids, chunk=chunk)
        self._take(capture_at)
        self.calls.append(("run", len(self.ids), capture_at))

    def run_from(self, ids, h, chunk=None, drain=True, capture_at=None):
        super().run_from(ids, h, chunk=chunk, drain=drain)
        assert capture_at is None or drain
        self._take(capture_at)
        self.calls.append(("run_from", len(self.ids), h, capture_at))

    def run_span(self, ids, first_chunk, n_tokens, drain=True, chunk=None, capture_at=None):
        super().run_span(ids, first_chunk, n_tokens, drain=drain, chunk=chunk)
        assert capture_at is None or (drain and capture_at >= first_chunk * chunk)
        self._take(capture_at)
        self.calls.append(("run_span", n_tokens, capture_at))

    def load_prefix(self, model, h, slot=None, block_table=None, hist=None):
        super().load_prefix(model, h, slot=slot, block_table=block_table, hist=hist)
        self.calls.append(("load_prefix", h))

    def handoff(self, model, n_tokens, block_table=None, slot=None, from_tokens=0, captured=False):
        if not captured:
            super().handoff(model, n_tokens, block_table=block_table, slot=slot, from_tokens=from_tokens)
            self.calls.append(("handoff", n_tokens, from_tokens))
            return
        assert self.cap is not None and len(self.cap) == n_tokens, "handoff(captured) of a boundary not captured"
        assert from_tokens == n_tokens, "a captured handoff carries no KV"
        assert isinstance(model, F.Contract) and model._obj is self.model
        self.model.hist[slot], self.model.conv_ok[slot] = list(self.cap), True
        self.calls.append(("captured", n_tokens))


def _make(monkeypatch):
    monkeypatch.setattr(AC, "PrefixPP", CapturePP)
    monkeypatch.setattr(F, "PP_API", F.PP_API + ("can_capture",))
    m, pf = AC.make(monkeypatch)
    monkeypatch.setattr(A, "PLAIN_HOLD", 10**6)
    return m, pf, m.engine.pp._obj


def test_miss_stores_its_boundary_in_one_pass(monkeypatch):
    """turn 1 (40 tokens, the PP takes 39): one run to 39 with the boundary 32 captured, its state handed in and an
    entry at 32 built from it with the pool's KV of 0 .. 32 after the final handoff (from 0); no load_prefix. The
    greedy chain is the uncached one; the next turn hits the answer's entry"""
    m, pf, pp = _make(monkeypatch)
    run = AF.Runner(m)
    prompt = [(7 * i + 3) % V for i in range(40)]
    entries = AC.AnswerModel.entries
    toks = AC._turn(run, 0, prompt, 30, plain=True)
    eng, pc = m.engine, m.engine.prefix_cache
    assert pp.calls[:3] == [("run", 39, 32), ("captured", 32), ("handoff", 39, 0)], pp.calls
    assert not [c for c in pp.calls if c[0] == "load_prefix"], pp.calls
    assert pc.peek(prompt + [0]) == 32 and AC.AnswerModel.entries == entries + 1, "the boundary's entry"
    _, entry = pc.lookup(prompt[:33])
    assert entry["hist"] == prompt[:32] and entry["kv"] == prompt[:32], "the entry is the state and KV at 32"
    r = m.slots.res_of[0]
    assert eng.entry_of[r][0] == 32, "the slot's KV below 32 is the entry's (a later entry's parent)"
    run.finish(0)
    turn2 = toks[:-1] + [(5 * i + 1) % V for i in range(9)]
    restores = pf.restores
    AC._turn(run, 0, turn2, 6, plain=True)
    assert pf.restores == restores + 1 and pc.stats["hit_tokens"] >= 64, pc.stats


def test_hit_with_a_new_boundary(monkeypatch):
    """a turn that hits (64, the answer's entry) and reaches a new boundary (96): load_prefix(64), one run_from to the
    end capturing 96, the final handoff from 64 (the restored KV), the entry at 96 taking the hit entry's KV pieces
    (Strata (나) RESIDENT_HOST_SHARE)"""
    monkeypatch.setattr(VR, "HOST_SHARE", True)
    m, pf, pp = _make(monkeypatch)
    run = AF.Runner(m)
    prompt = [(7 * i + 3) % V for i in range(40)]
    toks = AC._turn(run, 0, prompt, 30, plain=True)
    run.finish(0)
    turn2 = toks[:-1] + [(5 * i + 1) % V for i in range(40)]
    n2 = len(turn2) - 1
    H2 = n2 // BLK * BLK
    pp.calls.clear()
    par = getattr(pf, "parent_tokens", 0)
    AC._turn(run, 0, turn2, 6, plain=True)
    h = m.engine.prefix_cache.stats["hit_tokens"]
    assert H2 - 64 >= BLK and h >= 64, (H2, h)
    assert pp.calls[:4] == [
        ("load_prefix", 64),
        ("run_from", n2, 64, H2),
        ("captured", H2),
        ("handoff", n2, 64),
    ], pp.calls
    assert m.engine.prefix_cache.peek(turn2 + [0]) == H2
    assert pf.parent_tokens - par == 64, "the new entry took the hit entry's KV pieces"
    assert getattr(pp, "hists_given", 0) >= 1, "the hit's load_prefix took the restored snapshot's history (다-3)"


def test_flag_off_drains_and_reloads(monkeypatch):
    """RESIDENT_STORE_CAPTURE=0: the miss runs to 32, hands off, stores, reloads (load_prefix 32) and runs the rest"""
    monkeypatch.setattr(VR, "STORE_CAPTURE", False)
    m, pf, pp = _make(monkeypatch)
    run = AF.Runner(m)
    prompt = [(7 * i + 3) % V for i in range(40)]
    AC._turn(run, 0, prompt, 4, plain=True)
    assert [c[0] for c in pp.calls[:5]] == ["run", "handoff", "load_prefix", "run_from", "handoff"], pp.calls
    assert not [c for c in pp.calls if c[0] == "captured"], pp.calls
    assert m.engine.prefix_cache.peek(prompt + [0]) == 32


def test_pp_without_capture_drains_and_reloads(monkeypatch):
    """a PP without the capture buffers (RESIDENT_PREFIX_CAPTURE=0, or an older prefill): the drain path"""
    monkeypatch.setattr(CapturePP, "can_capture", False)
    m, pf, pp = _make(monkeypatch)
    run = AF.Runner(m)
    AC._turn(run, 0, [(7 * i + 3) % V for i in range(40)], 4, plain=True)
    assert "load_prefix" in [c[0] for c in pp.calls] and "captured" not in [c[0] for c in pp.calls], pp.calls


def test_entry_and_taps_after_the_first_token(monkeypatch):
    """(다-3) RESIDENT_DEFER_HOST: the prompt's prefill call ends with its boundary state snapshotted but no entry yet
    (its host copy queued) and its window taps not taken; the next engine call (a decode step) builds both first"""
    m, pf, pp = _make(monkeypatch)
    taps = []
    m.engine.on_taps = lambda r, lo, n, parts=None: taps.append((r, lo, n))
    run = AF.Runner(m)
    prompt = [(7 * i + 3) % V for i in range(40)]
    run.arrive([0], [prompt])
    eng, pc = m.engine, m.engine.prefix_cache
    assert pp.calls[:3] == [("run", 39, 32), ("captured", 32), ("handoff", 39, 0)], pp.calls
    assert pc.peek(prompt + [0]) == 0 and not taps, "built before the first token"
    assert [k for k, _ in eng._pending] == ["taps", "store"], eng._pending
    m.mode = "PLAIN"
    run.step()
    assert pc.peek(prompt + [0]) == 32 and taps == [(m.slots.res_of[0], 0, 39)] and not eng._pending
    r = m.slots.res_of[0]
    assert eng.entry_of[r][0] == 32


def test_defer_off_builds_at_once(monkeypatch):
    """RESIDENT_DEFER_HOST=0: the entry and the taps within the prefill call, as before"""
    monkeypatch.setattr(VR, "DEFER_HOST", False)
    m, pf, pp = _make(monkeypatch)
    taps = []
    m.engine.on_taps = lambda r, lo, n, parts=None: taps.append((r, lo, n))
    run = AF.Runner(m)
    prompt = [(7 * i + 3) % V for i in range(40)]
    run.arrive([0], [prompt])
    assert m.engine.prefix_cache.peek(prompt + [0]) == 32 and len(taps) == 1 and not m.engine._pending


def test_engine_hooks_the_pp_reset():
    """the engine's queue runs before any PP pass: RowsEngine sets the PP's on_reset to its flush (PPPrefill calls it
    at the start of every reset)"""
    from types import SimpleNamespace

    pp = SimpleNamespace(on_reset=None)
    eng = VR.RowsEngine(SimpleNamespace(), pp, None, V, V, 8, 1024)
    assert pp.on_reset == eng.flush_stores
    done = []
    eng.on_taps = lambda *a: done.append(a)
    eng._pending.append(("taps", (3, 0, 10, None)))
    pp.on_reset()
    assert done == [(3, 0, 10, None)] and not eng._pending


def test_a_decode_step_runs_what_the_last_step_left():
    """(다-3) under async scheduling a prompt's first token leaves the engine after the next step's dispatch: a decode
    step's flush (step=True) keeps what was queued since the last dispatch for one more call — a first-token crossing's
    state snapshotted on device now, before the step moves its slot on — and runs what the previous dispatch left; a
    crossing whose snapshot cannot be allocated is dropped; any other flush runs everything"""
    from types import SimpleNamespace

    snaps, fail = [], {7}

    def snapshot_state(r):
        if r in fail:
            raise RuntimeError("out of DRAM")
        snaps.append(r)
        return ("dev", r)

    eng = VR.RowsEngine(
        SimpleNamespace(snapshot_state=snapshot_state), SimpleNamespace(on_reset=None), None, V, V, 8, 1024
    )
    done = []
    eng.on_taps = lambda *a: done.append(("taps",) + a)
    eng.cross_snapshot = lambda r, B, dev=None: done.append(("cross", r, B, dev))
    eng._store = lambda *a, state=None: done.append(("store", a[1], state))
    eng._pending += [("taps", (3, 0, 10, None)), ("cross", (3, 1024)), ("store", ("ids", 512, 3, [0], None, 0, "S"))]
    eng._pending.append(("cross", (7, 2048)))
    eng.flush_stores(step=True)
    assert not done and snaps == [3], (done, snaps)
    assert [k for k, _ in eng._pending] == ["taps", "cross", "store"] and eng._aged == 3, eng._pending
    eng._pending.append(("taps", (4, 0, 20, None)))  # (another prompt's, queued after that dispatch)
    eng.flush_stores(step=True)
    assert done == [("taps", 3, 0, 10, None), ("cross", 3, 1024, ("dev", 3)), ("store", 512, "S")], done
    assert eng._pending == [("taps", (4, 0, 20, None))] and eng._aged == 1
    eng._pending.append(("cross", (5, 1024)))
    eng.flush_stores()
    assert done[-2:] == [("taps", 4, 0, 20, None), ("cross", 5, 1024, None)] and not eng._pending and not eng._aged


def test_first_token_crossing_snapshotted_before_the_step_moves_on(monkeypatch):
    """(다-3) a prompt of whole blocks crosses a boundary with its first-token launch: its state is snapshotted at the
    next decode step's dispatch, before that step moves the slot on, and read to host after it; the answer entry the
    finish leaves is the boundary's (the fake's entry_from checks the state consumed exactly its tokens)"""
    m, pf = AC.make(monkeypatch)
    monkeypatch.setattr(A, "PLAIN_HOLD", 10**6)
    run = AF.Runner(m)
    prompt = [(7 * i + 3) % V for i in range(2 * BLK)]
    run.arrive([0], [prompt])
    m.mode = "PLAIN"
    eng, r = m.engine, m.slots.res_of[0]
    assert eng._pending == [("cross", (r, 2 * BLK))], eng._pending
    took, read = [], []
    snap0, cross0 = pf.snapshot_state, eng.cross_snapshot
    monkeypatch.setattr(pf, "snapshot_state", lambda s: took.append(len(pf.hist[s])) or snap0(s))
    monkeypatch.setattr(eng, "cross_snapshot", lambda r, B, dev=None: read.append(dev is not None) or cross0(r, B, dev))
    run.step()
    assert took == [2 * BLK] and read == [True] and eng.cross[r][0] == 2 * BLK, (took, read)
    for _ in range(3):
        run.step()
    run.finish(0)
    assert eng.answer_stats["entries"] == 1, eng.answer_stats
