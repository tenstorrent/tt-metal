# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""pone G0 (CPU, no device): the split tail zone on the SERVER's grid (PONE_TAIL_STAIR=split, DECISIONS.md 12-03; track sched task 1).

The server's P chunks come from the plugin's step pieces (one P chunk per prefill step) and ``pone_driver.plan_chunks``, not from ``p_tail.zone_plan``.
Split only holds when the piece before the zone ends at the cut floor512(n - R):

* the plugin ends that piece there (capability ``prefill_zone_cut`` from ``pone_driver.plugin_capabilities``; plugin ``scheduler.zone_cut_piece_end``,
  which must equal ``p_tail.piece_end``);
* ``plan_chunks`` splits a multi-chunk FINAL piece at the same cut (a lost start re-planned from below it, a plugin without the step unit);
* the chunks and their zone flags (``p_tail.zone_flag``) then equal ``p_tail.zone_plan(split=True)`` from the request's start (0 or a resume point h);
* a non-final piece that crosses the cut (a plugin without the capability) is counted and logged (``zone_cut_missed``), never fatal.

The last test drives the plugin's REAL vLLM scheduler into ``PPrefill`` (skipped when the plugin with ``zone_cut_piece_end`` and its tests are not
importable: mount ssinghal/pone-sched-plugin over the image's editable install).

Run: python -m pytest --noconftest models/demos/blackhole/deepseek_v41_flash/tests/test_pone_zone_cut_cpu.py (torch, no ttnn).
"""

import importlib
import importlib.util
import sys
from pathlib import Path

import pytest
import torch

from models.demos.blackhole.deepseek_v41_flash.tt import p_tail as PT
from models.demos.blackhole.deepseek_v41_flash.tt import pone_driver as PD

C = 5120
R = 3072
SIZES_A = (5120,)  # Phase A: P's 5120 geometry only (DSV41_PONE_SIZES=5120, composed)
SIZES_ALL = (1024, 2048, 3072, 4096, 5120)
STARTS = (0, 512, 4096, 5120, 10240, 20480)


@pytest.fixture
def split(monkeypatch):
    monkeypatch.setenv("PONE_TAIL_STAIR", "split")
    monkeypatch.delenv("PONE_TAIL_R", raising=False)
    monkeypatch.delenv("PONE_TAIL_RESUME_B", raising=False)


def _zone_plan(n, start):
    """p_tail.zone_plan(split=True) as [(lo, hi, flag)], or None where it refuses the request (a resume whose zone starts at h without the carry)"""
    try:
        return [tuple(c) for c in PT.zone_plan(n, C, R=R, start=start, split=True)]
    except ValueError:
        return None


def _served(n, start, sizes=SIZES_A, cut=True):
    """the server's chunks of a request [start, n): the plugin's pieces (one unit each, ended at the cut by p_tail.piece_end when ``cut``), each
    split by plan_chunks, flagged by p_tail.zone_flag -> [(lo, hi, size, flag)]"""
    out, pos = [], start
    while pos < n:
        end = min(pos + C, n)
        if cut:
            end = PT.piece_end(pos, end, n, C, R=R, split=True)
        for ch in PD.plan_chunks(pos, end, sizes, total=n):
            out.append((ch.lo, ch.hi, ch.size, PT.zone_flag(ch.lo, ch.hi, n, R=R, start=start)))
        pos = end
    return out


# ---- plan_chunks ------------------------------------------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("start", STARTS)
@pytest.mark.parametrize("sizes", [SIZES_A, SIZES_ALL])
def test_final_multi_chunk_piece_follows_the_split_grid(split, start, sizes):
    seen = 0
    for n in range(start + 1, start + 4 * C + 1, 61):
        want = _zone_plan(n, start)
        if want is None:
            continue
        got = PD.plan_chunks(start, n, sizes, total=n)
        assert [(c.lo, c.hi) for c in got] == [(lo, hi) for lo, hi, _ in want], (n, start)
        assert all(
            c.size in sizes and c.size >= c.hi - c.lo and (c.size == min(s for s in sizes if s >= c.hi - c.lo))
            for c in got
        )
        seen += 1
    assert seen > 250


def test_non_final_piece_and_split_off_are_unchanged(split, monkeypatch):
    uniform = [(0, 5120, 5120), (5120, 10240, 5120)]
    assert [
        tuple(c) for c in PD.plan_chunks(0, 10240, SIZES_A, total=10317)
    ] == uniform  # (does not end the sequence: the plugin cuts it)
    assert [tuple(c) for c in PD.plan_chunks(0, 10317, SIZES_A, total=10317)] == [
        (0, 5120, 5120),
        (5120, 7168, 5120),
        (7168, 10317, 5120),
    ]
    assert [tuple(c) for c in PD.plan_chunks(0, 10317, SIZES_A)] == uniform + [
        (10240, 10317, 5120)
    ]  # (no total: as before)
    monkeypatch.setenv("PONE_TAIL_STAIR", "off")
    assert [tuple(c) for c in PD.plan_chunks(0, 10317, SIZES_A, total=10317)] == uniform + [(10240, 10317, 5120)]


# ---- the served grid and its zone flags == zone_plan(split=True) ------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("start", STARTS)
def test_served_grid_and_flags_equal_zone_plan_split(split, start):
    seen = two = 0
    for n in range(start + 1, start + 5 * C + 1, 53):
        want = _zone_plan(n, start)
        if want is None:
            continue
        got = _served(n, start)
        assert [(lo, hi, f) for lo, hi, _, f in got] == want, (n, start)
        assert sum(f is None for *_, f in got) == sum(f is None for *_, f in want)
        uni = _served(n, start, cut=False)
        assert len(got) == len(uni)  # the number of P chunks (= prefill steps) is unchanged
        two += sum(f is None for *_, f in uni) == 2 and sum(f is None for *_, f in got) == 1
        seen += 1
    assert seen > 350 and two > 100  # (many two-zone requests became one-zone ones)


def test_served_grid_examples(split):
    # tail's g2s_a requests (R 3072, chunk 5120)
    assert [(lo, hi) for lo, hi, *_ in _served(10317, 0)] == [(0, 5120), (5120, 7168), (7168, 10317)]
    assert [(lo, hi) for lo, hi, *_ in _served(12017, 0)] == [(0, 5120), (5120, 8704), (8704, 12017)]
    # a resume at h 4096 (n 11216): [4096, 7680) non-zone, [7680, 11216) the one zone chunk
    assert [(lo, hi, f) for lo, hi, _, f in _served(11216, 4096)] == [(4096, 7680, False), (7680, 11216, None)]


def test_resume_b_zone_at_h(split, monkeypatch):
    """apc's contract row 6: with the decoder carry restored at h (PONE_TAIL_RESUME_B=1), a zone may start at h; no cut is needed (z = h)"""
    monkeypatch.setenv("PONE_TAIL_RESUME_B", "1")
    n, h = 12000, 10240
    assert PT.piece_end(h, n, n, C, R=R, split=True) == n
    assert [tuple(c) for c in PD.plan_chunks(h, n, SIZES_A, total=n)] == [(h, n, 5120)]
    assert PT.zone_flag(h, n, n, R=R, start=h, carry_from=h) is None
    with pytest.raises(ValueError):  # allow-pytest.raises: CPU test with --noconftest
        PT.zone_flag(h, n, n, R=R, start=h)  # (without the carry: refused, as zone_plan)


# ---- the plugin capability ---------------------------------------------------------------------------------------------------------------------------------------------


def _caps(monkeypatch, alignment=512):
    monkeypatch.setenv("DSV41_PONE_FABRIC", "0")  # (no ttnn on the CPU host)
    return PD.plugin_capabilities(alignment, PD.PCapacity(step_tokens=C, sizes=SIZES_A))


def test_capability_follows_the_split_switch(monkeypatch):
    monkeypatch.delenv("PONE_TAIL_R", raising=False)
    monkeypatch.setenv("PONE_TAIL_STAIR", "split")
    assert _caps(monkeypatch)["prefill_zone_cut"] == {"rows": R, "unit": C, "grid": 512}
    monkeypatch.setenv("PONE_TAIL_R", "4096")
    assert _caps(monkeypatch)["prefill_zone_cut"]["rows"] == 4096
    monkeypatch.setenv("PONE_TAIL_STAIR", "off")
    assert "prefill_zone_cut" not in _caps(monkeypatch)
    monkeypatch.setenv("PONE_TAIL_STAIR", "split")
    with pytest.raises(ValueError):  # allow-pytest.raises: CPU test with --noconftest
        _caps(monkeypatch, alignment=1024)  # (the cut grid 512 is not on a 1024 alignment)


def test_capability_unset_follows_the_pone_composition(monkeypatch):
    """the capabilities are read at import time, BEFORE pone_wire.compose_env sets the composed flags: an unset PONE_TAIL_STAIR takes the composition's value"""
    from models.demos.blackhole.deepseek_v41_flash.tt import pone_wire as PW

    monkeypatch.delenv("PONE_TAIL_STAIR", raising=False)
    monkeypatch.delenv("DSV41_PONE", raising=False)
    assert "prefill_zone_cut" not in _caps(monkeypatch) and not PD.split_on()
    monkeypatch.setenv("DSV41_PONE", "1")
    composed = dict((n, v) for n, v, _ in PW.composed_flags(dict(DSV41_PONE="1"))).get("PONE_TAIL_STAIR")
    assert PD.split_on() == (composed == "split")
    assert ("prefill_zone_cut" in _caps(monkeypatch)) == (composed == "split")


# ---- PPrefill ---------------------------------------------------------------------------------------------------------------------------------------------------------


class FlagBackend:
    """records every chunk with the zone flag the wire's backend computes (p_tail.zone_flag from the request's start)"""

    def __init__(self):
        self.chunks, self.start, self.total, self.ev = [], {}, {}, 0

    def begin(self, user, rid, start, total, nocommit):
        self.start[user], self.total[user] = int(start), int(total)

    def chunk(self, user, tokens, lo, hi, size, final, vis, want_logits):
        self.ev += 1
        self.chunks.append((lo, hi, size, final, PT.zone_flag(lo, hi, self.total[user], R=R, start=self.start[user])))
        return self.ev

    def wait(self, ev):
        pass

    def first(self, users, want_logits):
        return {u: (7, None) for u in users}

    def drop(self, user):
        pass


def _drive(pp, user, rid, n, start, pieces):
    t = torch.zeros(n, dtype=torch.long)
    for lo, hi in pieces:
        pp.run([(user, t, lo, hi)], {user: n}, {user: hi == n}, {user: rid})


def test_pprefill_runs_the_plugins_pieces_on_the_split_grid(split):
    logs = []
    for n, h in ((10317, 0), (12017, 0), (11216, 4096), (30000, 10240), (25000, 0)):
        be = FlagBackend()
        pp = PD.PPrefill(be, PD.PCapacity(step_tokens=C, sizes=SIZES_A), log=logs.append)
        pieces, pos = [], h
        while pos < n:
            end = PT.piece_end(pos, min(pos + C, n), n, C, R=R, split=True)
            pieces.append((pos, end))
            pos = end
        _drive(pp, 3, f"r{n}", n, h, pieces)
        assert [(lo, hi, f) for lo, hi, _, _, f in be.chunks] == _zone_plan(n, h), n
        assert pp.stats.get("zone_cut_missed", 0) == 0 and pp.stats.get("multi_chunk_steps", 0) == 0
    assert not logs


def test_a_piece_across_the_cut_is_counted_not_fatal(split):
    """a plugin without prefill_zone_cut: uniform 5120 pieces; the zone takes two chunks (still exact: zone_flag), zone_cut_missed counts it"""
    logs = []
    be = FlagBackend()
    pp = PD.PPrefill(be, PD.PCapacity(step_tokens=C, sizes=SIZES_A), log=logs.append)
    _drive(pp, 1, "u", 10317, 0, [(0, 5120), (5120, 10240), (10240, 10317)])
    assert [(lo, hi, f) for lo, hi, _, _, f in be.chunks] == [
        (0, 5120, False),
        (5120, 10240, None),
        (10240, 10317, None),
    ]
    assert pp.stats["zone_cut_missed"] == 1 and len(logs) == 1 and "crosses the zone cut 7168" in logs[0]


def test_lost_start_replanned_from_below_the_cut_splits_the_final_piece(split):
    """A-10: the backend binds at h < start; the final piece [h, n) holds several chunks and plan_chunks cuts it on the split grid"""

    class Lost(FlagBackend):
        def begin(self, user, rid, start, total, nocommit):
            super().begin(user, rid, 0, total, nocommit)
            return 0

    be = Lost()
    pp = PD.PPrefill(be, PD.PCapacity(step_tokens=C, sizes=SIZES_A), log=lambda m: None)
    _drive(pp, 2, "l", 10317, 7168, [(7168, 10317)])
    assert [(lo, hi, f) for lo, hi, _, _, f in be.chunks] == _zone_plan(10317, 0)


# ---- the plugin's rule and its real scheduler ------------------------------------------------------------------------------------------------------------------------


def _plugin_rule():
    sched = pytest.importorskip("vllm_tt_plugin.scheduler")
    if not hasattr(sched, "zone_cut_piece_end"):
        pytest.skip("this vllm_tt_plugin has no zone_cut_piece_end (ssinghal/pone-sched-plugin)")
    return sched.zone_cut_piece_end


def test_plugin_rule_equals_p_tail_piece_end():
    rule = _plugin_rule()
    n_cut = 0
    for total in list(range(1, 4 * C + 2, 37)) + [10317, 12017, 15361, 1_044_480]:
        for pos in range(0, total, 512):
            for budget in (C, 4096, 2048):
                end = min(pos + budget, total)
                want = PT.piece_end(pos, end, total, C, R=R, split=True)
                assert rule(pos, end, total, R, C, 512) == want, (pos, end, total)
                n_cut += want < end
    assert n_cut > 1000


def _plugin_tests():
    """the plugin's own test package (its real-scheduler harness), imported by path under another name (tt-metal has a ``tests`` package too)"""
    import vllm_tt_plugin

    root = Path(vllm_tt_plugin.__file__).resolve().parents[2] / "tests"
    if not (root / "test_prefill_step_unit.py").exists():
        pytest.skip(f"the plugin's tests are not at {root}")
    if "vtt_plugin_tests" not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            "vtt_plugin_tests", root / "__init__.py", submodule_search_locations=[str(root)]
        )
        pkg = importlib.util.module_from_spec(spec)
        sys.modules["vtt_plugin_tests"] = pkg
        spec.loader.exec_module(pkg)
    return importlib.import_module("vtt_plugin_tests.test_prefill_step_unit")


@pytest.mark.parametrize("decoder", [False, True])
def test_real_scheduler_drives_pprefill_on_the_split_grid(split, monkeypatch, decoder):
    """the plugin's real vLLM scheduler with pone's capabilities (step unit + zone cut) -> each prefill step's piece -> PPrefill.run -> the backend's
    chunks and zone flags == zone_plan(split=True); one P chunk per prefill step; with a decoding request the 2:1 cadence holds (no PPP)
    """
    _plugin_rule()
    SU = _plugin_tests()
    monkeypatch.delenv("DSV41_PONE_MAX_PARTIAL", raising=False)
    caps = _caps(monkeypatch)
    s = SU._sched(
        prefill_step_tokens=caps["prefill_step_tokens"],
        prefill_zone_cut=caps["prefill_zone_cut"],
        max_model_len=65536,
        max_num_seqs=6,
    )
    assert s._zone_cut == (R, C, 512)
    if decoder:
        SU._with_decoder(s)
    reqs = {"A": 10317, "B": 12017, "C": 15361, "D2": 8000}
    users = {rid: i for i, rid in enumerate(reqs)}
    for rid, n in reqs.items():
        s.add_request(SU._req(rid, n))
    be = FlagBackend()
    pp = PD.PPrefill(be, PD.PCapacity(step_tokens=C, sizes=SIZES_A), log=lambda m: None)
    per_rid, phases = {rid: [] for rid in reqs}, []
    for _ in range(120):
        phase, sched = SU._step(s)
        phases.append(phase)
        pre = {r: k for r, k in sched.items() if r in reqs}
        if phase == "P":
            assert len(pre) == 1, sched
            ((rid, k),) = pre.items()
            r = s.requests[rid]
            lo, hi, total = r.num_computed_tokens - k, r.num_computed_tokens, reqs[rid]
            u = users[rid]
            n0 = len(be.chunks)
            pp.run([(u, torch.zeros(total, dtype=torch.long), lo, hi)], {u: total}, {u: hi == total}, {u: rid})
            assert len(be.chunks) == n0 + 1  # one P chunk per prefill step
            per_rid[rid].append(be.chunks[-1])
        if all(s.requests[x].num_computed_tokens >= reqs[x] for x in reqs):
            break
    for rid, n in reqs.items():
        assert [(lo, hi, f) for lo, hi, _, _, f in per_rid[rid]] == _zone_plan(n, 0), rid
    two_zone = sum(
        _zone_plan(n, 0) != [(lo, min(lo + C, n), PT.zone_flag(lo, min(lo + C, n), n, R=R)) for lo in range(0, n, C)]
        for n in reqs.values()
    )
    assert (
        pp.stats.get("zone_cut_missed", 0) == 0 and s._zone_cuts == two_zone == 4
    )  # (every request here is a two-zone one on the uniform grid)
    if decoder:
        run = "".join(phases)
        assert "PPP" not in run and "D" in run
