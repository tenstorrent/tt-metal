# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""DSV41_PFOPT_HIT_TRACES (CPU only, the pone wire fakes of test_pone_wire_cpu): one main-size APC-hit junk request per start class.

* the list: off by default; on, one h per (h mod 5120, h mod 192) class on the 512 grid (27 off the grid + the aligned one), every h above twice
  the lane's maximum, suffix 2000 (a main-size hit, one partial zone chunk with the tip tap inside it);
* the boot warm runs each as an APC hit (prefix [0, h) on the main size, the request begun AT h, history + parts A / B restored at h, its chunk
  [h, n) on the main size as the zone chunk), like the lane's hits; the lane's own hits are unchanged;
* the capture pass runs them while capturing and stops once the trace region's free MiB falls below DSV41_PFOPT_HIT_FREE_MIN; with
  DSV41_PFOPT_HIT_PREFIX_CAPTURE=0 the prefixes capture nothing.
"""

import pytest

from models.demos.blackhole.deepseek_v41_flash.tests.test_pone_wire_cpu import (  # noqa: F401 (env: the module's fixture)
    CH,
    LANE,
    FakeTraceSet,
    _hooks,
    env,
    mk_lane,
)
from models.demos.deepseek_v41_flash_d_p.tt import p_trace_set as PTS


def _on(env, hits=True):
    for k in (
        "DSV41_PONE_LANE",
        "PONE_WIRE_RESUME",
        "PONE_P_TRACE_LANE_RESUME",
        "PONE_TAIL_RESUME_B",
        "PONE_TAIL",
        "PONE_P_TRACE_B",
    ):
        env.setenv(k, "1")
    env.setenv("PONE_P_TRACE_START_CLASS", "1")
    env.setenv("PONE_P_TRACE_START_CLASS_SIZES", "")
    if hits:
        env.setenv("DSV41_PFOPT_HIT_TRACES", "1")


def _cls(h):
    return (h % CH, h % PTS.RING if h % CH else -1)


def test_main_hits_list(env):
    _on(env, hits=False)
    ft, m, p, st, tl, be = mk_lane()
    assert be._main_hits() == []  # (flag off)
    lane = be._lane_hits()
    env.setenv("DSV41_PFOPT_HIT_TRACES", "1")
    hits = be._main_hits()
    assert len(hits) == 28 and all(n - h == 2000 for h, n in hits)
    assert {_cls(h) for h, _ in hits} == {(q, r) for q in range(512, CH, 512) for r in (0, 64, 128)} | {(0, -1)}
    assert min(h for h, _ in hits) > 2 * 1024 and all(h % 512 == 0 for h, _ in hits)
    assert all(be._request_size(h, n) == CH for h, n in hits)
    assert hits[0][0] % CH == 0 and all(h % CH for h, _ in hits[1:])  # (the aligned class first)
    assert be._lane_hits() == lane  # (the lane's list does not move)
    env.setenv("DSV41_PFOPT_HIT_CLASSES", "4096/0,0/-1,512/128,9999/0")
    assert [_cls(h) for h, _ in be._main_hits()] == [(4096, 0), (0, -1), (512, 128)]
    env.delenv("DSV41_PFOPT_HIT_CLASSES")
    env.setenv("DSV41_PFOPT_HIT_MAX", "5")
    assert len(be._main_hits()) == 5
    env.setenv("DSV41_PFOPT_HIT_SUFFIX", "2000,4000")
    assert len(be._main_hits()) == 10
    env.setenv("PONE_P_TRACE_START_CLASS_SIZES", "1024")
    assert be._main_hits() == []  # (no start classes for the main size: the keys could never exist)
    env.setenv("PONE_P_TRACE_START_CLASS_SIZES", "")
    env.delenv("PONE_TAIL_RESUME_B")
    assert be._main_hits() == []  # (no restored decoder carry: a zone at h is refused)


def test_boot_warm_runs_main_hits_as_apc_hits(env):
    _on(env)
    ft, m, p, st, tl, be = mk_lane()
    _hooks(p)
    be.WARM_REQUESTS = ()
    be.LANE_REQUESTS = ()
    be.warm(0)
    calls = [(c["lo"], c["hi"], c["size"]) for c in p.runtime.calls]
    hits = be._main_hits()
    for h, n in hits:
        assert (h, n, CH) in calls, (h, n)
        assert any(lo == 0 and size == CH for lo, hi, size in calls if hi <= h)
        assert ("seed", CH, h) in p.hooks and ("carryA", CH, h, 20) in p.hooks and ("carryB", CH, h, 20) in p.hooks
    assert be.stats["main_hits"]["requests"] == 28 and be.stats["lane_hits"]["requests"] == 12
    assert not be.req and be.free_slots == [0]
    hit_calls = [c for c in p.runtime.calls if (c["lo"], c["hi"]) in set(hits)]
    assert len(hit_calls) == 28 and all(c["last"] is None and c["keep"] for c in hit_calls)


def _capture(env, be, p):
    rt = p.runtime
    rt.ptraces, rt.ptrace_capture, rt.ptrace_why = FakeTraceSet(), False, {}
    seen = []
    orig = rt.prefill_chunk

    def chunk(*a, **k):
        seen.append((k["actual_start"], k["actual_end"], rt.cur, rt.ptrace_capture))
        return orig(*a, **k)

    rt.prefill_chunk = chunk
    be.TRACE_REQUEST = 5120 + 2560
    be.capture_traces(7)
    return seen


def test_capture_pass_runs_main_hits_while_capturing(env):
    _on(env)
    env.setenv("DSV41_PFOPT_HIT_MAX", "6")
    ft, m, p, st, tl, be = mk_lane()
    _hooks(p)
    seen = _capture(env, be, p)
    hits = [(lo, hi) for lo, hi, size, cap in seen if (lo, hi) in set(be._main_hits()) and size == CH]
    assert hits == be._main_hits() and all(cap for *_, cap in seen)
    assert p.runtime.ptraces.frozen and be.stats["main_hits"]["requests"] == 6


def test_capture_pass_stops_when_the_trace_region_is_full(env):
    _on(env)
    env.setenv("DSV41_PFOPT_HIT_MAX", "8")
    ft, m, p, st, tl, be = mk_lane()
    _hooks(p)
    free = iter([100.0] * 3 + [3.0] * 1000)
    be._trace_free_mib = lambda: next(free)
    env.setenv("DSV41_PFOPT_HIT_FREE_MIN", "4")
    _capture(env, be, p)
    assert be.stats["main_hits"]["requests"] == 3 and not be.req and be.free_slots == [0]


def test_prefix_capture_off(env):
    _on(env)
    env.setenv("DSV41_PFOPT_HIT_PREFIX_CAPTURE", "0")
    env.setenv("DSV41_PFOPT_HIT_MAX", "4")
    ft, m, p, st, tl, be = mk_lane()
    _hooks(p)
    seen = _capture(env, be, p)
    hits = set(be._main_hits())
    mh = [s for s in seen if (s[0], s[1]) in hits]
    assert mh and all(cap for *_, cap in mh)
    # (every main-hit prefix chunk ran with capture off; the lane's hits and the trace-B requests still capture)
    assert any(not cap for *_, cap in seen) and p.runtime.ptrace_capture is False


@pytest.mark.parametrize("flag", ["0", "1"])
def test_lane_hits_unchanged_by_the_flag(env, flag):
    _on(env, hits=flag == "1")
    env.setenv("DSV41_PFOPT_HIT_MAX", "3")
    ft, m, p, st, tl, be = mk_lane()
    _hooks(p)
    be.WARM_REQUESTS = ()
    be.LANE_REQUESTS = ()
    be.warm(0)
    lane_calls = [(c["lo"], c["hi"]) for c in p.runtime.calls if c["size"] == LANE and c["lo"] > 0]
    assert lane_calls == [(h, n) for h, n in be._lane_hits()]
