# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The DFly2 pass as traces (spec hy4_specs/dfly2_device_spec.md 3.4 R4; WP8: DecodeModel._r4_forms, _r4_pass,
_replay, walk_write's and _walk_queue's choice, set_pass_steps), host only: a DecodeModel shell with a stand-in
drafter, ttnn's trace calls recorded instead of made. No device, no program.

What the board cannot show before it runs (the mock captures nothing): which traces a pass queues and in which order
(section, S x step, verify4; or verify2 alone when every block is one row wide), that a form is launched program by
program until a pass has run it (a capture records and runs nothing: a form is captured only behind a pass that
compiled it) and captured once, and that a model without R4 takes no part in the per-pass steps.
"""

import contextlib

import pytest

from models.experimental.hy4_preview.fused.model import decode_model as DM


class Drafter:
    """The drafter's interface DecodeModel uses in the form of R4 (fused/dfly2 section.py Drafter)."""

    def __init__(self, per_pass=True):
        self.d_in, self.per_pass, self.steps = object(), per_pass, 0

    def set_steps(self, steps):
        assert self.per_pass
        self.steps = int(steps)

    def section_programs(self):
        return [("section", None, None)]

    def step_programs(self):
        return [("step", None, None)]

    def keep_programs(self):
        return [("keep", None, None)]


@pytest.fixture
def model(monkeypatch):
    calls = []
    ids = iter(range(100, 1000))

    def begin(mesh, cq_id=0):
        calls.append(("begin",))
        return next(ids)

    monkeypatch.setattr(DM.ttnn, "begin_trace_capture", begin)
    monkeypatch.setattr(DM.ttnn, "end_trace_capture", lambda mesh, tid, cq_id=0: calls.append(("end", tid)))
    monkeypatch.setattr(
        DM.ttnn, "execute_trace", lambda mesh, tid, cq_id=0, blocking=False: calls.append(("replay", tid))
    )
    monkeypatch.setattr(DM.tracing, "noted", lambda mesh, what: contextlib.nullcontext())
    m = DM.DecodeModel.__new__(DM.DecodeModel)
    m.drafter, m.mesh, m.traced = Drafter(), None, True
    m._r4_traces, m._r4_ran, m._warm_steps = {}, set(), 0
    m.calls = calls

    def launch(after=None, tail=True):
        calls.append(("launch", m.drafter.steps))

    m._launch = launch
    m._r4_form = lambda form: calls.append(("record", form))
    return m


def replays(m):
    names = {tid: form for form, tid in m._r4_traces.items()}
    return [names[c[1]] for c in m.calls if c[0] == "replay"]


def test_forms_of_a_pass(model):
    m = model
    assert m._r4
    m.set_pass_steps(0)
    assert m._r4_forms() == ["verify2"] and m._r4_forms(state=False) == ["verify2_nostate"]
    m.set_pass_steps(3)
    assert m._r4_forms() == ["section", "step", "step", "step", "verify4"]
    with pytest.raises(AssertionError):  # allow-pytest.raises: a host assertion, no device
        m._r4_forms(state=False)


def test_compiled_then_captured_then_replayed(model):
    m = model
    m.set_pass_steps(2)
    m._r4_pass()  # (no pass has run these forms: the pass is launched program by program)
    assert m.calls == [("launch", 2)] and m._r4_ran == {"section", "step", "verify4"} and not m._r4_traces
    m.calls.clear()
    m._r4_pass()  # (compiled: each form captured once (a capture runs nothing), then the pass's traces replayed)
    assert [c for c in m.calls if c[0] == "record"] == [
        ("record", "section"),
        ("record", "step"),
        ("record", "verify4"),
    ]
    assert replays(m) == ["section", "step", "step", "verify4"]
    m.calls.clear()
    m.set_pass_steps(5)  # (another S: the same traces, the step's replayed five times; nothing captured)
    m._r4_pass()
    assert not [c for c in m.calls if c[0] in ("record", "launch")]
    assert replays(m) == ["section"] + ["step"] * 5 + ["verify4"]
    m.calls.clear()
    m.set_pass_steps(0)  # (every block one row wide: the verify alone; its form has not run yet)
    m._r4_pass()
    assert m.calls == [("launch", 0)]
    m.calls.clear()
    m._r4_pass()
    assert [c for c in m.calls if c[0] == "record"] == [("record", "verify2")] and replays(m) == ["verify2"]
    assert m._r4_ready()
    m.calls.clear()
    m._replay(2)  # (time_pass's replays)
    assert replays(m) == ["verify2"]


def test_the_warm_up_compiles_and_captures_every_form(model):
    """PrefillDecodeModel's warm-up in the form of R4: plain passes with S = 1 and S = 0, twice each, leave all four
    forms captured (the step's trace is the same whatever S)."""
    m = model
    for steps in (1, 0, 1, 0):
        m.set_pass_steps(steps)
        m._r4_pass()
    assert set(m._r4_traces) == {"section", "step", "verify4", "verify2"}
    for steps in range(7):
        m.set_pass_steps(steps)
        assert m._r4_ready()


def test_without_r4_the_steps_are_the_drafters_own(model):
    m = model
    m.drafter = Drafter(per_pass=False)
    m.drafter.steps = 6
    assert not m._r4
    m.set_pass_steps(2)  # (a model whose section runs in every pass: no part in the per-pass steps)
    assert m.drafter.steps == 6
    m.drafter = None
    assert not m._r4
    m.set_pass_steps(3)


def test_trace_room_keeps_the_r4_captures():
    """The build's trace check keeps TRACE_DECODE_R4_MB for the decode side when the drafter is attached (five decode
    captures, R4) and TRACE_DECODE_MB otherwise (WP8 review)."""
    from models.experimental.hy4_preview.fused.model import prefill_decode_model as M

    room = M.PrefillDecodeModel._trace_room
    assert M.TRACE_DECODE_R4_MB > M.TRACE_DECODE_MB
    free = 2 * 52 + M.TRACE_DECODE_MB  # (two more stack captures of 52 MB and the plain decode side: just fits)
    room((51, 208), (208 - free, 208), 2, 1)
    with pytest.raises(  # allow-pytest.raises: a host assertion, no device
        AssertionError, match=f"{M.TRACE_DECODE_R4_MB} MB are still to come"
    ):  # allow-pytest.raises: a host assertion, no device
        room((51, 208), (208 - free, 208), 2, 1, M.TRACE_DECODE_R4_MB)
    room((51, 208), (208 - free - (M.TRACE_DECODE_R4_MB - M.TRACE_DECODE_MB), 208), 2, 1, M.TRACE_DECODE_R4_MB)
