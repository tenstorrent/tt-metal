"""F348 (owner 2026-12-07, DeepSeek-V4.1 MO.1): an agent's gate --check never re-measures a gate whose every unit
already passed, unless it says why."""

from models.demos.common.bringup.core import gate as G

STALE = "stale (passed on other code under test or command: runs again)"


def _status(monkeypatch, states):
    monkeypatch.setattr(G, "delta_status", lambda spec, ledger, tid: [(f"T.1#u{i}", s) for i, s in enumerate(states)])


def test_every_unit_passed_on_other_code_is_refused(monkeypatch):
    _status(monkeypatch, [STALE] * 11)
    why = G.passed_rerun_refusal(None, None, "T.1")
    assert why and "F348" in why and "restore the code" in why and "--rerun-passed" in why


def test_a_reason_or_fresh_lets_it_run(monkeypatch):
    _status(monkeypatch, [STALE] * 3)
    assert G.passed_rerun_refusal(None, None, "T.1", why="the kernel changed after the gate") is None
    assert G.passed_rerun_refusal(None, None, "T.1", fresh=True) is None


def test_real_work_is_not_refused(monkeypatch):
    for states in ([STALE, "not run"], [STALE, "FAIL at 2026-12-07T21:00:00"], ["kept (PASS at x)", STALE], []):
        _status(monkeypatch, states)
        assert G.passed_rerun_refusal(None, None, "T.1") is None, states
