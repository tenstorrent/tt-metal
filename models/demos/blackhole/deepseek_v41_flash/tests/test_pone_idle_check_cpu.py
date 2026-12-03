# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""pone G0 (CPU): the idle check after a release (pone_driver.idle_check_after_release, DSV41_PONE_IDLE_CHECK=1; the Phase B server smoke's A1).
Off by default; on, it runs the backend's idle_check() only when the release left no request on P and no live model user, and logs one line."""

from types import SimpleNamespace

from models.demos.blackhole.deepseek_v41_flash.tt import pone_driver as PD


class Backend:
    def __init__(self, ok=True):
        self.calls, self.ok = 0, ok

    def idle_check(self):
        self.calls += 1
        return self.ok, "idle ok: pages free per row [1, 1, 1, 1]" if self.ok else "requests 1 reservations [] left"


def _gen(live=(), lives=None, backend=None):
    lc = PD.PLifecycle()
    for u, (rid, total) in (lives or {}).items():
        lc.bind(u, rid, 0, total)
    return SimpleNamespace(
        pp=SimpleNamespace(lc=lc, backend=backend or Backend()), slots=SimpleNamespace(live=set(live))
    )


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("DSV41_PONE_IDLE_CHECK", raising=False)
    g = _gen()
    assert PD.idle_check_after_release(g) is None and g.pp.backend.calls == 0


def test_runs_only_when_nothing_is_held(monkeypatch, capsys):
    monkeypatch.setenv("DSV41_PONE_IDLE_CHECK", "1")
    monkeypatch.setattr(PD, "gen_log", print)
    g = _gen(live={3})
    assert PD.idle_check_after_release(g) is None and g.pp.backend.calls == 0  # (a user still live: decoding)
    g = _gen(lives={2: ("r", 9000)})
    assert PD.idle_check_after_release(g) is None and g.pp.backend.calls == 0  # (a request still on P)
    g = _gen()
    assert PD.idle_check_after_release(g) is True and g.pp.backend.calls == 1
    assert "DSV4.1 pone idle check: ok=True idle ok" in capsys.readouterr().out
    g = _gen(backend=Backend(ok=False))
    assert PD.idle_check_after_release(g) is False
    assert "ok=False requests 1" in capsys.readouterr().out


def test_backend_without_idle_check(monkeypatch):
    monkeypatch.setenv("DSV41_PONE_IDLE_CHECK", "1")
    g = SimpleNamespace(pp=SimpleNamespace(lc=PD.PLifecycle(), backend=object()), slots=SimpleNamespace(live=set()))
    assert PD.idle_check_after_release(g) is None
