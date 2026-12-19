# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""DSV41_SRV292_PREHASH: the admission shadow's budget cap follows the flag (20 ms by default instead of DSV41_ADMIT_BUDGET_MS), so an
optional prehash item whose estimate is above 8 ms runs in a long enough device wait; with the flag off nothing changes."""


from models.demos.blackhole.deepseek_v41_flash.tt import admit_shadow as AS
from models.demos.blackhole.deepseek_v41_flash.tt import srv292 as SRV


def _queue():
    t = [0.0]
    return AS.ShadowQueue(cap_ms=8.0, guard_ms=0.5, must_in_budget=False, clock=lambda: t[0]), t


def test_cap_follows_the_flag(monkeypatch):
    monkeypatch.delenv("DSV41_SRV292_PREHASH_SWITCH", raising=False)
    for on, want in (("0", 8.0), ("1", 20.0)):
        monkeypatch.setenv("DSV41_SRV292_PREHASH", on)
        q, _ = _queue()
        q.note_wait(1.0, 24.0)  # (the device was still busy 24 ms after the shadow's 1 ms)
        assert q.budget == want


def test_switch_file(monkeypatch, tmp_path):
    f = tmp_path / "sw"
    f.write_bytes(b"1")
    monkeypatch.setenv("DSV41_SRV292_PREHASH", "0")
    monkeypatch.setenv("DSV41_SRV292_PREHASH_SWITCH", str(f))
    SRV._SW.clear()
    assert SRV.prehash_on() and SRV.admit_cap(8.0) == 20.0
    f.write_bytes(b"0")
    SRV._SW.clear()
    assert not SRV.prehash_on() and SRV.admit_cap(8.0) == 8.0
