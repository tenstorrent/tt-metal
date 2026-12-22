# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of DSV41_PH_EARLY (tt/pone_driver.py PPrefill.run): a new request's first-chunk Engram prepack submitted BEFORE the bind, from
the chunk the plan will cut at the piece's planned start; DSV41_PFINT_EEARLY's after-bind prepack then skipped for the same chunk, and kept
when the bind moved the start (a lost hit) or the flag is off. Host only (test_pone_sched_cpu's FakeBackend + epre hooks).

    python -m pytest --noconftest -p no:cacheprovider -q tests/test_ph_early_cpu.py
"""

import pytest
import torch

from models.demos.blackhole.deepseek_v41_flash.tests.test_pone_sched_cpu import FakeBackend, _cap, _tok
from models.demos.blackhole.deepseek_v41_flash.tt import ph_flags as PF
from models.demos.blackhole.deepseek_v41_flash.tt import pone_driver as PD


class EpreBackend(FakeBackend):
    def __init__(self, lose_to=None):
        super().__init__()
        self.lose_to = lose_to

    def begin(self, user, rid, start, total, nocommit):
        super().begin(user, rid, start, total, nocommit)
        return self.lose_to if self.lose_to is not None else start

    def epre_at(self, user, tokens, lo, hi, size):
        self.calls.append(("epre_at", user, lo, hi, size))
        return 2

    def epre_first(self, user, tokens, lo, hi, size):
        self.calls.append(("epre_first", user, lo, hi, size))
        return 2


@pytest.fixture(autouse=True)
def flags(monkeypatch):
    monkeypatch.delenv("DSV41_PH_LIVE_DIR", raising=False)
    monkeypatch.setenv("DSV41_PFINT_EEARLY", "1")
    PF._CUR.clear()
    yield
    PF._CUR.clear()


@pytest.mark.parametrize("on", ["0", "1"])
def test_early_prepack_before_the_bind(monkeypatch, on):
    monkeypatch.setenv("DSV41_PH_EARLY", on)
    be = EpreBackend()
    pp = PD.PPrefill(be, _cap())
    t = _tok(12000)
    out = pp.run([(3, t, 4096, 7000)], {3: 7000}, {3: True}, {3: "h"})
    assert out[3][0] == 103
    k = be.kinds()
    if on == "1":
        assert k[:3] == ["epre_at", "begin", "chunk"] and "epre_first" not in k
        assert be.calls[0] == ("epre_at", 3, 4096, 7000, 3072) and pp.stats["ph_early_used"] == 1
    else:
        assert k[:3] == ["begin", "epre_first", "chunk"] and "epre_at" not in k


def test_lost_hit_keeps_the_after_bind_prepack(monkeypatch):
    monkeypatch.setenv("DSV41_PH_EARLY", "1")
    be = EpreBackend(lose_to=0)
    pp = PD.PPrefill(be, _cap())
    t = _tok(12000)
    pp.run([(1, t, 4096, 7000)], {1: 7000}, {1: True}, {1: "h"})
    k = be.kinds()
    assert k[:3] == ["epre_at", "begin", "epre_first"] and pp.stats["ph_early_missed"] == 1
    assert ("epre_first", 1, 0, 5120, 5120) in be.calls


def test_continued_pieces_and_live_switch(monkeypatch, tmp_path):
    monkeypatch.setenv("DSV41_PH_LIVE_DIR", str(tmp_path))
    (tmp_path / "DSV41_PH_EARLY").write_text("1")
    be = EpreBackend()
    pp = PD.PPrefill(be, _cap())
    t = _tok(12000)
    PF.refresh()
    pp.run([(2, t, 0, 5120)], {2: 12000}, {2: False}, {2: "c"})
    (tmp_path / "DSV41_PH_EARLY").write_text("0")
    PF.refresh()
    pp.run([(2, t, 5120, 10240)], {2: 12000}, {2: False}, {2: "c"})
    assert [c[0] for c in be.calls if c[0].startswith("epre")] == [
        "epre_at"
    ]  # (a continued piece binds nothing: no prepack here)
    assert torch.is_tensor(t)
