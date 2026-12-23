# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""lane rf-phost DSV41_PH_ONE_KEYS (tt/ph_keys.py): item parsing and each item's junk request plan (the captured piece is one full chunk:
a mid chunk at the bsel start, the hit's first piece for cont0); the capture pass hook reads nothing when the switch is empty."""

import pytest

from models.demos.blackhole.deepseek_v41_flash.tt import ph_keys as PK
from models.demos.blackhole.deepseek_v41_flash.tt.pone_wire import piece_ends


def test_items(monkeypatch):
    monkeypatch.delenv("DSV41_PH_ONE_KEYS", raising=False)
    assert PK.one_keys() == []
    monkeypatch.setenv("DSV41_PH_ONE_KEYS", "bsel, cont0")
    assert PK.one_keys() == ["bsel", "cont0"]
    monkeypatch.setenv("DSV41_PH_ONE_KEYS", "bsel,nope")
    try:
        PK.one_keys()
        raised = None
    except ValueError as e:
        raised = str(e)
    assert raised is not None and "nope" in raised


@pytest.mark.parametrize("split", ["split", "off"])
@pytest.mark.parametrize("item", ["bsel", "cont0"])
def test_plan_captures_one_full_chunk(monkeypatch, item, split):
    monkeypatch.setenv("PONE_TAIL_STAIR", split)
    monkeypatch.delenv("DSV41_PH_BSEL_AT", raising=False)
    cs = 5120
    h, n, cap = PK.plan(item, cs)
    assert cap % cs == 0 and h <= cap and cap + cs < n
    ends = piece_ends(n, 128 * 9, start=h, chunk=cs)
    los = [h] + ends[:-1]
    full = [(lo, hi) for lo, hi in zip(los, ends) if lo == cap and hi == lo + cs]
    assert len(full) == 1 and full[0][1] < n  # (a non-final full chunk at cap)
    if item == "bsel":
        assert cap >= 522240 and h == 0
    else:
        assert cap == h and h % cs == 0


def test_bsel_at(monkeypatch):
    monkeypatch.setenv("DSV41_PH_BSEL_AT", "527360")
    assert PK.plan("bsel", 5120)[2] == 527360
    monkeypatch.setenv("DSV41_PH_BSEL_AT", "527000")
    try:
        PK.plan("bsel", 5120)
        ok = False
    except AssertionError:
        ok = True
    assert ok
