# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of DSV41_PH_HIT_BUDGET's pure parts (tt/pone_wire.py): the pair order (served share, ties in scan order) and the budget stop rule
(trace region, DRAM margin, cap), so a budget that does not fit skips pairs instead of allocating.

    python -m pytest --noconftest -p no:cacheprovider -q tests/test_ph_budget_cpu.py
"""

from models.demos.blackhole.deepseek_v41_flash.tt import pone_wire as PW


def _first():
    c, ring = 5120, 192
    first = {}
    for h in range(2560, 2560 + 15360 + 1, 512):
        first.setdefault((h % c, h % ring if h % c else -1), h)
    return first


def test_order_follows_the_served_share():
    first = _first()
    assert len(first) == 28
    pairs = PW.ph_budget_pairs(first, lambda h, n: True)
    assert len(pairs) == 56 and len(set(pairs)) == 56
    shares = [PW.PH_HIT_PRIOR.get(((h % 5120), (h % 192 if h % 5120 else -1), sx), 0.0) for h, n, sx in pairs]
    assert shares == sorted(shares, reverse=True)
    h, n, sx = pairs[0]
    assert (h % 5120, sx) == (0, 2000) and n == h + 2000  # (the aligned class <= R: the largest share)
    assert pairs[1][0] % 5120 == 0 and pairs[1][2] == 3300  # (then the aligned class > R)


def test_ties_keep_scan_order_and_fits_filters():
    first = {(512, 0): 512, (1024, 0): 1024, (0, -1): 5120}
    prior = {}  # (no share: all tied)
    pairs = PW.ph_budget_pairs(first, lambda h, n: n - h <= 2688, prior=prior)
    assert pairs == [(512, 2512, 2000), (1024, 3024, 2000), (5120, 7120, 2000)]


def test_budget_stop_rule():
    stop = PW.ph_budget_stop
    assert stop(20.0, 80.0, 1.9, 4.0, 66.0, 0.0, 0.0) is None
    assert "trace region" in stop(5.0, 80.0, 1.9, 4.0, 66.0, 0.0, 0.0)
    assert "DRAM free" in stop(20.0, 60.0, 1.9, 4.0, 66.0, 0.0, 0.0)
    assert "cap" in stop(20.0, 80.0, 1.9, 4.0, 66.0, 9.0, 10.0)
    assert stop(20.0, 80.0, 1.9, 4.0, 66.0, 8.0, 10.0) is None


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("DSV41_PH_HIT_BUDGET", raising=False)
    assert not PW.ph_hit_budget_on()
    monkeypatch.setenv("DSV41_PH_HIT_BUDGET", "1")
    assert PW.ph_hit_budget_on()


def test_low_dram_message_names_free_margin_and_skips():
    m = PW.ph_low_dram_message(64.3, 66.0, 9)
    assert (
        "ERROR" in m
        and "64.3" in m
        and "66" in m
        and "ALL P chunk traces skipped" in m
        and "9 capture requests" in m
        and "1.7" in m
    )


def test_stats_line_carries_the_skip(monkeypatch):
    monkeypatch.setenv("PONE_WIRE_STATS_EVERY", "1")
    lines = []
    w = PW.PoneBackend.__new__(PW.PoneBackend)
    w.log = lines.append
    w.stats = {"finish_traced": 0, "finish_eager": 3}
    w._stats_line()
    assert "ptrace_skipped_low_dram" not in lines[-1]  # (the passing case: the line is unchanged)
    w.stats["ptrace_skipped_low_dram"] = 64.3
    w._stats_line()
    assert "'ptrace_skipped_low_dram': 64.3" in lines[-1]
