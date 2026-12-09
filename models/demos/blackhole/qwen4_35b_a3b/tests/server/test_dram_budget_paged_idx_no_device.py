# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU, no device (P3h x QWEN4_PAGED_IDX, slice 3b, agent A): ``server/dram_budget.py`` with the paged index pool.

With ``o.pidx`` set the per-lane index slab term is 0 and the pool takes its place: ``pages x paged_idx.page_bytes()`` (90,112 B per page, 11 layers x 8,192 B) on top of the KV pool of the SAME pages, plus the S1 table, the shared
score buffer and the pad / staging transients.  Flag off, ``usage`` and the refusal are what they were (``test_dram_budget_no_device.py`` is untouched and still the pin of that).  The arm page counts of the P3h window
(``window_v3c.sh``: A8 12,512, A4 8,960, A16 12,400 pages, bf16 rows) fit the budget with the static slab and do NOT with the paged index: the cross-lane window must lower them (the test pins the exact counts).
What they cannot prove: that the allocating code (``PagedIdx.alloc_pool`` / ``score_buf``) allocates what the formulas say on silicon (the window's DRAM readings do); the transient terms are upper bounds taken from C's code, not measurements.
"""

import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_dram_budget_no_device as base  # noqa: E402

from models.demos.blackhole.qwen4_35b_a3b.ttnn import paged_idx as pi  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import paged_kv as pk  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import dram_budget as dram  # noqa: E402

GIB = 1 << 30
OLD_KEYS = {"pages", "page_bytes", "pool", "slab", "block_map", "transient", "arena", "other"}
IDX_KEYS = {"idx_page_bytes", "idx_pool", "idx_table", "idx_score", "idx_transient"}
# the window's arms (window_v3c.sh armcfg): B -> (pages, DRAM budget bytes, K-split) with the default bf16 rows (no QWEN4_PAGED_KV_ROW_BYTES)
ARMS = {8: (12512, 26352845586, False), 4: (8960, 21883932115, True), 16: (12400, 26226144051, False)}
TIER = 16000
INDEX_WINS = {
    (8, "1M"),
    (16, "512K"),
    (16, "1M"),
}  # the (B, tier) pairs where the freed slab is more than the index pool of the same pages (F1 rows, catalog budgets)


def o(B, context=TIER, pidx=True):
    return SimpleNamespace(users=32, live=B, mtp_pair_users=None, context=context, pidx=object() if pidx else None)


def arm_env(monkeypatch, B, pages=None):
    base_pages, budget, ksplit = ARMS[B]
    monkeypatch.setenv("QWEN4_PREFIX_CACHE", "1")
    monkeypatch.setenv("QWEN4_QSA_LIVE_LANES", "1")
    monkeypatch.setenv("QWEN4_QSA_KSPLIT", "1" if ksplit else "0")
    monkeypatch.delenv(dram.ROW_ENV, raising=False)
    monkeypatch.setenv(dram.ENV, str(budget))
    monkeypatch.setenv(pk.PAGES_ENV, str(base_pages if pages is None else pages))


def items(u):
    return ("pool", "slab", "block_map", "transient", "arena", "other") + (
        ("idx_pool", "idx_table", "idx_score", "idx_transient") if "idx_pool" in u else ()
    )


def total(u):
    return sum(u[k] for k in items(u))


def test_flag_off_has_no_paged_index_item_and_the_message_is_unchanged(monkeypatch):
    arm_env(monkeypatch, 8, 100000)
    for obj in (
        o(8, pidx=False),
        SimpleNamespace(users=32, live=8, mtp_pair_users=None, context=TIER),
    ):  # pidx None / the attribute absent (every pre-IDX options object)
        u = dram.usage(obj)
        assert set(u) == OLD_KEYS and u["slab"] > 0
    msg = base.refusal(o(8, pidx=False))
    assert "idx" not in msg and "paged index" not in msg
    assert re.search(
        r"pool = 100000 pages x 1408 KiB, arena = 197 records\); set QWEN4_PAGED_KV_PAGES <= [0-9]+, lower", msg
    )


def test_flag_on_replaces_the_slab_by_the_pool_and_adds_the_s1_items(monkeypatch):
    arm_env(monkeypatch, 8)
    off, on = dram.usage(o(8, pidx=False)), dram.usage(o(8))
    assert set(on) == OLD_KEYS | IDX_KEYS
    assert on["slab"] == 0 and off["slab"] > 0
    for k in ("pages", "page_bytes", "pool", "block_map", "transient", "arena", "other"):
        assert on[k] == off[k]  # nothing else moved
    pages, w = on["pages"], TIER // 4 + 32 + 32  # block map width = (ctx + 128) // 4 + 32 index rows per lane
    assert on["idx_page_bytes"] == pi.page_bytes() == 11 * 8192 == 90112
    assert on["idx_pool"] == pi.pool_bytes(pages) == pages * 90112
    assert on["idx_table"] == pi.table_bytes(w)
    width = pi.s1_width(w)
    assert on["idx_score"] == 32 * width * 2
    assert on["idx_transient"] == 32 * width * 2 + pi.stage_bytes(w)
    assert width % pi.S1_COLS == 0 and width >= w


def test_the_pool_term_is_the_allocating_codes_own_arithmetic():
    """``alloc_pool`` is ``zeros(n_pages, 1, 32, 128)`` bf16 per layer: pages x 32 x 128 x 2 B x 11 layers."""
    for pages in (3, 100, 12512):
        assert pi.pool_bytes(pages) == 11 * pages * pi.TILE * pi.DIM * 2
        assert pi.pool_bytes(pages, layers=1) == pages * pi.LAYER_PAGE_BYTES == pages * 8192


@pytest.mark.parametrize("B", sorted(ARMS))
def test_the_window_arm_pages_fit_the_static_slab_but_not_the_paged_index(monkeypatch, B):
    """The finding for the cross-lane window: the v3c arm pages leave 440-565 MiB, the pool of the index needs ~1.1 GB more."""
    arm_env(monkeypatch, B)
    u = dram.check(o(B, pidx=False))  # holds: what W-A runs
    assert 0 < ARMS[B][1] - total(u) < GIB
    msg = base.refusal(o(B))
    assert "idx_pool" in msg and "paged index" in msg
    fit = int(re.search(r"QWEN4_PAGED_KV_PAGES <= ([0-9]+)", msg).group(1))
    assert fit < ARMS[B][0] and fit > 0.95 * ARMS[B][0]


def test_the_exact_page_counts_the_cross_arms_may_use(monkeypatch):
    """Pinned numbers (bf16 rows, tier 16000): the cross-lane window sets QWEN4_PAGED_KV_PAGES to these or lower; K-split B = 4 uses the 1088 B row."""
    got = {}
    for B in ARMS:
        arm_env(monkeypatch, B, 100000)
        got[B] = int(re.search(r"QWEN4_PAGED_KV_PAGES <= ([0-9]+)", base.refusal(o(B))).group(1))
    assert got == {8: 12191, 4: 8759, 16: 12108}


@pytest.mark.parametrize("B,tier", [(b, t) for b in (4, 8, 16) for t in ("16000", "128K", "1M")])
def test_with_the_flag_the_suggested_pages_are_the_exact_boundary(monkeypatch, expect_error, B, tier):
    base.env(monkeypatch, B, 200000)
    ctx = base.TIERS[tier]
    msg = base.refusal(o(B, ctx))
    fit = int(re.search(r"QWEN4_PAGED_KV_PAGES <= ([0-9]+)", msg).group(1))
    static_fit = int(re.search(r"QWEN4_PAGED_KV_PAGES <= ([0-9]+)", base.refusal(o(B, ctx, pidx=False))).group(1))
    assert fit > 0 and (fit > static_fit) == (
        (B, tier) in INDEX_WINS
    )  # a page costs its KV bytes plus 90,112 B of index, but the per-lane slab (it grows with the tier) is gone: the pool wins only at the longest tiers
    base.env(monkeypatch, B, fit)
    dram.check(o(B, ctx))
    base.env(monkeypatch, B, fit + 1)
    with expect_error(ValueError, "exceeded"):
        dram.check(o(B, ctx))


def test_a_budget_equal_to_the_sum_of_every_item_holds_and_one_byte_less_does_not(monkeypatch, expect_error):
    arm_env(monkeypatch, 8)
    ob = o(8)
    u = dram.usage(ob)
    monkeypatch.setenv(dram.ENV, str(total(u)))
    dram.check(ob)
    monkeypatch.setenv(dram.ENV, str(total(u) - 1))
    with expect_error(ValueError, "exceeded"):
        dram.check(ob)
    for k in IDX_KEYS - {
        "idx_page_bytes"
    }:  # each new item is counted: dropping any one of them makes the sum too small to be the boundary
        monkeypatch.setenv(dram.ENV, str(total(u) - u[k]))
        with expect_error(ValueError, "exceeded"):
            dram.check(ob)


def test_the_message_names_the_paged_index_items(monkeypatch):
    arm_env(monkeypatch, 8, 100000)
    msg = base.refusal(o(8))
    for k in ("idx_pool", "idx_table", "idx_score", "idx_transient", "slab 0.000"):
        assert k in msg
    assert "pool = 100000 pages x 1408 KiB + 88 KiB of paged index" in msg


@pytest.mark.parametrize("B,tier", [(8, "16000"), (8, "128K"), (16, "16000"), (4, "16000")])
def test_the_catalog_pool_sizes_of_the_static_slab_are_refused_with_the_paged_index(monkeypatch, expect_error, B, tier):
    """b7 / D: a catalog entry that turns QWEN4_PAGED_IDX on needs its own page count (97 % of the fit printed by the refusal), not the pages of the static-slab entry."""
    pages = base.CATALOG[B][3][tier]
    base.env(monkeypatch, B, pages)
    dram.check(o(B, base.TIERS[tier], pidx=False))
    with expect_error(ValueError, "paged index"):
        dram.check(o(B, base.TIERS[tier]))
