# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU, no device: K-S, ``server/dram_budget.py`` under the spec flag (``QWEN4_DFL_K`` >= 2): the K-draft model has no MTP draft layer (10 pool layers, not 11), and the boot check adds the drafter's resident bytes and the ring
records.  Pinned to the shipped B = 4 / 1M / e4m3 catalog entry (15120 pages per pair, free DRAM 21,883,932,115 B per chip, K-split row 576).  Flag off: ``usage`` / ``check`` are what they were (the catalog tests of
test_dram_budget_no_device.py are the other half of that proof)."""

import os
from types import SimpleNamespace

from models.demos.blackhole.qwen4_35b_a3b.ttnn import paged_kv as pk
from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import iface
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import dram_budget as dram
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import wide

GIB = 1 << 30
BUDGET_B4, PAGES_B4_1M = 21_883_932_115, 15120


def opts(B=4, context=1 << 20):
    return SimpleNamespace(users=32, live=B, mtp_pair_users=None, context=context)


def env(monkeypatch, k="7", pages=PAGES_B4_1M, images=None, slots=None):
    for key, v in dict(QWEN4_PREFIX_CACHE="1", QWEN4_QSA_LIVE_LANES="1", QWEN4_QSA_KSPLIT="1").items():
        monkeypatch.setenv(key, v)
    monkeypatch.setenv(dram.ROW_ENV, "576")
    monkeypatch.setenv(dram.ENV, str(BUDGET_B4))
    monkeypatch.setenv(pk.PAGES_ENV, str(pages))
    monkeypatch.delenv(wide.ENV, raising=False) if k is None else monkeypatch.setenv(wide.ENV, k)
    monkeypatch.delenv(dram.RING_IMAGES_ENV, raising=False) if images is None else monkeypatch.setenv(
        dram.RING_IMAGES_ENV, str(images)
    )
    monkeypatch.delenv(dram.SLOTS_ENV, raising=False) if slots is None else monkeypatch.setenv(
        dram.SLOTS_ENV, str(slots)
    )


def max_pages(monkeypatch, **kw):
    lo, hi = 1000, PAGES_B4_1M
    while lo < hi:
        mid = (lo + hi + 1) // 2
        env(monkeypatch, pages=mid, **kw)
        try:
            dram.check(opts())
            lo = mid
        except ValueError:
            hi = mid - 1
    return lo


def test_the_constants_are_the_drafters_arithmetic():
    assert (
        iface.ring_bytes_per_chip(1) == 5_324_800 == iface.ring_record_bytes() // 2
    )  # one kv head's image: 2 L x RS 2080 x hd 128 x bf16
    assert iface.ring_bytes_per_chip(4) == 21_299_200
    assert dram.DRAFT_HEAD_BYTES == (248320 // 4) * 2048 * 2 == 254_279_680


def test_flag_off_the_usage_is_the_old_one(monkeypatch):
    env(monkeypatch, k=None)
    u = dram.usage(opts())
    assert not {"draft", "ring_arena", "min_pages"} & set(u) and u["page_bytes"] == 11 * 128 * 576
    env(monkeypatch, k="1")  # K = 1 = today's V2 round (the MTP head is built): also unchanged
    assert dram.usage(opts()) == u


def test_spec_pool_has_ten_layers_and_the_two_terms_are_added(monkeypatch):
    env(monkeypatch)
    u = dram.usage(opts())
    assert u["page_bytes"] == 10 * 128 * 576 == 737_280 and u["pool"] == PAGES_B4_1M * 737_280
    assert u["ring_arena"] == 197 * 5_324_800 and u["draft"] == dram.draft_bytes(
        4
    ) == 253_577_728 + 254_279_680 + 21_299_200 + (64 << 20)
    assert u["min_pages"] == 8197  # one full 1M request (1M / 128 + the reserve): the pool may never go below it
    env(monkeypatch, images=2)
    assert dram.usage(opts())["ring_arena"] == 197 * 2 * 5_324_800


def test_the_catalog_pool_overshoots_by_a_hair_with_one_image_per_chip(monkeypatch, expect_error):
    """B = 4, 1M, 197 records, ONE image per chip (the SPMD layout): 0.023 GiB over: 15086 pages (-0.2 %) or 195 records fit."""
    env(monkeypatch)
    with expect_error(ValueError, "exceeded by 0.023 GiB.*QWEN4_PAGED_KV_PAGES <= 15086"):
        dram.check(opts())
    assert max_pages(monkeypatch) == 15086
    env(monkeypatch, pages=15086)
    u = dram.check(opts())
    assert (
        BUDGET_B4
        - sum(u[k] for k in ("pool", "slab", "block_map", "transient", "arena", "other", "draft", "ring_arena"))
        >= 0
    )


def test_two_images_per_chip_need_a_pool_9_6_percent_smaller(monkeypatch, expect_error):
    env(monkeypatch, images=2)
    with expect_error(ValueError, "QWEN4_PAGED_KV_PAGES <= 13663"):
        dram.check(opts())
    assert max_pages(monkeypatch, images=2) == 13663 and 13663 > 8197


def test_a_budget_that_cannot_hold_one_request_is_refused_with_that_message(monkeypatch, expect_error):
    env(monkeypatch, slots=1100)  # absurd record count: even a 8197-page pool does not leave room
    with expect_error(
        ValueError, "cannot hold one full-context request \\(8197 pages.*lower QWEN4_PREFIX_RECORD_SLOTS"
    ):
        dram.check(opts())


def test_bad_image_count_is_refused(monkeypatch, expect_error):
    env(monkeypatch, images=3)
    with expect_error(ValueError, "QWEN4_DRAFT_RING_IMAGES"):
        dram.usage(opts())
    assert os.environ[dram.RING_IMAGES_ENV] == "3"
