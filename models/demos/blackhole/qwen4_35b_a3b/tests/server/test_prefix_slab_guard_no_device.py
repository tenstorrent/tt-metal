# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU, no device (REQ_A8_LANE_SLAB_GENERATION.md A, slice 3b, agent A): the lane-bound slab guard of ``PrefixCache(slab_guard=True)``.

Without the paged index the index keys are a per-lane slab that a prefix hit does not carry: a hit is valid only on a lane whose slab still holds the chain's keys.  Pinned: the donor's lane serves the hit, another lane
(or the donor's lane after an intervening request / an uncached prefill) is capped at the common prefix of the chains (a miss when there is none) and the cap is the ledger's ``slab``; ``begin`` of a miss empties the
lane's record, a hit truncates it to its resume, ``commit`` sets it to the request's chain, ``abort`` leaves the truncated one; a refused reservation changes nothing; the guard off (the default) is byte for byte the
old cache.  The adapter's one prefill funnel invalidates the lane for every prefill the cache did not open.  ``confirm`` is lane-blind: the scheduler may count a hit the lane cannot serve (``phantom``), the stream stays right.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_adapter_prefix_host as ah  # noqa: E402
import test_prefix_cache_no_device as tc  # noqa: E402

from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.page_pool import PoolFull  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.prefix_index import page_keys  # noqa: E402

A = tc.A  # 96 pages of token 1 + 50 tokens: records at 4096 / 8192 / 12288
B = tc.toks((1, 32), (2, 64), tail=50)  # the first 32 pages (4096 tokens) are A's, then another prompt


def run(c, st, lane, t, **kw):
    h, ran = tc.prefill(c, st, lane, t, **kw)
    c.kv.release(lane)
    return h, ran


def test_the_donors_lane_serves_the_hit_and_another_lane_of_the_pair_is_capped_to_a_miss():
    c, st = tc.make(slab_guard=True)
    run(c, st, 0, A)
    h, ran = run(c, st, 1, A)  # lane 1 (same pair) never held the chain: its slab has other bytes
    assert h.start == 0 and ran[0] == (0, 4096) and h.ledger["slab"] == 12288 and h.ledger["hit"] == 0
    assert c.S["slab"] == 12288 and c.S["phantom"] == 12288  # confirm() is lane-blind: the scheduler counted 12288
    h, ran = run(c, st, 0, A)  # the donor's lane
    assert h.start == 12288 and h.ledger["slab"] == 0 and ran == [(12288, 12338)]
    h, ran = run(c, st, 1, A)  # lane 1 ran the chain cold: its slab holds it now
    assert h.start == 12288 and h.ledger["slab"] == 0
    c.check()


def test_an_intervening_request_on_the_lane_caps_the_hit_at_the_common_prefix_of_the_chains():
    c, st = tc.make(slab_guard=True)
    run(c, st, 0, A)
    h, _ = run(
        c, st, 0, B
    )  # shares A's first 32 pages: served from the slab that A wrote (rows below 4096 are A's = B's)
    assert h.start == 4096 and h.ledger["slab"] == 0
    assert c.slab[0] == tuple(page_keys(B, tc.SALT))  # the lane holds B's chain now
    h, ran = run(c, st, 0, A)  # A's records are resident at 12288 but the lane holds B's rows above 4096
    assert h.start == 4096 and h.ledger["slab"] == 12288 - 4096 and ran[0] == (4096, 8192)
    assert h.ledger["rec"] == 0 and sum(
        h.ledger[k] for k in ("hit", "unseen", "cap", "evict", "wrong_pair", "stride", "rec", "slab")
    ) == len(A)
    c.check()


def test_the_cap_walks_back_to_a_page_that_has_a_record():
    c, st = tc.make(slab_guard=True)
    run(c, st, 0, A)
    run(c, st, 0, tc.toks((1, 40), (2, 56), tail=50))  # shares 40 pages with A; the lane now holds this chain
    h, ran = run(c, st, 0, A)  # the common prefix is 40 pages, but records sit at 32 / 64 / 96 only: resume at 32 pages
    assert h.start == 4096 and ran[0] == (4096, 8192) and h.ledger["slab"] == 12288 - 4096
    c.check()


def test_begin_empties_a_miss_truncates_a_hit_and_an_abort_keeps_what_begin_left():
    c, st = tc.make(slab_guard=True)
    run(c, st, 0, A)
    keys = tuple(page_keys(A, tc.SALT))
    tc.prefill(
        c, st, 0, A, fail_after=0
    )  # a hit that aborts after its first chunk: blocks below the resume are untouched
    assert c.slab[0] == keys[: 12288 // 128] == keys
    h, _ = run(c, st, 0, A)
    assert h.start == 12288  # still served
    tc.prefill(c, st, 1, A, fail_after=0)  # a miss on lane 1 that aborts: the slab was partly rewritten
    assert c.slab[1] == ()
    h, _ = run(c, st, 1, A)
    assert h.start == 0 and h.ledger["slab"] == 12288
    c.check()


def test_a_prefill_the_cache_did_not_open_empties_the_lane():
    c, st = tc.make(slab_guard=True)
    run(c, st, 0, A)
    c.slab_invalidate(0)
    h, _ = run(c, st, 0, A)
    assert h.start == 0 and h.ledger["slab"] == 12288


def test_a_refused_reservation_leaves_the_lanes_record_alone(monkeypatch, expect_error):
    c, st = tc.make(slab_guard=True)
    run(c, st, 0, A)
    before = c.slab[0]

    def full(*a, **k):
        raise PoolFull("no pages")

    monkeypatch.setattr(c.kv, "reserve_shared", full)
    with expect_error(PoolFull, "no pages"):
        c.begin(0, A, 12288, len(A) + 64, req="r")
    assert c.slab[0] == before and c.S["requests"] == 1  # only the donor committed


def test_the_guard_off_is_the_old_cache():
    c, st = tc.make()
    assert c.slab is None and "slab" not in c.S
    run(c, st, 0, A)
    h, _ = run(c, st, 1, A)  # no lane binding: any lane of the pair hits
    assert h.start == 12288 and "slab" not in h.ledger
    c.slab_invalidate(1)  # a no-op


# ------------------------------------------------------------------------------------------------------------------------ through the adapter: its one prefill funnel


def guarded_adapter():
    pg = ah.pk.PagedKV(h=ah.H, pool_users=ah.POOL_USERS, ctx=ah.CONTEXT + 128, pool_cls=ah.SharedPairPool)
    model = ah.PMtp(8, ah.CONTEXT, pg)
    drv = ah.PDriver(model)
    prefix = ah.PrefixCache(pg, ah.SALT, arena_slots=64, store=ah.PStore(drv), grid=ah.CH, ladder=(), slab_guard=True)
    a = ah.ad.Qwen4MTPForCausalLM(model, drv, None, 8, ah.CONTEXT, mrope=True, ms_cls=None, vision=None, prefix=prefix)
    return a, model, drv, pg


def test_the_adapters_funnel_invalidates_the_lane_for_a_prefill_the_cache_did_not_open():
    a, model, drv, pg = guarded_adapter()
    P = ah.prompt(1, 1000)
    assert ah.first(ah.call(a, [P])) == [ah.cold_first(P)]  # lane 0, cold
    a.release_request(0)
    drv.ran.clear()
    assert ah.first(ah.call(a, [P], starts=[ah.sched_start(a, P)])) == [ah.cold_first(P)] and drv.ran == [(768, 1000)]
    a.release_request(0)
    other = ah.prompt(2, 600)
    a._bind_and_prefill(0, other)  # an uncached prefill on lane 0 (what an image row does): rewrites the lane's slab
    a.release_request(0)
    drv.ran.clear()
    start = ah.sched_start(a, P)
    assert start == 768  # the scheduler side is lane-blind: it counts the hit the donor's lane no longer holds
    assert ah.first(ah.call(a, [P], starts=[start])) == [ah.cold_first(P)]  # the stream is right
    assert drv.ran[0] == (0, 256) and drv.ran[-1] == (768, 1000)  # ... because the model ran the whole cold plan
    assert a.prefix.S["slab"] == 768 and a.prefix.S["phantom"] == 768
    ah.books(a, pg)


def test_boot_refuses_the_lane_bound_guard_together_with_the_admission_gate(monkeypatch, expect_error):
    cls = ah.fresh(
        monkeypatch,
        QWEN4_PREFIX_CACHE="1",
        QWEN4_PAGED_KV="1",
        QWEN4_PREFIX_CACHE_LANE_BOUND_IDX="1",
        QWEN4_ADMISSION="1",
    )
    monkeypatch.delenv("QWEN4_PAGED_IDX", raising=False)
    with expect_error(ValueError, "admission gate promises the pages"):
        cls.initialize_vllm_model(None, ah.SimpleNamespace(shape=(1, 4)), 8, ah.CONTEXT)
