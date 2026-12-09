# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU, no device (ADM-2): the admission gate THROUGH the plugin adapter: ``admit_request`` / ``release_admission`` / ``begin_pass`` / ``validate_admissible``, ``prefill_forward(request_ids=)`` consuming the holds (the row's slot
is relabelled onto an idle lane of the hold's pair, the lane reserves the HOLD's rows not the whole context, the pinned chain becomes the lane's own references), failure paths, image rows, and a seeded plugin-like replay.
Same toy driver as ``test_adapter_prefix_host`` (the first token depends on the real resume, KV rows are read back through the lane's page table).  ``mutants_p3h_v10.py`` breaks each rule once."""

import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_adapter_prefix_host as t  # noqa: E402

from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import adapter as ad  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.admission import ADMIT, WAIT  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.page_pool import PAGE, pages_needed, reserved_pages  # noqa: E402

prompt, call, first, cold_first, idle, make = t.prompt, t.call, t.first, t.cold_first, t.idle, t.make
CONTEXT, H = t.CONTEXT, t.H


def gated(monkeypatch, **kw):
    monkeypatch.setenv("QWEN4_ADMISSION", "1")
    a, model, drv, pg = make(**kw)
    assert a.gate is not None
    return a, model, drv, pg


def go(a, rid, p, slot, max_tokens=64):
    """What the plugin does for one request: ask the gate, start the request where the gate says, prefill the slot with the request id."""
    adm = a.admit_request(rid, p, max_tokens, ())
    assert adm.verdict == ADMIT, adm
    res = call(a, [p], starts=[adm.hit_tokens], slots=[slot], request_ids=[rid])
    assert first(res) == [cold_first(p)]  # hit == cold, whatever the pair and the lane
    return adm


def pair_of(a, slot):
    return a.lanes.lane[slot] // H


def mapped(a, slot):
    lane = a.lanes.lane[slot]
    pair, user = a.paged.where(lane)
    return int(a.paged.pools[pair].mapped[user])


# ------------------------------------------------------------------------------------------------------------------------ flag, capability, boot
def test_the_gate_exists_only_under_its_flag_and_request_ids_are_ignored_without_it(monkeypatch):
    monkeypatch.delenv("QWEN4_ADMISSION", raising=False)
    a, model, drv, pg = make()
    assert a.gate is None
    p = prompt(1, 700)
    res = call(a, [p], slots=[0], request_ids=["ignored"])
    assert first(res) == [cold_first(p)] and mapped(a, 0) == pages_needed(CONTEXT + 2)  # the whole context, as before
    a.release_request(0)
    idle(a, pg)


def test_capability_and_boot_follow_the_flags(monkeypatch, expect_error):
    monkeypatch.delenv("QWEN4_PREFIX_CACHE", raising=False)
    monkeypatch.delenv("QWEN4_ADMISSION", raising=False)
    assert "gates_admission" not in t.fresh(monkeypatch).model_capabilities
    monkeypatch.setenv("QWEN4_ADMISSION", "1")
    assert "gates_admission" not in t.fresh(monkeypatch).model_capabilities  # no cache: no gate
    cls = t.fresh(monkeypatch, QWEN4_PREFIX_CACHE="1")
    assert cls.model_capabilities["gates_admission"] is True
    cls = t.fresh(monkeypatch)
    monkeypatch.delenv("QWEN4_PREFIX_CACHE")
    mesh = t.SimpleNamespace(shape=(1, 4))
    with expect_error(ValueError, "needs QWEN4_PREFIX_CACHE=1"):
        cls.initialize_vllm_model(None, mesh, 8, CONTEXT)


def test_a_cache_without_its_gate_flag_has_no_gate_and_no_capability(monkeypatch):
    monkeypatch.delenv("QWEN4_ADMISSION", raising=False)
    cls = t.fresh(monkeypatch, QWEN4_PREFIX_CACHE="1")
    assert "gates_admission" not in cls.model_capabilities


# ------------------------------------------------------------------------------------------------------------------------ the bind
def test_a_held_request_reserves_its_hold_not_the_whole_context_and_the_hold_is_over(monkeypatch):
    a, model, drv, pg = gated(monkeypatch)
    p = prompt(1, 1000)
    adm = a.admit_request("r1", p, 64, ())
    assert (adm.verdict, adm.pair, adm.hit_tokens) == (ADMIT, 0, 0) and a.gate.holds["r1"].tokens == 1064
    call(a, [p], slots=[3], request_ids=["r1"])
    assert (
        pair_of(a, 3) == 0 and a.lanes.lane[3] == 3
    )  # the slot's own lane was on pair 0 too: no relabel without a reason
    assert mapped(a, 3) == pages_needed(1064 + 2) == 9 and not a.gate.holds  # 9 pages, not 33
    assert a.gate.S["bound"] == 1 and a.gate.S["released"] == 1 and not a.gate.blocked
    assert a._occupied_lanes() == [a.lanes.lane[3]]
    a.gate.check()
    a.release_request(3)
    idle(a, pg)
    assert a._occupied_lanes() == []


def test_a_hit_is_served_on_the_pair_that_holds_it_even_when_the_slot_is_on_the_other(monkeypatch):
    a, model, drv, pg = gated(monkeypatch)
    P = prompt(1, 1000)
    go(a, "c", P, slot=4)  # a cold request goes where the gate puts it: pair 0 (free lanes tie), whatever the slot says
    assert pair_of(a, 4) == 0 and a.lanes.lane[4] == 0 and a.lanes.lane[0] == 4  # slots 4 and 0 swapped labels
    a.release_request(4)
    adm = a.admit_request("w", P, 64, ())
    assert (adm.pair, adm.hit_tokens) == (0, 768)
    assert tuple(a.gate.holds["w"].pin.pages) and (pg.pools[0].pins[a.gate.holds["w"].pin.pages] == 1).all()
    drv.events.clear()
    res = call(a, [P], starts=[768], slots=[5], request_ids=["w"])  # slot 5 = lane 5 = pair 1
    assert first(res) == [cold_first(P)] and drv.events == [("prefill", a.lanes.lane[5], 768)]
    assert pair_of(a, 5) == 0 and a.prefix.S["phantom"] == 0 and a.prefix.S["wrong_pair"] == 0
    assert not pg.pools[0].pins.any() and not a.prefix.arena.pins
    a.release_request(5)
    idle(a, pg)


def test_rows_swap_lanes_with_each_other_and_four_rows_move_to_one_pair(monkeypatch):
    a, model, drv, pg = gated(monkeypatch)
    A, B = prompt(1, 700), prompt(2, 800)
    ia, ib = a.admit_request("a", A, 64, ()), a.admit_request("b", B, 64, ())
    assert (ia.pair, ib.pair) == (0, 1)
    res = call(
        a, [A, B], slots=[4, 0], request_ids=["a", "b"]
    )  # slot 4 sits on pair 1, slot 0 on pair 0: the hold pairs are the other way round
    assert first(res) == [cold_first(A), cold_first(B)] and (pair_of(a, 4), pair_of(a, 0)) == (0, 1)
    assert sorted(a.lanes.lane) == list(range(8)) and len(set(a.lanes.lane[s] for s in (0, 4))) == 2
    for s in (0, 4):
        a.release_request(s)
    idle(a, pg)
    P = prompt(3, 1000)
    go(a, "c", P, slot=0)
    a.release_request(0)
    rows = [P[:900] + prompt(20 + k, 100) for k in range(4)]  # four hits, all on pair 0, from four slots of pair 1
    ads = [a.admit_request(f"h{k}", rows[k], 64, ()) for k in range(4)]
    assert [(x.pair, x.hit_tokens) for x in ads] == [(0, 768)] * 4
    res = call(a, rows, starts=[768] * 4, slots=[4, 5, 6, 7], request_ids=[f"h{k}" for k in range(4)])
    assert first(res) == [cold_first(r) for r in rows] and all(pair_of(a, s) == 0 for s in (4, 5, 6, 7))
    assert sorted(a.lanes.lane) == list(range(8)) and sorted(a.lanes.lane[s] for s in (4, 5, 6, 7)) == [0, 1, 2, 3]
    assert a.prefix.S["phantom"] == 0
    for s in (4, 5, 6, 7):
        a.release_request(s)
    idle(a, pg)


def test_a_row_without_a_hold_takes_the_inline_path_and_its_lane_is_not_taken_by_a_mover(monkeypatch):
    a, model, drv, pg = gated(monkeypatch)
    A, B = prompt(1, 700), prompt(2, 800)
    assert a.admit_request("a", A, 64, ()).pair == 0
    res = call(
        a, [A, B], slots=[4, 0], request_ids=["a", "never-asked"]
    )  # slot 4 must move to pair 0; slot 0 (no hold) sits on lane 0 there
    assert first(res) == [cold_first(A), cold_first(B)]
    assert (a.lanes.lane[4], a.lanes.lane[0]) == (1, 0)
    assert mapped(a, 4) == pages_needed(700 + 64 + 2) and mapped(a, 0) == pages_needed(CONTEXT + 2)
    for s in (0, 4):
        a.release_request(s)
    idle(a, pg)


def test_a_row_on_its_pair_keeps_its_lane_and_the_mover_takes_another_one(monkeypatch):
    a, model, drv, pg = gated(monkeypatch)
    P = prompt(3, 1000)
    go(a, "c", P, slot=0)
    a.release_request(0)
    rows = [P[:900] + prompt(40, 100), P[:900] + prompt(41, 100)]
    ads = [a.admit_request(f"h{k}", rows[k], 64, ()) for k in range(2)]
    assert [(x.pair, x.hit_tokens) for x in ads] == [(0, 768)] * 2
    res = call(a, rows, starts=[768, 768], slots=[0, 4], request_ids=["h0", "h1"])
    assert first(res) == [cold_first(r) for r in rows]
    assert (a.lanes.lane[0], a.lanes.lane[4]) == (
        0,
        1,
    )  # the stayer kept lane 0, the mover got the lowest other lane of the pair
    for s in (0, 4):
        a.release_request(s)
    idle(a, pg)


def test_a_moved_row_never_takes_a_live_lane(monkeypatch):
    a, model, drv, pg = gated(monkeypatch)
    go(a, "live0", prompt(1, 700), slot=0)  # lane 0 of pair 0 is live
    go(a, "live1", prompt(3, 700), slot=4)  # and lane 4 of pair 1: three free lanes on each pair
    N = prompt(2, 800)
    adm = a.admit_request("n", N, 64, ())
    assert adm.pair == 0
    res = call(
        a, [N], slots=[5], request_ids=["n"]
    )  # slot 5 sits on pair 1 and moves to pair 0: lane 1, not the live lane 0
    assert first(res) == [cold_first(N)] and a.lanes.lane[5] == 1 and a.lanes.lane[0] == 0
    assert sorted(a._tags) == [0, 1, 4]
    for s in (0, 4, 5):
        a.release_request(s)
    idle(a, pg)


def test_a_reprefill_of_a_live_slot_into_another_pair_releases_its_old_lane(monkeypatch):
    a, model, drv, pg = gated(monkeypatch)
    go(a, "old", prompt(1, 700), slot=0)  # pair 0, lane 0 live
    N = prompt(2, 800)
    adm = a.admit_request("new", N, 64, ())
    assert adm.pair == 1  # three free lanes on pair 0, four on pair 1
    res = call(
        a, [N], slots=[0], request_ids=["new"]
    )  # the plugin re-prefills slot 0 without a release_request: its old request is gone
    assert first(res) == [cold_first(N)] and pair_of(a, 0) == 1
    assert a._occupied_lanes() == [a.lanes.lane[0]] and list(a._tags) == [a.lanes.lane[0]]
    a.release_request(0)
    idle(a, pg)


def test_a_hold_whose_pair_has_no_idle_lane_is_a_request_error_and_nothing_leaks(monkeypatch, expect_error):
    a, model, drv, pg = gated(monkeypatch)
    P = prompt(1, 700)
    assert a.admit_request("r", P, 64, ()).pair == 0
    for s in range(
        4
    ):  # a gate bug in miniature: the four lanes of pair 0 fill up behind the hold's back (rows without ids)
        call(a, [prompt(10 + s, 300)], slots=[s])
    with expect_error(ad.Qwen4RequestError, "no idle lane on pair 0"):
        call(a, [P], slots=[4], request_ids=["r"])
    assert not a.gate.holds and sorted(a._tags) == [0, 1, 2, 3] and mapped(a, 4) == 0
    for s in range(4):
        a.release_request(s)
    idle(a, pg)


def test_wrong_number_of_request_ids_is_refused_before_any_lane_is_touched(monkeypatch, expect_error):
    a, model, drv, pg = gated(monkeypatch)
    with expect_error(ValueError, "2 rows, request_ids 1"):
        call(a, [prompt(1, 300), prompt(2, 300)], slots=[0, 1], request_ids=["x"])
    assert not drv.events
    idle(a, pg)


# ------------------------------------------------------------------------------------------------------------------------ WAIT instead of the refusal
def test_a_burst_that_does_not_fit_waits_and_is_admitted_when_a_lane_finishes(monkeypatch):
    a, model, drv, pg = gated(monkeypatch, pages=reserved_pages(8) + 20)  # 20 data pages per pair
    ps = [prompt(10 + k, 1500) for k in range(3)]
    for k in range(2):
        go(a, f"r{k}", ps[k], slot=k, max_tokens=1000)  # 20 pages each: one per pair
    assert {pair_of(a, 0), pair_of(a, 1)} == {0, 1}
    a.begin_pass()
    w = a.admit_request("r2", ps[2], 1000, ())
    assert (w.verdict, w.reason) == (WAIT, "pages") and a.gate.S["would_refuse"] == 1  # a refusal today
    a.begin_pass()
    assert a.admit_request("r2", ps[2], 1000, ()).verdict == WAIT
    assert (
        a.gate.S["would_refuse"] == 1 and a.gate.S["waited"] == 2
    )  # counted once as a would-refuse, every ask as a wait
    a.release_request(0)  # request 0 finished
    a.begin_pass()
    adm = a.admit_request("r2", ps[2], 1000, ())
    assert adm.verdict == ADMIT
    res = call(a, [ps[2]], starts=[adm.hit_tokens], slots=[2], request_ids=["r2"])
    assert first(res) == [cold_first(ps[2])]
    for s in (1, 2):
        a.release_request(s)
    idle(a, pg)


def test_validate_admissible_names_what_can_never_run(monkeypatch):
    a, model, drv, pg = gated(monkeypatch, pages=reserved_pages(8) + 20)
    assert a.validate_admissible(1500, 1000) is None
    assert "can never fit" in a.validate_admissible(1500, 10**6)
    assert "cannot be admitted" in a.validate_admissible(CONTEXT, 1)
    assert "cannot be admitted" in a.validate_admissible(0, 1)


def test_release_admission_and_begin_pass_are_idempotent_pass_throughs(monkeypatch):
    a, model, drv, pg = gated(monkeypatch)
    P = prompt(1, 1000)
    go(a, "c", P, slot=0)
    a.release_request(0)
    a.begin_pass()
    adm = a.admit_request("x", P, 64, ())
    assert adm.hit_tokens == 768 and (pg.pools[0].pins != 0).any()
    a.release_admission("x")
    a.release_admission("x")
    a.release_admission("unknown")
    assert not a.gate.holds and not any(p.pins.any() for p in pg.pools) and not a.prefix.arena.pins
    idle(a, pg)


# ------------------------------------------------------------------------------------------------------------------------ failure paths
def test_a_failed_prefill_of_a_held_row_gives_back_lane_pages_pin_and_hold(monkeypatch, expect_error):
    a, model, drv, pg = gated(monkeypatch)
    P = prompt(1, 1000)
    go(a, "c", P, slot=0)
    a.release_request(0)
    adm = a.admit_request("w", P, 64, ())
    assert adm.hit_tokens == 768
    drv.fail_at = 1000
    with expect_error(RuntimeError, "device error"):
        call(a, [P], starts=[768], slots=[1], request_ids=["w"])
    assert not a.gate.holds and not any(p.pins.any() for p in pg.pools)
    idle(a, pg)
    drv.fail_at = None
    assert a.admit_request("w", P, 64, ()).hit_tokens == 768  # the chain survived the failed attempt
    call(a, [P], starts=[768], slots=[1], request_ids=["w"])
    a.release_request(1)
    idle(a, pg)


def test_a_reservation_that_still_fails_is_a_request_error_and_the_pin_and_hold_go_back(monkeypatch, expect_error):
    a, model, drv, pg = gated(monkeypatch, pages=reserved_pages(8) + 24)  # 24 data pages per pair
    P = prompt(1, 1000)
    go(a, "c", P, slot=0)
    a.release_request(0)
    adm = a.admit_request("w", P, 64, ())
    assert (adm.pair, adm.hit_tokens) == (0, 768) and a.gate.holds["w"].pages == 9 - 6
    pg.reserve(1, 18 * PAGE - 2)  # a gate bug in miniature: someone took the free pages behind its back (pair 0)
    with expect_error(ad.Qwen4RequestError, "no KV pages"):
        call(a, [P], starts=[768], slots=[2], request_ids=["w"])
    assert not a.gate.holds and not any(p.pins.any() for p in pg.pools) and not a.prefix.arena.pins
    assert a.prefix.confirm(P) == 768  # nothing of the chain was lost
    pg.release(1)
    idle(a, pg)


# ------------------------------------------------------------------------------------------------------------------------ images
def test_image_rows_are_gated_too_and_reserve_their_hold(monkeypatch):
    a, model, drv, pg = gated(monkeypatch, vision=t.Vis())
    Pi, T = t.img_prompt(), prompt(13, 600)
    ai = a.admit_request("im", Pi, 64, (object(),))
    at = a.admit_request("tx", T, 64, ())
    assert ai.hit_tokens == 0 and a.gate.holds["im"].pin is None
    toks = torch.zeros(2, 600, dtype=torch.int64)
    toks[0, :300], toks[1] = torch.tensor(Pi), torch.tensor(T)
    m = {k: [v[0], None] for k, v in t.media(Pi).items()}
    out = a.prefill_forward(
        toks, None, None, prompt_lens=np.array([300, 600]), start_pos=np.array([0, 0]), empty_slots=[4, 0],
        request_ids=["im", "tx"], **m,
    )  # fmt: skip
    assert first(out) == [cold_first(Pi), cold_first(T)]
    assert (pair_of(a, 4), pair_of(a, 0)) == (ai.pair, at.pair) and not a.gate.holds
    assert mapped(a, 4) == pages_needed(300 + 64 + 2) and mapped(a, 0) == pages_needed(600 + 64 + 2)
    assert drv.vlog and a._S_lane[a.lanes.lane[4]] != 0 and a._S_lane[a.lanes.lane[0]] == 0
    for s in (4, 0):
        a.release_request(s)
    idle(a, pg)


# ------------------------------------------------------------------------------------------------------------------------ audit B-3 / A-1 / A-11, a plugin-like replay
SEEDS = 60  # A-9: 8 seeds sat below the first counterexample of the audit


def test_a_pinned_hit_is_served_whatever_start_pos_the_scheduler_gives_vllm_stage_a_starts_at_zero(monkeypatch):
    a, model, drv, pg = gated(monkeypatch, pages=reserved_pages(8) + 50)
    base = prompt(1, 1000)
    go(a, "donor", base, 0)
    a.release_request(0)
    p = base + prompt(2, 300)
    adm = a.admit_request("r1", p, 64, ())
    assert adm.verdict == ADMIT and adm.hit_tokens == 768
    drv.events.clear()
    res = call(a, [p], starts=[0], slots=[1], request_ids=["r1"])  # the scheduler's own count is 0
    assert first(res) == [cold_first(p)] and drv.events[0][2] == 768 and a.prefix.S["phantom"] == 0
    assert mapped(a, 1) == pages_needed(len(p) + 64 + 2) and not a.gate.holds
    a.release_request(1)
    idle(a, pg)


def test_confirm_answers_the_record_at_or_below_the_schedulers_count_not_the_count(monkeypatch):
    """A-1: vLLM's own block hit is 448, records are at 256 and 512: the model will serve 256, so it says 256 (it said 448 and `phantom` counted 192)."""
    a, model, drv, pg = make(arena=8)
    p = prompt(1, 700)
    call(a, [p], slots=[0])
    a.release_request(0)
    assert (
        a.confirm_prefix_cache_hit(p, (), 704) == 512
        and a.confirm_prefix_cache_hit(p, (), 448) == 256
        and a.confirm_prefix_cache_hit(p, (), 255) == 0
    )
    call(a, [p], starts=[a.confirm_prefix_cache_hit(p, (), 448)], slots=[1])
    assert a.prefix.S["phantom"] == 0


def test_a_held_chain_is_not_evicted_for_an_earlier_row_of_the_same_call(monkeypatch):
    """A-11: two rows in one call, the cold row first (both start at 0): its reservation evicts the oldest evictable chain.  The held row's chain is older than another cached one: only its hold (pin) keeps it alive until its own ``begin``."""
    a, model, drv, pg = gated(monkeypatch, pages=reserved_pages(8) + 20)
    for lane in range(
        4, 8
    ):  # pair 1 has no idle lane (one page each: the gate counts a lane taken when the pool maps anything): everything goes to pair 0
        pg.reserve(lane, 1)
    x, y, z = prompt(1, 1000), prompt(2, 1000), prompt(3, 1000)
    for rid, p in (("x", x), ("y", y)):  # X cached first (older), then Y
        go(a, rid, p, 0)
        a.release_request(0)
    ah = a.admit_request("h", x + prompt(4, 30), 64, ())  # pins X (768 tokens, 6 pages), promises 3 fresh pages
    ac = a.admit_request("c", z, 64, ())  # cold, 9 pages: needs 4 of Y's pages on top of the free ones
    assert ah.verdict == ac.verdict == ADMIT and ah.pair == ac.pair == 0 and ah.hit_tokens == 768
    ph = x + prompt(4, 30)
    drv.events.clear()
    pins, begin = [], a.prefix.begin

    def spy(*args, **kw):  # the hold lives until every row has its own pages: a pinned row begins with its pin alive
        pins.append(None if kw.get("pin") is None else kw["pin"].live)
        return begin(*args, **kw)

    monkeypatch.setattr(a.prefix, "begin", spy)
    res = call(a, [z, ph], starts=[0, 0], slots=[0, 1], request_ids=["c", "h"])
    assert first(res) == [cold_first(z), cold_first(ph)]
    assert [e[2] for e in drv.events] == [0, 768], "the held row lost its chain to the cold row before it began"
    assert True in pins and False not in pins, f"a row began with its hold already released: {pins}"
    for s in (0, 1):
        a.release_request(s)
    for lane in range(4, 8):
        pg.release(lane)
    idle(a, pg)


def test_seeded_plugin_replay_every_admitted_request_runs_with_its_told_hit_and_the_books_balance(monkeypatch):
    done = waits = hits = 0
    for seed in range(SEEDS):
        rng = random.Random(seed)
        data = rng.choice([30, 50, 80])
        a, model, drv, pg = gated(monkeypatch, pages=reserved_pages(8) + data, arena=rng.choice([4, 16]))
        base = [prompt(100 + v, 2000) for v in range(3)]
        waiting, ready, live, n = [], {}, {}, 0  # live: slot -> request id
        for _ in range(70):
            op = rng.choice(["arrive", "arrive", "pass", "pass", "bind", "bind", "finish"])
            if op == "arrive":
                n += 1
                p = base[rng.randrange(3)][: rng.choice([300, 900, 1500])] + prompt(1000 + n, rng.choice([20, 90]))
                mt = rng.choice([1, 64, 300])
                if pages_needed(len(p) + mt + 2) <= data:
                    waiting.append((f"q{n}", p, mt))
            elif op == "pass":
                a.begin_pass()
                for item in list(waiting):
                    adm = a.admit_request(item[0], item[1], item[2], ())
                    if adm.verdict == ADMIT:
                        waiting.remove(item)
                        ready[item[0]] = (item[1], adm.hit_tokens)
                    else:
                        waits += 1
            elif op == "bind" and ready and len(live) < 8:
                rid = rng.choice(sorted(ready))
                p, told = ready.pop(rid)
                slot = rng.choice([s for s in range(8) if s not in live])
                drv.events.clear()
                res = call(
                    a, [p], starts=[rng.choice([told, 0])], slots=[slot], request_ids=[rid]
                )  # B-3: stage A starts every request at 0
                assert first(res) == [cold_first(p)] and drv.events[0][2] >= told, "the told hit is not the served hit"
                live[slot] = rid
                done += 1
                hits += told > 0
            elif op == "finish" and live:
                s = rng.choice(sorted(live))
                a.release_request(s)
                del live[s]
            a.gate.check()
            a.prefix.check()
            for p_ in pg.pools:
                p_.check()
            assert sorted(a.lanes.lane) == list(range(8))
            assert set(a._occupied_lanes()) == {a.lanes.lane[s] for s in live}
        for s in list(live):
            a.release_request(s)
        for rid in ready:
            a.release_admission(rid)
        idle(a, pg)
        assert not a.gate.holds and not any(p_.pins.any() for p_ in pg.pools) and a.prefix.S["phantom"] == 0
    assert done > 60 and waits > 30 and hits > 5
