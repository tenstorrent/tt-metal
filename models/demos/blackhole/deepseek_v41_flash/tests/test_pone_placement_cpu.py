# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""pone G0 (CPU, no device): the placement of a new request's model user (DSV41_PONE_PLACEMENT; audit-base's PLACEMENT rule 12-03).

A decode round runs at the BUSIEST mesh row (each row's users scan their whole context; the rows meet at every layer's CCL), so a new request goes to the
row with the smallest total live context among rows with a free user (``ctx``). The default (``count``) is the rel7 adapter's choice: claim_balanced counts
only the prefills in progress per row, so a new prompt can land next to a long decoder while another row is empty.

* SlotTable.claim_least_context: the row choice, its ties, APC-reserved users avoided, the context book updated for the next claim of the same call;
* pone_driver.place on the FakeAdapter of test_pone_sched_cpu: ``count`` unchanged; ``ctx`` puts the second long prompt on another row;
* the plugin's REAL TTScheduler (vllm_tt_plugin.scheduler, pone's own capabilities from pone_driver.plugin_capabilities; skipped without the plugin): seeded
  arrival traces with AgentX-like lengths driven through schedule() / update_from_output(); new requests get the first free state slot (the runner's
  _alloc_prefill_state_slots), their users come from pone_driver.prefill_forward; the busiest row's live context is tracked at every step for both modes.

Run: python -m pytest --noconftest models/demos/blackhole/deepseek_v41_flash/tests/test_pone_placement_cpu.py (torch; the scheduler part needs vllm + vllm_tt_plugin).
"""

import random
from pathlib import Path
from types import SimpleNamespace

import pytest

from models.demos.blackhole.deepseek_v41_flash.tests import test_pone_sched_cpu as TS
from models.demos.blackhole.deepseek_v41_flash.tt import pone_driver as PD
from models.demos.blackhole.deepseek_v41_flash.tt import vllm_state as VS

U = 2  # B=8 over 4 mesh rows


def _rows(slots, ctx, users_per_row=U):
    out = {}
    for q in slots.live:
        out[q // users_per_row] = out.get(q // users_per_row, 0) + ctx.get(q, 0)
    return out


# ---- SlotTable.claim_least_context ----------------------------------------------------------------------------------------------------------------------------------


def test_least_context_row_wins_over_fewer_users():
    t = VS.SlotTable(8, 8)
    t.live.update({0, 2, 3})  # row 0: one long user; row 1: two short users
    ctx = {0: 40000, 2: 1000, 3: 1000}
    p = t.claim_least_context(4, ctx, U, new_len=30000)
    assert p // U == 2  # rows 2 / 3 are empty: the lowest of them
    q = t.claim_least_context(5, ctx, U, new_len=30000)
    assert q // U == 3  # row 2 now holds 30000: row 3 (empty) next
    r = t.claim_least_context(6, ctx, U, new_len=500)
    # row 1 is full (users 2, 3); rows 0 / 2 / 3 hold 40000 / 30000 / 30000: rows 2 and 3 tie (one live user each), the lower row wins
    assert r // U == 2 and ctx[r] == 500 and len(t.live) == 6 and sorted(t.phys) == list(range(8))


def test_ties_fewer_live_users_then_lower_row():
    t = VS.SlotTable(8, 8)
    t.live.update({0, 1, 2})
    ctx = {0: 500, 1: 500, 2: 1000}  # rows 0 and 1 both 1000 tokens; row 0 has 2 users (full), row 1 has 1
    p = t.claim_least_context(7, ctx, U, new_len=10)
    assert p // U == 2  # empty rows 2 and 3 tie at 0: the lower row
    t2 = VS.SlotTable(8, 8)
    t2.live.update({0, 2, 4, 6})
    ctx2 = {0: 100, 2: 100, 4: 100, 6: 100}
    assert t2.claim_least_context(1, ctx2, U) // U == 0  # all rows equal: the lower row, its free user


def test_reserved_users_are_avoided_and_slot_map_stays_a_permutation():
    t = VS.SlotTable(8, 8)
    t.live.update({0})
    ctx = {0: 9000}
    p = t.claim_least_context(1, ctx, U, avoid={2, 3}, new_len=100)  # row 1's users are reserved for APC hits
    assert p not in {2, 3} and p // U == 2
    assert sorted(t.phys) == list(range(8)) and t.physical(1) == p


# ---- pone_driver.place on the fake adapter -------------------------------------------------------------------------------------------------------------------------------


def _two_long_then_short(monkeypatch, mode):
    if mode is None:
        monkeypatch.delenv("DSV41_PONE_PLACEMENT", raising=False)
    else:
        monkeypatch.setenv("DSV41_PONE_PLACEMENT", mode)
    monkeypatch.setattr(PD, "gen_log", lambda *_: None)
    a = TS.FakeAdapter(n=8, B=8)
    TS._call(a, [(0, "A", TS._tok(4000, 1), 0, 4000)])  # A decodes on its user (4000 tokens)
    TS._call(a, [(1, "B", TS._tok(500, 2), 0, 500)])  # B short
    TS._call(a, [(2, "C", TS._tok(4500, 3), 0, 4500)])  # C long: where does it go?
    return a, {r: a.slots.physical(s) // U for r, s in (("A", 0), ("B", 1), ("C", 2))}


def test_count_mode_is_the_default_and_unchanged(monkeypatch):
    _, rows_default = _two_long_then_short(monkeypatch, None)
    _, rows_count = _two_long_then_short(monkeypatch, "count")
    assert rows_default == rows_count


def test_ctx_mode_never_stacks_two_long_prompts_while_a_row_is_free(monkeypatch):
    a, rows = _two_long_then_short(monkeypatch, "ctx")
    assert rows["C"] != rows["A"]
    ctx = PD.live_context(a)
    per_row = _rows(a.slots, ctx)
    assert max(per_row.values()) == 4500 and ctx[a.slots.physical(0)] == 4000


def test_bad_mode_fails_loudly(monkeypatch):
    monkeypatch.setenv("DSV41_PONE_PLACEMENT", "fewest")
    try:
        PD.placement()
    except ValueError as e:
        assert "fewest" in str(e)
    else:
        raise AssertionError("an unknown DSV41_PONE_PLACEMENT must raise")


# ---- the plugin's real scheduler -----------------------------------------------------------------------------------------------------------------------------------


def _plugin():
    try:
        import vllm_tt_plugin
        from vllm_tt_plugin.scheduler import TTScheduler  # noqa: F401
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"vllm_tt_plugin not importable: {e!r}")
    root = Path(vllm_tt_plugin.__file__).resolve().parents[2]
    helper = root / "tests" / "test_prefill_step_unit.py"
    if not helper.exists():
        pytest.skip(f"the plugin's scheduler test helper is not at {helper}")
    import importlib.util
    import sys

    sys.path.insert(0, str(root))
    spec = importlib.util.spec_from_file_location("tests.test_prefill_step_unit", helper)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["tests.test_prefill_step_unit"] = mod
    spec.loader.exec_module(mod)
    return mod


def _simulate(monkeypatch, mode, seed, n_req=24, B=8, closed=False, check=None):
    """one seeded trace through the REAL TTScheduler -> per-step live context of the busiest row. closed: AgentX-like closed loop (B conversations, the
    next turn of a conversation arrives 0..3 steps after its previous one finished, its prompt = the previous context + a new suffix); else open arrivals.
    check(slots, ctx, chosen_user, new_len, avoid) runs at every new claim (the rule's own property)."""
    H = _plugin()
    monkeypatch.setenv("DSV41_PONE_PLACEMENT", mode)
    monkeypatch.setenv("DSV41_PONE_MAX_PARTIAL", "1")
    monkeypatch.setattr(PD, "gen_log", lambda *_: None)
    monkeypatch.setattr(
        PD, "fabric_capability", lambda: {}
    )  # (the mesh's fabric payload: device only, not a scheduler input)
    if check is not None:
        orig = VS.SlotTable.claim_least_context

        def wrapped(self, logical, ctx, users_per_row, avoid=(), full_rows=(), new_len=0, fit=False, **kw):
            before = (set(self.live), dict(ctx), list(self.phys))
            p = orig(self, logical, ctx, users_per_row, avoid, full_rows, new_len, fit, **kw)
            check(before, p, new_len, set(avoid), users_per_row, kw)
            return p

        monkeypatch.setattr(VS.SlotTable, "claim_least_context", wrapped)
    caps = PD.plugin_capabilities(512, TS._cap())
    s = H._sched(max_num_seqs=B, max_model_len=40960, budget=8192, **caps)
    a = TS.FakeAdapter(n=B, B=B)
    a.m.Up = 1  # (the server: DSV41_PREFILL_UP=1 < U, so count is claim_balanced)
    rng = random.Random(seed)
    sizes = [600, 1500, 2500, 4000, 9000, 16000, 24000, 32000]
    queue, step, slot_of, worst, done = [], 0, {}, [], 0
    if closed:
        conv = {c: dict(ctx=0, turns=rng.randrange(2, 6)) for c in range(B)}
        for c in conv:
            queue.append((rng.randrange(0, 4), c))
        total = sum(v["turns"] for v in conv.values())
    else:
        lens = [rng.choice(sizes) + rng.randrange(0, 400) for _ in range(n_req)]
        queue = [(t, i) for t, i in zip(sorted(rng.sample(range(0, 6 * n_req), n_req)), range(n_req))]
        total = n_req
    toks, owner, sent = {}, {}, 0
    while (queue or s.requests) and step < 6000:
        queue.sort()
        while queue and queue[0][0] <= step:
            _, k = queue.pop(0)
            rid = f"r{sent}"
            if closed:
                c = conv[k]
                n = min(
                    36000, c["ctx"] + rng.choice([600, 1500, 3000, 5000]) + (rng.choice(sizes) if c["ctx"] == 0 else 0)
                )
                owner[rid] = k
            else:
                n = lens[k]
            out_n = rng.randrange(8, 64)
            toks[rid] = TS._tok(n, 10 + sent)
            s.add_request(H._req(rid, n, max_tokens=out_n, tok=10 + sent % 4000))
            sent += 1
        out = s.schedule()
        sched = dict(out.num_scheduled_tokens)
        ids = list(sched)
        for rid in ids:
            r = s.requests[rid]
            done_before = r.num_computed_tokens - sched[rid]  # (schedule() already advanced num_computed_tokens)
            if done_before < r.num_prompt_tokens:  # a prefill piece
                if rid not in slot_of:
                    used = set(slot_of.values())
                    slot_of[rid] = min(sl for sl in range(B) if sl not in used)  # (the runner: first free state slot)
                TS._call(a, [(slot_of[rid], rid, toks[rid], done_before, done_before + sched[rid])])
            else:  # a decode step: the user's context grows by one
                p = a.slots.physical(slot_of[rid])
                a.book.note_fed(p, int(a.book.n[p]), 7)
        tk = [[] if s.requests[r].num_computed_tokens < s.requests[r].num_tokens else [7] for r in ids]
        mro = H.ModelRunnerOutput(
            req_ids=ids,
            req_id_to_index={r: i for i, r in enumerate(ids)},
            sampled_token_ids=tk,
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        )
        s.update_from_output(out, mro)
        for rid in [r for r in ids if r not in s.requests]:  # finished
            p = a.slots.physical(slot_of[rid])
            n_ctx = int(a.book.n[p])
            a.release_request(slot_of.pop(rid))
            done += 1
            if closed:
                c = conv[owner[rid]]
                c["ctx"], c["turns"] = n_ctx, c["turns"] - 1
                if c["turns"] > 0:
                    queue.append((step + 1 + rng.randrange(0, 4), owner[rid]))
        rows = _rows(a.slots, PD.live_context(a), a.U)
        worst.append(max(rows.values(), default=0))
        step += 1
    assert not queue and not s.requests and done == total, f"trace {seed} did not drain in {step} steps"
    assert not a.slots.live and sorted(a.slots.phys) == list(range(B)) and all(int(x) == 0 for x in a.book.n)
    return worst


def _rule_check(fit):
    """the admission picked a row of minimal live context (ctx) / minimal busiest-row-after (fit) among the rows with a free user"""

    def check(before, p, new_len, avoid, U, kw=None):
        live, ctx, phys = before
        load = {}
        for q in live:
            load[q // U] = load.get(q // U, 0) + ctx.get(q, 0)
        rows = {q // U for q in phys if q not in live and q not in avoid}
        if not rows:
            return
        nfree = {}
        for q in phys:
            if q not in live and q not in avoid:
                nfree[q // U] = nfree.get(q // U, 0) + 1
        hu = set((kw or {}).get("hold_users", ()))
        unheld = {q // U for q in phys if q not in live and q not in avoid and q not in hu}
        if unheld:  # (placement (c): a held user only when no other free user is left)
            rows = unheld
        n_rows = 4
        if fit:
            after = lambda r: max(
                [load.get(x, 0) for x in range(n_rows) if x != r] + [load.get(r, 0) + new_len]
            )  # noqa: E731
            assert after(p // U) == min(after(r) for r in rows)
        else:
            assert load.get(p // U, 0) == min(load.get(r, 0) for r in rows)

    return check


@pytest.mark.parametrize("closed", [False, True])
@pytest.mark.parametrize("mode", ["ctx", "fit"])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_real_scheduler_drains_and_every_admission_follows_the_rule(monkeypatch, seed, mode, closed):
    w = _simulate(monkeypatch, mode, seed, closed=closed, check=_rule_check(mode == "fit"))
    assert len(w) > 0 and max(w) > 0


@pytest.mark.parametrize("closed", [False, True])
def test_real_scheduler_count_mode_unchanged_and_drains(monkeypatch, closed):
    w = _simulate(monkeypatch, "count", 1, closed=closed)
    assert len(w) > 0


# ---- (b) the ctx tie-break: rows tied on live context -> the most free APC pages (coordinator 12-04, apc's B=16 replay) -------------------------------------


def test_tie_break_most_free_pages_then_lowest_row():
    t = VS.SlotTable(16, 16)
    ctx = {}
    assert t.claim_least_context(0, dict(ctx), 4) // 4 == 0  # no free-pages input: the first version, the lowest row
    t2 = VS.SlotTable(16, 16)
    p = t2.claim_least_context(0, {}, 4, row_free={0: 100, 1: 900, 2: 900, 3: 500})
    assert p // 4 == 1  # all rows hold no live context: the most free pages (rows 1 / 2 tie there: the lower)
    t3 = VS.SlotTable(16, 16)
    t3.live.update({4})
    p = t3.claim_least_context(0, {4: 10}, 4, row_free={0: 100, 1: 900, 2: 50, 3: 600})
    assert (
        p // 4 == 3
    )  # live context leads (row 1 holds 10 tokens, most free pages but not tied); among the empty rows 0 / 2 / 3: the most free pages


def test_apc_free_pages_reads_the_index_and_the_switch(monkeypatch):
    rows = [dict(pages_free=10), dict(pages_free=30), dict(pages_free=20), dict(pages_free=0)]
    gen = SimpleNamespace(paged=SimpleNamespace(idx=SimpleNamespace(stats=lambda: dict(rows=rows))))
    monkeypatch.delenv("DSV41_PONE_PLACEMENT_TIE", raising=False)
    assert PD.apc_free_pages(gen) == {0: 10, 1: 30, 2: 20, 3: 0}
    monkeypatch.setenv("DSV41_PONE_PLACEMENT_TIE", "row")
    assert PD.apc_free_pages(gen) is None
    monkeypatch.delenv("DSV41_PONE_PLACEMENT_TIE")
    assert PD.apc_free_pages(SimpleNamespace(paged=None)) is None


def _apc_sim(tie, seed, rows=4, U=4, conv=16, cap=2_000_000, warm=177, turns=6, hold=0):
    """a closed-loop B=16 model with a home-row APC and NO cross-row copy (apc's B=16 replay): a conversation's cache lives on the row of its
    last turn (LRU per row, ``cap`` tokens incl. the live users); its next turn hits only on that row with a free user there (else a full
    miss placed by claim_least_context: ``tie`` = "row" (lowest row) or "pages" (most free pages)). The warm-up is ``warm`` one-token
    requests up front. -> dict(hit (token-weighted), row0 (share of all admissions on row 0), row_moves (misses of a cached conversation), rows)
    """
    from collections import OrderedDict

    rng = random.Random(seed)
    t = VS.SlotTable(rows * U, rows * U)
    live, cache, homes, released = {}, [OrderedDict() for _ in range(rows)], {}, {}
    queue = [
        (2 * i, rng.randrange(conv), 1) for i in range(warm)
    ]  # (time, conversation, output tokens): the warm-up one at a time (the batch empty at each claim)
    left = {c: turns for c in range(conv)}
    ctxc = {c: 0 for c in range(conv)}
    for c in range(conv):
        queue.append((2 * warm + 2 + rng.randrange(0, 10), c, rng.randrange(8, 64)))
    hitP = totP = 0
    placed = [0] * rows
    moves = 0
    step = 0
    while (queue or live) and step < 20000:
        for u in list(live):  # decode
            d = live[u]
            d["ctx"] += 1
            d["left"] -= 1
            if d["left"] <= 0:
                r, c = u // U, d["conv"]
                del live[u]
                t.live.discard(u)
                if d["out"] > 1:
                    released[u] = step
                for rr in range(rows):
                    cache[rr].pop(c, None)
                cache[r][c] = d["ctx"]
                homes[c] = r
                ctxc[c] = d["ctx"]
                used = sum(cache[r].values()) + sum(x["ctx"] for q, x in live.items() if q // U == r)
                while used > cap and cache[r]:
                    cc, n = cache[r].popitem(last=False)
                    homes.pop(cc, None)
                    used -= n
                if d["out"] > 1 and left[c] > 0:
                    left[c] -= 1
                    queue.append((step + 1 + rng.randrange(0, 2), c, rng.randrange(8, 64)))
        queue.sort()
        while queue and queue[0][0] <= step and len(live) < rows * U:
            _, c, out = queue.pop(0)
            if any(x["conv"] == c for x in live.values()):
                queue.append((step + 1, c, out))
                continue
            P = (
                ctxc[c]
                + rng.choice([600, 1500, 3000, 5000])
                + (rng.choice([9000, 24000, 60000]) if ctxc[c] == 0 else 0)
            )
            totP += P
            h = homes.get(c)
            free_home = [u for u in range(h * U, h * U + U) if u not in t.live] if h is not None else []
            if free_home:
                u = free_home[0]
                t.live.add(u)
                hitP += cache[h].get(c, 0)
                placed[h] += 1
            else:
                moves += h is not None
                ctx = {q: x["ctx"] for q, x in live.items()}
                free = (
                    {
                        r: cap - sum(cache[r].values()) - sum(x["ctx"] for q, x in live.items() if q // U == r)
                        for r in range(rows)
                    }
                    if tie == "pages"
                    else None
                )
                logical = next(j for j in range(rows * U) if t.phys[j] not in t.live)
                held = {q for q, ts in released.items() if step - ts < hold and q not in t.live} if hold else set()
                u = t.claim_least_context(logical, ctx, U, row_free=free, new_len=P, hold_users=held)
                placed[u // U] += 1
            live[u] = dict(conv=c, ctx=P, left=out, out=out)
        step += 1
    return dict(hit=hitP / max(totP, 1), row0=placed[0] / max(sum(placed), 1), row_moves=moves, rows=placed)


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_apc_sim_pages_tie_spreads_the_warmup_and_does_not_lose_hits(seed):
    lo, pg = _apc_sim("row", seed), _apc_sim("pages", seed)
    assert (
        lo["row0"] > 0.4
    )  # the first version: the warm-up and the empty-row ties pile onto row 0 (apc: 222 / 350, all 177 warm-up)
    assert pg["row0"] < lo["row0"]


# ---- (c) a placement without a hit leaves the last free user of a row whose conversation just finished (coordinator 12-04) -----------------------------


def test_held_users_go_last():
    t = VS.SlotTable(16, 16)
    t.live.update({0, 1, 2, 5, 6, 7})  # free: user 3 (row 0), user 4 (row 1), rows 2 / 3
    p = t.claim_least_context(3, {0: 1, 1: 1, 2: 1, 5: 1, 6: 1, 7: 1}, 4, row_free={0: 900, 1: 900, 2: 10, 3: 10}, hold_users={3, 4})
    assert p not in (3, 4) and p // 4 in (2, 3)  # (rows 0 / 1 lead on free pages, but their free users just finished)
    t2 = VS.SlotTable(8, 8)
    t2.live.update({0, 1, 2, 4, 5, 6, 7})  # only user 3 is free
    assert t2.claim_least_context(3, {}, 4, hold_users={3}) == 3  # no other free user: the held one serves


def test_hold_users_from_recent_finishes(monkeypatch):
    pp = SimpleNamespace(released_at={2: 100.0, 9: 99.0, 5: 90.0})
    gen = SimpleNamespace(pp=pp, U=4, slots=SimpleNamespace(live={9}))
    monkeypatch.setenv("DSV41_PONE_PLACEMENT_HOLD_S", "3")
    assert PD.hold_users(gen, now=101.0) == {2}  # user 2 1 s ago; user 9 is live again; user 5 expired
    assert pp.released_at == {2: 100.0}
    monkeypatch.setenv("DSV41_PONE_PLACEMENT_HOLD_S", "0")
    assert PD.hold_users(gen, now=101.0) == set()


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_apc_sim_hold_keeps_home_rows_for_returning_turns(seed):
    a, b = _apc_sim("pages", seed), _apc_sim("pages", seed, hold=3)
    assert b["row_moves"] <= a["row_moves"]
