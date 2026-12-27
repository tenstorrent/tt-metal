# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Speculation through the adapter as the plugin drives it, over the checking stand-in: every request's text equals its plain text while
requests join, leave, are cut short, are sampled on the host, cross blocks and reach the end of the context."""
import random

import hostonly  # noqa: F401
import numpy as np
import pytest
import torch
from plugin_sim import BLOCK, CONTEXT, K, Plugin, deny_room, plain, schedule, table, words
from test_adapter_host import model  # noqa: F401


@pytest.fixture
def spec(monkeypatch):
    monkeypatch.setenv("MUSE_SPECULATE", "1")


@pytest.mark.parametrize("trial", range(6))
def test_text_is_the_plain_text(spec, model, trial):  # noqa: F811
    done = schedule(Plugin(model, 350), 400, trial)
    c = model.stats.c
    assert c["spec_cycles"] > 50 and c["spec_tokens"] > 1.5 * c["spec_users"], c
    for q in done:
        assert q["text"] == plain(model, q)


def test_the_end_of_the_context(spec, model):  # noqa: F811
    for n in (CONTEXT - 60, CONTEXT - 17, CONTEXT - 2):
        p = Plugin(model, 350)
        q = p.add(words(n, n), 5, limit=10**6)
        while p.live:
            p.step()
        assert len(q["text"]) >= CONTEXT and q["text"] == plain(model, q)


def test_the_block_table_holds_the_running_requests_blocks_only(spec, model, monkeypatch):  # noqa: F811
    """at every cycle, while requests join, leave and change groups and lanes"""
    cycle, x, seen = model.gen.spec_cycle, model.spec, []

    def spec_cycle():
        size, want = x._size(), np.zeros_like(x.table[: x.rows])
        for g, s in enumerate(x.streams):
            n = (s.end + 2 * size) // BLOCK + 1
            want[g * size : (g + 1) * size, :n] = s.blocks[:n]
        assert np.array_equal(x.table[: x.rows], want), [(s.end, len(s.blocks)) for s in x.streams]
        seen.append(size)
        return cycle()

    monkeypatch.setattr(model.gen, "spec_cycle", spec_cycle)
    for n in (3000, 200):
        p = Plugin(model, 350)
        p.add(words(n, n), 5, limit=60)
        while p.live:
            p.step()
    schedule(Plugin(model, 350), 400, 0)
    assert len(seen) > 100 and len(set(seen)) > 1


def test_coverage():
    from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.speculator import Coverage

    c, b = Coverage(100, BLOCK), np.arange(10, 60)
    c.fill(b, 0, 300)
    assert c.start(b, 300) == 0 and c.start(b, 310) == 310
    c.fill(b, 310, 330)  # ten positions decoded plainly
    assert c.start(b, 330) == 310
    c.fill(b, 330, 4000)
    assert c.start(b, 700) == 310 and c.start(b, 4000) == 4000 - 2048
    c.fill(b[20:], 0, 64)  # its block 0 is another text's block 20 now
    assert c.start(b, 22 * BLOCK) == 21 * BLOCK


@pytest.mark.parametrize("accept, narrow", [("0.55", True), ("0.99", False)])
def test_the_lane_follows_the_acceptance(spec, model, monkeypatch, accept, narrow):  # noqa: F811
    monkeypatch.setenv("MUSE_STANDIN_ACCEPT", accept)
    for users in (1, 2, 3):
        before = dict(model.stats.c)
        p = Plugin(model, 350)
        qs = [p.add(words(90 + i, 7 * users + i), 5 + i, limit=900) for i in range(users)]
        while p.live:
            p.step()
        n = {k: model.stats.c[k] - before[k] for k in before}
        share = n["spec_narrow"] / n["spec_users"]
        assert (share > 0.8) == (narrow and users < 3) and (share < 0.2) == (not narrow or users == 3), (users, n)
        assert n["spec_switches"] < 12
        for q in qs:
            assert q["text"] == plain(model, q)


def test_the_first_decode_does_not_wait_for_its_answer(spec, model, monkeypatch):  # noqa: F811
    """vLLM submits it before it sends the first token: it must return while its cycle still runs."""
    p, seen, forward = Plugin(model, 350), [], model.decode_forward
    q = p.add(words(90, 3), 5, limit=40)

    def decode_forward(*a, **k):
        out = forward(*a, **k)
        seen.append((k.get("spec_mode"), getattr(out, "host_answered", None), model.spec.flight is not None))
        return out

    monkeypatch.setattr(model, "decode_forward", decode_forward)
    while p.live:
        p.step()
    monkeypatch.undo()
    assert seen[0] == (None, True, True), seen[0]
    assert q["text"] == plain(model, q)


def test_no_cycle_runs_on_after_the_end_of_a_reply(spec, model, monkeypatch):  # noqa: F811
    from models.autoports.meta_models_muse_glimmer_1_5_30b.tt import speculator

    for ends, users in ((True, 1), (True, 2), (False, 1)):
        with monkeypatch.context() as mp:
            mp.setattr(speculator, "EOS", frozenset(range(202048) if ends else ()))  # every token ends a reply, or none does
            p = Plugin(model, 350)
            qs = [p.add(words(90 + i, 3 + i), 5 + i, limit=60) for i in range(users)]
            while p.live:
                p.step()
                known = p.live and all(x.end >= x.last for x in model.spec.streams)  # to the last token the request may have
                assert (model.spec.flight is None) == (ends or known) or not p.live
        for q in qs:  # a client that ignores the end still gets the plain text
            assert q["text"] == plain(model, q)


def test_no_cycle_runs_on_after_a_reply_of_full_length(spec, model, monkeypatch):  # noqa: F811
    """The next request's prefill would wait for it: vLLM tells the proposer where each request ends. Neither the cycle that found
    the last token starts another, nor does a step submitted before the host had that token."""
    p, cycle = Plugin(model, 350, late=True), model.spec._cycle

    def wanted():
        assert any(s.last is None or s.end < s.last for s in model.spec.streams), "a cycle past the end of every reply"
        cycle()

    monkeypatch.setattr(model.spec, "_cycle", wanted)
    for i, users in enumerate((1, 2, 1, 1)):
        qs = [p.add(words(90 + i, 3 + i + u), 5 + i, limit=60) for u in range(users)]
        while p.live:
            p.step()
        assert model.spec.flight is None
        for q in qs:
            assert len(q["text"]) == q["n"] + 60 and q["text"] == plain(model, q)


def test_the_next_turn_does_not_take_over_the_end_of_the_first(spec, model):  # noqa: F811
    """Same seed, and the first turn's text and blocks go on: its stream looks like the first one's, behind that one's end."""
    p, prompt = Plugin(model, 350, late=True), words(90, 7)
    for turn, limit in enumerate((20, 60, 40)):
        p.free.sort(reverse=True)  # the same blocks again
        q = p.add(prompt, 5, limit=limit)
        while p.live:
            p.step()
        assert len(q["text"]) == len(prompt) + limit and q["text"] == plain(model, q)
        prompt = q["text"] + words(40, turn)  # beyond what the last cycle found


def test_twins_keep_their_own_limits(spec, model):  # noqa: F811
    """the same prompt at the same time, greedy, so equal tokens at equal positions, but other max_tokens"""
    for i in range(24):
        limits = [60, *(5 + (7 * i + 11 * j) % 40 for j in range(1 + i % 7))]
        p = Plugin(model, 350)
        qs = [p.add(words(100, i), 5, 0.0, limit=n) for n in limits]
        while p.live:
            p.step()
        assert [len(q["text"]) for q in qs] == [100 + n for n in limits] and all(q["text"] == plain(model, q) for q in qs)


@pytest.mark.parametrize("limit", [1, 2, 3])
def test_a_new_request_does_not_go_on_in_a_dead_ones_stream(spec, model, limit):
    """the same seed, blocks, length and first token, one word of the prompt changed: vLLM hands a freed block without a hash out first"""
    same = 0
    for i in range(40):
        p = Plugin(model, 350)
        text = words(100, i)
        a = p.add(text, 5, 0.0, limit=limit)
        while p.live:
            p.step()
        first, block = a["text"][100], a["blocks"][0]
        p.free.remove(block)
        p.free.append(block)
        text[50] = 1000 + (text[50] + 7) % 8000
        b = p.add(text, 5, 0.0, limit=30)
        assert b["blocks"] == [block]
        same += b["text"][100] == first
        while p.live:
            p.step()
        assert b["text"] == plain(model, b)
    assert same > 3


def test_a_dead_requests_cycle_does_not_change_what_a_new_prompt_covers(spec, model):
    tried = 0
    for i in range(30):
        p = Plugin(model, 350)
        p.add(words(300, 1000 + i), 1, 0.0, limit=10**6)
        a = p.add(words(200, i), 2, 0.0, limit=random.randrange(5, 60))
        while a in p.live:
            p.step()
        flight = model.spec.flight
        if flight is None or not any(s.blocks[0] == model.placed[a["blocks"][0]] for s in flight[1]):
            continue
        for b in a["blocks"]:
            p.free.remove(b)
        p.free += a["blocks"][::-1]
        tried += 1
        c = p.add(words(random.choice([130, 150, 180, 200, 250]), 5000 + i), 3, 0.0, limit=40)
        assert c["blocks"][:2] == a["blocks"][:2]
        blocks = model.placed[np.array(c["blocks"][:2])]
        p.step()
        assert model.spec.cover.start(blocks, c["n"]) == 0, "the drafter does not see the whole prompt"
        while c in p.live:
            p.step()
        assert c["text"] == plain(model, c)
    assert tried > 5


@pytest.mark.parametrize("ends", ["none", "often", "always"])
def test_no_room_for_a_cycle(spec, model, monkeypatch, ends):
    """a request comes to the end of the context while others leave: its older drafts take more cycles than have room for their rows"""
    from models.autoports.meta_models_muse_glimmer_1_5_30b.tt import speculator

    monkeypatch.setattr(speculator, "EOS", {"none": frozenset(), "often": frozenset((1013, 1016)), "always": frozenset(range(202048))}[ends])
    for t in range(120):
        random.seed(t)
        p = Plugin(model, 380)
        users, edge, leave = random.choice([2, 2, 3, 9]), CONTEXT - random.randint(18, 60), random.randint(1, 14)
        q = p.add(words(edge, t), 5, random.choice([0.0, 1.0]), limit=10**6)
        others = [p.add(words(50 + i, t * 50 + i), 6 + i, limit=10**6) for i in range(users - 1)]
        for i in range(60):
            if i == leave:
                for x in others:
                    p.drop(x)
            if q not in p.live:
                break
            p.step()
        assert len(q["text"]) == CONTEXT and q["text"] == plain(model, q)
    if ends == "always":
        assert model.stats.c["spec_single_tokens"], "no trial came to the case"


@pytest.mark.parametrize("trial", range(6))
def test_room_denied_at_random(spec, model, trial):
    """one-row steps at any moment of a schedule, not only at the end of the context"""
    undo = deny_room(trial)
    try:
        done = schedule(Plugin(model, 350), 400, trial)
    finally:
        undo()
    print("single tokens", model.stats.c["spec_single_tokens"])
    assert done and model.stats.c["spec_single_tokens"] > 5
    for q in done:
        assert q["text"] == plain(model, q)


def test_ids_of_a_greedy_step_the_host_samples(spec, model):
    """min_tokens moves a greedy request's step to the host; the plugin still asks a verify for ids, and gives no sampling parameters"""
    p = Plugin(model, 350)
    a, b = p.add(words(200, 1), 1, 0.0, limit=60), p.add(words(90, 2), 2, 0.0, limit=60)
    for q in (a, b):
        q["want"] = plain(model, dict(q, text=q["text"] + [0] * 5))
    tok, pos = torch.zeros((4, 1 + K), dtype=torch.int32), torch.full((4, 1 + K), -1, dtype=torch.int32)
    valid = torch.zeros(4, dtype=torch.int32)
    for r, (q, n) in enumerate(((a, 3), (b, 2))):  # b's second draft is wrong
        at = len(q["text"]) - 1
        p.grow(q, at + K + 2)
        tok[r, : 1 + n] = torch.tensor(q["want"][at : at + 1 + n])
        pos[r, : 1 + n], valid[r] = at + torch.arange(1 + n), n
    tok[1, 2] += 1
    out = model.decode_forward(tok, pos, table(a["blocks"], b["blocks"], batch=4), model.kv, num_valid_drafts=valid, accepted_counts=torch.ones(4),
                               spec_mode="argmax_ids", reload_inputs=True, read_from_device=False).argmax_ids  # fmt: skip
    assert out[0, :4].tolist() == a["want"][201:205] and out[1, :2].tolist() == b["want"][91:93]
