# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Speculation through the adapter as the plugin drives it, over the checking stand-in: every request's text equals its plain text while
requests join, leave, are cut short, are sampled on the host, cross blocks and reach the end of the context."""
import hostonly  # noqa: F401
import numpy as np
import pytest
from plugin_sim import BLOCK, CONTEXT, Plugin, plain, schedule, words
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


def test_no_cycle_runs_on_after_a_reply_of_full_length(spec, model):  # noqa: F811
    """The next request's prefill would wait for it: vLLM tells the proposer where each request ends."""
    p = Plugin(model, 350)
    for i, users in enumerate((1, 2, 1, 1)):
        qs = [p.add(words(90 + i, 3 + i + u), 5 + i, limit=60) for u in range(users)]
        while p.live:
            p.step()
        assert model.spec.flight is None
        for q in qs:
            assert q["text"][: q["n"] + 60] == plain(model, q)[: q["n"] + 60]
