# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The decode loop on a model with a prefill entry (PLAN.md 18), on the scripted model with ``prefill=True``: long
prompts come in by prefill passes (all but the last token, which is a step), short ones by steps, the choice is by
tokens per pass, a reused row restarts at the grid point below the common prefix, the row is chosen by what it keeps
and then by release order, the tokens a request gets do not depend on how its prompt came in, decode rows get their
passes between prefill passes, cancellation and a failing prefill, and a model without the entry is served as before. CPU only; the
scripted model checks the contract of ``step``, ``reset_row`` and ``prefill`` on every call.

Most cases use a grid and chunk of 16 tokens (the device's are 4,096), so that a prompt of 70 tokens is five passes
(69 tokens; the 70th is the step that gives the first generated token)."""

import random
import threading

import pytest

from models.experimental.hy4_preview.fused.serve.decode_loop import DecodeLoop, DecodeRequest
from models.experimental.hy4_preview.fused.serve.scripted_model import ScriptedModel, hash_token
from models.experimental.hy4_preview.fused.serve.tests.test_decode_loop import EOS, WAIT, Sink, make, prompt, request

G = 16


def pmodel(**kw):
    kw.setdefault("prefill_chunk", G)
    kw.setdefault("prefill_grid", G)
    return ScriptedModel(prefill=True, record=True, **kw)


def pmake(model, **kw):
    kw.setdefault("prefill_min_tokens", 8)
    return make(model, **kw)


def together(loop, specs):
    """Requests that are admitted in ONE iteration: the loop cannot read its queue while the test holds its lock."""
    with loop._cv:
        return [request(loop, ids, m) for ids, m in specs]


def rows_are_true(loop, model):
    """The loop's record of every row is what the model holds (call after ``loop.stop()``)."""
    for row, held in zip(loop._rows, model.history):
        assert row.kept == (held or []) and row.position == len(row.kept)


def P(row, start, end):
    return ("prefill", row, start, end)


def R(row, keep=0):
    return ("reset", row, keep)


def S(first, count=1):
    return [("step", k) for k in range(first, first + count)]


def test_a_prompt_longer_than_one_chunk():
    """The device's sizes (4,096): 10,000 prompt tokens are three passes over 9,999 of them and ONE step."""
    model = ScriptedModel(rows=8, prefill=True, record=True)
    assert (model.supports_prefill, model.supports_rewind, model.prefill_chunk, model.prefill_grid) == (True, True, 4096, 4096)  # fmt: skip
    loop = make(model)  # the loop's defaults: prefill_min_tokens 64, decode_between 4
    ids = prompt(1, 10_000)
    req, sink = request(loop, ids, 5)
    assert sink.wait() == model.expected(ids, 5)
    loop.stop()
    assert model.events == [R(0), P(0, 0, 4096), P(0, 4096, 8192), P(0, 8192, 9999)] + S(0, 5)  # no rewind
    # the first step is the last prompt token at its position; its output is the first generated token
    assert model.calls[0] == ((ids[-1],) + (None,) * 7, (9999,) + (None,) * 7)
    assert model.calls[1][0][0] == sink.tokens[0] and model.calls[1][1][0] == 10_000
    assert (req.reused, req.prefill_tokens, req.prefill_passes, req.step_tokens, req.passes) == (0, 9999, 3, 1, 5)
    s = loop.stats()
    assert (s["prefill_passes"], s["prefill_tokens"], s["passes"], s["prompt_tokens_fed"]) == (3, 9999, 5, 1)
    assert (s["resets"], s["rewinds"], s["reused_tokens"], s["prefilled_requests"], s["generated"]) == (1, 0, 0, 1, 5)
    assert s["prefill"] == {"chunk": 4096, "grid": 4096, "min_tokens": 64, "decode_between": 4}
    assert s["rows_prefilling"] == 0 and s["first_tokens"] == 1
    record = req.record()
    assert record["prefill_tokens"] == 9999 and record["step_tokens"] == 1 and record["reused_tokens"] == 0
    assert (
        0 < record["admit_to_first_s"] <= record["ttft_s"] and s["admit_to_first_s_max"] == record["admit_to_first_s"]
    )
    assert s["recent_requests"] == [
        {"rid": req.rid, "prompt_tokens": 10_000, "reused_tokens": 0, "prefill_tokens": 9999, "prefill_passes": 3,
         "step_tokens": 1, "generated": 5, "finish": "length", "admit_to_first_s": record["admit_to_first_s"]}
    ]  # fmt: skip
    rows_are_true(loop, model)


def test_a_short_prompt_goes_by_steps():
    """Fewer than ``prefill_min_tokens`` (default 64) tokens per pass, (N - 1 - K) / passes: steps, as without a
    prefill."""
    model = ScriptedModel(rows=2, prefill=True, record=True)
    loop = make(model)
    short = prompt(2, 64)  # 63 to go
    a, sink = request(loop, short, 3)
    assert sink.wait() == model.expected(short, 3)
    assert model.events == [R(0)] + S(0, 64 + 3 - 1) and model.prefill_passes == 0
    assert (a.prefill_tokens, a.step_tokens, a.reused) == (0, 64, 0)
    longer = prompt(3, 65)  # 64 to go: one prefill pass of 64 tokens (the row released longest ago: row 1)
    b, sink = request(loop, longer, 3)
    assert sink.wait() == model.expected(longer, 3)
    loop.stop()
    assert model.events[67:] == [R(1), P(1, 0, 64)] + S(66, 3)
    assert (b.prefill_tokens, b.step_tokens, b.reused, b.row) == (64, 1, 0, 1)
    s = loop.stats()
    assert (s["prefill_passes"], s["prefill_tokens"], s["prompt_tokens_fed"], s["prefilled_requests"]) == (1, 64, 65, 1)
    rows_are_true(loop, model)


def test_a_second_turn_restarts_at_the_grid_point_below_the_common_prefix():
    model = pmodel(rows=2)
    loop = pmake(model)
    p = prompt(10, 40)
    a, sink_a = request(loop, p, 6)
    gen, _ = sink_a.wait()
    assert model.events == [R(0), P(0, 0, 16), P(0, 16, 32), P(0, 32, 39)] + S(0, 6)
    # the row holds the 40 prompt tokens and 5 outputs. The next turn shares 43 tokens with it (K = 43, inside the
    # third chunk) and has 73: 29 to go in three passes from 32 (the grid point below 43), so it is prefilled
    turn2 = p + gen[:3] + prompt(11, 30)
    n_events = len(model.events)
    b, sink_b = request(loop, turn2, 4)
    assert sink_b.wait() == model.expected(turn2, 4)
    assert model.events[n_events:] == [R(0, 32), P(0, 32, 48), P(0, 48, 64), P(0, 64, 72)] + S(6, 4)
    assert (b.row, b.reused, b.prefill_tokens, b.step_tokens, b.prefill_passes) == (0, 32, 40, 1, 3)
    assert model.calls[6] == ((turn2[72], None), (72, None))
    # a third turn with 2 tokens to go (under the 8 per pass of this loop): cut back to the common prefix, steps
    turn3 = turn2 + sink_b.tokens[:2] + prompt(12, 3)
    n_events = len(model.events)
    c, sink_c = request(loop, turn3, 2)
    assert sink_c.wait() == model.expected(turn3, 2)
    assert model.events[n_events:] == [R(0, 75)] + S(10, 3 + 2 - 1)
    assert (c.row, c.reused, c.prefill_tokens, c.step_tokens) == (0, 75, 0, 3)
    # a fourth turn continues everything the row holds (78 + 1 tokens) with 41 more: K = 79, prefilled from 64
    held = turn3 + sink_c.tokens[:1]
    assert loop._rows[0].kept == held
    turn4 = held + [held[-1] + 1] + prompt(13, 40)
    d, sink_d = request(loop, turn4, 1)
    assert sink_d.wait() == model.expected(turn4, 1) and (d.row, d.reused, d.prefill_passes) == (0, 64, 4)
    # a common prefix that ends exactly on the grid (64 of the 120 tokens the row holds, in a prompt of 84)
    turn5 = turn4[:64] + prompt(14, 20)
    n_events = len(model.events)
    e, sink_e = request(loop, turn5, 1)
    assert sink_e.wait() == model.expected(turn5, 1)
    assert model.events[n_events:] == [R(0, 64), P(0, 64, 80), P(0, 80, 83)] + S(model.passes - 1)
    loop.stop()
    s = loop.stats()
    assert s["reused_tokens"] == 32 + 75 + 64 + 64 and s["resets"] == 1
    assert s["prefill_tokens"] == 39 + 40 + (119 - 64) + 19 and s["rewinds"] == 4
    rows_are_true(loop, model)


def test_the_same_tokens_by_prefill_by_steps_and_by_a_mix():
    """A request's tokens are a function of its prompt alone: prefill, steps, or a row that got part by each."""
    eos = lambda h: hash_token(h, eos_id=EOS, eos_after=150)  # noqa: E731
    lengths = [1, 2, 7, 9, 10, 16, 17, 33, 64, 100, 131]

    def run(model, **kw):
        loop = make(model, **kw)
        got = []
        for i, n in enumerate(lengths):  # one after the other, and all at once
            ids = prompt(300 + i, n)
            got.append((ids, 6, request(loop, ids, 6)[1].wait()))
        sinks = [(ids, 9, request(loop, ids, 9)[1]) for ids in (prompt(400 + i, n) for i, n in enumerate(lengths))]
        got += [(ids, m, sink.wait()) for ids, m, sink in sinks]
        # a conversation: each turn continues the last (a few tokens by steps on a prefilled row, then a long turn
        # that is prefilled over tokens that came by steps and by generation, then one that runs into EOS)
        ids = prompt(500, 50)
        for extra, m in [(0, 5), (3, 5), (40, 5), (2, 3), (30, 60)]:
            ids = ids + prompt(600 + extra, extra)
            tokens, finish = request(loop, ids, m)[1].wait()
            got.append((ids, m, (tokens, finish)))
            ids = ids + tokens
        loop.stop()
        for ids, m, result in got:
            assert result == model.expected(ids, m, stop_ids=[EOS])
        return [result for _, _, result in got], loop.stats()

    by_steps, s0 = run(ScriptedModel(rows=4, next_token=eos, rewind=True))
    by_prefill, s1 = run(pmodel(rows=4, next_token=eos), prefill_min_tokens=8)
    all_prefill, s2 = run(pmodel(rows=4, next_token=eos), prefill_min_tokens=0)  # whenever there is a pass to run
    odd_grid, s3 = run(pmodel(rows=4, next_token=eos, prefill_chunk=40, prefill_grid=12), prefill_min_tokens=8)
    assert by_steps == by_prefill == all_prefill == odd_grid
    assert any(finish == "stop" for _, finish in by_steps) and any(finish == "length" for _, finish in by_steps)
    assert s0["prefill_passes"] == 0 and s0["prefill"] is None
    # with min 8: both ways were used; with min 0: every prompt token but each request's last came by prefill
    # (the two 1-token prompts have no pass to run), and how a prompt came in adds up to its length
    assert s1["prefill_passes"] > 0 and s1["prompt_tokens_fed"] > s1["done"]
    assert s2["prompt_tokens_fed"] == s2["done"] == s2["prefilled_requests"] + 2 == 2 * len(lengths) + 5
    assert s3["prefill"]["chunk"] == 36  # a chunk of 40 on a grid of 12: passes of 36, each starts on the grid


def test_decode_rows_get_their_passes_between_prefill_passes():
    """A row that decodes while another row's long prompt comes in: ``decode_between`` decode passes after every
    prefill pass, the prefilling row idle in them, and both requests get their own tokens."""
    model = pmodel(rows=4)
    loop = pmake(model, decode_between=3)
    a_ids, b_ids = prompt(20, 3), prompt(21, 70)
    (a, sink_a), (b, sink_b) = together(loop, [(a_ids, 40), (b_ids, 4)])
    assert sink_a.wait() == model.expected(a_ids, 40) and sink_b.wait() == model.expected(b_ids, 4)
    loop.stop()
    assert (a.row, b.row) == (0, 1)
    assert model.events == (
        [R(0), R(1), P(1, 0, 16)] + S(0, 3) + [P(1, 16, 32)] + S(3, 3) + [P(1, 32, 48)] + S(6, 3)
        + [P(1, 48, 64)] + S(9, 3) + [P(1, 64, 69)] + S(12, 30)
    )  # fmt: skip
    # the twelve decode passes between the prefill passes ran row 0 alone, at positions 0 .. 11
    assert [call[1] for call in model.calls[:12]] == [(k, None, None, None) for k in range(12)]
    # the pass after the last prefill pass has row 1's last prompt token at position 69, beside row 0's
    assert model.calls[12] == ((sink_a.tokens[9], b_ids[69], None, None), (12, 69, None, None))
    assert model.calls[13][0][1] == sink_b.tokens[0] and model.calls[13][1] == (13, 70, None, None)
    s = loop.stats()
    assert (s["prefill_passes"], s["passes"], s["rows_served"]) == (5, 42, 42 + 4)
    rows_are_true(loop, model)


def test_prefill_passes_back_to_back_when_nothing_decodes_and_first_come_first_served():
    """Two long prompts and no other work: the first one's passes run back to back; once it decodes, the second
    one's passes wait for ``decode_between`` decode passes; when the first has ended they are back to back again."""
    model = pmodel(rows=4)
    loop = pmake(model, decode_between=2)
    b_ids, c_ids = prompt(30, 70), prompt(31, 40)
    (b, sink_b), (c, sink_c) = together(loop, [(b_ids, 3), (c_ids, 2)])
    assert sink_b.wait() == model.expected(b_ids, 3) and sink_c.wait() == model.expected(c_ids, 2)
    loop.stop()
    assert model.events == (
        [R(0), R(1), P(0, 0, 16), P(0, 16, 32), P(0, 32, 48), P(0, 48, 64), P(0, 64, 69)]
        + S(0, 2) + [P(1, 0, 16)] + S(2) + [P(1, 16, 32), P(1, 32, 39)] + S(3, 2)
    )  # fmt: skip
    assert [call[1][:2] for call in model.calls] == [(69, None), (70, None), (71, None), (None, 39), (None, 40)]
    assert b.t_first < c.t_first
    rows_are_true(loop, model)


def test_decode_between_zero_prefills_first():
    model = pmodel(rows=2)
    loop = pmake(model, decode_between=0)
    a_ids, b_ids = prompt(35, 2), prompt(36, 40)
    (_, sink_a), (_, sink_b) = together(loop, [(a_ids, 5), (b_ids, 2)])
    assert sink_a.wait() == model.expected(a_ids, 5) and sink_b.wait() == model.expected(b_ids, 2)
    loop.stop()
    assert model.events == [R(0), R(1), P(1, 0, 16), P(1, 16, 32), P(1, 32, 39)] + S(0, 6)


def test_cancel_during_the_prefill_phase():
    """The row is free at the next iteration and holds what the completed passes wrote: the next request reuses
    exactly that (the scripted model checks that the row holds ids[:start])."""
    holder = {}

    def on_prefill(k):
        if k == 1:  # the second pass is starting: it completes, then the row is given back
            holder["loop"].cancel(holder["b"])
        if k == 5:  # the first pass of ``e`` below is starting: ``f``, which queues behind it, is cancelled
            holder["loop"].cancel(holder["f"])

    model = pmodel(rows=2, on_prefill=on_prefill)
    loop = holder["loop"] = pmake(model)
    b_ids = prompt(40, 70)
    with loop._cv:
        b, sink_b = request(loop, b_ids, 4)
        holder["b"] = b
    assert sink_b.wait() == ([], "cancelled")
    assert model.events == [R(0), P(0, 0, 16), P(0, 16, 32)]
    assert (b.prefill_tokens, b.prefill_passes, b.generated, b.pf_pos) == (32, 2, 0, None)
    # a prompt that shares 40 tokens with the cancelled one: the row holds 32 of them, and they are reused as they are
    d_ids = b_ids[:40] + prompt(41, 30)
    d, sink_d = request(loop, d_ids, 3)
    assert sink_d.wait() == model.expected(d_ids, 3)
    assert model.events[3:] == [P(0, 32, 48), P(0, 48, 64), P(0, 64, 69)] + S(0, 3)
    assert (d.row, d.reused, d.prefill_tokens) == (0, 32, 37)
    # cancelled while it waits behind another request's prefill passes, before a pass of its own: its row was reset
    # at admission and holds nothing
    e_ids, f_ids = prompt(42, 30), prompt(43, 30)
    n_events = len(model.events)
    with loop._cv:
        (e, sink_e), (f, sink_f) = together(loop, [(e_ids, 2), (f_ids, 2)])
        holder["f"] = f
    assert sink_f.wait() == ([], "cancelled") and sink_e.wait() == model.expected(e_ids, 2)
    loop.stop()
    assert (e.row, f.row, f.prefill_tokens) == (1, 0, 0)
    assert model.events[n_events:] == [R(1), R(0), P(1, 0, 16), P(1, 16, 29)] + S(3, 2)
    s = loop.stats()
    assert (s["cancelled"], s["done"], s["rows_prefilling"], s["rows_bound"]) == (2, 2, 0, 0)
    assert [r["finish"] for r in s["recent_requests"]] == ["cancelled", "length", "cancelled", "length"]
    rows_are_true(loop, model)


def test_prefill_or_steps_is_decided_by_tokens_per_pass():
    """The device's sizes, default 64: prefill when (N - 1 - K) / passes >= 64, with the passes over [start, N - 1)."""
    model = ScriptedModel(rows=1, prefill=True, record=True)
    loop = make(model)
    # N - 1 on the chunk boundary: ONE pass (to N it would be two), and the last token's step
    p1 = prompt(90, 4097)
    a, sink = request(loop, p1, 1)
    assert sink.wait() == model.expected(p1, 1) and model.events == [R(0), P(0, 0, 4096)] + S(0)
    # K = 4,095 of N = 4,200: 104 tokens to go, but from the grid point 0 they are two passes, 52 per pass: steps
    p2 = p1[:4095] + [(p1[4095] + 1) % 1000] + prompt(91, 104)
    n_events = len(model.events)
    b, sink = request(loop, p2, 1)
    assert sink.wait() == model.expected(p2, 1) and len(p2) == 4200
    assert model.events[n_events:] == [R(0, 4095)] + S(1, 105)
    assert (b.reused, b.prefill_tokens, b.step_tokens) == (4095, 0, 105)
    # a turn that adds 559 tokens to the 4,200 the row holds: one pass from 4,096
    p3 = p2 + prompt(92, 559)
    n_events = len(model.events)
    c, sink = request(loop, p3, 1)
    assert sink.wait() == model.expected(p3, 1)
    assert model.events[n_events:] == [R(0, 4096), P(0, 4096, 4758)] + S(106)
    assert (c.reused, c.prefill_tokens, c.step_tokens) == (4096, 662, 1)
    # the same 559 tokens on a row that holds 8,000: two passes from 4,096 (279 tokens to go per pass)
    p4 = prompt(93, 8000)
    d, sink = request(loop, p4, 1)
    assert sink.wait() == model.expected(p4, 1) and (d.reused, d.prefill_passes, d.prefill_tokens) == (0, 2, 7999)
    p5 = p4 + prompt(94, 559)
    n_events = len(model.events)
    e, sink = request(loop, p5, 1)
    assert sink.wait() == model.expected(p5, 1)
    assert model.events[n_events:] == [R(0, 4096), P(0, 4096, 8192), P(0, 8192, 8558)] + S(model.passes - 1)
    assert (e.reused, e.prefill_passes, e.prefill_tokens, e.step_tokens) == (4096, 2, 4462, 1)
    loop.stop()
    for req in (a, b, c, d, e):
        assert req.reused + req.prefill_tokens + req.step_tokens == req.n
    rows_are_true(loop, model)

    # start == N - 1: no pass at all, also in a loop that prefills whenever there is a pass (prefill_min_tokens=0)
    model = pmodel(rows=1)
    loop = pmake(model, prefill_min_tokens=0)
    ids = prompt(95, 17)
    for _ in range(2):
        _, sink = request(loop, ids, 1)
        assert sink.wait() == model.expected(ids, 1)
    loop.stop()
    assert model.events == [R(0), P(0, 0, 16)] + S(0) + [R(0, 16)] + S(1)


def test_a_short_chat_takes_the_empty_row_not_the_row_of_a_long_conversation():
    """The device's sizes. Row 0 holds a conversation of 12,300 tokens; a 42-token prompt shares its first 15
    tokens (a chat template's opening). It would be fed by steps on either row, and 15 kept tokens (fewer than
    prefill_min_tokens) do not decide the row: it takes the row released longest ago, the empty one."""
    model = ScriptedModel(rows=2, prefill=True, record=True)
    loop = make(model)
    conv = prompt(100, 12_300)
    a, sink_a = request(loop, conv, 2)
    gen, _ = sink_a.wait()
    assert a.row == 0 and a.prefill_passes == 4
    chat = conv[:15] + [(conv[15] + 1) % 1000] + prompt(101, 26)
    n_events = len(model.events)
    b, sink_b = request(loop, chat, 3)
    assert sink_b.wait() == model.expected(chat, 3) and len(chat) == 42
    assert (b.row, b.reused, b.step_tokens) == (1, 0, 42)
    assert model.events[n_events:] == [R(1)] + S(2, 42 + 3 - 1)
    # the conversation's next turn finds its row as it left it: one pass from 12,288
    turn2 = conv + gen + prompt(102, 600)
    n_events = len(model.events)
    c, sink_c = request(loop, turn2, 2)
    assert sink_c.wait() == model.expected(turn2, 2)
    assert (c.row, c.reused, c.prefill_passes) == (0, 12_288, 1)
    assert model.events[n_events : n_events + 2] == [R(0, 12_288), P(0, 12_288, 12_901)]
    # where the line is: 100 shared tokens of a prompt that goes by steps (20 to go) are kept, on the row that has them
    other = conv[:100] + [(conv[100] + 1) % 1000] + prompt(103, 20)
    d, sink_d = request(loop, other, 1)
    assert sink_d.wait() == model.expected(other, 1) and (d.row, d.reused, d.prefill_passes) == (0, 100, 0)
    loop.stop()
    rows_are_true(loop, model)


def test_rows_that_tie_after_the_rounding_to_the_grid_go_by_release_order():
    """Two rows share 40 and 35 tokens with a prompt that is prefilled: both keep 32 (grid 16). The row released
    longest ago is taken, not the one with the longer common prefix; the empty third row keeps nothing and loses."""
    model = pmodel(rows=3)
    loop = pmake(model)
    base = prompt(110, 40)
    x = base + prompt(111, 10)
    y = base[:35] + [(base[35] + 1) % 1000] + prompt(112, 14)
    (a, sink_a), (b, sink_b) = together(loop, [(x, 40), (y, 2)])  # y ends first: its row is the older one
    sink_a.wait(), sink_b.wait()
    assert (a.row, b.row) == (0, 1) and b.t_done < a.t_done
    assert loop._rows[1].released < loop._rows[0].released
    new = base + [(x[40] + 1) % 1000] + prompt(113, 59)
    n_events = len(model.events)
    c, sink_c = request(loop, new, 2)
    assert sink_c.wait() == model.expected(new, 2)
    assert (c.row, c.reused) == (1, 32) and model.events[n_events : n_events + 2] == [R(1, 32), P(1, 32, 48)]
    # now row 1 is the one released last: the next such prompt takes row 0 (40 shared tokens on both, 32 kept)
    again = base + [(x[40] + 2) % 1000] + prompt(114, 59)
    n_events = len(model.events)
    d, sink_d = request(loop, again, 2)
    assert sink_d.wait() == model.expected(again, 2)
    assert (d.row, d.reused) == (0, 32) and model.events[n_events : n_events + 2] == [R(0, 32), P(0, 32, 48)]
    # a row that keeps more wins over an older one: 48 kept on row 0 (K = 50) against 32 on row 1
    more = again[:50] + [(again[50] + 1) % 1000] + prompt(115, 40)
    e, sink_e = request(loop, more, 1)
    assert sink_e.wait() == model.expected(more, 1) and (e.row, e.reused) == (0, 48)
    loop.stop()
    assert model.resets == [1, 1, 0]  # the third row was never used
    rows_are_true(loop, model)


def test_a_failing_prefill_ends_everything():
    def on_prefill(k):
        if k == 1:
            raise RuntimeError("prefill is unrecoverable")

    model = pmodel(rows=2, on_prefill=on_prefill)
    loop = pmake(model, decode_between=2)
    (a, sink_a), (b, sink_b), (c, sink_c) = together(
        loop, [(prompt(50, 2), 100), (prompt(51, 70), 4), (prompt(52, 3), 5)]  # c waits: both rows are taken
    )
    reason = "error: RuntimeError: prefill is unrecoverable"
    assert sink_a.wait()[1] == reason and sink_b.wait() == ([], reason) and sink_c.wait() == ([], reason)
    loop._thread.join(WAIT)
    assert loop.error == "RuntimeError: prefill is unrecoverable" and model.closed == 1
    # one prefill pass, the two decode passes after it, then the pass that failed: nothing touched the model after
    assert model.events == [R(0), R(1), P(1, 0, 16)] + S(0, 2) and model.prefill_passes == 1 and model.passes == 2
    assert len(sink_a.tokens) == 1  # the output of its second prompt token
    with pytest.raises(RuntimeError, match="not running"):  # allow-pytest.raises: host-side check
        loop.submit(DecodeRequest([1], 1, Sink()))


class Plain:
    """The plain interface of PLAN.md 7 and nothing else: no capability attributes, no keep, no prefill."""

    def __init__(self, **kw):
        self.inner = ScriptedModel(record=True, **kw)
        self.rows, self.max_positions = self.inner.rows, self.inner.max_positions

    def reset_row(self, row):
        self.inner.reset_row(row)

    def step(self, tokens, positions):
        return self.inner.step(tokens, positions)


def test_a_model_without_prefill_is_served_as_before():
    for model, inner in [(m, m.inner) for m in [Plain(rows=2)]] + [(m, m) for m in [ScriptedModel(rows=2, rewind=True, record=True)]]:  # fmt: skip
        loop = make(model, prefill_min_tokens=0, decode_between=0)  # the two parameters mean nothing here
        ids = prompt(60, 200)
        req, sink = request(loop, ids, 4)
        assert sink.wait() == inner.expected(ids, 4)
        loop.stop()
        assert inner.events == [R(0)] + S(0, 200 + 4 - 1)
        s = loop.stats()
        assert (s["prefill_passes"], s["prefill_tokens"], s["prefill_s"], s["prefill"]) == (0, 0, 0.0, None)
        assert (s["passes"], s["prompt_tokens_fed"], req.step_tokens, req.prefill_tokens) == (203, 200, 200, 0)

    # a prefill entry without a rewind is not used (a reused row could not be cut back to the grid)
    model = pmodel(rows=1)
    model.supports_rewind = False
    loop = make(model, prefill_min_tokens=0)
    ids = prompt(61, 50)
    _, sink = request(loop, ids, 2)
    assert sink.wait() == model.expected(ids, 2)
    loop.stop()
    assert model.prefill_passes == 0 and model.passes == 51 and loop.stats()["prefill"] is None


def test_a_grid_the_chunk_cannot_reach_is_refused_when_the_model_is_built():
    loop = DecodeLoop(lambda: pmodel(prefill_chunk=8, prefill_grid=16)).start()
    assert loop.ready.wait(WAIT) and "prefill_grid 16 / prefill_chunk 8" in loop.error


def test_time_in_prefill_and_decode_passes_is_counted():
    model = pmodel(rows=2, prefill_s=0.03, pass_s=0.004)
    loop = pmake(model)
    ids = prompt(70, 70)
    req, sink = request(loop, ids, 6)
    assert sink.wait() == model.expected(ids, 6)
    loop.stop()
    s = loop.stats()
    assert s["prefill_passes"] == 5 and s["passes"] == 6
    assert 5 * 0.03 <= s["prefill_s"] < 5 * 0.03 + 1.0 and 6 * 0.004 <= s["step_s"] < 6 * 0.004 + 1.0
    # admission to first token: the five prefill passes and one step
    first = req.record()["admit_to_first_s"]
    assert 5 * 0.03 + 0.004 <= first < 5 * 0.03 + 0.004 + 1.0 and s["admit_to_first_s_sum"] == first


def test_soak_with_prefill():
    """300 requests on 8 rows: prompts of 1 to 11 tokens (a third) or 12 to 139 (grid 16, prefill from 8 tokens per
    pass), arrivals between and during passes, one in five cancelled at a random moment, and at one prefill pass in
    sixteen a request that is in its prefill phase is cancelled by the device thread; the last hundred come in ten
    rounds of five new conversations and then their five next turns (3, 20 or 45 more tokens: the rows still hold
    them). Every request that ran to its end has its own function's tokens, every cancelled one a
    beginning of them; the scheduling rule is checked at every prefill pass by the device thread itself; at the end
    the loop's record of every row is what the model holds."""
    rng, device_rng = random.Random(11), random.Random(12)
    between = 3
    state = {"steps_since": between, "broken": [], "with_decode_work": 0, "cancelled_in_phase": {}}

    def on_step(k):
        state["steps_since"] += 1

    def on_prefill(k):  # on the device thread, inside the loop's own iteration: its state is still
        decoding = [r for r in loop._rows if r.req is not None and r.req.pf_pos is None]
        if decoding:
            state["with_decode_work"] += 1
            if state["steps_since"] < between:
                state["broken"].append((k, state["steps_since"]))
        state["steps_since"] = 0
        if device_rng.random() < 1 / 16:
            victim = device_rng.choice(list(loop._prefill_q))
            state["cancelled_in_phase"][victim.rid] = victim
            loop.cancel(victim)

    model = ScriptedModel(
        rows=8, prefill=True, prefill_chunk=G, prefill_grid=G, pass_s=0.0003, prefill_s=0.0006,
        next_token=lambda h: hash_token(h, eos_id=EOS, eos_after=150), on_step=on_step, on_prefill=on_prefill,
    )  # fmt: skip
    loop = pmake(model, decode_between=between)
    jobs = []

    def launch(ids):
        m = rng.randrange(1, 40)
        req, sink = request(loop, ids, m)
        jobs.append((ids, m, sink, req))
        if rng.random() < 1 / 5:
            threading.Timer(rng.random() * 0.6, loop.cancel, [req]).start()
        if rng.random() < 0.3:
            threading.Event().wait(rng.random() * 0.004)

    for i in range(200):
        launch(prompt(3000 + i, rng.randrange(1, 12) if i % 3 == 0 else rng.randrange(12, 140)))
    for job in jobs:
        job[2].wait()
    for i in range(10):
        for k in range(5):
            launch(prompt(4000 + 10 * i + k, rng.randrange(1, 60)))
        for job in jobs[-5:]:
            job[2].wait()
        for k, base in enumerate(jobs[-5:]):  # the next turn of each: what it was given, and more
            launch(base[0] + base[2].tokens + prompt(5000 + 10 * i + k, rng.choice([3, 3, 20, 45])))
    ended = {"stop": 0, "length": 0, "cancelled": 0}
    cancelled_in_prefill = prefilled = stepped = reusing = 0
    for ids, m, sink, req in jobs:
        tokens, finish = sink.wait()
        want, want_finish = model.expected(ids, m, stop_ids=[EOS])
        ended[finish] += 1
        prefilled += req.prefill_passes > 0
        stepped += req.prefill_passes == 0 and req.row is not None
        reusing += req.reused > 0
        if finish == "cancelled":
            assert tokens == want[: len(tokens)]
            cancelled_in_prefill += req.prefill_passes > 0 and req.generated == 0 and req.fed < req.n - 1
        else:
            assert (tokens, finish) == (want, want_finish)
            # how the prompt came in: reused + prefilled + stepped
            assert req.reused + req.prefill_tokens + req.step_tokens == req.n
    loop.stop()
    s = loop.stats()
    assert loop.error is None and s["done"] + s["cancelled"] == 300 and ended["cancelled"] == s["cancelled"]
    assert state["broken"] == [], state["broken"]
    assert ended["stop"] > 0 and ended["length"] > 0 and prefilled > 50 and stepped > 10
    in_phase = list(state["cancelled_in_phase"].values())
    assert all(r.finish == "cancelled" and r.generated == 0 and r.pf_pos is None for r in in_phase)
    assert len(in_phase) > 20 and cancelled_in_prefill > 3 and reusing > 20
    assert s["prefill_passes"] == model.prefill_passes and s["prefill_tokens"] == model.prefill_tokens
    assert s["passes"] == model.passes and s["rows_prefilling"] == 0
    rows_are_true(loop, model)
    print(f"soak with prefill: {ended} ({len(in_phase)} cancelled in their prefill phase, {cancelled_in_prefill} "
          f"of them between two of their passes), {prefilled} "
          f"requests prefilled, {stepped} by steps, {s['prefill_passes']} prefill passes "
          f"({state['with_decode_work']} with decode work present) / {s['prefill_tokens']} tokens, {s['passes']} "
          f"decode passes, {s['rows_served'] / s['passes']:.2f} rows per pass, {s['reused_tokens']} tokens reused by "
          f"{reusing} requests, "
          f"{s['rewinds']} rewinds, {s['resets']} resets")  # fmt: skip
