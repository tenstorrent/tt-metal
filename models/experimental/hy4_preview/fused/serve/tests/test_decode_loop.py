# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The decode-only loop (decode_loop.py) on the scripted model: rows, idle rows, staggered starts, more requests
than rows, EOS / stop ids, cancellation, a request arriving during a pass, refusals, prefix reuse, a failing model,
the device-owner thread. CPU only; the scripted model checks the DecodeModel contract on every call."""

import random
import threading

import pytest

from models.experimental.hy4_preview.fused.serve.decode_loop import DecodeLoop, DecodeRequest, PromptTooLong
from models.experimental.hy4_preview.fused.serve.scripted_model import ScriptedModel, hash_token

EOS = 999_999
WAIT = 30.0


class Sink:
    """What a request was handed."""

    def __init__(self):
        self.tokens, self.finish, self.done = [], None, threading.Event()
        self.threads = set()

    def __call__(self, token, finish):
        self.threads.add(threading.get_ident())
        if token is not None:
            assert self.finish is None, "a token after the finish"
            self.tokens.append(token)
        if finish is not None:
            assert self.finish is None, "two finishes"
            self.finish = finish
            self.done.set()

    def wait(self):
        assert self.done.wait(WAIT), "the request did not end"
        return self.tokens, self.finish


def make(model, **kw):
    loop = DecodeLoop(lambda: model, eos_ids=[EOS], **kw).start()
    assert loop.ready.wait(WAIT) and loop.error is None
    return loop


def request(loop, ids, max_new, **kw):
    sink = Sink()
    req = DecodeRequest(ids, max_new, sink, **kw)
    loop.submit(req)
    return req, sink


def prompt(seed, n):
    rng = random.Random(seed)
    # (SAST: this generator makes test data or a delay, never a secret or an identifier; a reproducible one is wanted)
    # bearer:disable python_lang_weak_random
    return [rng.randrange(1000) for _ in range(n)]


def test_one_request():
    model = ScriptedModel(rows=8, record=True)
    loop = make(model)
    ids = prompt(1, 11)
    req, sink = request(loop, ids, 7)
    assert sink.wait() == model.expected(ids, 7)
    assert sink.finish == "length" and len(sink.tokens) == 7
    loop.stop()
    # one pass per prompt token, then one per generated token but the first (it came with the last prompt token)
    assert model.passes == 11 + 7 - 1 == req.passes
    assert model.resets == [1] + [0] * 7
    # the row was fed the prompt at positions 0 .. 10, then its own outputs; the other rows were idle in every pass
    fed = [call[0][0] for call in model.calls]
    assert fed == ids + sink.tokens[:-1]
    assert [call[1][0] for call in model.calls] == list(range(17))
    assert all(call[0][1:] == (None,) * 7 and call[1][1:] == (None,) * 7 for call in model.calls)
    s = loop.stats()
    assert (s["passes"], s["rows_served"], s["prompt_tokens_fed"], s["generated"], s["done"]) == (17, 17, 11, 7, 1)


def test_rows_share_passes_and_stay_apart():
    """Three requests of different lengths in the same passes: each gets its own function's tokens."""
    gate = threading.Event()
    model = ScriptedModel(rows=4, record=True, on_step=lambda k: gate.wait(WAIT))
    loop = make(model)
    specs = [(prompt(s, n), m) for s, n, m in [(2, 5, 9), (3, 12, 3), (4, 1, 14)]]
    sinks = [request(loop, ids, m)[1] for ids, m in specs]  # all three wait before the first pass runs
    gate.set()
    for (ids, m), sink in zip(specs, sinks):
        assert sink.wait() == model.expected(ids, m)
    loop.stop()
    assert model.max_active == 3
    assert model.passes == max(n + m - 1 for n, m in [(5, 9), (12, 3), (1, 14)])  # nothing ran alone that could share
    # the first pass ran the three prompts' first tokens at position 0 and left the fourth row idle
    assert model.calls[0] == ((specs[0][0][0], specs[1][0][0], specs[2][0][0], None), (0, 0, 0, None))
    # pass 5: row 0 generates (5 prompt tokens fed), row 1 is still in its prompt, row 2 generates
    tokens, positions = model.calls[5]
    assert positions == (5, 5, 5, None) and tokens[1] == specs[1][0][5]
    assert tokens[0] == sinks[0].tokens[0] and tokens[2] == sinks[2].tokens[4]


def test_staggered_starts():
    """Requests that start at different passes: a row feeds its prompt while others generate."""
    model = ScriptedModel(rows=3, record=True)
    late = {}

    def on_step(k):
        for at, (ids, m) in list(pending.items()):
            if k == at:
                late[at] = request(loop, ids, m)
                del pending[at]

    model.on_step = on_step
    pending = {4: (prompt(11, 6), 5), 9: (prompt(12, 3), 8)}
    late_specs = dict(pending)
    loop = make(model)
    first = (prompt(10, 2), 20)
    _, sink0 = request(loop, *first)
    assert sink0.wait() == model.expected(*first)
    for at, (ids, m) in late_specs.items():
        req, sink = late[at]
        assert sink.wait() == model.expected(ids, m)
        # submitted while pass ``at`` ran: its first token went into the next pass, at position 0 of its row
        row = req.row
        first_pass = next(i for i, call in enumerate(model.calls) if call[1][row] is not None)
        assert first_pass == at + 1 and model.calls[first_pass][1][row] == 0
        assert model.calls[first_pass][0][row] == ids[0]
        # in that pass row 0 was generating (its position is past its 2-token prompt)
        assert model.calls[first_pass][1][0] == first_pass and first_pass >= 2
    loop.stop()


def test_more_requests_than_rows_fifo():
    gate = threading.Event()
    model = ScriptedModel(rows=4, record=True, on_step=lambda k: gate.wait(WAIT))
    loop = make(model)
    specs = [(prompt(100 + i, 1 + i % 5), 2 + (i * 7) % 6) for i in range(20)]
    pairs = [request(loop, ids, m) for ids, m in specs]
    gate.set()
    for (ids, m), (req, sink) in zip(specs, pairs):
        assert sink.wait() == model.expected(ids, m)
    loop.stop()
    assert model.max_active == 4
    # arrival order is admission order: a later request never got its row before an earlier one
    bound = [req.t_bound for req, _ in pairs]
    assert bound == sorted(bound)
    assert loop.stats()["done"] == 20 and sum(model.resets) == 20


def test_eos_stop_ids_and_ignore_eos():
    model = ScriptedModel(rows=2, next_token=lambda h: hash_token(h, eos_id=EOS, eos_after=9))
    loop = make(model)
    ids = prompt(5, 4)
    # the reply ends by itself: 5 tokens (histories of 4 .. 8), then EOS, which is not handed out
    req, sink = request(loop, ids, 50)
    tokens, finish = sink.wait()
    assert finish == "stop" and len(tokens) == 5 and EOS not in tokens
    assert (tokens, finish) == model.expected(ids, 50, stop_ids=[EOS])
    assert req.generated == 6  # the EOS pass is counted
    # a request's own stop id
    stop = tokens[2]
    _, sink = request(loop, ids, 50, stop_ids=[stop])
    assert sink.wait() == (tokens[:2], "stop")
    # ignore_eos: EOS is a token like any other and the request runs to its length
    _, sink = request(loop, ids, 12, ignore_eos=True)
    tokens2, finish2 = sink.wait()
    assert finish2 == "length" and len(tokens2) == 12 and tokens2[:5] == tokens and tokens2[5] == EOS
    # EOS as the token that also reaches max_new: "stop"
    _, sink = request(loop, ids, 6)
    assert sink.wait() == (tokens, "stop")
    loop.stop()


def test_cancel_in_flight_and_waiting():
    passes = threading.Semaphore(0)
    model = ScriptedModel(rows=1, record=True, on_step=lambda k: passes.acquire(timeout=WAIT))
    loop = make(model)
    a, sink_a = request(loop, prompt(6, 3), 1000)
    b, sink_b = request(loop, prompt(7, 3), 1000)  # waits: the one row is taken
    c_spec = (prompt(8, 2), 4)
    c, sink_c = request(loop, *c_spec)
    for _ in range(6):  # a: 3 prompt passes + 3 more
        passes.release()
    while len(sink_a.tokens) < 4:
        threading.Event().wait(0.001)
    loop.cancel(b)  # cancelled while waiting: it never gets a row
    loop.cancel(a)  # cancelled in flight: the row is given back before the next pass
    for _ in range(100):
        passes.release()
    assert sink_a.wait()[1] == "cancelled" and sink_b.wait() == ([], "cancelled")
    assert sink_a.tokens == model.expected(a.ids, 1000)[0][: len(sink_a.tokens)] and len(sink_a.tokens) <= 5
    assert sink_c.wait() == model.expected(*c_spec)
    loop.stop()
    assert b.row is None and c.row == 0 and model.resets == [2]
    s = loop.stats()
    assert s["cancelled"] == 2 and s["done"] == 1


def test_request_arrives_during_a_pass():
    in_pass, go = threading.Event(), threading.Event()

    def on_step(k):
        if k == 3:
            in_pass.set()
            go.wait(WAIT)

    model = ScriptedModel(rows=2, record=True, on_step=on_step)
    loop = make(model)
    a_spec, b_spec = (prompt(20, 2), 10), (prompt(21, 4), 3)
    _, sink_a = request(loop, *a_spec)
    assert in_pass.wait(WAIT)  # the device thread is inside pass 3
    b, sink_b = request(loop, *b_spec)  # submit returns at once, from this thread
    assert model.passes == 3 and b.row is None
    go.set()
    assert sink_a.wait() == model.expected(*a_spec) and sink_b.wait() == model.expected(*b_spec)
    loop.stop()
    assert model.calls[3][1] == (3, None)  # the pass it arrived in ran without it
    assert model.calls[4][1] == (4, 0) and model.calls[4][0][1] == b_spec[0][0]  # the next pass has it at position 0


def test_refusals():
    model = ScriptedModel(rows=2, max_positions=64)
    loop = make(model)
    sink = Sink()
    with pytest.raises(PromptTooLong, match="exceeds the 64 positions"):  # allow-pytest.raises: host-side check
        loop.submit(DecodeRequest(prompt(30, 40), 25, sink))
    with pytest.raises(PromptTooLong, match="empty"):  # allow-pytest.raises: host-side check
        loop.submit(DecodeRequest([], 5, sink))
    with pytest.raises(PromptTooLong, match="at least 1"):  # allow-pytest.raises: host-side check
        loop.submit(DecodeRequest([1], 0, sink))
    assert sink.tokens == [] and sink.finish is None and loop.stats()["refused"] == 3
    # exactly at the limit: accepted, and no position reaches max_positions (the scripted model asserts it)
    ids = prompt(31, 40)
    _, sink = request(loop, ids, 24)
    assert sink.wait() == model.expected(ids, 24)
    loop.stop()
    assert loop.error is None


def test_prefix_reuse():
    model = ScriptedModel(rows=2, record=True)
    loop = make(model)
    p = prompt(40, 6)
    a, sink_a = request(loop, p, 5)
    gen, _ = sink_a.wait()
    # the row holds the prompt and the outputs that were fed back: all but the last
    extended = p + gen + prompt(41, 3)
    before = model.passes
    b, sink_b = request(loop, extended, 4)
    assert sink_b.wait() == model.expected(extended, 4)
    assert b.row == a.row and b.reused == len(p) + 4 and model.resets[a.row] == 1
    # only the tokens the row did not hold cost passes: 14 - 10 prompt tokens, then 3 more outputs
    assert model.passes - before == (len(extended) - b.reused) + 4 - 1
    # a prompt that does not continue any row: the row released longest ago is reset (the other one, never used)
    other = prompt(42, 5)
    c, sink_c = request(loop, other, 2)
    assert sink_c.wait() == model.expected(other, 2) and c.reused == 0 and c.row != a.row
    # the same prompt again: the row holds prompt + 1 output, which is not a prefix of the prompt -> reset
    d, sink_d = request(loop, other, 2)
    assert sink_d.wait() == model.expected(other, 2) and d.reused == 0
    # a prompt equal to what a row holds is not a PROPER prefix (its last token must still run): reset
    held = extended + sink_b.tokens[:-1]
    e, sink_e = request(loop, held, 2)
    assert sink_e.wait() == model.expected(held, 2) and e.reused == 0
    loop.stop()
    assert loop.stats()["reused_tokens"] == len(p) + 4

    model = ScriptedModel(rows=2)
    loop = make(model, prefix_reuse=False)
    _, s1 = request(loop, p, 5)
    s1.wait()
    b, s2 = request(loop, extended, 4)
    assert s2.wait() == model.expected(extended, 4) and b.reused == 0 and sum(model.resets) == 2
    loop.stop()


def test_model_failure_ends_everything():
    def on_step(k):
        if k == 5:
            raise RuntimeError("device is unrecoverable")

    model = ScriptedModel(rows=1, on_step=on_step)
    loop = make(model)
    _, sink_a = request(loop, prompt(50, 2), 100)
    _, sink_b = request(loop, prompt(51, 2), 100)  # waiting
    assert sink_a.wait()[1] == "error: RuntimeError: device is unrecoverable"
    assert sink_b.wait() == ([], "error: RuntimeError: device is unrecoverable")
    assert len(sink_a.tokens) == 4  # passes 0 .. 4 ran: 2 prompt tokens, outputs of passes 1 .. 4
    loop._thread.join(WAIT)
    with pytest.raises(RuntimeError, match="not running"):  # allow-pytest.raises: host-side check
        loop.submit(DecodeRequest([1], 1, Sink()))
    assert model.passes == 5  # nothing touched the model after the failure


def test_factory_failure():
    def factory():
        raise OSError("no device")

    loop = DecodeLoop(factory).start()
    assert loop.ready.wait(WAIT) and loop.error == "model factory: OSError: no device"


def test_one_thread_owns_the_model():
    seen = {"factory": None, "reset": set(), "step": set()}

    class Model(ScriptedModel):
        def reset_row(self, row):
            seen["reset"].add(threading.get_ident())
            super().reset_row(row)

        def step(self, tokens, positions):
            seen["step"].add(threading.get_ident())
            return super().step(tokens, positions)

    def factory():
        seen["factory"] = threading.get_ident()
        return Model(rows=2)

    loop = DecodeLoop(factory, eos_ids=[EOS]).start()
    assert loop.ready.wait(WAIT)
    sinks = [request(loop, prompt(60 + i, 3), 4)[1] for i in range(5)]
    for s in sinks:
        s.wait()
    loop.stop()
    owner = seen["factory"]
    assert owner != threading.get_ident() and seen["reset"] == {owner} and seen["step"] == {owner}
    assert all(s.threads == {owner} for s in sinks)  # tokens are handed out by the device thread


def test_stop_ends_requests_in_flight():
    gate = threading.Event()
    model = ScriptedModel(rows=1, on_step=lambda k: gate.wait(WAIT))
    loop = make(model)
    _, sink_a = request(loop, prompt(70, 2), 100)
    _, sink_b = request(loop, prompt(71, 2), 100)
    stopper = threading.Thread(target=loop.stop)
    stopper.start()
    gate.set()
    stopper.join(WAIT)
    assert sink_a.wait()[1] == "error: the server stopped" and sink_b.wait()[1] == "error: the server stopped"


def test_soak_random_arrivals_and_cancels():
    """300 requests, random lengths, arrivals between passes and during them, one in six cancelled at a random
    moment, the last hundred half continuations of finished ones: every request that ran to its end has exactly its
    own function's tokens, every cancelled one a prefix of them."""
    rng = random.Random(7)
    model = ScriptedModel(rows=8, next_token=lambda h: hash_token(h, eos_id=EOS, eos_after=40), pass_s=0.0003)
    loop = make(model)
    jobs = []

    def launch(ids):
        # bearer:disable python_lang_weak_random
        m = rng.randrange(1, 25)
        req, sink = request(loop, ids, m)
        jobs.append((ids, m, sink, req))
        # bearer:disable python_lang_weak_random
        if rng.random() < 1 / 6:
            # bearer:disable python_lang_weak_random
            threading.Timer(rng.random() * 0.3, loop.cancel, [req]).start()
        # bearer:disable python_lang_weak_random
        if rng.random() < 0.3:
            # bearer:disable python_lang_weak_random
            threading.Event().wait(rng.random() * 0.004)

    for i in range(200):
        # bearer:disable python_lang_weak_random
        launch(prompt(1000 + i, rng.randrange(1, 30)))
    for job in jobs:
        job[2].wait()
    finished = [j for j in jobs if j[2].finish == "length"]
    for i in range(100):
        # bearer:disable python_lang_weak_random
        ids = prompt(2000 + i, rng.randrange(1, 30))
        if i % 2 == 0:  # continue a finished conversation: its row may still hold it (prefix reuse)
            # bearer:disable python_lang_weak_random
            base = finished[-1 - rng.randrange(12)]
            ids = base[0] + base[2].tokens + ids[:3]
        launch(ids)
    ended = {"stop": 0, "length": 0, "cancelled": 0}
    in_flight = 0
    for ids, m, sink, req in jobs:
        tokens, finish = sink.wait()
        want, want_finish = model.expected(ids, m, stop_ids=[EOS])
        ended[finish] += 1
        if finish == "cancelled":
            assert tokens == want[: len(tokens)]
            in_flight += req.row is not None
        else:
            assert (tokens, finish) == (want, want_finish)
    loop.stop()
    s = loop.stats()
    assert loop.error is None and s["done"] + s["cancelled"] == 300 and ended["cancelled"] == s["cancelled"]
    # (how many were cancelled in flight, how many continuations found their row and how full the passes were depend
    # on timing: they are printed, and each has a test of its own above)
    assert ended["stop"] > 0 and ended["length"] > 0
    print(f"soak: {ended} ({in_flight} cancelled in flight), {s['passes']} passes, "
          f"{s['rows_served'] / s['passes']:.2f} rows per pass, {s['reused_tokens']} prompt tokens reused, "
          f"{s['resets']} resets")  # fmt: skip


def test_prefix_reuse_with_a_rewinding_model():
    """reset_row(row, keep=k): the common beginning of a row and a new prompt is reused, whatever follows it in the
    row (a chat's next turn shares the conversation up to the previous generation prompt)."""
    model = ScriptedModel(rows=2, rewind=True, record=True)
    loop = make(model)
    p = prompt(80, 10)
    a, sink_a = request(loop, p, 6)
    gen, _ = sink_a.wait()
    # the next turn: the same 10 tokens, then other text than what the row went on with
    turn2 = p + prompt(81, 5)
    before = model.passes
    b, sink_b = request(loop, turn2, 4)
    assert sink_b.wait() == model.expected(turn2, 4)
    assert b.row == a.row and b.reused == 10 and model.rewinds == 1 and model.resets[a.row] == 1
    assert model.passes - before == 5 + 4 - 1  # only the 5 new prompt tokens were fed
    assert model.calls[before][1][a.row] == 10  # ... starting at position 10
    # the very same prompt again: everything but its last token is reused (that one must run for the first output)
    before = model.passes
    c, sink_c = request(loop, turn2, 3)
    assert sink_c.wait() == model.expected(turn2, 3) and c.reused == len(turn2) - 1
    assert model.passes - before == 1 + 3 - 1
    # a prompt that shares nothing: a plain reset of the other row
    other = prompt(82, 4)
    d, sink_d = request(loop, other, 2)
    assert sink_d.wait() == model.expected(other, 2) and d.reused == 0 and d.row != a.row
    # a continuation (the row's tokens are a proper prefix): no rewind is needed, none is issued
    cont = other + sink_d.tokens + prompt(83, 2)
    rewinds = model.rewinds
    e, sink_e = request(loop, cont, 2)
    assert sink_e.wait() == model.expected(cont, 2) and e.reused == len(other) + 1 and model.rewinds == rewinds
    loop.stop()
    s = loop.stats()
    assert s["rewinds"] == 2 and s["resets"] == 2 and s["reused_tokens"] == 10 + (len(turn2) - 1) + len(other) + 1
