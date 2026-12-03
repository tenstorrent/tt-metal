# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The vLLM path of the split on the host (no device, no vLLM): tt-metal's side is the ENGINE the plugin loads
(serve/generator_vllm_board.py HYV4BoardEngine: board_engine.BoardEngine and its declaration), the plugin's side is
the serving loop that drives it (vllm_tt_plugin.hy4: the Scheduler, and vllm_loop.ServingLoop, which turns that loop
one iteration per engine step of vLLM).

The main case: ONE request script (first turns of several lengths, second turns that continue a stored conversation,
short answers arriving on top of long ones) through
    a. the serving loop as server.py runs it (Scheduler.start: its own thread, requests submitted to it), and
    b. the vLLM path: ``ServingLoop.serve_step`` called as the plugin's runner calls it from vLLM's engine step
       (arrivals handed over between two steps, a request ended by vLLM's own count of its tokens, its id among the
       next step's departures),
    c. the plugin's own TTModelScheduledScheduler and TTModelScheduledRunner around that loop (with vLLM installed),
on the same engine (BoardEngine over scripted_pool.ScriptedPoolModel, whose tokens are a function of everything a
row's frames hold) and a clock that only the engine's operations advance. Required: the same sequence of device
operations, argument for argument (every copy, every prefill pass with its positions, every table write with its
rows, every pass of blocks with rows, positions, tokens and drafts: so the same passes, rows and parks), and the
model's own tokens for every request. And the same operations as BEFORE the serving loop moved to the plugin
(``BEFORE``: recorded from the tree at 5b80ec8ea58, where scheduler.py was this directory's).
"""

from __future__ import annotations

import hashlib
import json
import threading
import time as real_time
from types import SimpleNamespace

import numpy as np
import pytest

from models.experimental.hy4_preview.fused.serve import policy as pol
from models.experimental.hy4_preview.fused.serve import scheduler as sched_mod
from models.experimental.hy4_preview.fused.serve.board_engine import BoardEngine
from models.experimental.hy4_preview.fused.serve.config import ServeConfig
from models.experimental.hy4_preview.fused.serve.generator_vllm_board import HYV4BoardEngine
from models.experimental.hy4_preview.fused.serve.scheduler import Request, Scheduler
from models.experimental.hy4_preview.fused.serve.scripted_pool import ScriptedPoolModel, expected

from vllm_tt_plugin.hy4.vllm_loop import (
    SERVE_DEFAULTS,
    ServingLoop,
    StepResult,
)  # (the plugin's: the path is set above)

FRAME = 8192
EOS = 7
# r22's serving form: policy guard 256 / 7 s, queue sjf, the cap, blocks up to 4 by rule short, park K 5 / 256 / 2 s
FORM = dict(
    time_scale=0.0, pass_rows=True, rows=8, policy="guard", policy_k=256, max_wait_s=7.0, queue="sjf", prefill_cap=8,
    block_max=4, block_rule="short", park_rows=5, park_short=256, park_max_s=2.0,
)  # fmt: skip


class Clock:
    """scheduler.py's ``time``: perf_counter is advanced by the engine's operations and by nothing else."""

    def __init__(self):
        self.t = 0.0

    def perf_counter(self):
        return self.t

    def __getattr__(self, name):
        return getattr(real_time, name)


# The device operations of ``script(seed)`` through Scheduler.start BEFORE the move (tt-metal 5b80ec8ea58, the loop in
# fused/serve/scheduler.py; goal50/vllm3/old_dump.py): form -> (operations, sha256 of them, sha256 of the texts).
BEFORE = {
    "r22": (850, "e4af566617778a5ac8ad13556a6d2ae9819ec9ca192fbec5fa2cfe5aca451e3b", "f1ea99eaa0887565fe39e5a8de84be814a2949587097dd83fb0d91388b99b6fd"),
    "no_park": (823, "4234bd51444fc8b7a48d9c4c672303b8e1f417356977259592009e4f40b5a23b", "e7b7720c2858b443bd028eb5d442dbdfa8774f9dbf899c0c4e8e0580f2354852"),
    "no_blocks": (61, "8ca3da955235bd43b5ace82728de38847428925eb8d7a67e8085ea1a66c69edb", "e7b7720c2858b443bd028eb5d442dbdfa8774f9dbf899c0c4e8e0580f2354852"),
    "ratio_fifo": (860, "75f841aec786d02e83c3b0a7c1024fa6329a321a1a345e757d79ea4537ad52bf", "e7b7720c2858b443bd028eb5d442dbdfa8774f9dbf899c0c4e8e0580f2354852"),
}  # fmt: skip
FORMS = {"r22": (41, {}), "no_park": (7, dict(park_rows=0)), "no_blocks": (7, dict(block_max=1, park_rows=0)),
         "ratio_fifo": (7, dict(policy="ratio", policy_k=4, queue="fifo"))}  # fmt: skip


def digest(what) -> str:
    return hashlib.sha256(json.dumps(what, default=int, separators=(",", ":")).encode()).hexdigest()


class Recorded(BoardEngine):
    """Every device operation with its arguments, in order; each advances the clock by about what it costs."""

    COST = dict(copy_in=0.002, copy_out=0.003, copy_pool=0.002, prefill=0.9, tables=0.004, blocks=0.026)

    def __init__(self, clock, grid=512, eos_at=None):
        model = ScriptedPoolModel(max_positions=4 * FRAME, pool_frames=96, draft_steps=2, prefill_grid=grid)
        super().__init__(model, clock=False)
        self.vclock, self.ops = clock, []

    def _op(self, name, *what):
        self.ops.append((name,) + what)
        self.vclock.t += self.COST[name]

    def copy_in(self, pairs):
        self._op("copy_in", tuple(map(tuple, pairs)))
        super().copy_in(pairs)

    def copy_out(self, pairs):
        self._op("copy_out", tuple(map(tuple, pairs)))
        super().copy_out(pairs)

    def copy_pool(self, pairs):
        self._op("copy_pool", tuple(map(tuple, pairs)))
        super().copy_pool(pairs)

    def prefill_pass(self, start, end, ids):
        self._op("prefill", int(start), int(end), len(ids), int(ids[start]))
        super().prefill_pass(start, end, ids)

    def write_tables(self, tables):
        rows = tuple(tuple(f) for f in tables.get("frames_by_row", tables["frames"]))
        self._op("tables", rows, tuple(sorted((k, tuple(v)) for k, v in tables.get("blocks", {}).items())))
        super().write_tables(tables)

    def decode_blocks(self, blocks, ahead=False):
        self._op(
            "blocks", tuple((b.start, tuple(b.rows), b.position, b.token, tuple(b.drafts), b.want) for b in blocks)
        )
        return super().decode_blocks(blocks)


def script(seed=41):
    """[(when, prompt, limit)]: when = None (at the start) or (request, tokens): sent once that request has that
    many tokens (or has ended). Six long answers behind prompts of one to three passes; two waves of short answers
    on top; second turns of two conversations (the stored prompt, its answer, new text: the store continues them
    on the 512 grid); a prompt that shares nothing."""
    rng = np.random.default_rng(seed)
    text = lambda n: rng.integers(1000, 120000, n).astype(np.int32)
    out = []
    for i, (n, m) in enumerate([(600, 700), (4500, 800), (9000, 900), (700, 650), (5200, 750), (800, 850)]):
        out.append((None, text(n), m))
    for m in (90, 200):
        out.append(((0, 40), text(650 + m), m))
    for m in (64, 150, 30):
        out.append(((1, 420), text(5000 + m), m))
    # second turns: request 8 (a short answer of the second wave) and request 4 (a long one), continued (the store's
    # index is in blocks of 4,096 tokens: a conversation is found again from its first whole block on)
    for first, extra, m in ((8, 300, 120), (4, 2500, 60)):
        _, prompt, limit = out[first]
        again = np.concatenate([prompt, np.asarray(expected(prompt, limit), dtype=np.int32), text(extra)])
        out.append(((first, limit), again, m))
    out.append(((2, 880), text(12000), 40))
    return out


class Trace:
    """What a run leaves: the engine's operations and every request's tokens and end."""

    def __init__(self, eng, texts, reasons, stats):
        self.ops, self.texts, self.reasons, self.stats = getattr(eng, "ops", None), texts, reasons, stats


def due(items, sent, generated, ended):
    """Indices of the script not sent yet whose condition holds, in the script's order."""
    out = []
    for i, (when, _, _) in enumerate(items):
        if i in sent:
            continue
        if when is None or (when[0] in sent and (generated(when[0]) >= when[1] or ended(when[0]))):
            out.append(i)
    return out


def run_loop(items, cfg, clock, eos_id=None):
    """a. the loop in its own thread; a request is submitted from the device thread (inside the emit of the token
    that makes it due), so the loop takes it at its next iteration."""
    eng = Recorded(clock)
    sched = Scheduler(cfg, eng, eos_id=eos_id)
    reqs, texts, reasons = {}, {}, {}
    cv = threading.Condition()

    def send(i):
        _, prompt, limit = items[i]

        def emit(tok, fin):
            if tok is not None:
                texts[i].append(int(tok))
            else:
                with cv:
                    reasons[i] = fin
                    cv.notify_all()
            more()

        texts[i] = []
        reqs[i] = Request(np.asarray(prompt, dtype=np.int32), limit, emit, ignore_eos=eos_id is None)
        sched.submit(reqs[i])

    def more():
        for i in due(items, reqs, lambda j: reqs[j].generated, lambda j: j in reasons):
            send(i)

    more()
    sched.start()
    try:
        with cv:
            assert cv.wait_for(lambda: len(reasons) == len(items), 120), f"requests did not end: {sorted(reasons)}"
    finally:
        sched.stop()
    assert sched.fatal is None, sched.fatal
    return Trace(eng, texts, reasons, sched.stats())


def arrival(i, prompt, limit, eos_id=None):
    return SimpleNamespace(
        request_id=f"cmpl-{i}", prompt_token_ids=[int(t) for t in prompt], max_tokens=int(limit), eos_token_id=eos_id
    )


def run_vllm(items, cfg, clock, eos_id=None, stop_ids=(), probe=None, engine=None):
    """b. vLLM's engine step in miniature (EngineCore.step with the plugin's model-scheduled scheduler and runner):
    schedule (every request that arrived becomes an arrival of this step; the ids of the requests that ended since
    the last step are its departures) -> the model's serve_step -> update_from_output (the tokens appended one by
    one under vLLM's stop checks: the request's end token, another stop token, its limit; what follows a stop is
    dropped)."""
    eng = engine or Recorded(clock)
    model = ServingLoop(eng, cfg, eos_id=eos_id)
    if probe is not None:
        model.set_pending_input_probe(probe)
    sent, texts, reasons, live = {}, {}, {}, {}
    waiting, finished, cached = [], [], {}
    steps = 0

    def more():
        for i in due(items, sent, lambda j: len(texts[j]), lambda j: j in reasons):
            sent[i] = True
            texts[i] = []
            waiting.append(i)

    more()
    while len(reasons) < len(items):
        steps += 1
        assert steps < 200000, "the engine does not end"
        arrivals = [arrival(i, items[i][1], items[i][2], eos_id) for i in waiting]
        for i in waiting:
            live[f"cmpl-{i}"] = i
        departures, waiting[:], finished[:] = tuple(finished), [], []
        result = model.serve_step(arrivals, departures)
        assert isinstance(result, StepResult)
        cached.update({live[rid]: n for rid, n in result.cached_tokens.items() if rid in live})
        for rid, why in result.errors.items():
            if rid in live:
                reasons[live.pop(rid)] = why
                finished.append(rid)
        for rid, tokens in result.tokens.items():
            if rid not in live:
                continue  # (vLLM ended it before these arrived)
            i = live[rid]
            for tok in tokens:
                texts[i].append(int(tok))
                why = None
                if eos_id is not None and tok == eos_id:
                    why = "stop"
                elif tok in stop_ids:
                    why = "stop_id"
                elif len(texts[i]) >= items[i][2]:
                    why = "length"
                if why is not None:
                    reasons[i] = why
                    del live[rid]
                    finished.append(rid)
                    break
        more()
    result = model.serve_step([], tuple(finished))  # (the step that only carries the last departures)
    assert not result.tokens and model.sched.fatal is None, model.sched.fatal
    trace = Trace(eng, texts, reasons, model.stats())
    trace.cached, trace.model, trace.steps = cached, model, steps
    return trace


@pytest.fixture
def clock():
    clock, saved = Clock(), sched_mod.time
    sched_mod.time = clock
    try:
        yield clock
    finally:
        sched_mod.time = saved


@pytest.mark.parametrize("short", ["", "1024"])
def test_the_vllm_path_runs_the_loops_device_steps(clock, monkeypatch, short):
    """The same script through the loop's own thread and through serve_step: the same device operations in the same
    order with the same arguments, and every request gets the model's tokens. Also with the short prefill stack's
    switch on (HY4_PREFILL_SHORT: the model's own choice of the stack by a pass's size; nothing of the loop reads it).
    """
    monkeypatch.setenv("HY4_PREFILL_SHORT", short)
    items = script()
    cfg = ServeConfig.load(**FORM)
    a = run_loop(items, cfg, clock)
    clock.t = 0.0
    b = run_vllm(items, cfg, clock)
    right = {i: expected(p, m) for i, (_, p, m) in enumerate(items)}
    assert a.texts == right and b.texts == right
    assert set(a.reasons.values()) == {"length"} and set(b.reasons.values()) == {"length"}
    assert len(a.ops) == len(b.ops), (len(a.ops), len(b.ops))
    for n, (x, y) in enumerate(zip(a.ops, b.ops)):
        assert x == y, f"device operation {n}: the loop {x[:3]} .. the vLLM path {y[:3]} .."
    # what the script exercises (so that the equality above says something about each rule)
    kinds = [op[0] for op in a.ops]
    passes = [op[1] for op in a.ops if op[0] == "blocks"]
    assert kinds.count("prefill") >= 12 and kinds.count("copy_in") >= 2 and kinds.count("tables") >= 10
    assert any(len(rows) == 4 for p in passes for _, rows, *_ in p) and any(len(p) >= 6 for p in passes)
    for key in (
        "parks",
        "park_changes",
        "prefill_passes",
        "decode_passes",
        "table_writes",
        "continued",
        "new",
        "draft_rows",
        "drafts_accepted",
        "swaps",
    ):
        assert a.stats[key] == b.stats[key], (key, a.stats[key], b.stats[key])
    assert a.stats["parks"] > 0 and a.stats["continued"] == 2 and a.stats["prefill_run_max"] <= cfg.prefill_cap
    # a second turn restarts on the 512 grid below what the store holds; vLLM is told what was reused
    # (the store keeps a conversation's rows up to its prompt: the answer's are given back when the request ends)
    assert b.cached[11] == len(items[8][1]) // 512 * 512 == 4608 and b.cached[0] == 0
    assert b.cached[12] == len(items[4][1]) // 512 * 512 == 5120
    v = b.stats["vllm"]
    assert v["arrivals"] == len(items) == v["departures"] and v["cancels"] == 0 and v["errors"] == 0 and v["live"] == 0
    assert v["steps"]["decode"] == b.stats["decode_passes"] and v["steps"]["prefill"] == b.stats["prefill_passes"]
    # ... and they are the operations of the loop before it moved to the plugin
    assert (len(a.ops), digest(a.ops), digest(sorted(a.texts.items()))) == BEFORE["r22"]
    print(f"\nHY4_VSCHED same steps (HY4_PREFILL_SHORT={short or 'unset'}): {len(a.ops)} device operations ({kinds.count('prefill')} prefill passes, "
          f"{len(passes)} decode passes, {kinds.count('tables')} table writes), parks {a.stats['parks']}, set changes {a.stats['park_changes']}, "
          f"engine steps {b.steps}; equal to the loop's before the move (sha256 {BEFORE['r22'][1][:12]})")  # fmt: skip


@pytest.mark.parametrize("name", ["no_park", "no_blocks", "ratio_fifo"])
def test_the_same_steps_in_other_forms(clock, name):
    """Without the park rule, without blocks, and under another policy and queue order: still the loop's steps, and
    the steps of the loop before the move."""
    seed, form = FORMS[name]
    items = script(seed=seed)
    cfg = ServeConfig.load(**{**FORM, **form})
    a = run_loop(items, cfg, clock)
    clock.t = 0.0
    b = run_vllm(items, cfg, clock)
    assert a.ops == b.ops and a.texts == b.texts == {i: expected(p, m) for i, (_, p, m) in enumerate(items)}
    assert (len(a.ops), digest(a.ops), digest(sorted(a.texts.items()))) == BEFORE[name]


def test_end_token_ends_the_request_on_both_sides(clock):
    """A request vLLM ends on the model's end token: the loop ends it on that token itself (no pass runs for it
    afterwards) and hands the token to vLLM, which stops on it; the same passes as the loop's own."""
    rng = np.random.default_rng(3)
    prompts = [rng.integers(1000, 120000, 700 + 40 * i).astype(np.int32) for i in range(3)]
    eos = [expected(p, 60)[k] for p, k in zip(prompts, (17, 33, 59))]
    cfg = ServeConfig.load(**{**FORM, "park_rows": 0})
    for p, e, k in zip(prompts, eos, (17, 33, 59)):
        clock.t = 0.0
        a = run_loop([(None, p, 400)], cfg, clock, eos_id=e)
        clock.t = 0.0
        b = run_vllm([(None, p, 400)], cfg, clock, eos_id=e)
        first = expected(p, 60).index(e)  # (the token may come earlier than where it was taken from)
        assert a.reasons[0] == "stop" and len(a.texts[0]) == first, "the loop does not emit the end token"
        assert b.reasons[0] == "stop" and b.texts[0] == expected(
            p, first + 1
        ), "vLLM gets the end token and stops on it"
        assert a.ops == b.ops
        assert b.stats["vllm"]["ended_by_loop"] == 1 and b.stats["vllm"]["cancels"] == 0


def test_a_stop_of_vllms_own_reaches_the_loop_as_a_cancel(clock):
    """vLLM ends a request on a stop token the loop does not know (or a stop string, or an abort): the loop learns
    it from the next step's departures, takes the request off its rows and gives its frames back; the others'
    tokens are the model's."""
    rng = np.random.default_rng(5)
    prompts = [rng.integers(1000, 120000, 800 + 50 * i).astype(np.int32) for i in range(4)]
    stop = expected(prompts[1], 200)[90]
    items = [(None, p, 300) for p in prompts]
    b = run_vllm(items, ServeConfig.load(**FORM), clock, stop_ids={stop})
    cut = expected(prompts[1], 200).index(stop)
    assert b.reasons[1] == "stop_id" and b.texts[1] == expected(prompts[1], cut + 1)
    for i in (0, 2, 3):
        if stop in expected(prompts[i], 300):
            continue
        assert b.reasons[i] == "length" and b.texts[i] == expected(prompts[i], 300)
    v, s = b.stats["vllm"], b.stats
    assert v["cancels"] >= 1 and s["cancelled"] == v["cancels"] and v["live"] == 0
    assert s["rows_bound"] == 0 and s["waiting_prefill"] == 0 and s["parked_now"] == 0


def test_a_request_the_loop_refuses_is_an_error(clock):
    """A prompt beyond the longest conversation: the loop's refusal reaches vLLM as the request's error, the other
    request is served."""
    rng = np.random.default_rng(9)
    good = rng.integers(1000, 120000, 900).astype(np.int32)
    long = rng.integers(1000, 120000, 4 * FRAME - 10).astype(np.int32)
    b = run_vllm([(None, good, 50), (None, long, 64)], ServeConfig.load(**FORM), clock)
    assert b.reasons[0] == "length" and b.texts[0] == expected(good, 50)
    assert b.reasons[1].startswith("error: prompt") and b.texts[1] == []
    assert b.stats["vllm"]["errors"] == 1 and b.stats["rejected"] == 1


def test_the_engines_input_queue_keeps_a_pass_from_being_queued_ahead():
    """On an engine that walks (a decode pass queued ahead behind the read of the one before): while the plugin's
    probe says something waits in vLLM's input queue, no pass is queued ahead; without it they are. The tokens are
    the text either way."""
    from models.experimental.hy4_preview.fused.serve.tests import test_device_walk as TW

    def run(probe):
        cfg = ServeConfig.load(
            time_scale=0.0,
            pass_rows=True,
            rows=8,
            block_max=4,
            kv_tokens=400 * FRAME,
            accept_seed=3,
            block_rule="short",
        )
        eng = TW.WalkEngine(cfg)
        rng = np.random.default_rng(3)
        items = []
        for i, m in enumerate((300, 260, 220)):
            n = 4100 + 300 * i + int(rng.integers(0, 50))
            items.append((None, rng.integers(1000, 120000, n).astype(np.int32), m))
            eng.last[n - 1] = n - 1 + m - 1
        out = run_vllm(items, cfg, Clock(), probe=probe, engine=eng)
        for i, (_, p, m) in enumerate(items):
            assert out.texts[i] == [eng.text(len(p) - 1, len(p) - 1 + k) for k in range(1, m + 1)], i
        assert not eng.problems and eng.wd.c["mismatch"] == 0 and not eng.wd.in_flight
        return out.stats, eng.wd.c

    stats, c = run(None)
    assert stats["walk_ahead"] > 0.8 * stats["decode_passes"] and c["device"] > c["host"]
    held, c2 = run(lambda: True)  # (something always waits: every pass is the host's)
    assert held.get("walk_ahead", 0) == 0 and c2["device"] == 0 and held["vllm"]["pending_probe"] is True
    assert held["decode_passes"] == c2["host"]


def test_stats_and_close(tmp_path):
    """What the server's drivers read is in stats(); the files of HY4_VLLM_OUT; release_persistent_capture closes the
    model once and leaves no request behind."""
    rng = np.random.default_rng(1)
    eng = Recorded(Clock())
    model = ServingLoop(eng, ServeConfig.load(**FORM), out=str(tmp_path))
    p = rng.integers(1000, 120000, 5000).astype(np.int32)
    got, n = [], 0
    result = model.serve_step([arrival(0, p, 40)], ())
    while len(got) < 40:
        got += result.tokens.get("cmpl-0", [])
        n += 1
        assert n < 500
        result = model.serve_step([], ("cmpl-0",) if len(got) >= 40 else ())
    assert got == expected(p, 40)
    s = model.stats()
    for key in (
        "park",
        "parks",
        "park_changes",
        "parked_now",
        "policy",
        "queue",
        "prefill_grid",
        "block_max",
        "kv_conversations",
        "blocks_by_rows",
        "passes_by_users_rows",
        "vllm",
    ):
        assert key in s, key
    assert s["policy"].startswith("guard(") and s["queue"] == "sjf" and s["prefill_grid"] == 512 and s["block_max"] == 4
    assert s["vllm"]["steps"]["prefill"] == 2 and s["vllm"]["steps"]["decode"] == s["decode_passes"]
    stuck = model.serve_step(
        [arrival(1, rng.integers(1000, 120000, 6000).astype(np.int32), 400)], ()
    )  # (in flight at the close)
    model.release_persistent_capture()
    model.release_persistent_capture()
    assert eng.model.closed == 1 and model.sched._stop
    record = [json.loads(line) for line in open(tmp_path / "requests.jsonl")]
    assert record[0]["prompt"] == 5000 and record[0]["generated"] == 40 and record[0]["host"]["vllm_id"] == "cmpl-0"
    final = json.loads(open(tmp_path / "stats_final.json").read())
    assert (
        stuck.tokens == {}
        and final["vllm"]["arrivals"] == 2
        and (tmp_path / "prefill_passes.log").read_text().count("prefill rid") == 3
    )
    assert json.loads(open(tmp_path / "config.json").read())["policy"] == "guard"


def test_an_order_of_another_thread_asks_the_engine_for_a_step():
    """vLLM's engine steps only while a request is live. An order given on the admin port (another thread) wakes the
    loop, and with the plugin's request_step in place asks the engine for a step; the step's turn carries the order
    out. What the device's own thread does (submit, cancel inside serve_step) asks for nothing."""
    eng = Recorded(Clock())
    model = ServingLoop(eng, ServeConfig.load(**FORM))
    asked = []
    model.set_step_request(lambda: asked.append(threading.get_ident()))
    rng = np.random.default_rng(2)
    p = rng.integers(1000, 120000, 5000).astype(np.int32)
    got, result = [], model.serve_step([arrival(0, p, 8)], ())
    while len(got) < 8:
        got += result.tokens.get("cmpl-0", [])
        result = model.serve_step([], ("cmpl-0",) if len(got) >= 8 else ())
    assert got == expected(p, 8) and asked == [], "the device thread's own submits and cancels ask for no step"
    assert model.stats()["kv_conversations"] == 1

    def orders():
        model.sched.clear_store()
        model.sched.set_policy("ratio", 4, None, "fifo")
        model.sched.set_park(2, 128, 1.0)

    t = threading.Thread(target=orders)
    t.start()
    t.join()
    assert len(asked) == 3 and set(asked) == {t.ident}
    assert model.stats()["kv_conversations"] == 1, "nothing is carried out before the engine steps"
    assert model.serve_step([], ()).idle  # (the step the engine runs for the request)
    s = model.stats()
    assert s["kv_conversations"] == 0 and s["policy"].startswith("ratio(1 prefill : 4 decode)") and s["queue"] == "fifo"
    assert s["park"] == dict(rows=2, short=128, max_s=1.0)


def test_the_class_declares_the_engine_and_the_loop_has_the_defaults():
    """tt-metal's class is an engine and says so; it has every step the plugin's loop drives and nothing that
    chooses between them. The loop's defaults (the plugin's) are the serving form's."""
    from vllm_tt_plugin.config import TT_DEVICE_STEP_ENGINE_METHODS

    assert HYV4BoardEngine.model_capabilities["device_step_engine"] is True
    assert "schedules_device_steps" not in HYV4BoardEngine.model_capabilities
    assert issubclass(HYV4BoardEngine, BoardEngine) and not hasattr(HYV4BoardEngine, "serve_step")
    for step in TT_DEVICE_STEP_ENGINE_METHODS + (
        "decode_blocks",
        "drop_flight",
        "pass_cost",
        "work_area",
        "model_switch",
        "set_grid",
    ):
        assert callable(getattr(HYV4BoardEngine, step)), step
    cfg = ServeConfig.load(None, **SERVE_DEFAULTS)
    assert pol.make(cfg.policy, cfg.policy_k, cfg.max_wait_s, cfg.prefill_cap).describe() == (
        "guard(no prefill while an answer of <= 256 tokens decodes, or after 7 s), at most 8 prefill passes in a row"
    )


# ---- the same script through the PLUGIN's own scheduler and runner (needs vLLM and vllm_tt_plugin: skipped without) --
def plugin_pair(max_model_len):
    """vllm_tt_plugin's TTModelScheduledScheduler as vLLM's EngineCore builds it for the class (the platform's
    config-time hook resolves it from the class's declaration) and a TTModelScheduledRunner."""
    from contextlib import ExitStack
    from pathlib import Path
    from unittest.mock import patch

    import vllm_tt_plugin
    from vllm.config import CacheConfig, DeviceConfig, ModelConfig, ParallelConfig, SchedulerConfig, VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.kv_cache_layout import KVCacheLayout
    from vllm.v1.structured_output import StructuredOutputManager
    from vllm_tt_plugin.config import TT_MODEL_SCHEDULED_SCHEDULER_CLS, TT_MODEL_SCHEDULED_WORKER_CLS
    from vllm_tt_plugin.model_scheduled import TTModelScheduledRunner, TTModelScheduledScheduler

    local = Path(vllm_tt_plugin.__file__).parents[2] / "tests" / "model_configs" / "qwen2"
    if not local.is_dir():
        pytest.skip(f"the plugin's test model configuration is not at {local}")
    model_config = ModelConfig(model=str(local), dtype="float16", seed=42, skip_tokenizer_init=True)
    model_config.max_model_len = max_model_len
    scheduler_config = SchedulerConfig(
        max_num_seqs=64, max_num_batched_tokens=max_model_len, max_model_len=max_model_len, enable_chunked_prefill=False,
        async_scheduling=False, is_encoder_decoder=model_config.is_encoder_decoder,
    )  # fmt: skip
    with ExitStack() as stack:
        for target, kw in (
            ("vllm_tt_plugin.platform.TTPlatform._tt_vllm_config", dict(new=None)),
            ("vllm_tt_plugin.platform.register_tt_models", {}),
            ("vllm_tt_plugin.platform._resolve_standard_dp_visible_device_groups", dict(return_value=None)),
            (
                "vllm.model_executor.models.registry.ModelRegistry.get_supported_archs",
                dict(return_value=["TTQwen2ForCausalLM"]),
            ),
            (
                "vllm.model_executor.model_loader.utils.get_model_architecture",
                dict(return_value=(HYV4BoardEngine, None)),
            ),
        ):
            stack.enter_context(patch(target, **kw))
        config = VllmConfig(
            scheduler_config=scheduler_config, model_config=model_config, parallel_config=ParallelConfig(),
            cache_config=CacheConfig(block_size=16, gpu_memory_utilization=0.9, cache_dtype="auto", enable_prefix_caching=False),
            device_config=DeviceConfig(device="cpu"),
        )  # fmt: skip
    assert config.parallel_config.worker_cls == TT_MODEL_SCHEDULED_WORKER_CLS
    assert config.scheduler_config.scheduler_cls == TT_MODEL_SCHEDULED_SCHEDULER_CLS
    config.cache_config.kv_cache_layout = KVCacheLayout.LBNHC.name
    config.cache_config.num_gpu_blocks = 1
    scheduler = TTModelScheduledScheduler(
        vllm_config=config, kv_cache_config=KVCacheConfig(num_blocks=1, kv_cache_tensors=[], kv_cache_groups=[]),
        block_size=16, log_stats=True, structured_output_manager=StructuredOutputManager(config),
    )  # fmt: skip
    return scheduler, TTModelScheduledRunner.__new__(TTModelScheduledRunner)


def run_plugin(items, cfg, clock):
    """c. the plugin's scheduler and runner around the loop over the engine, stepped as vLLM's EngineCore.step steps them:
    schedule -> execute_model -> update_from_output; requests are vLLM's own Request objects, ended by vLLM."""
    from vllm.sampling_params import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import init_none_hash
    from vllm.v1.request import Request as VRequest

    init_none_hash(sha256)
    scheduler, runner = plugin_pair(4 * FRAME)
    eng = Recorded(clock)
    runner.model = model = ServingLoop(eng, cfg)
    sent, texts, reasons, cached = {}, {}, {}, {}
    steps = 0

    def more():
        for i in due(items, sent, lambda j: len(texts[j]), lambda j: j in reasons):
            sent[i], texts[i] = True, []
            params = SamplingParams(max_tokens=int(items[i][2]), ignore_eos=True)
            params.update_from_generation_config({}, eos_token_id=EOS)
            scheduler.add_request(
                VRequest(
                    request_id=f"cmpl-{i}",
                    prompt_token_ids=[int(t) for t in items[i][1]],
                    sampling_params=params,
                    pooling_params=None,
                    block_hasher=None,
                )
            )

    more()
    while scheduler.has_requests():
        steps += 1
        assert steps < 200000, "the engine does not end"
        output = scheduler.schedule()
        outputs = scheduler.update_from_output(output, runner.execute_model(output))
        for client in outputs.values():
            for o in client.outputs:
                i = int(o.request_id.split("-")[1])
                texts[i] += list(o.new_token_ids)
                if o.prefill_stats is not None:
                    cached[i] = o.prefill_stats.num_cached_tokens
                if o.finish_reason is not None:
                    reasons[i] = str(o.finish_reason)
        more()
    assert len(reasons) == len(items) and model.sched.fatal is None, (sorted(reasons), model.sched.fatal)
    trace = Trace(eng, texts, reasons, model.stats())
    trace.cached, trace.steps = cached, steps
    return trace


@pytest.mark.parametrize("short", ["", "1024"])
def test_the_plugins_scheduler_and_runner_run_the_loops_device_steps(clock, monkeypatch, short):
    """The script of the first test through vllm_tt_plugin's own TTModelScheduledScheduler and
    TTModelScheduledRunner: the device operations are the serving loop's, operation for operation, and those of the
    loop before the move; vLLM ends every request at its limit and reports the store's reuse as the request's
    cached tokens. Also with the short prefill stack's switch on."""
    pytest.importorskip("vllm")
    pytest.importorskip("vllm_tt_plugin.model_scheduled")
    monkeypatch.setenv("HY4_PREFILL_SHORT", short)
    items = script()
    cfg = ServeConfig.load(**FORM)
    a = run_loop(items, cfg, clock)
    clock.t = 0.0
    c = run_plugin(items, cfg, clock)
    assert c.texts == a.texts == {i: expected(p, m) for i, (_, p, m) in enumerate(items)}
    assert set(c.reasons.values()) == {"length"}
    assert len(a.ops) == len(c.ops), (len(a.ops), len(c.ops))
    for n, (x, y) in enumerate(zip(a.ops, c.ops)):
        assert x == y, f"device operation {n}: the loop {x[:3]} .. the plugin's path {y[:3]} .."
    assert c.stats["parks"] == a.stats["parks"] > 0 and c.stats["park_changes"] == a.stats["park_changes"]
    assert c.cached[11] == 4608 and c.cached[12] == 5120 and c.cached[0] == 0
    v = c.stats["vllm"]
    assert v["arrivals"] == len(items) and v["cancels"] == 0 and v["errors"] == 0 and v["live"] == 0
    assert (len(c.ops), digest(c.ops), digest(sorted(c.texts.items()))) == BEFORE["r22"]
    print(f"\nHY4_VSCHED the plugin's scheduler and runner (HY4_PREFILL_SHORT={short or 'unset'}): {len(c.ops)} device operations equal to "
          f"the loop's and to the loop's before the move, {c.steps} engine steps")  # fmt: skip


def test_the_engines_own_switches_and_books():
    """What the loop's admin port hands the engine (BoardEngine.model_switch: the model's switches, not the loop's):
    None on a model without a decode model on a device; on one, the switch is the decode model's from its next pass
    on. The work area's books at the loop's end are marked as said by the engine itself."""
    eng = Recorded(Clock())
    eng.model.dm = None
    assert eng.model_switch({"sync_before_read": "1"}) is None
    eng.model.dm = SimpleNamespace(sync_before_read=False, spin=None)
    out = eng.model_switch({"sync_before_read": "1", "probe_every": "50", "probe_replays": "4"})
    assert out == dict(sync_before_read=True, probe_every=50, spin_wait=False)
    assert eng.model.dm.sync_before_read is True and (eng.probe_every, eng.probe_replays) == (50, 4)
    out = eng.model_switch({"spin_wait": "1", "spin_share": "0.9", "spin_margin_ms": "1.0"})
    assert out["spin_wait"] is True and out["spin"]["share"] == 0.9 and abs(out["spin"]["margin_ms"] - 1.0) < 1e-9
    assert eng.model_switch({"spin_wait": "0"})["spin_wait"] is False and eng.model.dm.spin is None
    eng.model.work_area_books = lambda when: {"when": when}
    assert eng.work_area("asked") == {"when": "asked"} and not getattr(eng.model, "_work_area_at_close", False)
    assert eng.work_area("shutdown") == {"when": "shutdown"} and eng.model._work_area_at_close is True


def test_the_trace_region_of_the_plugins_mesh_is_held_against_the_models_own(monkeypatch):
    """Under vLLM the plugin opens the mesh, so the trace region is the launch's; the class says at the build what
    the mesh has against PrefillDecodeModel.open()'s own choice for the form (trace_region_bytes: 256 MB one stack,
    320 MB two stacks of the default programs, 64 MB a stack + 16 with the fused programs: r28's 144 MB)."""
    pdm = pytest.importorskip("models.experimental.hy4_preview.fused.model.prefill_decode_model")
    from models.experimental.hy4_preview.fused.serve.generator_vllm_board import trace_region_note

    for name in ("HY4_PREFILL_SHORT", "HY4_PREFILL_LONG", "HY4_PF_FUSE"):
        monkeypatch.delenv(name, raising=False)
    have = {"mb": (0, 256)}
    monkeypatch.setattr(pdm, "trace_region_mb", lambda mesh: have["mb"])
    assert "256 MB for 1 prefill stack(s)" in trace_region_note(None, {}) and "the same" in trace_region_note(None, {})
    monkeypatch.setenv("HY4_PREFILL_SHORT", "1024")
    note = trace_region_note(None, {})
    assert "320 MB for 2 prefill stack(s)" in note and f"NOT THE SAME: launch with TRACE_REGION={320 << 20}" in note
    monkeypatch.setenv("HY4_PF_FUSE", "ihc,coef")  # (r24's and r28's programs: a stack's trace is a third)
    note = trace_region_note(None, {})
    assert "144 MB for 2 prefill stack(s)" in note and f"TRACE_REGION={144 << 20}" in note
    have["mb"] = (0, 144)
    assert trace_region_note(None, {}).endswith("the same")
    assert "144 MB for 2" in trace_region_note(None, {"prefill_short": 1024})  # (the argument, as open() reads it)
    monkeypatch.setenv("HY4_PREFILL_LONG", "0")  # (the short stack alone)
    assert "256 MB for 1 prefill stack(s)" in trace_region_note(None, {})
    have["mb"] = None  # (a device that does not say)
    assert trace_region_note(None, {}).startswith("the device does not say")
    monkeypatch.setattr(pdm, "trace_region_mb", lambda mesh: 1 / 0)
    assert trace_region_note(None, {}).startswith("not known (ZeroDivisionError")
