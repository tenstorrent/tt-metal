# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The served text of a request equals the torch reference's own greedy generation for the same rendered prompt,
token for token (host_model.py: the reference's decode step behind the DecodeModel interface, on the first layers of
the real checkpoint; the comparison is the reference's prefill form on the same weights).

Slow and heavy (loads layers of the checkpoint; about 0.4 s per row and token with 2 layers on 16 threads): runs only
with HY4_HOST_MODEL=1. HY4_HOST_LAYERS (default 2) picks the depth; 3 adds a layer that attends over the picks of
the full layer below ("shared"). CPU only."""

import os
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from models.experimental.hy4_preview.fused.serve.decode_server import TextStream
from models.experimental.hy4_preview.fused.serve.prompt import PromptEncoder
from models.experimental.hy4_preview.fused.serve.tests.serving import MODEL_DIR, Running

pytestmark = pytest.mark.skipif(
    os.environ.get("HY4_HOST_MODEL") != "1", reason="set HY4_HOST_MODEL=1 (slow, loads the checkpoint)"
)
LAYERS = int(os.environ.get("HY4_HOST_LAYERS", "2"))
ROWS = 4


@pytest.fixture(scope="module")
def srv():
    from models.experimental.hy4_preview.fused.serve.host_model import HostDecodeModel

    with Running(lambda: HostDecodeModel(layers=LAYERS, rows=ROWS, max_positions=512), ready_s=900) as s:
        print(f"\nhost model: {LAYERS} layers {s.model.types}, loaded in {s.model.load_s:.1f} s")
        yield s


@pytest.fixture(scope="module")
def enc():
    return PromptEncoder(MODEL_DIR)


def test_rows_decode_equals_the_prefill_form(srv):
    """Three rows with different texts, started at different passes: every row's output at every position is the
    argmax of the reference's whole-sequence pass over that row's tokens."""
    m = srv.model
    seqs = [
        [120000, 3048, 12433, 25, 439, 64, 5294, 100, 2000, 33],
        [7, 8, 9, 120001, 64, 64, 64, 11],
        [50000, 3, 120029, 77, 1234],
    ]
    start = [0, 2, 5]
    rows = [1, 3, 0]
    got = [[] for _ in seqs]
    for r in rows:
        m.reset_row(r)
    for k in range(max(s + len(q) for s, q in zip(start, seqs))):
        tokens, positions = [None] * ROWS, [None] * ROWS
        for i, (s, q) in enumerate(zip(start, seqs)):
            if s <= k < s + len(q):
                tokens[rows[i]], positions[rows[i]] = q[k - s], k - s
        out = m.step(tokens, positions)
        for i, (s, q) in enumerate(zip(start, seqs)):
            if s <= k < s + len(q):
                got[i].append(out[rows[i]])
            else:
                assert out[rows[i]] is None
    for q, g in zip(seqs, got):
        logits = m.reference_logits(q)
        assert g == logits.argmax(-1).tolist()
        top2 = logits.topk(2, -1).values
        print(f"  {len(q)} positions equal; smallest top-1 margin {float((top2[:, 0] - top2[:, 1]).min()):.4f} logits")


CASES = {
    "chat, default reasoning": dict(
        path="/v1/chat/completions", body={"messages": [{"role": "user", "content": "What is the capital of France?"}]}
    ),
    "chat, no_think": dict(
        path="/v1/chat/completions",
        body={"messages": [{"role": "user", "content": "Name one noble gas."}], "reasoning_effort": "no_think"},
    ),
    "chat, system + two turns, streamed": dict(
        path="/v1/chat/completions",
        body={
            "messages": [
                {"role": "system", "content": "Answer briefly."},
                {"role": "user", "content": "Is 7 prime?"},
                {"role": "assistant", "content": "Yes."},
                {"role": "user", "content": "And 9?"},
            ],
            "stream": True,
        },
    ),
    "completion": dict(path="/v1/completions", body={"prompt": "The three primary colours are red,"}),
}
MAX_NEW = 10


def test_served_requests_equal_the_reference_greedy_generation(srv, enc):
    m = srv.model
    eos = srv.server.eos_id

    def ask(name):
        case = CASES[name]
        body = {**case["body"], "max_tokens": MAX_NEW, "return_token_ids": True, "temperature": 0.9}
        if body.get("stream"):
            chunks, done, _ = srv.stream(case["path"], body)
            assert done
            deltas = [c["choices"][0]["delta"] for c in chunks if c["choices"]]
            return {
                "prompt_ids": chunks[0]["prompt_token_ids"],
                "ids": [t for c in chunks if c["choices"] for t in c["choices"][0].get("token_ids", [])],
                "reasoning": "".join(d.get("reasoning", "") for d in deltas),
                "content": "".join(d.get("content", "") for d in deltas),
                "finish": chunks[-1]["choices"][0]["finish_reason"],
            }
        r = srv.client.post(case["path"], json=body)
        assert r.status_code == 200, r.text
        d = r.json()
        c = d["choices"][0]
        msg = c.get("message") or {"content": c["text"]}
        return {"prompt_ids": d["prompt_token_ids"], "ids": c["token_ids"], "reasoning": msg.get("reasoning") or "",
                "content": msg.get("content") or "", "finish": c["finish_reason"]}  # fmt: skip

    t0 = time.time()
    with ThreadPoolExecutor(len(CASES)) as pool:  # all four at once: they share the passes
        served = dict(zip(CASES, pool.map(ask, CASES)))
    stats = srv.server.loop_.stats()
    print(f"\nserved {len(CASES)} requests in {time.time() - t0:.0f} s: {stats['passes']} passes, "
          f"{stats['rows_served'] / stats['passes']:.2f} rows per pass, {m.step_s / m.passes:.2f} s per pass")  # fmt: skip
    assert stats["rows_bound"] == 0
    for name, case in CASES.items():
        got = served[name]
        body = case["body"]
        # the prompt: the checkpoint's chat template through the host encoder, or the raw text
        if "messages" in body:
            want_prompt = enc.encode_whole(enc.render(body)).tolist()
        else:
            want_prompt = enc.encode_whole(body["prompt"]).tolist()
        assert got["prompt_ids"] == want_prompt
        # the reference's own greedy generation for these ids: the whole sequence run again for every new token
        t0 = time.time()
        ref = m.reference_generate(want_prompt, MAX_NEW, eos_id=eos)
        ended = ref[-1] == eos
        assert got["ids"] == (ref[:-1] if ended else ref), name
        assert got["finish"] == ("stop" if ended else "length")
        # and the text is those ids' text, split at the think-end id as the server splits it
        thinking = "messages" in body and body.get("reasoning_effort") != "no_think"
        ts = TextStream(enc.tokenizer, thinking, srv.server.think_ids, [])
        parts = {"reasoning": "", "content": ""}
        for kind, piece in [p for t in got["ids"] for p in ts.push(t)] + ts.finish():
            parts[kind] += piece
        assert (got["reasoning"], got["content"]) == (parts["reasoning"], parts["content"])
        text = (parts["reasoning"] + parts["content"]).replace("\n", "\\n")
        print(f"  {name}: prompt {len(want_prompt)} tokens, {len(got['ids'])} generated ids equal the reference's "
              f"({time.time() - t0:.0f} s); text {text!r}")  # fmt: skip


def test_a_longer_generation_is_the_greedy_path_of_the_prefill_form(srv, enc):
    """48 tokens served; one whole-sequence pass of the reference over prompt + generated: its argmax at every
    position from the last prompt token on is the next served token (greedy, by induction over the positions)."""
    body = {"messages": [{"role": "user", "content": "Write a haiku about silicon."}], "max_tokens": 48,
            "ignore_eos": True, "return_token_ids": True}  # fmt: skip
    d = srv.client.post("/v1/chat/completions", json=body).json()
    prompt, gen = d["prompt_token_ids"], d["choices"][0]["token_ids"]
    assert len(gen) == 48 and d["usage"]["completion_tokens"] == 48
    logits = srv.model.reference_logits(prompt + gen[:-1])
    assert logits.argmax(-1).tolist()[len(prompt) - 1 :] == gen
    top2 = logits[len(prompt) - 1 :].topk(2, -1).values
    margins = top2[:, 0] - top2[:, 1]
    print(f"\n  prompt {len(prompt)} tokens + 48 generated: equal; top-1 margin min {float(margins.min()):.4f}, "
          f"median {float(margins.median()):.3f} logits")  # fmt: skip


def test_a_rewound_row_is_the_row_fed_afresh(srv):
    """reset_row(row, keep=k) on the host model: the row keeps its first k positions; what it gives for another
    continuation, ids and logits, is what the prefill form gives for that whole sequence."""
    m = srv.model
    first = [120000, 3048, 12433, 25, 439, 64, 5294, 100]
    second = first[:5] + [2000, 33, 44]
    row = 2
    m.reset_row(row)
    for p, t in enumerate(first):
        tokens, positions = [None] * ROWS, [None] * ROWS
        tokens[row], positions[row] = t, p
        m.step(tokens, positions)
    m.reset_row(row, keep=5)
    got, logits = [], None
    for p in range(5, len(second)):
        tokens, positions = [None] * ROWS, [None] * ROWS
        tokens[row], positions[row] = second[p], p
        ids, logits = m.step(tokens, positions, want_logits=True)
        got.append(ids[row])
        assert ids[:row] + ids[row + 1 :] == [None] * (ROWS - 1) and float(logits[[0, 1, 3]].abs().max()) == 0.0
    ref = m.reference_logits(second)
    assert got == ref.argmax(-1).tolist()[5:]
    rel = float((logits[row] - ref[-1]).abs().max() / ref[-1].abs().max())
    assert rel < 1e-4, rel
    print(f"\n  after keep=5: 3 positions equal the prefill form; logits max relative difference {rel:.2e}")
