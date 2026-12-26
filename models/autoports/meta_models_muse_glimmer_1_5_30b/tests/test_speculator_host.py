# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Speculation through the adapter as the plugin drives it, over the checking stand-in: every request's text equals its plain text while
requests join, leave, are cut short, are sampled on the host, cross blocks and reach the end of the context."""
import random

import hostonly  # noqa: F401
import numpy as np
import pytest
import torch
from test_adapter_host import BLOCK, CONTEXT, USERS, model, params, prefill, table, words  # noqa: F401

from models.autoports.meta_models_muse_glimmer_1_5_30b.tt import sampling_ref as ref

K, CAP = 15, lambda n: 15 if n == 1 else 7 if n == 2 else 3 if n <= 4 else 0


@pytest.fixture
def spec(monkeypatch):
    monkeypatch.setenv("MUSE_SPECULATE", "1")


class Plugin:
    """the runner's rules: SPEC_DECODE_CONTRACT.md 4, 4b, 4d, 4e"""

    def __init__(self, m, blocks=390):
        self.m, self.free, self.live = m, list(range(1, blocks)), []
        random.shuffle(self.free)

    def add(self, prompt, seed, t=1.0, limit=100, host=False):
        q = dict(text=list(prompt), n=len(prompt), seed=seed, t=t, limit=limit, host=host, blocks=[], drafts=[], count=1)
        self.grow(q, len(prompt))
        q["text"] += prefill(self.m, [q["text"]], [q["blocks"]], slots=[len(self.live)], sp=params(1, [seed], t)).reshape(-1).tolist()
        for x in self.live:
            x["count"] = 1
        self.live.append(q)
        return q

    def grow(self, q, tokens):
        while len(q["blocks"]) * BLOCK < min(tokens, CONTEXT):
            q["blocks"].append(self.free.pop())

    def drop(self, q):
        self.live.remove(q)
        self.free += q["blocks"]
        random.shuffle(self.free)

    def step(self):
        m, live = self.m, self.live
        b, host = next(b for b in (1, 4, 8, 16) if b >= len(live)), any(q["host"] for q in live)
        tok, pos = torch.zeros((b, 1 + K), dtype=torch.int32), torch.full((b, 1 + K), -1, dtype=torch.int32)
        valid, counts = torch.zeros(b, dtype=torch.int32), torch.ones(b, dtype=torch.int32)
        for r, q in enumerate(live):
            p = len(q["text"]) - 1
            d = q["drafts"][: min(CAP(len(live)), random.choice([K, K, K, 2]))]
            self.grow(q, p + 1 + K + 1)
            tok[r, : 1 + len(d)] = torch.tensor([q["text"][-1], *d])
            pos[r, : 1 + len(d)] = p + torch.arange(1 + len(d))
            valid[r], counts[r], q["drafts"] = len(d), q["count"], []
        kw = dict(kv_cache=m.kv, reload_inputs=True, reload_sampling_params=not host, reset_sampling_state=not host, read_from_device=False,
                  sampling_params=None if host else params(b, [q["seed"] for q in live] + [None] * (b - len(live))))  # fmt: skip
        if not host:
            kw["sampling_params"].temperature = [q["t"] for q in live] + [1.0] * (b - len(live))
        pt = table(*(q["blocks"] for q in live), batch=b)
        wide = bool(valid.any() or (counts[: len(live)] > 1).any())
        if wide:
            out = m.decode_forward(tok, pos, pt, num_valid_drafts=valid, accepted_counts=counts, spec_mode="logits" if host else "argmax_ids", **kw)
            out = out.logits if host else out.argmax_ids
        else:
            out = m.decode_forward(tok[:, :1], pos[:, 0], pt, **kw)
        out, _ = m.read_decode_output(out, async_read=True)
        out = m.process_decode_output_host(out, is_tokens=not host)
        if host:  # the plugin's sampler, here with the device's draw, so that the texts compare
            x, out = out if wide else out[:, :1], torch.zeros(out.shape[:2], dtype=torch.int64)
            for r, q in enumerate(live):
                for j in range(1 + int(valid[r])):
                    v, i = x[r, j].topk(ref.MAX_TOP_K)
                    par = ref.RowParams.make(q["t"], 64, 0.95, q["seed"], softcap=None)
                    w = ref.weights(v.numpy(), par, softcap=None)
                    out[r, j] = i[0] if par.k == 1 else i[ref.draw(w, ref.uniform(par.seed, len(q["text"]) + j))]
        committed, at, n = torch.full((b, 1 + K), -1, dtype=torch.int32), torch.full((b, 1 + K), -1, dtype=torch.int32), torch.ones(b, dtype=torch.int32)
        for r, q in enumerate(live):
            c = 0
            while c < int(valid[r]) and int(out[r, c]) == int(tok[r, 1 + c]):
                c += 1
            new = out[r, : c + 1].tolist()
            p = len(q["text"])
            committed[r, : c + 1], at[r, : c + 1], n[r] = torch.tensor(new), p + torch.arange(c + 1), c + 1
            q["text"] += new
            q["count"] = c + 1
        d = m.propose_draft_tokens(K, committed, at, n)
        for r, q in enumerate(live):
            q["drafts"] = d.draft_token_ids[r, : min(int(d.num_valid[r]), CONTEXT - len(q["text"]))].tolist()
        for q in [q for q in live if len(q["text"]) >= min(q["n"] + q["limit"], CONTEXT)]:
            self.drop(q)


def plain(m, q):
    """the same request alone, one token per step"""
    b = list(range(350, 350 + CONTEXT // BLOCK))
    text = q["text"][: q["n"]]
    text = text + prefill(m, [text], [b], sp=params(1, [q["seed"]], q["t"])).reshape(-1).tolist()
    s, m.spec = m.spec, None
    while len(text) < len(q["text"]):
        o = m.decode_forward(torch.tensor([[text[-1]]]), torch.tensor([len(text) - 1]), table(b), m.kv, sampling_params=params(1, [q["seed"]], q["t"]),
                             reload_inputs=True, reload_sampling_params=True)  # fmt: skip
        text.append(int(o[0, 0]))
    m.spec = s
    return text


@pytest.mark.parametrize("trial", range(6))
def test_text_is_the_plain_text(spec, model, trial):  # noqa: F811
    random.seed(trial)
    p, done = Plugin(model, 350), []
    for i in range(400):
        few = i // 100 % 2 == 0
        if len(p.live) < (3 if few else 9) and random.random() < (0.05 if few else 0.3):
            host, t = random.random() < 0.1, random.choice([0.0, 1.0])
            done.append(p.add(words(random.randint(1, 700), 100 * trial + i), random.getrandbits(63), t, random.randint(1, 150), host))
        if p.live:
            p.step()
        if p.live and random.random() < 0.01:
            p.drop(random.choice(p.live))  # aborted
    c = model.stats.c
    assert c["spec_cycles"] > 20 and c["spec_tokens"] > 1.5 * c["spec_users"], c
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
