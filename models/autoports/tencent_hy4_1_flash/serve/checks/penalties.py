# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Stand-in server only: greedy replies under each penalty equal, token for token, what the penalty's definition gives on
the stand-in's logits, alone and with 16 different requests at once. This tests the host sampling path exactly; the API
suite's penalty tests judge word statistics, which random text passes or fails by chance."""

import asyncio
import glob
import os
import sys

import numpy as np

from models.autoports.tencent_hy4_1_flash.serve.fake_backend import CELL, FakeBackend, chain_of
from models.autoports.tencent_hy4_1_flash.tt.hf_config import load_text_config

from .client import args, complete, prompt, report, session

PENALTIES = [
    dict(repetition_penalty=1.5),
    dict(presence_penalty=1.2),
    dict(frequency_penalty=1.2),
    dict(repetition_penalty=1.2, presence_penalty=0.5, frequency_penalty=0.3),
]


def expected(fake, ids, n, repetition_penalty=1.0, presence_penalty=0.0, frequency_penalty=0.0):
    out, cell = [], np.zeros(1, CELL)[0]
    chain = int(chain_of(0, np.array(ids, np.int32))[-1])
    count = np.zeros(fake.plan_.vocab, np.float32)
    seen = np.zeros(fake.plan_.vocab, bool)
    seen[ids] = True
    for i in range(n):
        cell["chain"] = chain
        x = fake._full(cell).copy()
        x[seen] = np.where(x[seen] > 0, x[seen] / np.float32(repetition_penalty), x[seen] * np.float32(repetition_penalty))
        x -= np.float32(frequency_penalty) * count + np.float32(presence_penalty) * (count > 0)
        token = int(np.argmax(x))
        out.append(token)
        seen[token], count[token] = True, count[token] + 1
        chain = int(chain_of(chain, np.array([token], np.int32))[-1])
    return out


async def run(a):
    home = os.environ.get("HF_HOME", "/home/ttuser/bringup-hy41-opus56/hf")
    snap = glob.glob(f"{home}/hub/models--tencent--Hy4.1-flash/snapshots/*")[0]
    text = load_text_config(snap)
    fake = FakeBackend(None, snap, text, FakeBackend.plan(text, 4, 16384, 16))
    words = [int(x) for x in fake.cand[:40]]  # prompts hold common words, so the repetition penalty acts from the start
    cases = [(prompt(50 + i, i) + words[i :: 3], PENALTIES[i % 4]) for i in range(16)]
    want = [expected(fake, ids, a.tokens, **p) for ids, p in cases]
    plain = [expected(fake, ids, a.tokens) for ids, _ in cases]
    bad = []
    async with session() as http:
        ask = lambda ids, p: complete(http, a.port, ids, a.tokens, temperature=0.0, ignore_eos=True, **p)
        alone = [await ask(*c) for c in cases[:4]]
        together = await asyncio.gather(*(ask(*c) for c in cases))
    for label, got in (("alone", alone), ("together", together)):
        bad += [f"{label} {cases[i][1]}: differs" for i, r in enumerate(got) if r.ids != want[i]]
    acted = sum(w != p for w, p in zip(want, plain))
    return dict(cases=len(cases), tokens=a.tokens, penalty_changes_the_reply=f"{acted} of {len(cases)}", failed=bad)


def main():
    ap = args(__doc__)
    ap.add_argument("--tokens", type=int, default=200)
    a = ap.parse_args()
    result = asyncio.run(run(a))
    report(a, result)
    sys.exit(bool(result["failed"]))


if __name__ == "__main__":
    main()
