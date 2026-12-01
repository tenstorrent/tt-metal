# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""t1079 arm helpers: no device and no tree import, so the host checks them before a job (`arms1079.py selftest`).

  prompt_of   the three prompt forms of the text-handling input
  Philox      a CUDA-style start-noise draw: Philox 4x32-10 with Box-Muller, after AUTOMATIC1111's rng_philox.py
              (its docstring's expected vector is the self-test). Assumption, no CUDA box checked it here: the first
              draw of a generator is what torch.randn(shape, generator=torch.Generator("cuda").manual_seed(seed))
              gives; the second draw's counter offset (+1 here) may differ from real CUDA.
  shifted     the scheduler's sigma list for a shift: shift * s / (1 + (shift - 1) * s) over linspace(1, 0, points)
"""

from __future__ import annotations

import sys

import numpy as np

CHAT_HEAD = "<|im_start|>user\n"
CHAT_TAIL = "<|im_end|>\n<|im_start|>assistant\n"
PAD = "<|endoftext|>"
RAW_TOKENS = 270  # the s4 hedgehog prompt (cases-lr.json case 4) under the model's tokenizer, no special tokens
TOKENS = {"raw": RAW_TOKENS, "chat": 278, "pad512": 512}


def prompt_of(form: str, prompt: str) -> str:
    """raw: as served. chat: the Qwen chat turn around it. pad512: pad tokens after it up to 512 tokens (no mask in
    our encoder call, so the pad rows are encoded, reach the DiT as text rows and move the media clock origin)."""
    if form == "raw":
        return prompt
    if form == "chat":
        return CHAT_HEAD + prompt + CHAT_TAIL
    if form == "pad512":
        return prompt + PAD * (TOKENS["pad512"] - RAW_TOKENS)
    raise ValueError(form)


_M = (0xD2511F53, 0xCD9E8D57)
_W = (0x9E3779B9, 0xBB67AE85)
_INV = np.array([2.3283064e-10], dtype=np.float32)
_INV_2PI = np.array([2.3283064e-10 * 6.2831855], dtype=np.float32)


def _u32(x):
    return x.view(np.uint32).reshape(-1, 2).transpose(1, 0)


def _round(counter, key):
    v1 = _u32(counter[0].astype(np.uint64) * _M[0])
    v2 = _u32(counter[2].astype(np.uint64) * _M[1])
    counter[0] = v2[1] ^ counter[1] ^ key[0]
    counter[1] = v2[0]
    counter[2] = v1[1] ^ counter[3] ^ key[1]
    counter[3] = v1[0]


def _philox4_32(counter, key, rounds=10):
    for _ in range(rounds - 1):
        _round(counter, key)
        key[0] = key[0] + _W[0]
        key[1] = key[1] + _W[1]
    _round(counter, key)
    return counter


def _box_muller(x, y):
    u = x * _INV + _INV / 2
    v = y * _INV_2PI + _INV_2PI / 2
    return (np.sqrt(-2.0 * np.log(u)) * np.sin(v)).astype(np.float32)


class Philox:
    def __init__(self, seed: int) -> None:
        self.seed, self.offset = int(seed), 0

    def randn(self, shape) -> np.ndarray:
        n = int(np.prod(shape))
        counter = np.zeros((4, n), dtype=np.uint32)
        counter[0] = self.offset
        counter[2] = np.arange(n, dtype=np.uint32)
        self.offset += 1
        key = np.empty(n, dtype=np.uint64)
        key.fill(self.seed)
        g = _philox4_32(counter, _u32(key))
        return _box_muller(g[0], g[1]).reshape(shape)


def shifted(shift: float, points: int = 9) -> list[float]:
    s = np.linspace(1.0, 0.0, points, dtype=np.float64)
    return [float(x) for x in shift * s / (1.0 + (shift - 1.0) * s)]


def _selftest(tokenizer_dir: str, cases: str) -> None:
    import json

    want = np.array(
        [
            [-0.92466259, -0.42534414, -2.6438457, 0.14518388],
            [-0.12086647, -0.57972564, -0.62285122, -0.32838709],
            [-1.07454231, -0.36314407, -1.67105067, 2.26550497],
        ],
        dtype=np.float32,
    )
    got = Philox(0).randn((3, 4))
    assert np.allclose(got, want, atol=1e-5), got
    v = Philox(42).randn((1, 24, 72, 48, 84))
    a = Philox(42).randn((810, 64))
    print(f"philox: the reference vector holds; seed 42 video mean {v.mean():.4f} std {v.std():.4f} shape {v.shape}")
    assert abs(float(v.mean())) < 0.002 and abs(float(v.std()) - 1.0) < 0.002 and np.isfinite(v).all()
    assert abs(float(a.std()) - 1.0) < 0.02
    twelve = [round(x, 5) for x in shifted(12.0)]
    assert twelve == [1.0, 0.98824, 0.97297, 0.95238, 0.92308, 0.87805, 0.8, 0.63158, 0.0], twelve
    for shift in (6.0, 12.0, 24.0):
        print(f"shift {shift:g}: {[round(x, 5) for x in shifted(shift)]}")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tokenizer_dir)
    prompt = json.load(open(cases))["4"]["video_prompt"]
    raw = tok(prompt, add_special_tokens=False)["input_ids"]
    for form, count in TOKENS.items():
        ids = tok(prompt_of(form, prompt), add_special_tokens=False)["input_ids"]
        assert len(ids) == count, (form, len(ids))
        at = 3 if form == "chat" else 0
        assert ids[at : at + len(raw)] == raw, f"{form}: the prompt's own ids moved"
        print(f"text {form}: {len(ids)} tokens, the prompt's {len(raw)} ids unchanged at {at}")
    print("selftest ok")


if __name__ == "__main__":
    assert sys.argv[1] == "selftest", sys.argv
    _selftest(sys.argv[2], sys.argv[3])
