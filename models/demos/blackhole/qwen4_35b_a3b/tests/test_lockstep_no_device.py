# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Host tests of the lockstep hand-off schedule: hybrid (prefill p, decode the rest) == prefill-by-decode (p = 0) for a toy per-lane model."""

import random

import pytest

from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import lockstep


def toy(prompts):
    """Per-lane order-sensitive 'model': next token = f(last 3 fed tokens of that lane); ``prefill(p)`` = the state after the first p tokens."""
    hist = [[] for _ in prompts]
    nxt = lambda h: (sum((i + 1) * t for i, t in enumerate(h[-3:])) * 2654435761 + len(h)) % 1000  # noqa: E731

    def prefill(p):
        for u, x in enumerate(prompts):
            hist[u] = list(x[:p])
        return [nxt(h) for h in hist]

    def step(t, fed):
        assert all(len(h) == t for h in hist), "lanes must share the position"
        for u, f in enumerate(fed):
            hist[u].append(f)
        return [nxt(h) for h in hist]

    return prefill, step


@pytest.mark.parametrize("seed", range(5))
def test_hybrid_equals_prefill_by_decode(seed):
    rng = random.Random(seed)
    prompts = [[rng.randrange(1000) for _ in range(rng.randrange(5, 30))] for _ in range(8)]
    total = 60
    ref = lockstep.decode(prompts, 0, total, toy(prompts)[1])
    assert all(i != -1 for ids in ref for i in ids)
    for p in sorted({1, min(map(len, prompts)) // 2, min(map(len, prompts))}):
        prefill, step = toy(prompts)
        assert lockstep.decode(prompts, p, total, step, first=prefill(p)) == ref


def test_p_bounds_and_first(expect_error):
    prompts = [[1, 2, 3], [4, 5, 6, 7]]
    with expect_error(ValueError):
        lockstep.decode(prompts, 4, 10, lambda t, f: f, first=[0, 0])
    with expect_error(ValueError):
        lockstep.decode(prompts, 2, 10, lambda t, f: f)
    with expect_error(ValueError):
        lockstep.decode(prompts, 0, 4, lambda t, f: f)


def test_prefill_policy_min_n(monkeypatch):
    monkeypatch.delenv(lockstep.MIN_N_ENV, raising=False)
    assert lockstep.min_n() == 128
    p, ev = lockstep.choose_p([34, 50, 67])  # GSM8K 0-shot: common prefix < 128 -> prefill by decode
    assert (p, ev["mode"], ev["p_wanted"]) == (0, "decode", 34) and "min_n" in ev["reason"]
    p, ev = lockstep.choose_p([900, 950, 1010])  # 5-shot: the shared few-shot prefix puts p >= 128
    assert (p, ev["mode"], ev["min_n"]) == (900, "sp4", 128)
    assert lockstep.choose_p([100, 900])[0] == 0  # mixed lengths: the policy applies to the COMMON prefix
    assert lockstep.choose_p([128, 900])[0] == 128  # the boundary is inclusive
    assert (
        lockstep.choose_p([900, 950], requested=64)[0] == 0 and lockstep.choose_p([900, 950], requested=2000)[0] == 900
    )
    assert lockstep.choose_p([34, 50], requested=16, floor=0)[0] == 16  # floor 0 = always SP4 (controls / dose runs)
    monkeypatch.setenv(lockstep.MIN_N_ENV, "32")
    assert lockstep.choose_p([34, 50])[0] == 34 and lockstep.choose_p([34, 50], floor=128)[0] == 0
    assert lockstep.choose_p([34, 50], requested=0)[1]["reason"] == "p = 0 requested"
