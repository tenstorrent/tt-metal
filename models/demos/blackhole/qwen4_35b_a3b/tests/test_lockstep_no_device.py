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
