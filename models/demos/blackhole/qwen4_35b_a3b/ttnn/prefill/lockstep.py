# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Lockstep multi-user decode after a serial SP4 prefill (host only, no device import).

The B=32 decode shares ONE position (GDN conv ring pos % 4, PLE ring pos % 9 and the QSA phases are static per trace: ``model.check_positions``), so users with
different prompt lengths cannot all be handed off at their own n.  Hybrid hand-off: every user is prefilled with its first ``p <= min(len)`` tokens (any ``p``,
serial, ``driver.prefill_forward(prompt[:p], .., user=lane)``), then ALL lanes decode from position ``p``: lane u is fed its own remaining prompt token while
``t < len(prompt_u)`` (teacher forced, the output is ignored) and its own previous output afterwards - exactly the prefill-by-decode loop of
``tests/perf/mtp/run_loop_chain.py`` started at position p instead of 0.  ``p = 0`` IS that baseline.
"""

from __future__ import annotations

import os
from typing import Callable, Sequence

MIN_N_ENV = "QWEN4_PREFILL_MIN_N"
DEFAULT_MIN_N = 128  # below this the SP4 prefill gains no TTFT over lockstep prefill-by-decode and perturbs the state (b6 GSM8K gate, D-84)


def min_n(override: int | None = None) -> int:
    """SP4 prefill is used only from this prompt length on: ``override``, else ``QWEN4_PREFILL_MIN_N``, else 128 (0 = always)."""
    return int(override if override is not None else os.environ.get(MIN_N_ENV, DEFAULT_MIN_N))


def choose_p(lens: Sequence[int], requested: int | None = None, floor: int | None = None) -> tuple[int, dict]:
    """Hand-off position of a batch + its policy event.  ``p`` = the common prefix (``min(lens)``, or ``requested`` clipped to it); a common prefix shorter than
    ``min_n`` goes through prefill-by-decode (``p = 0``, the exact baseline loop).  Mixed lengths: the policy applies to the common prefix, never per user.
    """
    lo, mn = min(lens), min_n(floor)
    want = lo if requested is None else min(int(requested), lo)
    p = want if want >= mn else 0
    return p, dict(ev="prefill_policy", min_n=mn, plen_min=lo, plen_max=max(lens), p_wanted=want, p=p, mode="sp4" if p else "decode",
                   reason="common prefix >= min_n" if p else ("p = 0 requested" if want == 0 else "common prefix < min_n: prefill by decode"))  # fmt: skip


def decode(
    prompts: Sequence[Sequence[int]],
    p: int,
    total: int,
    step: Callable[[int, list[int]], list[int]],
    first: Sequence[int] | None = None,
) -> list[list[int]]:
    """Token ids ``[U][total]`` (prompt, then the generated ids) of U lanes decoding in lockstep from position ``p`` to ``total - 1``.

    ``step(t, fed) -> next``: one decode step at position t with the token ``fed[u]`` for lane u, returns each lane's greedy next token.
    ``first[u]``: the prefill head's token after the first ``p`` tokens (needed iff ``p > 0``; used only by lanes with ``len(prompt_u) == p``).
    """
    n = [len(x) for x in prompts]
    if not 0 <= p <= min(n):
        raise ValueError(f"hand-off position {p} must be in [0, {min(n)}]")
    if p > 0 and first is None:
        raise ValueError("p > 0 needs the prefill's first tokens")
    if total <= max(n):
        raise ValueError(f"total {total} leaves no generated token for a prompt of {max(n)}")
    ids = [list(x) + [-1] * (total - len(x)) for x in prompts]
    prev = list(first) if first is not None else [0] * len(prompts)
    for u, x in enumerate(n):
        if x == p and p > 0:
            ids[u][p] = int(prev[u])
    for t in range(p, total - 1):
        fed = [ids[u][t] for u in range(len(prompts))]
        prev = step(t, fed)
        for u, x in enumerate(n):
            if t + 1 >= x:
                ids[u][t + 1] = int(prev[u])
    return ids
