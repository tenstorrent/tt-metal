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

from typing import Callable, Sequence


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
