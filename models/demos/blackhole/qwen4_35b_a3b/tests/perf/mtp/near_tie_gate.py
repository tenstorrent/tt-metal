# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The k >= 2 near-tie-aware G1' (D-134), as a function: the ring's k >= 2 tokens may differ from the plain model's only where the plain model is itself a coin flip.

``flips`` = the FIRST divergence of each (user, prompt) position, with the plain model's top-2 logit margin there (bf16 lm-head logits, 1 ulp = 0.125) and the number of
token-exact rounds before it.  ``base`` = the plain margins of every compared position (the rate at which a RANDOM position is a near tie: 27 % <= 0.5 on the L40 ring).
Pass = no flip above ``hard`` (8 ulp), the share of flips <= ``tol`` is far above the base rate (one-sided binomial p < ``p_max``), and every divergence comes after at least
``min_rounds`` token-exact rounds (an early flip is a broken round, not a tie).  No flips at all = bit-equal = pass (k = 1)."""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Flip:
    margin: float  # plain top-2 margin at the first divergence
    rounds: int  # token-exact rounds before it


def binom_sf(x: int, n: int, p: float) -> float:
    """One-sided P(X >= x), X ~ Binomial(n, p)."""
    return sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(x, n + 1))


def verdict(flips, base, *, tol=0.5, hard=1.0, p_max=1e-3, min_rounds=16) -> dict:
    flips = list(flips)
    base = list(base)
    if not flips:
        return dict(ok=True, n=0, why="bit-equal")
    if not base:
        raise ValueError("the base rate needs the plain margins of the compared positions")
    n = len(flips)
    near = sum(f.margin <= tol for f in flips)
    p0 = sum(m <= tol for m in base) / len(base)
    p = binom_sf(near, n, p0)
    above = sum(f.margin > hard for f in flips)
    early = sum(f.rounds < min_rounds for f in flips)
    why = [
        w
        for w, bad in (
            (f"{above} flip(s) above margin {hard}", above),
            (f"{near}/{n} flips <= {tol} vs base rate {p0:.3f}: p = {p:.2e} >= {p_max}", p >= p_max),
            (f"{early} flip(s) before {min_rounds} token-exact rounds", early),
        )
        if bad
    ]
    return dict(
        ok=not why,
        n=n,
        near=near,
        base_rate=p0,
        p=p,
        above_hard=above,
        early=early,
        why="; ".join(why) or "near-tie flips",
    )
