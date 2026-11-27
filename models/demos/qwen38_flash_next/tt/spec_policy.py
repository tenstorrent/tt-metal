# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Choosing each speculative step's width k (drafts per user) from the live users and their acceptance.

A verify step of width k costs more the more rows it carries: on the Galaxy (8, 4) the extra rows are mostly MoE work
(expert-parallel dispatch / combine and more experts read), so a step's cost grows with live users x k, while its gain
is each live user's expected tokens. With few live users a wide step is cheap and pays; with a full batch it may not
(upstream MiMo / Gemma / Qwen3.8 spec engines all ended up choosing k from the live-user count, down to plain decode).
That holds where a step carries only the live users' rows (upstream's row buckets). Our verify traces carry every
slot's rows (inactive slots compute), so a step's cost depends on k only and the live count changes just the gain:
StepCost(trace_users=32) models that.

SpecPolicy picks, per step, the width (one of the captured verify widths) with the most expected tokens per ms:

    throughput(k) = sum over live users u of E_u(min(k, limit_u)) / cost.ms(k, live)
    E_u(d) = 1 + sum_{j=1..d} prod_{i=1..j} a_u[i]

a_u[i]: user u's conditional acceptance at draft depth i (draft i accepted given drafts 1..i-1 were), an EWMA of what
its verify steps showed, starting from a prior (the S1 CPU chain hit rates). The cost comes from a measured table
{k: ms} or the linear StepCost model (estimates until measured). Switching needs the new width to win by `margin` for
`hold_steps` steps in a row (acceptance is noisy; switching itself is free: every width's traces are captured).

KByLive is the static alternative: a width per live-user range, e.g. "1-8:3,9-16:2,17-32:1".
"""

from dataclasses import dataclass

import torch

# S1 (2026-11-23, CPU bf16, 8 users, --prompts long, per_stream MTP reading): conditional hit rate of chained MTP
# drafts at depth 1..4 given the earlier depths hit [M, CPU]; deeper depths repeat the last value.
DEFAULT_PRIOR = (0.84, 0.81, 0.46, 0.58)


def expected_tokens(cond, depth):
    """cond float [..., D] (conditional acceptance at depth 1..D), depth int [...] or int -> expected tokens of a step
    with `depth` drafts: 1 + sum_{j<=depth} prod_{i<=j} cond[i]."""
    cond = torch.as_tensor(cond, dtype=torch.float64)
    reach = torch.cumprod(cond, dim=-1)  # P(drafts 1..j all accepted)
    depth = torch.as_tensor(depth, dtype=torch.long).clamp(min=0, max=cond.shape[-1])
    mask = torch.arange(1, cond.shape[-1] + 1) <= depth[..., None]
    return 1.0 + (reach * mask).sum(-1)


@dataclass
class StepCost:
    """Linear model of a step's time, ms, by width k and live users (estimates until a measured table replaces it):
    plain_ms for k = 0 (a plain decode step); a verify step adds verify_fixed_ms (verify inputs, slot selection, scan
    overhead), per_row_ms per extra row (live users x k: mostly MoE) and draft_ms per draft depth (the MTP head and its
    chain). Defaults [D, 2026-11-27]: fitted to the 48-layer e2e (real checkpoint, ISL 1024, 32 users, traced, MTP):
    plain step 72.4 ms, full verify steps 94.3 / 110.0 / 120.2 ms at k = 1 / 2 / 3 [M] -> fixed 8.9, 0.27 ms per
    extra row (8.5 ms per extra input at 32 users), 4.5 ms per draft depth (the chain's device time per depth [M]);
    within 0.5 ms at k = 1 and 3, 2.4 ms under at k = 2.

    trace_users: the users whose rows a step carries whatever the live count. Our verify traces have one fixed shape
    per k for all slots (one user per chip; an inactive slot's rows still go through every block, the MoE dispatch
    included), so a step costs the same with 1 or 32 live users: trace_users = 32 models that. None (default): the
    rows scale with the live users, which only a row-bucketed trace (upstream's 1/2/4/8-user buckets) would give.
    The fit above is at 32 live users, where both agree."""

    plain_ms: float = 72.4
    verify_fixed_ms: float = 8.9
    per_row_ms: float = 0.27
    draft_ms: float = 4.5
    trace_users: int = None

    def ms(self, k, live):
        if k == 0:
            return self.plain_ms
        users = live if self.trace_users is None else self.trace_users
        return self.plain_ms + self.verify_fixed_ms + self.per_row_ms * users * k + self.draft_ms * k


@dataclass
class TableCost:
    """Measured step times: {k: ms} (one batch size), or {k: {live: ms}} (interpolated linearly in live, held flat
    outside the measured range)."""

    table: dict

    def ms(self, k, live):
        entry = self.table[k]
        if not isinstance(entry, dict):
            return float(entry)
        points = sorted(entry.items())
        if live <= points[0][0]:
            return float(points[0][1])
        for (l0, m0), (l1, m1) in zip(points, points[1:]):
            if live <= l1:
                return float(m0 + (m1 - m0) * (live - l0) / (l1 - l0))
        return float(points[-1][1])


class SpecPolicy:
    """Width choice per speculative step (module docstring). widths: the captured verify widths (k >= 1; 0 too if the
    caller can run a plain step in the loop); cost: StepCost / TableCost (anything with ms(k, live)); prior: the
    conditional acceptance a new user starts from; alpha: EWMA weight of one observation; margin / hold_steps: the
    switching hysteresis."""

    def __init__(self, widths, cost=None, prior=DEFAULT_PRIOR, alpha=0.1, margin=0.03, hold_steps=2):
        self.widths = sorted({int(k) for k in widths})
        assert self.widths and self.widths[0] >= 0, f"widths {widths}"
        self.cost = cost or StepCost()
        depth = max(self.widths[-1], 1)
        prior = list(prior)[:depth] + [prior[-1]] * max(0, depth - len(prior))
        self.prior = torch.tensor(prior, dtype=torch.float64)
        self.alpha, self.margin, self.hold_steps = alpha, margin, hold_steps
        self.acceptance = None  # [users, depth] conditional acceptance per user
        self.current = None  # the width of the last step
        self._candidate, self._streak = None, 0
        self.chosen = {}  # width -> steps run at it

    @property
    def max_width(self):
        return self.widths[-1]

    def start(self, n_users):
        """A new batch of n users, every user at the prior."""
        self.acceptance = self.prior.repeat(n_users, 1)
        self.current, self._candidate, self._streak = None, None, 0
        self.chosen = {}

    def reset_user(self, u):
        """User u's slot took a new request: back to the prior."""
        self.acceptance[u] = self.prior

    def add_user(self):
        """A user joined the running batch (generate_speculative joins): one more user, at the prior. -> its index."""
        self.acceptance = torch.cat([self.acceptance, self.prior[None]])
        return self.acceptance.shape[0] - 1

    def throughput(self, k, live, limits=None):
        """Expected tokens per ms of a width-k step: live bool [users]; limits int [users]: each user's draft cap (its
        tokens left - 1), None: k."""
        live = torch.as_tensor(live, dtype=torch.bool)
        n_live = int(live.sum())
        if n_live == 0:
            return 0.0
        depth = torch.full((live.numel(),), k, dtype=torch.long)
        if limits is not None:
            depth = torch.minimum(depth, torch.as_tensor(limits, dtype=torch.long).clamp(min=0))
        tokens = expected_tokens(self.acceptance, depth)[live].sum().item()
        return tokens / self.cost.ms(k, n_live)

    def best(self, live, limits=None):
        """-> (width, {width: throughput}) without hysteresis."""
        scores = {k: self.throughput(k, live, limits) for k in self.widths}
        return max(scores, key=lambda k: (scores[k], -k)), scores  # ties: the narrower width

    def choose(self, live, limits=None):
        """The width of the next step (hysteresis on top of best()); records it in chosen."""
        k, scores = self.best(live, limits)
        if self.current is None or self.current not in scores:
            self.current, self._candidate, self._streak = k, None, 0
        elif k != self.current and scores[k] > scores[self.current] * (1.0 + self.margin):
            self._streak = self._streak + 1 if k == self._candidate else 1
            self._candidate = k
            if self._streak >= self.hold_steps:
                self.current, self._candidate, self._streak = k, None, 0
        else:
            self._candidate, self._streak = None, 0
        self.chosen[self.current] = self.chosen.get(self.current, 0) + 1
        return self.current

    def update(self, offered, accepted, active=None):
        """After a step: offered int [users] (drafts each user verified), accepted int [users] (how many of them it
        kept), active bool [users]. Depth j <= accepted: a hit; depth accepted + 1 (if offered): a miss; deeper depths
        were not tested (conditional acceptance: no observation)."""
        offered = torch.as_tensor(offered, dtype=torch.long)
        accepted = torch.as_tensor(accepted, dtype=torch.long)
        active = torch.ones_like(offered, dtype=torch.bool) if active is None else torch.as_tensor(active).bool()
        depth = torch.arange(1, self.acceptance.shape[1] + 1)[None, :]
        hit = (depth <= accepted[:, None]) & (depth <= offered[:, None])
        miss = (depth == accepted[:, None] + 1) & (depth <= offered[:, None])
        seen = (hit | miss) & active[:, None]
        target = hit.to(torch.float64)
        self.acceptance = torch.where(seen, (1 - self.alpha) * self.acceptance + self.alpha * target, self.acceptance)

    def summary(self):
        return {
            "widths": self.widths,
            "steps_per_width": dict(sorted(self.chosen.items())),
            "acceptance_mean_by_depth": self.acceptance.mean(0).tolist() if self.acceptance is not None else None,
        }


class KByLive:
    """Static width per live-user range (the policy upstream MiMo / Gemma ship): ranges {(lo, hi): k}, or a spec string
    "1-8:3,9-16:2,17-32:1" (k = 0: plain decode). Same interface as SpecPolicy; acceptance is not used."""

    def __init__(self, ranges):
        if isinstance(ranges, str):
            ranges = parse_k_by_live(ranges)
        self.ranges = dict(ranges)
        self.widths = sorted(set(self.ranges.values()))
        self.current = None
        self.chosen = {}

    @property
    def max_width(self):
        return self.widths[-1]

    def start(self, n_users):
        self.current, self.chosen = None, {}

    def reset_user(self, u):
        pass

    def add_user(self):
        pass

    def choose(self, live, limits=None):
        n = int(torch.as_tensor(live, dtype=torch.bool).sum())
        for (lo, hi), k in self.ranges.items():
            if lo <= n <= hi:
                self.current = k
                break
        else:
            self.current = self.widths[0]
        self.chosen[self.current] = self.chosen.get(self.current, 0) + 1
        return self.current

    def update(self, offered, accepted, active=None):
        pass

    def summary(self):
        return {"widths": self.widths, "steps_per_width": dict(sorted(self.chosen.items()))}


def parse_k_by_live(spec):
    """'1-8:3,9-16:2,17-32:1' -> {(1, 8): 3, (9, 16): 2, (17, 32): 1}; ranges must not overlap."""
    out = {}
    for part in spec.split(","):
        users, k = part.strip().split(":")
        lo, hi = (int(x) for x in users.split("-")) if "-" in users else (int(users), int(users))
        assert 1 <= lo <= hi and int(k) >= 0, f"bad range {part!r}"
        for a, b in out:
            assert hi < a or lo > b, f"{part!r} overlaps {a}-{b}"
        out[(lo, hi)] = int(k)
    return out
