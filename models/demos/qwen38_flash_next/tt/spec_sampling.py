# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Rejection sampling of speculative decoding, host side (torch only): the verify step of a sampled decode.

Greedy verification (tt/speculative.py accept) keeps a draft when it equals the target's argmax. A sampled decode
keeps the target's output distribution instead (Leviathan et al. 2023, Chen et al. 2023): draft j, drawn from the
drafter's distribution q_j, is accepted with probability min(1, p_j(d) / q_j(d)) where p_j is the target's distribution
at the same position; at the first rejection the step emits a token drawn from the normalised residual
max(0, p_j - q_j) and stops; when every draft is accepted it emits a bonus token drawn from p_{k+1}. Every emitted
token is then distributed exactly as plain sampling from the target would draw it, whatever q is.

Both distributions come from top-k candidates, (values, ids) per row, as the LM head produces them on device (Task
115: each chip's top candidates, merged on the host): the sampler's distribution is the softmax of the candidates'
values / temperature after top-p, zero for every other id. So p and q live on (at most) 2 K ids per position, and
the residual is taken over the union of the two candidate sets.

temperature 0 is greedy: p and q put all their mass on their argmax, so a draft is accepted exactly when it is the
target's argmax and the emitted token is the target's argmax (tt/speculative.py accept, bit for bit).
"""

from dataclasses import dataclass

import torch


@dataclass
class Candidates:
    """Top-k candidates of one or more logit rows: values float [..., K], ids int64 [..., K] (any order)."""

    values: torch.Tensor
    ids: torch.Tensor


@dataclass
class SamplingParams:
    """A request's sampling settings. temperature 0: greedy. top_p None: no nucleus cut. The top-k is the candidate
    count the LM head keeps."""

    temperature: float = 1.0
    top_p: float = None

    @property
    def greedy(self):
        return self.temperature == 0


def candidate_probs(cand, params):
    """The sampler's distribution over the candidates: probabilities float32 [..., K] (summing to 1 per row), in the
    candidates' order. Greedy: all mass on the largest value (the first one on a tie, as argmax)."""
    values = cand.values.float()
    if params.greedy:
        return torch.nn.functional.one_hot(values.argmax(dim=-1), values.shape[-1]).float()
    x = values / params.temperature
    if params.top_p is not None:
        sorted_x, order = x.sort(dim=-1, descending=True)
        sorted_p = sorted_x.softmax(dim=-1)
        mass_before = sorted_p.cumsum(dim=-1) - sorted_p  # the most likely candidate always stays (mass before: 0)
        x = x.scatter(-1, order, sorted_x.masked_fill(mass_before >= params.top_p, float("-inf")))
    return x.softmax(dim=-1)


def _prob_of(ids, probs, token):
    """Probability of token under a candidate distribution (0 when it is not a candidate)."""
    return float(probs[ids == token].sum())


def _draw(ids, probs, generator):
    return int(ids[torch.multinomial(probs, 1, generator=generator)])


def _residual(p_ids, p_probs, q_ids, q_probs):
    """The normalised residual max(0, p - q) over the union of both candidate sets -> (ids, probs); None when it is
    all zero (p == q on every id: a draft is then always accepted, so no residual is drawn)."""
    ids = torch.unique(torch.cat([p_ids, q_ids]))
    p = torch.zeros(ids.shape, dtype=torch.float64)
    q = torch.zeros(ids.shape, dtype=torch.float64)
    p.index_add_(0, torch.searchsorted(ids, p_ids), p_probs.double())
    q.index_add_(0, torch.searchsorted(ids, q_ids), q_probs.double())
    r = (p - q).clamp(min=0)
    total = float(r.sum())
    return None if total <= 0 else (ids, (r / total).float())


def rejection_verify(target, draft, drafts, params, generator):
    """One user's sampled verify step.

    target: Candidates [k + 1, K] (row j: the target's candidates after input j); draft: Candidates [k, K] (row j: the
    drafter's candidates of draft j + 1); drafts: the k draft tokens, draft j drawn from draft row j's distribution
    (draw_drafts); params: SamplingParams; generator: torch.Generator of this user's uniforms and draws.
    -> (a accepted drafts, emitted = drafts[:a] + [one token]: a + 1 tokens, as accept() returns them).
    Greedy params give accept()'s result (a draft is kept when it is the target's argmax)."""
    k = len(drafts)
    assert target.ids.shape[0] == k + 1 and draft.ids.shape[0] >= k, "k + 1 target rows and k draft rows"
    p_all, q_all = candidate_probs(target, params), candidate_probs(draft, params)
    for j, d in enumerate(int(t) for t in drafts):
        p_d, q_d = _prob_of(target.ids[j], p_all[j], d), _prob_of(draft.ids[j], q_all[j], d)
        if params.greedy:
            accepted = p_d == 1.0
        else:
            assert q_d > 0, f"draft {j + 1} ({d}) has no mass under its own distribution: not drawn from it"
            accepted = float(torch.rand((), generator=generator)) < min(1.0, p_d / q_d)
        if not accepted:
            residual = _residual(target.ids[j], p_all[j], draft.ids[j], q_all[j])
            ids, probs = residual if residual is not None else (target.ids[j], p_all[j])
            return j, [int(t) for t in drafts[:j]] + [_draw(ids, probs, generator)]
    return k, [int(t) for t in drafts] + [_draw(target.ids[k], p_all[k], generator)]


def draw_drafts(draft, params, generator):
    """Draft tokens drawn from the drafter's candidates: Candidates [k, K] -> int64 [k] (greedy: the argmaxes)."""
    probs = candidate_probs(draft, params)
    return torch.tensor([_draw(draft.ids[j], probs[j], generator) for j in range(probs.shape[0])], dtype=torch.long)
