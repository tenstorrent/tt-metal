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

The serving path (item 6, below rejection_verify): the drafts are point masses (MTP argmax, prompt lookup), so the
rule reduces to point_mass_accept, drawn with vLLM's sampler (tt/sampling.py) on the verify rows' device candidates
(sample_verify_targets; Qwen38FlashNextModel._verify_sampled, tt/spec_trace.py's sampled variant).
"""

from collections.abc import Mapping
from dataclasses import dataclass

import torch

from models.demos.qwen38_flash_next.tt.sampling import (
    MAX_CANDIDATE_TOP_K,
    PATH_CANDIDATES,
    PATH_FULL_NEEDS_LOGITS,
    PATH_FULL_TIES,
    candidates_cover_rows,
    draw,
)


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


# --- Sampled verify with point-mass drafts (upstream spec-decoding item 6) ---------------------------------------------
#
# The MTP head's drafts are the argmax of its distribution, and prompt-lookup drafts are copies: either way draft d_j is
# a point mass q_j = delta(d_j). Rejection sampling then reduces to: accept d_j with probability min(1, p_j(d_j) / 1) =
# p_j(d_j); on rejection draw from the residual max(0, p_j - delta(d_j)) / (1 - p_j(d_j)) = p_j conditioned on x != d_j;
# when every draft is accepted draw the bonus token from p_{k+1}. Drawing x_j ~ p_j and accepting while x_j == d_j does
# exactly that (P(x_j == d_j) = p_j(d_j); given x_j != d_j, x_j is distributed as p_j conditioned on != d_j). Simpler
# still: every emitted token is x_j, a plain draw from the target's distribution after the emitted prefix. So the step
# draws row by row, lazily, one draw per emitted token: with the same logits a seeded request emits the very tokens a
# plain sampled decode emits (TokenSampler draws from the same generator in the same order). p_j is the vLLM sampler's
# distribution (tt/sampling.py: temperature, top-k, top-p), drawn from the verify rows' candidates exactly as a plain
# decode step draws from its own (TokenSampler.from_candidates, its coverage check and full-logit fallback included).
#
# rejection_verify above stays the general rule (drafts drawn from a non-degenerate q); with q a point mass it gives the
# same distribution.


def point_mass_accept(drafts, draw):
    """One user's sampled verify step with point-mass drafts. drafts: its d draft tokens; draw(j): a token drawn from
    the target's distribution after input j (called lazily, in order, only for the rows the step reaches) -> (a, emitted
    = drafts[:a] + [x_a]) as speculative.accept returns them. draw = picks.__getitem__ is accept() itself."""
    for j, d in enumerate(int(t) for t in drafts):
        x = int(draw(j))
        if x != d:
            return j, [int(t) for t in drafts[:j]] + [x]
    return len(drafts), [int(t) for t in drafts] + [int(draw(len(drafts)))]


def point_mass_residual(probs, d):
    """The rejection residual of a point-mass draft d: max(0, p - delta(d)) normalised -> probs [V] (float64), or None
    when p(d) = 1 (a draft that is always accepted). point_mass_accept draws from it implicitly; the tests compare."""
    r = probs.double().clone()
    r[d] = (r[d] - 1.0).clamp(min=0.0)
    total = float(r.sum())
    return None if total <= 0 else r / total


@dataclass
class VerifySampling:
    """A verify step's sampling (the verifiers' verify(..., sampling=)): requests {(row, col): sampling.SlotRequest} of
    the active slots, sampler: sampling.TokenSampler. active: whether any request samples (an all-greedy step keeps the
    greedy verify, bit for bit)."""

    requests: dict
    sampler: object

    @property
    def active(self):
        return any(not req.params.greedy for req in self.requests.values())

    def targets(self, outputs, tokens, takes):
        return sample_verify_targets(outputs, tokens, takes, self.requests, self.sampler)


def sample_verify_targets(outputs, tokens, takes, requests, sampler):
    """The targets of a sampled verify step (item 6), as greedy picks for speculative.accept: per sampled user, inputs
    0..a hold drafts[:a] then the emitted token x_a (point_mass_accept), so accept(drafts, targets) gives the step's a and
    tokens; the rows past a repeat x_a (dropped by the commit; the MTP head's rows there roll back with it).

    outputs: a VerifySampledOutputs (tt/model.py: picks(), candidates() (ids, vals) [rows, cols, n, chips, K],
    logits() [rows, cols, n, vocab], each read on first use); tokens int [rows, cols, n]: the step's inputs (last
    emitted token, then the drafts); takes bool [rows, cols, n]: the inputs each slot takes (0..d); requests {(row, col):
    sampling.SlotRequest} of the active slots; sampler: sampling.TokenSampler (its per-slot generators; path_counts
    counts every emitted row). Greedy users take the greedy picks unchanged (bit for bit the greedy step's). A seeded
    request draws lazily, row by row, from its own generator (so it emits plain sampled decode's tokens); the unseeded
    requests' candidate rows are all drawn at once from the shared generator (_draw_unseeded), which changes their
    stream, not their distribution. Penalties and
    logprobs are not served here (their history would include the step's own accepted drafts) -> NotImplementedError.
    -> targets int64 [rows, cols, n]."""
    tokens = torch.as_tensor(tokens, dtype=torch.long)
    takes = torch.as_tensor(takes, dtype=torch.bool)
    sampled = {chip: req for chip, req in requests.items() if not req.params.greedy}
    for req in sampled.values():
        if req.params.has_penalties or req.params.logprobs:
            raise NotImplementedError(f"slot {req.slot}: penalties / logprobs in a sampled verify step")
    greedy_users = len(sampled) < len(requests)
    targets = outputs.picks().clone() if greedy_users else torch.zeros_like(tokens)
    rows = _candidate_rows(outputs, sampled, sampler)
    drawn = _draw_unseeded(rows, sampled, sampler)
    n = tokens.shape[-1]
    token_lists, input_counts = tokens.tolist(), takes.sum(dim=-1).tolist()  # host lists: no per-user tensor ops
    for (r, c), req in sampled.items():
        d = input_counts[r][c] - 1
        assert d >= 0, f"slot {req.slot}: a sampled user that takes no input"
        drafts = token_lists[r][c][1 : 1 + d]
        chip = (r, c)
        a, emitted = point_mass_accept(
            drafts,
            lambda j, chip=chip, req=req, batch=drawn.get(chip): _draw_row(outputs, rows, chip, j, req, sampler, batch),
        )
        token_lists[r][c] = emitted + [emitted[-1]] * (n - a - 1)
    if sampled:
        chips = list(sampled)
        index = tuple(torch.tensor(dim) for dim in zip(*chips))
        targets[index] = torch.tensor([token_lists[r][c] for r, c in chips], dtype=torch.long)
    return targets


def _order_key(values):
    """fp32 values -> int64 keys in the values' order (-0 == +0; NaN below -inf), as tt/lm_head_topk.py order_key."""
    bits = (values.float() + 0.0).view(torch.int32).to(torch.int64)
    keys = torch.where(bits < 0, -(bits & 0x7FFFFFFF), bits)
    return torch.where(torch.isnan(values), torch.full_like(keys, _NAN_KEY), keys)


_NAN_KEY = -0x7F800000 - 1
_ID_BITS = 18  # vocabulary ids below 2^18 (248,320): (value key, id) packs into one int64 sort key
# The merged prefix kept per verify row (_candidate_rows): twice MAX_CANDIDATE_TOP_K, so ties at the k-th rarely reach
# its end (a row where they do takes the full logits).
COMPACT = 2 * MAX_CANDIDATE_TOP_K


def _candidate_rows(outputs, sampled, sampler):
    """The candidate-served sampled users' distributions of every verify row, prepared in one batch, the same floats
    TokenSampler.from_candidates computes per row (so a seeded draw is the same token) without its sorts (~1 ms per
    128 x 256 sort on the host, 4 per row in the per-row path, 2026-11-27 [M]):
    - the merge (merge_candidates: value descending, id ascending): its first COMPACT entries are one topk of a packed
      (value, id) key;
    - top-k keeps the values >= the k-th; the rest of the merged list is below the COMPACT-th, which must be below the
      k-th after the temperature too, else the row is not covered (full logits), as for bf16 ties (candidates_cover);
    - top-p runs on the ascending list top_k_top_p sorts to: -inf first, then the kept values ascending, built by
      flipping the prefix (equal values have equal probabilities, so their order does not change the sums);
    - the draw (sampling.draw) takes the kept values in merged order padded with -inf to the merged width M, so the
      exponential noise pairs with the same candidates as in the per-row path.
    -> CandidateRows: {chip: (merged ids [n, COMPACT], kept logits [n, M], covered bool [n])}, the rows of every
    served user stacked. The draws: _draw_unseeded (one batch) and _draw_row (seeded requests, lazily)."""
    served = [(chip, req.params) for chip, req in sampled.items() if not sampler.needs_logits(req.params)]
    if not served:
        return CandidateRows({}, 0, None, None, None)
    ids, vals = outputs.candidates()
    index = tuple(torch.tensor(dim) for dim in zip(*(chip for chip, _ in served)))  # one gather of the users' rows
    chip_ids, chip_vals = ids[index], vals[index].float()  # [U, n, chips, K]
    u, n, chips, k = chip_vals.shape
    rows, m = u * n, chips * k
    flat_ids, flat_vals = chip_ids.reshape(rows, m), chip_vals.reshape(rows, m)
    assert int(flat_ids.max()) < (1 << _ID_BITS), "vocabulary ids beyond the packed sort key"
    c = min(COMPACT, m)
    key = _order_key(flat_vals) * (1 << _ID_BITS) + ((1 << _ID_BITS) - 1 - flat_ids)  # value desc, id asc
    top = key.topk(c, dim=-1, sorted=True).indices
    ids_c, vals_c = flat_ids.gather(-1, top), flat_vals.gather(-1, top)
    per_row = lambda f, dtype=None: torch.tensor([f(p) for _, p in served], dtype=dtype).repeat_interleave(n)  # noqa
    top_k = per_row(lambda p: min(p.top_k, m))
    temperature = per_row(lambda p: p.temperature, torch.float32)
    covered = candidates_cover_rows(chip_vals.reshape(rows, chips, k), vals_c.gather(-1, (top_k - 1)[:, None])[:, 0])
    scaled = vals_c / temperature[:, None]
    kth = scaled.gather(-1, (top_k - 1)[:, None])
    if c < m:  # the merged values past the prefix are <= its last: they must fall below the k-th, as in the full list
        covered &= scaled[:, -1] < kth[:, 0]
    scaled = scaled.masked_fill(scaled < kth, float("-inf"))
    p_on = per_row(lambda p: p.top_p < 1.0)
    if bool(p_on.any()):
        ascending = torch.full((rows, m), float("-inf"))
        ascending[:, m - c :] = scaled.flip(-1)
        cum = ascending.softmax(dim=-1).cumsum(dim=-1)
        drop = cum <= per_row(lambda p: 1 - p.top_p, torch.float32)[:, None]  # 1 - top_p in double, as top_k_top_p
        drop[:, -1] = False  # at least one
        scaled = scaled.masked_fill(p_on[:, None] & drop[:, m - c :].flip(-1), float("-inf"))
    kept = torch.full((rows, m), float("-inf"))
    kept[:, :c] = scaled
    return CandidateRows({chip: i for i, (chip, _) in enumerate(served)}, n, ids_c, kept, covered)


class CandidateRows(Mapping):
    """_candidate_rows' result: the verify rows of the candidate-served users stacked (user i's rows i * n .. i * n +
    n - 1): ids [U * n, COMPACT] (merged order), kept [U * n, M] (the sampler's logits, -inf where cut), covered
    [U * n]; as a mapping, chip -> that user's (ids [n, COMPACT], kept [n, M], covered [n])."""

    def __init__(self, index, n, ids, kept, covered):
        self.index, self.n, self.ids, self.kept, self.covered = index, n, ids, kept, covered
        self.covered_list = covered.tolist() if covered is not None else []

    def __getitem__(self, chip):
        i, n = self.index[chip], self.n
        return self.ids[i * n : (i + 1) * n], self.kept[i * n : (i + 1) * n], self.covered[i * n : (i + 1) * n]

    def __iter__(self):
        return iter(self.index)

    def __len__(self):
        return len(self.index)


def _draw_unseeded(rows, sampled, sampler):
    """One token for every verify row of the candidate-served UNSEEDED requests, drawn in one batch: vLLM's
    exponential race (sampling.draw: argmax of probs / q, q ~ Exp(1)) over all their rows at once, with noise from the
    shared generator (the one an unseeded request draws from). Each row's token has the row's distribution, and the
    rows are independent, so point_mass_accept taking row j's token when it reaches row j (and ignoring the rest)
    is the same rejection rule as the lazy draws; only the shared stream differs (unseeded: no stream to keep).
    - The race runs over the kept prefix only: the kept logits are in merged order (value descending) and the cut ones
      are -inf (probability 0, they never win), so the columns past the last kept one of every row are dropped.
    - q = -log(U), U ~ U[0, 1): Exp(1) by inversion, ~4x cheaper than Tensor.exponential_ on the host (2026-11-28).
    Rows not covered get a token too; _draw_row ignores it (they take the full logits).
    -> {chip: [n token ids]} (seeded requests, and users without candidate rows, absent)."""
    chips = [chip for chip in rows if sampled[chip].params.seed is None]
    if not chips:
        return {}
    n = rows.n
    starts = torch.tensor([rows.index[chip] * n for chip in chips])
    select = (starts[:, None] + torch.arange(n)).reshape(-1)
    ids = rows.ids.index_select(0, select)
    kept = rows.kept.index_select(0, select)[:, : ids.shape[-1]]
    width = int(((kept != float("-inf")) * torch.arange(1, kept.shape[-1] + 1)).max())  # past the last kept column
    probs = kept[:, : max(width, 1)].softmax(dim=-1)
    q = torch.rand(probs.shape, generator=sampler.generator(None, None)).log_().neg_()
    tokens = ids.gather(-1, (probs / q).argmax(dim=-1, keepdim=True))[:, 0].tolist()
    return {chip: tokens[i * n : (i + 1) * n] for i, chip in enumerate(chips)}


def _draw_row(outputs, rows, chip, j, req, sampler, drawn=None):
    """One token of user chip after its input j, as sampling.sample_step draws a decode step's: from the merged
    candidates when they serve the request and cover its top-k (rows: _candidate_rows' CandidateRows; drawn: the
    user's batch-drawn tokens (_draw_unseeded) or None (seeded: drawn here, from its generator)), else from the full
    logits."""
    p = req.params
    i = rows.index.get(chip)
    if i is not None:
        row = i * rows.n + j
        if rows.covered_list[row]:
            sampler.path_counts[PATH_CANDIDATES] += 1
            if drawn is not None:
                return drawn[j]
            return int(rows.ids[row][draw(rows.kept[row], sampler.generator(req.slot, p.seed))])
        sampler.path_counts[PATH_FULL_TIES] += 1
    else:
        sampler.path_counts[PATH_FULL_NEEDS_LOGITS] += 1
    return sampler.from_logits(req.slot, p, outputs.logits()[chip][j])[0]
