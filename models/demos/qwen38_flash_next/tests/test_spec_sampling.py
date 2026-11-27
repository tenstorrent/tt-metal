# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host-only checks of tt/spec_sampling.py (rejection sampling of speculative decoding). No device.

- statistical: every token a sampled verify step emits is distributed as plain sampling from the target (chi-square
  per output position, fixed seeds), for full-vocabulary candidates and for top-k candidates whose sets differ;
- greedy settings give tt/speculative.py accept()'s result exactly, and SpeculativeBatch's sampled path leaves the
  greedy users as they were;
- the sampler's distribution: temperature and top-p on the candidates.
"""

import pytest
import torch
from scipy.stats import chi2

from models.demos.qwen38_flash_next.tt.spec_sampling import (
    Candidates,
    SamplingParams,
    candidate_probs,
    draw_drafts,
    rejection_verify,
)
from models.demos.qwen38_flash_next.tt.speculative import SpeculativeBatch, accept

# A false alarm once in 1000 runs per position checked, at most: the seeds are fixed, so a pass stays a pass.
FALSE_ALARM = 1e-3
TRIALS = 20000


def _candidates(g, rows, vocab, k_cand):
    """Random candidates: each row k_cand distinct ids of the vocabulary with random values."""
    ids = torch.stack([torch.randperm(vocab, generator=g)[:k_cand] for _ in range(rows)])
    return Candidates(torch.randn(rows, k_cand, generator=g) * 1.5, ids)


def _chi_square_passes(counts, probs, ids, vocab):
    """counts [vocab] of observed tokens vs the distribution probs over ids -> (passes, statistic): no token outside
    the support occurs, and the chi-square statistic over the support stays below its 1 - FALSE_ALARM quantile."""
    expected = torch.zeros(vocab, dtype=torch.float64)
    expected[ids] = probs.double()
    support = expected > 0
    if int(counts[~support].sum()):
        return False, float("inf")  # a token the target never emits
    n = counts.sum()
    e = expected[support] * n
    stat = float(((counts[support] - e) ** 2 / e).sum())
    return stat < chi2.ppf(1 - FALSE_ALARM, int(support.sum()) - 1), stat


def _overlapping_case(vocab, k_cand, k, seed=7):
    """Target candidates [k + 1, k_cand] and drafter candidates [k, k_cand] whose sets share all but two ids per row
    (top-k sets of two models overlap, not match), so drafts are accepted, rejected and resampled from the residual."""
    g = torch.Generator().manual_seed(seed)
    target, draft = _candidates(g, k + 1, vocab, k_cand), _candidates(g, k, vocab, k_cand)
    shared = k_cand - 2
    draft.ids[:, :shared] = target.ids[:k, :shared]
    for j in range(k):
        others = [int(t) for t in torch.randperm(vocab, generator=g) if int(t) not in draft.ids[j, :shared].tolist()]
        draft.ids[j, shared:] = torch.tensor(others[:2])
    return target, draft


def _emitted_counts(verify, target, draft, params, vocab):
    """counts [k + 1, vocab] of the tokens TRIALS sampled verify steps emit at each output position."""
    k = draft.ids.shape[0]
    counts = torch.zeros(k + 1, vocab, dtype=torch.float64)
    run = torch.Generator().manual_seed(11)
    for _ in range(TRIALS):
        drafts = draw_drafts(draft, params, run)
        a, emitted = verify(target, draft, drafts, params, run)
        assert len(emitted) == a + 1 and emitted[:a] == drafts[:a].tolist()
        for j, t in enumerate(emitted):
            counts[j, t] += 1
    return counts


PARAMS = SamplingParams(temperature=0.8, top_p=0.95)


@pytest.mark.parametrize("vocab, k_cand", [(6, 6), (10, 5)])
def test_emitted_tokens_follow_the_target(vocab, k_cand):
    """k = 2: the first emitted token follows target row 0, the second (when the first draft is accepted) row 1, the
    bonus token (both accepted) row 2; the drafter's distribution differs from the target's at every row."""
    target, draft = _overlapping_case(vocab, k_cand, k=2)
    counts = _emitted_counts(rejection_verify, target, draft, PARAMS, vocab)
    p = candidate_probs(target, PARAMS)
    for j in range(3):
        ok, stat = _chi_square_passes(counts[j], p[j], target.ids[j], vocab)
        assert ok, f"output position {j}: chi-square {stat:.1f} over {int(counts[j].sum())} tokens"
    assert 0 < counts[1].sum() < TRIALS, "the test must see both accepted and rejected first drafts"


def test_the_statistical_check_catches_a_biased_sampler():
    """Negative control: accepting every draft emits the drafter's distribution, which the check must reject."""
    vocab = 6
    target, draft = _overlapping_case(vocab, 6, k=2)

    def accept_all(target, draft, drafts, params, generator):  # the bonus token does not matter here
        return len(drafts), drafts.tolist() + [int(target.ids[-1, 0])]

    counts = _emitted_counts(accept_all, target, draft, PARAMS, vocab)
    ok, _ = _chi_square_passes(counts[0], candidate_probs(target, PARAMS)[0], target.ids[0], vocab)
    assert not ok


def test_greedy_settings_equal_greedy_accept():
    g = torch.Generator().manual_seed(3)
    greedy = SamplingParams(temperature=0)
    for _ in range(200):
        k = int(torch.randint(1, 5, (), generator=g))
        target, draft = _candidates(g, k + 1, 12, 6), _candidates(g, k, 12, 6)
        picks = target.ids.gather(-1, target.values.argmax(-1, keepdim=True))[:, 0]
        drafts = draw_drafts(draft, greedy, g)
        # Make a random prefix of the drafts the target's picks, so every accept count occurs.
        n_match = int(torch.randint(0, k + 1, (), generator=g))
        drafts[:n_match] = picks[:n_match]
        assert rejection_verify(target, draft, drafts, greedy, g) == accept(drafts.tolist(), picks.tolist())


def test_candidate_probs():
    cand = Candidates(torch.tensor([[1.0, 3.0, 2.0, 0.0]]), torch.tensor([[7, 8, 9, 10]]))
    torch.testing.assert_close(candidate_probs(cand, SamplingParams(1.0)), cand.values.softmax(-1))
    torch.testing.assert_close(candidate_probs(cand, SamplingParams(0.5)), (cand.values / 0.5).softmax(-1))
    torch.testing.assert_close(candidate_probs(cand, SamplingParams(0)), torch.tensor([[0.0, 1.0, 0.0, 0.0]]))
    # top-p 0.8: the two most likely (0.665 + 0.245 >= 0.8) stay, in the candidates' order.
    kept = torch.tensor([3.0, 2.0]).softmax(-1)
    want = torch.tensor([[0.0, float(kept[0]), float(kept[1]), 0.0]])
    torch.testing.assert_close(candidate_probs(cand, SamplingParams(1.0, top_p=0.8)), want)


def test_batch_sampled_users_and_greedy_users():
    """SpeculativeBatch.advance with sampling for some users: the greedy users get accept() of their picks, a sampled
    user with fewer drafts than k is verified on its own rows only."""
    batch = SpeculativeBatch(n_users=2, k=3)
    batch.start([[1, 2, 3, 4, 1, 2], [5, 6]], first_tokens=[3, 7])
    tokens = batch.verify_inputs(limits=torch.tensor([3, 1]))  # user 0: 4 1 2; user 1: no match -> no drafts
    assert batch.draft_counts.tolist() == [3, 0]
    picks = torch.tensor([[4, 1, 0, 5], [7, 0, 0, 0]])
    g = torch.Generator().manual_seed(0)
    target = _candidates(g, 4, 12, 6)
    sampled = (target, _candidates(g, 3, 12, 6), SamplingParams(temperature=0), g)
    result = batch.advance(picks, sampling=[None, sampled])
    assert result.emitted[0] == [4, 1, 0] and result.kept[0] == 3  # greedy user: accept() of its picks
    target_pick = int(target.ids[0, target.values[0].argmax()])
    assert result.emitted[1] == [target_pick] and result.kept[1] == 1  # no drafts: the target's own token
    assert tokens.shape == (2, 4)
