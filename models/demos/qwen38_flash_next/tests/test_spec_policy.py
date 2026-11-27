# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host tests of the speculative step-width policy (tt/spec_policy.py) and its use in generate_speculative: no device."""

from types import SimpleNamespace

import pytest
import torch

from models.demos.qwen38_flash_next.tt.spec_policy import (
    DEFAULT_PRIOR,
    KByLive,
    SpecPolicy,
    StepCost,
    TableCost,
    expected_tokens,
    parse_k_by_live,
)
from models.demos.qwen38_flash_next.tt.speculative import SpeculativeBatch


# ------------------------------------------------------------------------------------------------ the policy
def test_expected_tokens_is_one_plus_the_reach_of_each_depth():
    cond = torch.tensor([0.8, 0.5, 0.5])
    assert expected_tokens(cond, 0).item() == pytest.approx(1.0)
    assert expected_tokens(cond, 1).item() == pytest.approx(1.8)
    assert expected_tokens(cond, 3).item() == pytest.approx(1 + 0.8 + 0.4 + 0.2)
    assert expected_tokens(cond, 9).item() == pytest.approx(1 + 0.8 + 0.4 + 0.2)  # deeper than known: capped


def test_update_counts_hits_up_to_the_accepted_depth_one_miss_after_and_nothing_deeper():
    p = SpecPolicy([3], prior=(0.5, 0.5, 0.5), alpha=0.5)
    p.start(4)
    # user 0 accepted 3 of 3; user 1 accepted 1 of 3 (depth 2 missed, depth 3 untested); user 2 inactive; user 3 got
    # one draft and missed it.
    p.update(offered=[3, 3, 3, 1], accepted=[3, 1, 3, 0], active=[True, True, False, True])
    a = p.acceptance
    assert a[0].tolist() == [0.75, 0.75, 0.75]
    assert a[1].tolist() == [0.75, 0.25, 0.5]
    assert a[2].tolist() == [0.5, 0.5, 0.5]
    assert a[3].tolist() == [0.25, 0.5, 0.5]


def test_few_live_users_take_the_widest_step_and_a_full_batch_a_narrower_one():
    p = SpecPolicy([1, 2, 3, 4], cost=StepCost(), hold_steps=1)
    p.start(32)
    few = torch.zeros(32, dtype=torch.bool)
    few[:2] = True
    full = torch.ones(32, dtype=torch.bool)
    k_few, _ = p.best(few)
    k_full, scores = p.best(full)
    assert k_few == 4
    assert k_full < k_few, scores
    assert scores[k_full] > scores[1]  # at the prior, drafting more than one still pays at 32 users


def test_low_acceptance_users_pull_the_width_down():
    p = SpecPolicy([1, 2, 3, 4], cost=StepCost(), hold_steps=1)
    p.start(8)
    live = torch.ones(8, dtype=torch.bool)
    k_prior, _ = p.best(live)
    for _ in range(50):  # every user misses its first draft
        p.update(offered=[4] * 8, accepted=[0] * 8)
    k_low, _ = p.best(live)
    assert k_low < k_prior and k_low == 1


def test_users_near_their_end_count_only_the_drafts_they_can_take():
    p = SpecPolicy([1, 4], cost=StepCost(per_row_ms=0.0, draft_ms=0.0, verify_fixed_ms=0.0), hold_steps=1)
    p.start(2)
    live = torch.ones(2, dtype=torch.bool)
    assert p.throughput(4, live, limits=[1, 1]) == pytest.approx(p.throughput(1, live, limits=[1, 1]))
    assert p.throughput(4, live) > p.throughput(1, live)


def test_switching_needs_the_new_width_to_win_for_hold_steps_in_a_row():
    p = SpecPolicy([1, 4], cost=StepCost(per_row_ms=1.0), hold_steps=3)  # rows dear: a full batch prefers 1
    p.start(32)
    full, few = torch.ones(32, dtype=torch.bool), torch.zeros(32, dtype=torch.bool)
    few[:1] = True
    first = p.choose(full)
    assert first == p.best(full)[0]
    want = p.best(few)[0]
    assert want != first
    assert [p.choose(few) for _ in range(3)] == [first, first, want]
    p.choose(full)  # one step back: the streak restarts
    assert p.current == want
    assert p.summary()["steps_per_width"] == {first: 3, want: 2}


def test_table_cost_interpolates_in_live_users():
    cost = TableCost({1: 100.0, 3: {8: 100.0, 32: 160.0}})
    assert cost.ms(1, 5) == 100.0
    assert cost.ms(3, 20) == pytest.approx(130.0)
    assert cost.ms(3, 2) == 100.0 and cost.ms(3, 64) == 160.0


def test_k_by_live_ranges(expect_error):
    assert parse_k_by_live("1-8:3, 9-16:2,17-32:1") == {(1, 8): 3, (9, 16): 2, (17, 32): 1}
    with expect_error(AssertionError, "overlaps"):
        parse_k_by_live("1-8:3,8-16:2")
    p = KByLive("1-8:3,9-32:2")
    p.start(32)
    live = torch.zeros(32, dtype=torch.bool)
    live[:5] = True
    assert p.choose(live) == 3
    assert p.choose(torch.ones(32, dtype=torch.bool)) == 2
    assert p.max_width == 3


def test_the_prior_extends_to_deeper_widths():
    p = SpecPolicy([6])
    assert p.prior.tolist() == list(DEFAULT_PRIOR) + [DEFAULT_PRIOR[-1]] * 2


# ------------------------------------------------------------------------------------------------ step width
def test_a_narrower_step_of_a_batch_takes_fewer_inputs_and_advances_the_same_way(expect_error):
    batch = SpeculativeBatch(2, 4)
    batch.start([[1, 2, 3, 1, 2, 3, 1, 2], [5, 6, 7, 5, 6, 7, 5]], [3, 6])
    tokens = batch.verify_inputs(width=2)
    assert tuple(tokens.shape) == (2, 3)
    assert tokens[0].tolist() == [3, 1, 2]  # last token, then 2 of the prompt-lookup drafts
    assert tuple(batch.input_activity(torch.ones(2, dtype=torch.bool)).shape) == (2, 3)
    result = batch.advance(torch.tensor([[1, 2, 3], [9, 9, 9]]))
    assert result.emitted[0] == [1, 2, 3] and result.emitted[1] == [9]
    with expect_error(AssertionError, "step width 5 of a k=4 batch"):
        batch.verify_inputs(width=5)


# ------------------------------------------------------------------------------------------------ generator loop
VOCAB = 23


def _next(t):
    """The stand-in model's greedy next token."""
    return (3 * int(t) + 1) % VOCAB


class _OracleVerifier:
    """A verify step of the stand-in model: pick t = _next(input t)."""

    widths_seen = []

    def __init__(self, model, k):
        self.k = k

    def verify(self, grid_tokens, grid_active):
        type(self).widths_seen.append(grid_tokens.shape[-1] - 1)
        return grid_tokens.clone().apply_(_next)

    def commit(self, kept):
        pass


def _stub_generator(monkeypatch, users):
    from models.demos.qwen38_flash_next.tt import generator as gen_module
    from models.demos.qwen38_flash_next.tt.generator import Qwen38FlashNextGenerator

    monkeypatch.setattr(gen_module, "OnePassVerifier", _OracleVerifier)
    g = Qwen38FlashNextGenerator.__new__(Qwen38FlashNextGenerator)
    g.model = SimpleNamespace(
        rows=1, cols=users, settle_gdn_slots=lambda: None, context_room=lambda: torch.full((1, users), 1 << 20)
    )
    g.eos_token_ids, g.trace, g.slots = (), False, list(range(users))
    g.last_prefill_path = "slots"

    def prefill_forward(prompts):
        logits = torch.zeros(len(prompts), VOCAB)
        for i, p in enumerate(prompts):
            logits[i, _next(p[-1])] = 1.0
        return logits

    g.prefill_forward = prefill_forward
    return g


def _plain(prompt, n):
    out, t = [], prompt[-1]
    for _ in range(n):
        t = _next(t)
        out.append(t)
    return out


@pytest.mark.parametrize("policy_kind", ["cost", "k_by_live"])
def test_generation_with_a_step_policy_equals_plain_greedy(monkeypatch, policy_kind):
    users, new = 4, 30
    g = _stub_generator(monkeypatch, users)
    # Prompts that hold the model's own cycle, so prompt lookup drafts hit often.
    prompts = [[s] + _plain([s], 40) for s in (2, 5, 7, 11)]
    if policy_kind == "cost":
        policy = SpecPolicy([1, 2, 4], cost=StepCost(), hold_steps=1)
    else:
        policy = KByLive("1-2:4,3-4:2")
    _OracleVerifier.widths_seen = []
    gen = g.generate_speculative(prompts, new, drafter="lookup", policy=policy)
    for i, p in enumerate(prompts):
        assert gen.tokens[i].tolist() == _plain(p, new)
    assert set(_OracleVerifier.widths_seen) <= set(policy.widths)
    stats = g.last_spec_stats
    assert stats["policy"]["steps_per_width"]
    assert 0.0 <= stats["acceptance_mean"] <= 1.0


def test_generation_without_a_policy_keeps_its_fixed_k(monkeypatch):
    g = _stub_generator(monkeypatch, 2)
    prompts = [[3] + _plain([3], 20), [4] + _plain([4], 20)]
    _OracleVerifier.widths_seen = []
    gen = g.generate_speculative(prompts, 12, 3, drafter="lookup")
    assert gen.tokens[0].tolist() == _plain(prompts[0], 12)
    assert set(_OracleVerifier.widths_seen) == {3} or all(w <= 3 for w in _OracleVerifier.widths_seen)
    assert "policy" not in g.last_spec_stats


class _CyclingPolicy:
    """Switches width every step (1, 3, 2, 1, ...): the loop must give the same tokens at any sequence of widths."""

    widths = [1, 2, 3]
    max_width = 3

    def start(self, n_users):
        self.i, self.updates = 0, 0

    def choose(self, live, limits=None):
        self.i += 1
        return (1, 3, 2)[(self.i - 1) % 3]

    def update(self, offered, accepted, active=None):
        self.updates += 1

    def summary(self):
        return {"steps_per_width": {"cycled": self.i}}


def test_generation_that_switches_width_every_step_equals_plain_greedy(monkeypatch):
    users, new = 3, 25
    g = _stub_generator(monkeypatch, users)
    prompts = [[s] + _plain([s], 30) for s in (1, 6, 9)]
    policy = _CyclingPolicy()
    _OracleVerifier.widths_seen = []
    gen = g.generate_speculative(prompts, new, drafter="lookup", policy=policy)
    for i, p in enumerate(prompts):
        assert gen.tokens[i].tolist() == _plain(p, new)
    assert set(_OracleVerifier.widths_seen) == {1, 2, 3}
    assert policy.updates == gen.decode_steps
