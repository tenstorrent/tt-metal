# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Chained MTP drafts on device (plan S5, tt/mtp.py MtpChain, Qwen38FlashNextModel.mtp_chain_drafts) on the host: the
chaining logic and the per-user draft limits, without a device.

- the depth plan: which users run each depth (their limits), which source row each user's input residual comes from
  (row a of the verify pass at depth 2, the previous depth's residual after; the first draft's after a prefill) and
  the one-hot select that picks it;
- run_chain: depth d's input tokens are depth d - 1's drafts, a user past its limit is not run, the chain stops when
  nobody runs a depth;
- mtp_chain_drafts on a stand-in model: depth d at each user's position + d - 2, the select switched to the chain
  residual from depth 3, the head's block sum saved before and put back after the chain (also when a depth fails).
The device drafts against the CPU chain (tests/mtp_reference.chained_draft_logits): tests/test_galaxy_mtp.py, not run.
"""

from types import SimpleNamespace

import pytest
import torch

from models.demos.qwen38_flash_next.tt.model import Qwen38FlashNextModel
from models.demos.qwen38_flash_next.tt.mtp import (
    chain_activity,
    chain_depths,
    chain_select_host,
    chain_source_rows,
    run_chain,
)

ROWS, COLS = 2, 4  # mesh rows, users per mesh row (the Galaxy: 8 x 4)


def test_depths_and_activity_follow_each_users_limit():
    active = torch.tensor([[True, True, True, False], [True, True, True, True]])
    limits = torch.tensor([[4, 1, 2, 4], [3, 0, 4, 2]])
    takes = chain_activity(active, limits, k=4)
    assert list(chain_depths(4)) == [2, 3, 4] and tuple(takes.shape) == (3, ROWS, COLS)
    for i, d in enumerate(chain_depths(4)):
        assert torch.equal(takes[i], active & (limits >= d)), f"depth {d}"
    assert chain_activity(active, limits, k=1).numel() == 0  # k = 1: no chain


@pytest.mark.parametrize("from_verify", [True, False])
def test_select_picks_each_users_source_row(from_verify):
    k = 3
    kept = torch.tensor([[1, 4, 2, 3], [3, 1, 4, 2]])
    source = chain_source_rows(kept, COLS, k, from_verify)
    select = chain_select_host(source, COLS, k)
    assert tuple(select.shape) == (ROWS, COLS, 1, 1, COLS, (k + 2) * COLS)
    g = torch.Generator().manual_seed(1)
    verify_rows = torch.randn(ROWS, (k + 1) * COLS, 8, generator=g)  # token-major: row t * COLS + c
    residual = torch.randn(ROWS, COLS, 8, generator=g)
    for r in range(ROWS):
        picked = select[r, 0, 0, 0] @ torch.cat([verify_rows[r], residual[r]])
        for c in range(COLS):
            want = verify_rows[r, (kept[r, c] - 1) * COLS + c] if from_verify else residual[r, c]
            assert torch.equal(picked[c], want), f"mesh row {r}, user {c}"
        for chip in range(COLS):  # every chip of the mesh row holds the row's select
            assert torch.equal(select[r, chip], select[r, 0])


def test_source_rows_refuse_a_kept_count_outside_the_pass(expect_error):
    with expect_error(AssertionError, "outside"):
        chain_source_rows(torch.tensor([[0, 1, 1, 1]]), COLS, 3, from_verify=True)


def test_run_chain_feeds_each_depth_the_previous_drafts_and_respects_limits():
    k = 4
    first = torch.arange(ROWS * COLS).reshape(ROWS, COLS) + 100
    active = torch.ones(ROWS, COLS, dtype=torch.bool)
    active[1, 3] = False
    limits = torch.tensor([[4, 1, 2, 3], [4, 4, 0, 4]])
    calls = []

    def depth_step(d, tokens, takes):
        calls.append((d, tokens.clone(), takes.clone()))
        return tokens * 10 + d  # a draft that names its input and depth

    drafts = run_chain(first, active, limits, k, depth_step)
    assert tuple(drafts.shape) == (ROWS, COLS, k)
    assert [d for d, _, _ in calls] == [2, 3, 4]
    assert torch.equal(calls[0][1], first)  # depth 2 takes draft 1
    for d, tokens, takes in calls[1:]:
        assert torch.equal(tokens, drafts[..., d - 2])  # depth d takes depth d - 1's drafts
    for r in range(ROWS):
        for c in range(COLS):
            depth = min(k, int(limits[r, c])) if active[r, c] else 1  # the deepest draft the user ran
            want = [int(first[r, c])]
            for d in range(2, depth + 1):
                want.append(want[-1] * 10 + d)
            got = drafts[r, c].tolist()
            assert got[: len(want)] == want, f"user ({r}, {c})"
            assert got[len(want) :] == [want[-1]] * (k - len(want))  # past the limit: never taken, repeated


def test_run_chain_stops_when_nobody_runs_a_depth():
    calls = []
    limits = torch.full((ROWS, COLS), 2)
    run_chain(
        torch.zeros(ROWS, COLS, dtype=torch.long),
        torch.ones(ROWS, COLS, dtype=torch.bool),
        limits,
        4,
        lambda d, tokens, takes: calls.append(d) or tokens,
    )
    assert calls == [2]


# --------------------------------------------------------------------------- mtp_chain_drafts on a stand-in model
class _Chain:
    def __init__(self, log):
        self.log = log

    def write_select(self, source):
        self.log.append(("select", source.clone()))

    def save_block_sum(self):
        self.log.append(("save",))

    def restore_block_sum(self):
        self.log.append(("restore",))


def _model(k, position, log):
    return SimpleNamespace(
        cols=COLS,
        mtp_chains={k: _Chain(log)},
        slots=SimpleNamespace(position=position.clone()),
        _chain_depth_eager=None,
    )


@pytest.mark.parametrize("from_verify", [True, False])
def test_chain_drafts_positions_selects_and_block_sum(from_verify):
    k, log = 3, []
    position = torch.tensor([[10, 20, 30, 40], [50, 60, 70, 80]])
    model = _model(k, position, log)
    kept = torch.tensor([[1, 2, 3, 4], [4, 3, 2, 1]])
    active = torch.ones(ROWS, COLS, dtype=torch.bool)
    active[0, 1] = False  # not a user of this step: any kept count
    kept[0, 1] = 0
    limits = torch.full((ROWS, COLS), k)
    depths = []

    def runner(chain, tokens, takes, positions):
        depths.append(len(depths) + 2)
        d = depths[-1]
        log.append(("depth", d))
        assert torch.equal(positions[takes], (position + d - 2)[takes]), f"depth {d}: positions"
        return tokens + 1

    first = torch.zeros(ROWS, COLS, dtype=torch.long)
    drafts = Qwen38FlashNextModel.mtp_chain_drafts(model, first, kept, active, limits, k, from_verify, runner)
    assert drafts[active].tolist() == [[0, 1, 2]] * int(active.sum())
    names = [e[0] for e in log]
    if from_verify:  # depth 2 from the verify rows, then the chain residual
        assert names == ["select", "save", "depth", "select", "depth", "restore"]
        assert torch.equal(log[0][1], chain_source_rows(torch.where(active, kept, 1), COLS, k, True))
        assert torch.equal(log[3][1], chain_source_rows(kept, COLS, k, False))
    else:  # after a first draft: the chain residual from depth 2 on
        assert names == ["select", "save", "depth", "depth", "restore"]
        assert torch.equal(log[0][1], chain_source_rows(kept, COLS, k, False))


def test_chain_puts_the_block_sum_back_when_a_depth_fails(expect_error):
    k, log = 3, []
    model = _model(k, torch.zeros(ROWS, COLS, dtype=torch.long), log)

    def runner(*_):
        raise RuntimeError("device")

    ones = torch.ones(ROWS, COLS, dtype=torch.long)
    with expect_error(RuntimeError, "device"):
        Qwen38FlashNextModel.mtp_chain_drafts(
            model, ones, ones, ones.bool(), torch.full((ROWS, COLS), k), k, True, runner
        )
    assert [e[0] for e in log][-1] == "restore"


# --------------------------------------------------------------------------- generate_speculative with MTP chains
VOCAB = 97


def _next(token):
    """The stand-in target's greedy next token."""
    return (token * 7 + 3) % VOCAB


class _FakeVerifier:
    """OnePassVerifier's interface: greedy picks of a deterministic target, MTP drafts that guess right unless
    wrong_depth names a depth the chain gets wrong."""

    def __init__(self, model, k, wrong_depth=None):
        self.model, self.k, self.wrong_depth = model, k, wrong_depth
        self.drafts = None
        self.chain_calls = []

    def verify(self, tokens, active):
        picks = _next(tokens)
        self.drafts = _next(picks)  # the head's draft after pick j: right
        return picks

    def commit(self, kept):
        pass

    def chain_drafts(self, first, kept, active, limits, from_verify=True, depth=None):
        self.chain_calls.append((from_verify, limits.clone(), active.clone()))
        self.depths = getattr(self, "depths", []) + [self.k if depth is None else depth]

        def depth_step(d, tokens, takes):
            out = _next(tokens)
            return (out + 1) % VOCAB if d == self.wrong_depth else out

        return run_chain(first, active, limits, self.k if depth is None else depth, depth_step)


def _generator(monkeypatch, k, wrong_depth=None):
    from models.demos.qwen38_flash_next.tt import generator as gen_module

    verifiers = []

    def make_verifier(model, k):
        verifiers.append(_FakeVerifier(model, k, wrong_depth))
        return verifiers[-1]

    monkeypatch.setattr(gen_module, "OnePassVerifier", make_verifier)
    model = SimpleNamespace(
        rows=ROWS,
        cols=COLS,
        vocab=VOCAB,  # the generator's host sampler (TokenSampler) takes it
        slots=SimpleNamespace(),
        mtp=object(),
        mtp_first_draft=lambda first, live: _next(first),
        settle_gdn_slots=lambda: None,
    )
    gen = gen_module.Qwen38FlashNextGenerator(model)

    def prefill_forward(prompts):
        gen.slots = gen_module.user_slots(len(prompts), ROWS, COLS)
        gen.last_prefill_path = "slots"
        last = torch.tensor([int(p[-1]) for p in prompts])
        return torch.nn.functional.one_hot(_next(last), VOCAB).float()

    gen.prefill_forward = prefill_forward
    return gen, verifiers


def _greedy(prompt, n):
    out, t = [], int(prompt[-1])
    for _ in range(n):
        t = _next(t)
        out.append(t)
    return out


@pytest.mark.parametrize("k, wrong_depth", [(1, None), (3, None), (4, 3), (3, 2)])
def test_generate_speculative_with_chained_mtp_drafts_is_greedy(monkeypatch, k, wrong_depth):
    """The tokens equal plain greedy decoding with any chain (right or wrong at a depth); a right chain takes
    ceil((n - 1) / (k + 1)) verify steps; every chain after the first draft runs from the verify rows, with each user's
    tokens left - 1 as its limit and only the users still generating."""
    gen, verifiers = _generator(monkeypatch, k, wrong_depth)
    prompts = [torch.tensor([5 + u, 9 + u]) for u in range(5)]
    n = 12
    result = gen.generate_speculative(prompts, n, k, stop_at_eos=False, drafter="mtp")
    for u, p in enumerate(prompts):
        assert result.tokens[u].tolist() == _greedy(p, n), f"user {u}"
    (verifier,) = verifiers
    if wrong_depth is None:
        assert result.decode_steps == -(-(n - 1) // (k + 1))
    if k == 1:
        assert not verifier.chain_calls
        return
    assert verifier.chain_calls[0][0] is False and all(c[0] for c in verifier.chain_calls[1:])
    for _, limits, active in verifier.chain_calls:
        assert bool((limits[active] <= n - 2).all())  # tokens left - 1, after at least the first token


class _CyclingPolicy:
    """A step policy that changes width every step (2, 4, 3, ...)."""

    widths = [2, 3, 4]
    max_width = 4

    def start(self, n_users):
        self.i = 0

    def choose(self, live, limits=None):
        self.i += 1
        return (2, 4, 3)[(self.i - 1) % 3]

    def update(self, offered, accepted, active=None):
        pass

    def summary(self):
        return {}


@pytest.mark.parametrize("wrong_depth", [None, 2])
def test_mtp_drafts_with_a_changing_step_width_are_greedy_and_chain_from_the_last_step(monkeypatch, wrong_depth):
    """With a step policy, each step's drafts come from the chain of the verifier that ran the previous step (its rows
    are the chain's source), as deep as the next step's width; the tokens still equal plain greedy decoding."""
    gen, verifiers = _generator(monkeypatch, 4, wrong_depth)
    prompts = [torch.tensor([5 + u, 9 + u]) for u in range(5)]
    n = 20
    result = gen.generate_speculative(prompts, n, stop_at_eos=False, drafter="mtp", policy=_CyclingPolicy())
    for u, p in enumerate(prompts):
        assert result.tokens[u].tolist() == _greedy(p, n), f"user {u}"
    by_k = {v.k: v for v in verifiers}
    assert sorted(by_k) == [2, 3, 4]
    # Step i runs at width w_i; the drafts for step i + 1 come from w_i's chain with depth w_{i + 1}.
    widths = [(2, 4, 3)[i % 3] for i in range(result.decode_steps)]
    for i, (w, w_next) in enumerate(zip(widths, widths[1:])):
        assert w_next in getattr(by_k[w], "depths", []), f"step {i}: no depth-{w_next} chain on the width-{w} verifier"
