# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Host tests for the integer distribution the draw samples from, and for its distance from a softmax.

These check the specification in ``oracle.py``: that a block's weights are its peak-aligned truncated masses,
that the coin picks a token in proportion to them, what finite coin resolution costs the tail, and how far the
integer distribution sits from an ideal softmax. That the kernels implement this specification is checked on
hardware by ``PolicyHead.__call__(check=True)``, which compares a device draw against this module.
"""

import math

import numpy as np
import pytest
import torch

from grpo_lora.sampler.oracle import BLOCK, COIN_ROWS, SHARD_BLOCKS, candidate, codes, draw, weights
from grpo_lora.sampler.tables import FRACTION, HELDOUT, TRAIN, exp_table
from grpo_lora.trajectory import VOCAB

BLOCKS = VOCAB // BLOCK


def bits(logits):
    """The bfloat16 bit patterns the projection hands the draw."""
    return torch.as_tensor(logits, dtype=torch.bfloat16).view(torch.int16).numpy().astype(np.uint16)


def row(peak, tail, rest):
    """One row of logits: ``peak`` at token 0, ``tail`` over the rest of block 0, ``rest`` everywhere else."""
    logits = np.full(VOCAB, rest, np.float64)
    logits[:BLOCK] = tail
    logits[0] = peak
    return bits(logits)


def coins(block_coin, uniform=1 << 63):
    """The three coins the kernels read for one row: four per chip for the blocks, one for the finish."""
    return [[block_coin] * COIN_ROWS] * 2, uniform


def test_a_block_weight_is_its_mantissa_shifted_to_the_block_peak():
    table = exp_table(TRAIN)
    peaks, w = weights(codes(row(0.0, -14.0, -64.0), table))
    assert w.shape == (BLOCKS, BLOCK)
    # The peak token keeps a full Q1.31 mantissa, and a logit 14 nats down keeps 11 bits of it.
    assert w[0, 0] == 1 << 31 and peaks[0] == 512
    assert (w[0, 1:] == 1785).all()
    assert abs(math.log(int(w[0, 1]) / (1 << 31)) + 14.0) < 1e-3
    # Below the block peak every weight is light, never heavy: truncation only removes mass.
    exact = (1 << 31) * np.exp(np.float64(-14.0))
    assert 0 < exact - int(w[0, 1]) < 1


def test_a_token_far_below_its_block_peak_is_truncated_to_zero_mass():
    """32 binary orders, about 22.2 nats, is the whole dynamic range of a block's weights."""
    table = exp_table(TRAIN)
    _, w = weights(codes(row(0.0, -22.5, -64.0), table))
    assert w[0, 0] == 1 << 31 and (w[0, 1:] == 0).all()
    assert candidate(w[0], 0xFFFFFFFF)[0] == 0  # even the last coin cannot reach a zero weight
    _, kept = weights(codes(row(0.0, -21.0, -64.0), table))
    assert (kept[0, 1:] > 0).all()


def test_the_coin_picks_a_token_in_proportion_to_its_weight():
    """A block's draw is a cumulative scan, so each token's share of the coins is its share of the mass."""
    rng = np.random.default_rng(7)
    w = rng.integers(1, 1 << 20, BLOCK, dtype=np.uint64)
    total = int(w.sum())
    sweep = rng.integers(0, 1 << 32, 200_000, dtype=np.uint64)
    target = (total * sweep.astype(object)) >> 32
    chosen = np.searchsorted(np.cumsum(w, dtype=np.uint64), np.array(target.tolist(), np.uint64), side="right")
    assert chosen[0] == candidate(w, int(sweep[0]))[0]
    counts = np.bincount(chosen, minlength=BLOCK) / len(sweep)
    share = w.astype(np.float64) / total
    assert np.abs(counts - share).max() < 4.0 * math.sqrt(share.max() / len(sweep))


def test_a_token_lighter_than_the_coin_resolution_can_be_unreachable():
    """The block coin is 32 bits, so a token holding less than 2**-32 of its block may never be drawn."""
    w = np.full(BLOCK, 1 << 31, np.uint64)
    w[7] = 1  # one part in 2**39 of the block: far below what a 32-bit coin resolves
    total = int(w.sum())
    reachable = [c for c in range(0, 1 << 32, 1 << 12) if candidate(w, c)[0] == 7]
    assert not reachable
    assert float(w[7]) / total < 2.0**-32


@pytest.mark.parametrize("temperature", [TRAIN, HELDOUT])
def test_the_reported_score_is_the_log_of_the_integer_probability(temperature):
    table = exp_table(temperature)
    logits = row(0.0, -3.0, -64.0)
    _, w = weights(codes(logits, table))
    for coin in (0, 1 << 20, 1 << 28, 0x7FFFFFFF, 0xF0000000):
        got = draw(logits, table, *coins(coin))
        assert got is not None and got.token < BLOCK
        exact = -math.log(int(w[0, got.token]) / int(w[0].sum(dtype=np.uint64)))
        assert abs(got.exact_nll - exact) < 1e-9
        # The kernel's Q22 score comes from a truncated base-two logarithm, so it sits a few ulps under it.
        assert abs(exact - got.nll) < 1e-6


def test_the_draw_follows_the_integer_distribution_over_the_whole_vocabulary():
    """Every block is live here, so the finish coin exercises the aligned block masses, not just block zero."""
    table = exp_table(TRAIN)
    rng = np.random.default_rng(3)
    logits = bits(rng.normal(0.0, 2.0, VOCAB))
    _, w = weights(codes(logits, table))
    seen = {}
    for i in range(64):
        uniform = (int(rng.integers(0, 1 << 32)) << 32) | int(rng.integers(0, 1 << 32))
        got = draw(logits, table, *coins(int(rng.integers(0, 1 << 32)), uniform))
        assert got is not None
        block, index = divmod(got.token, BLOCK)
        assert w[block, index] == got.mass > 0
        seen[got.token] = got.exact_nll
    assert len(seen) > 32  # the draw is not collapsing onto one token
    assert max(seen.values()) < 30.0


def test_the_error_against_an_ideal_softmax_stays_inside_the_tolerance_its_mass_sets():
    """The case that fails a flat 1e-4 bound: a tail token whose integer weight is only eleven bits."""
    table = exp_table(TRAIN)
    logits = row(0.0, -14.0, -64.0)
    reference = torch.as_tensor(logits.astype(np.int16), dtype=torch.int16).view(torch.bfloat16)
    log_softmax = reference.double().log_softmax(-1)
    worst = 0.0
    for coin in (0xFFF80000, 0xFFFF0000, 0xFFFFFFFF):
        got = draw(logits, table, *coins(coin))
        assert got is not None and 0 < got.token < BLOCK and got.mass == 1785
        error = abs(got.exact_nll + float(log_softmax[got.token]))
        worst = max(worst, error)
        assert error < got.softmax_tolerance
    # The old flat bound is the one that fails here; the mass-derived one holds with room to spare.
    assert 1e-4 < worst < 1e-3


def test_a_logit_outside_the_table_refuses_the_row():
    table = exp_table(TRAIN)
    logits = row(0.0, -1.0, -64.0)
    logits[5] = bits([2.0**17])[0]
    assert draw(logits, table, *coins(1 << 31)) is None


def test_the_tail_the_draw_cannot_reach_is_the_one_the_softmax_calls_negligible():
    """What truncation drops, in the units an importance ratio cares about."""
    table = exp_table(TRAIN)
    logits = row(0.0, -24.0, -64.0)
    _, w = weights(codes(logits, table))
    assert (w[0, 1:] == 0).all()
    reference = torch.as_tensor(logits.astype(np.int16), dtype=torch.int16).view(torch.bfloat16)
    dropped = float(reference.double().log_softmax(-1)[1:BLOCK].exp().sum())
    assert dropped < 1e-8
