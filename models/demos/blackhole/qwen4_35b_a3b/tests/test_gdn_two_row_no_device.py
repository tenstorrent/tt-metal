# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""WP1 (no device): the serial 2-row GDN step protocol (double-slot state + ``sel``, canonical ring + fix-up) against the
1-row oracle that processes only the committed tokens, over accept / reject sequences including consecutive rejects,
plus mutation checks: every injected protocol bug must be caught."""

import pytest
import torch

from models.demos.blackhole.qwen4_35b_a3b.tests import gdn_harness as H
from models.demos.blackhole.qwen4_35b_a3b.tests.gdn_two_row_model import MUTANTS, TwoRowShard, run_scenario

ROWS = 4
# lane u of step t: accept pattern with all-accept, all-reject, mixed, and runs of consecutive rejects / accepts per lane
ACCEPTS = [
    [True, True, True, True],
    [False, False, False, False],
    [True, False, True, False],
    [False, False, True, True],
    [False, True, False, True],
    [True, True, False, False],
    [False, False, False, True],
]
PCC_STATE = 0.99999
PCC_OUT = 0.9999


@pytest.fixture(scope="module")
def weights():
    return H.make_layer(7)


def _caught(report) -> bool:
    return any(
        r["gated_a"] < PCC_OUT or r["gated_b"] < PCC_OUT or min(r["state"]) < PCC_STATE or not r["ring_equal"]
        for r in report
    )


def test_protocol_matches_one_row_oracle(weights):
    report = run_scenario(weights, ROWS, ACCEPTS)
    for r in report:
        assert r["gated_a"] >= PCC_OUT, r
        assert r["gated_b"] >= PCC_OUT, r
        assert min(r["state"]) >= PCC_STATE, r
        assert r["ring_equal"], r


def test_all_reject_and_all_accept_streaks(weights):
    for pattern in ([[False] * ROWS] * 5, [[True] * ROWS] * 5):
        report = run_scenario(weights, ROWS, pattern, seed=9)
        assert not _caught(report), pattern


@pytest.mark.parametrize("mutant", MUTANTS)
def test_mutants_are_caught(weights, mutant):
    report = run_scenario(weights, ROWS, ACCEPTS, mutant=mutant)
    assert _caught(report), f"mutant {mutant} passed the oracle comparison"


def test_s0_only_comes_from_slot_sel(weights):
    """Poison the slot a lane does not select with NaN before every step: nothing may read it."""

    dev = TwoRowShard(weights, 0, ROWS)
    xa, xb = H.step_inputs(5, len(ACCEPTS), users=ROWS), H.step_inputs(105, len(ACCEPTS), users=ROWS)
    lanes = torch.arange(ROWS)
    for t, accept in enumerate(ACCEPTS):
        dev.slots[1 - dev.sel, lanes] = float("nan")
        gated_a, gated_b = dev.step(H.shard_rows(weights, 0, xa[t]), H.shard_rows(weights, 0, xb[t]))
        assert torch.isfinite(gated_a.float()).all() and torch.isfinite(gated_b.float()).all()
        dev.commit(torch.tensor(accept))
        assert torch.isfinite(dev.committed_state()).all(), f"step {t}: committed state not finite"


def test_both_slots_written_and_distinct(weights):
    dev = TwoRowShard(weights, 0, ROWS)
    x = H.step_inputs(5, 1, users=ROWS)[0]
    y = H.step_inputs(6, 1, users=ROWS)[0]
    dev.step(H.shard_rows(weights, 0, x), H.shard_rows(weights, 0, y))
    assert not torch.equal(dev.slots[0], dev.slots[1])
    assert dev.slots[0].abs().max() > 0 and dev.slots[1].abs().max() > 0
