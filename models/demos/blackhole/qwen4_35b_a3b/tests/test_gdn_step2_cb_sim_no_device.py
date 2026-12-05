# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""CB protocol of ``gdn_step2`` (reader / writer / compute transcribed in ``gdn_step2_cb_sim``) under random RISC speeds: no deadlock, no
aliased-view corruption, balanced CBs at the end, for 1..3 items per core (3 = the busiest core at 32 lanes) and the knob combinations; and
the mutations of the protocol the simulator must catch."""

import pytest

from models.demos.blackhole.qwen4_35b_a3b.tests.gdn_step2_cb_sim import Corruption, Stuck, simulate

SEEDS = range(60)


def outcome(**kw):
    seen = set()
    for seed in (None, *SEEDS):
        try:
            seen.add(simulate(seed=seed, **kw))
        except (Stuck, Corruption) as e:
            seen.add(str(e).split(":")[0])
    return seen


@pytest.mark.parametrize("items", [1, 2, 3])
@pytest.mark.parametrize("split,out_split", [(0, 0), (4, 4), (4, 0), (0, 4)])
def test_clean_protocol_completes(items, split, out_split):
    assert outcome(items=items, split=split, out_split=out_split) == {"COMPLETE"}


@pytest.mark.parametrize("depths", [(3, 1, 1), (2, 1, 1), (3, 2, 1), (3, 1, 2), (3, 2, 2)])
def test_depth_variants_with_three_items(depths):
    assert outcome(items=3, depth_in=depths[0], depth_s1=depths[1], depth_s2=depths[2]) == {"COMPLETE"}


def test_depth_in_floor():
    """The writer RISC prefetches S0 of all items first: depth >= items - 1 (items 3: 2 works, 1 deadlocks); the tail reads need items."""
    assert outcome(items=3, depth_in=1) == {"DEADLOCK"}
    assert outcome(items=2, depth_in=1) == {"COMPLETE"}
    assert outcome(items=3, depth_in=2, split=4) == {"UNDERSIZE"}


@pytest.mark.parametrize(
    "mutant,expected",
    [
        ("s1c_no_push", {"DEADLOCK"}),  # the exact-copy view of S1 is never made visible: the compute waits forever
        ("state_pop_early", {"CORRUPTION"}),  # S0's copy view popped before update_state reads it
    ],
)
def test_mutants_are_caught(mutant, expected):
    assert outcome(items=3, split=4, out_split=4, mutant=mutant) == expected


def test_missing_outs_reserve_is_a_race_the_random_schedules_find():
    """The compute's reserve of the writers' view is what keeps the packer off S1 pages the writer still sends: without it the
    corruption needs a slow writer, so only some schedules show it (and a device would hang or corrupt only sometimes).
    """
    assert "CORRUPTION" in outcome(items=3, mutant="no_outs_reserve")


def test_reader_tail_order_is_a_performance_choice_only():
    assert outcome(items=3, split=4, out_split=4, mutant="tails_first") == {"COMPLETE"}
