# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The record order, ownership and credits used by the GLM-5.4 visit runner."""

import pytest

from models.demos.common.prefill.runners.stage_layout import BoundaryPair, StageLayout
from models.demos.common.prefill.runners.visit_plan import configured_plan


def plan(stages, depth=2):
    return configured_plan(
        {"PREFILL_VISIT_PLAN": f"glm54_pp{stages}", "PREFILL_INFLIGHT_DEPTH": str(depth)}, "glm_5_4", stages
    )


@pytest.mark.parametrize("stages,counts", [(2, [40, 38]), (8, [13, 13, 7, 7, 7, 7, 12, 12])])
def test_owner_and_completions(stages, counts):
    p = plan(stages)
    assert [p.rank_slice(i).num_layers for i in range(stages)] == counts
    assert sorted(ack for i in range(stages) for ack in p.ack_ids(i)) == [*range(78), *range(104, 132)]
    for i in range(stages):
        ids = p.ack_ids(i)
        assert all(x - 78 in ids for x in ids if x >= 104)
    assert [pos for v in p.visits for pos in range(v.start, v.stop)] == list(range(106))


def test_gate_and_top_k_carries():
    pp2 = plan(2)
    assert [v.stage for v in pp2.visits] == [0, 1, 0, 1]
    assert [(v.seed, v.gate_input) for v in pp2.visits] == [(None, False), (38, True), (None, False), (None, False)]
    pp8 = plan(8)
    assert [v.stage for v in pp8.visits] == [0, 1, 2, 3, 4, 5, 4, 3, 2, 3, 4, 5, 6, 7]
    assert [v.stage for v in pp8.visits if v.transit] == [4, 3]
    assert [v.seed for v in pp8.visits if v.seed is not None] == [10, 30, 38, 46]
    assert [v.stage for v in pp8.visits if v.gate_input] == [3, 4, 5]


def test_unrolled_handoff_unchanged():
    p = configured_plan({"PREFILL_VISIT_PLAN": "glm54_u4"}, "glm_5_4", 4)
    assert [v.stop for v in p.visits] == [26, 54, 82, 106]
    assert [v.stage for v in p.visits if v.handoff] == [2]
    for v in p.visits:
        assert p.rank_slice(v.stage) == p.schedule.rank_slice(v.start, v.stop - v.start)


@pytest.mark.parametrize("stages", [2, 8])
@pytest.mark.parametrize("depth", [1, 2, 4])
def test_one_credit_and_partial_drain(stages, depth):
    p = plan(stages, depth)
    # Single warm-up completes before further submissions. Reuse the very same buffers.
    links = dict.fromkeys(p.links)
    for count in [1, depth, *range(1, depth)]:
        ready = {(0, i) for i in range(count)}
        closed = []
        for operations in p.rounds(count):
            assert len({p.visits[i].stage for i, _ in operations}) == len(operations)
            receiving = set()
            for i, slot in operations:
                ready.remove((i, slot))
                if i + 1 == len(p.visits):
                    closed.append(slot)
                    continue
                dst = p.visits[i + 1].stage
                assert dst not in receiving
                receiving.add(dst)
                link = p.visits[i].stage, dst
                assert links[link] is None
                links[link] = (i + 1, slot)
            # Delay all drains until every direct write has landed, then drain in reverse.
            for link, packet in reversed(links.items()):
                if packet is not None:
                    assert packet not in ready
                    ready.add(packet)
                    links[link] = None
        assert not ready and closed == list(range(count))


def test_reverse_seam():
    layout = StageLayout((1, 2, 1))
    assert layout.boundary_pairs(2, 4, receiver_stage=1) == [BoundaryPair(3, 1, (0, 2)), BoundaryPair(3, 2, (2, 4))]
    assert layout.boundary_pairs(1, 4, receiver_stage=0) == [BoundaryPair(1, 0, (0, 2)), BoundaryPair(2, 0, (2, 4))]


@pytest.mark.parametrize(
    "override",
    [
        {"PREFILL_INFLIGHT_DEPTH": "0"},
        {"PREFILL_INFLIGHT_DEPTH": "5"},
        {"PREFILL_PP_LAYER_COUNTS": "40,38"},
        {"PREFILL_PP_LAYER_OFFSET": "1"},
        {"PREFILL_VISIT_PLAN": "glm54_pp8"},
        {"PREFILL_NUM_LAYERS": "78"},
    ],
)
def test_reject_ambiguous_config(override, expect_error):
    with expect_error(ValueError):
        configured_plan({"PREFILL_VISIT_PLAN": "glm54_pp2", **override}, "glm_5_4", 2)
