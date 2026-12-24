# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Host-only: the pipeline positions of a looped model (pass_schedule.py) and the layer-ack layout over them
(layer_completion_layout.py), on a small looped schedule built by hand, no model adapter.

SCHEDULE is 5 layers whose layers 1-2 run twice: 7 positions,

    position  0      1      2      3      4      5      6
    (layer,k) (0,0)  (1,1)  (2,1)  (1,2)  (2,2)  (3,0)  (4,0)

so loop pass 1 is positions [1, 3), pass 2 is [3, 5), and every pass acks its position.
"""

import pytest

from models.demos.common.prefill.runners.layer_completion_layout import layer_completion_layout
from models.demos.common.prefill.runners.pass_schedule import PassSchedule, RankSlice, builds_kv_chunk_table

SCHEDULE = PassSchedule(passes=((0, 0), (1, 1), (2, 1), (1, 2), (2, 2), (3, 0), (4, 0)), num_layers=5)
# Four ranks: prelude, loop pass 1, loop pass 2, coda (the GLM-5.4 placement in small).
SPLIT = [(0, 1), (1, 2), (3, 2), (5, 2)]


def test_a_schedule_runs_every_layer(expect_error):
    with expect_error(ValueError, "must run each of the 3 layers"):
        PassSchedule(passes=((0, 0), (2, 0)), num_layers=3)


def test_rank_starts_exclude_the_inside_of_a_loop_pass():
    assert len(SCHEDULE) == 7
    assert SCHEDULE.valid_starts() == {0, 1, 3, 5, 6}


@pytest.mark.parametrize(
    "first, count, expected",
    [
        (0, 1, RankSlice(0, 1, ())),
        (1, 2, RankSlice(1, 2, (1,))),
        (3, 2, RankSlice(1, 2, (2,))),
        (5, 2, RankSlice(3, 2, ())),
        (0, 3, RankSlice(0, 3, (1,))),  # prelude + pass 1
        (3, 4, RankSlice(1, 4, (2,))),  # pass 2 + coda
        (0, 7, RankSlice(0, 5, (1, 2))),  # the whole model on one rank
    ],
    ids=["prelude", "pass1", "pass2", "coda", "prelude-pass1", "pass2-coda", "whole"],
)
def test_rank_slice_holds_whole_loop_passes(first, count, expected):
    assert SCHEDULE.rank_slice(first, count) == expected


@pytest.mark.parametrize(
    "first, count, match",
    [
        (2, 2, "a rank holds whole loop passes"),  # starts inside pass 1
        (0, 2, "a rank holds whole loop passes"),  # ends inside pass 1
        (1, 3, "a rank holds whole loop passes"),  # pass 1 into pass 2
        (5, 3, "outside the 7-pass schedule"),
    ],
    ids=["start-in-pass1", "end-in-pass1", "pass1-into-pass2", "past-the-end"],
)
def test_rank_slice_rejects_a_cut_loop_pass(first, count, match, expect_error):
    with expect_error(ValueError, match):
        SCHEDULE.rank_slice(first, count)


def test_loop_export_requires_supported_placement(expect_error):
    assert builds_kv_chunk_table(SCHEDULE, migration_requested=True, model_name="glm_5_4", num_ranks=1)
    with expect_error(RuntimeError, "single-rank"):
        builds_kv_chunk_table(SCHEDULE, migration_requested=True, model_name="glm_5_4", num_ranks=4)
    assert builds_kv_chunk_table(None, migration_requested=True, model_name="plain")
    assert builds_kv_chunk_table(None, migration_requested=False, model_name="plain")
    assert not builds_kv_chunk_table(SCHEDULE, migration_requested=False, model_name="looped")
    with expect_error(RuntimeError, "looped: KV migration of a looped model requires"):
        builds_kv_chunk_table(SCHEDULE, migration_requested=True, model_name="looped")


@pytest.mark.parametrize("mtp_levels", [0, 1], ids=["trunk", "mtp1"])
def test_looped_layer_completion_layout_per_rank(mtp_levels):
    """Every position acks once per chunk, under its ack id, ranks in position order; the last rank's extra rows
    (MTP) take ids from the end of the schedule."""
    layouts = [layer_completion_layout(SPLIT, r, extra_layers=mtp_levels, pass_schedule=SCHEDULE) for r in range(4)]
    assert {lay.completions_per_chunk for lay in layouts} == {7 + mtp_levels}
    assert [lay.rank_first_record for lay in layouts] == [0, 1, 3, 5]
    assert [lay.rank_record_count for lay in layouts] == [1, 2, 2, 2 + mtp_levels]
    assert all(not lay.rank_layer_ids for lay in layouts)  # dense, from rank_first_record


def test_single_stage_extra_rows_follow_every_pass():
    layout = layer_completion_layout([(0, 7)], 0, extra_layers=2, pass_schedule=SCHEDULE)
    assert layout.rank_first_record == 0 and layout.rank_record_count == 9
    assert not layout.rank_layer_ids


def test_mtp_after_a_shortened_trunk(monkeypatch):
    """Run six of seven positions. Two extra records at IDs 7 and 8 need a bound of nine."""
    from models.demos.common.prefill.runners import prefill_producer as producer
    from models.demos.common.prefill.runners.layer_completion_ring_reader import ChunkCoverage, Completion

    monkeypatch.setattr(producer, "PASS_SCHEDULE", SCHEDULE)
    monkeypatch.setattr(producer, "NUM_LAYERS", 6)
    monkeypatch.setattr(producer, "NUM_ACK_LAYERS", 6)
    monkeypatch.setattr(producer, "MTP_DECODE_LEVELS", 2)
    layout = layer_completion_layout([(0, 6)], 0, extra_layers=2, pass_schedule=SCHEDULE)
    assert layout.rank_layer_ids == [0, 1, 2, 3, 4, 5, 7, 8]
    count = producer._completion_layers_per_chunk(None)
    bound = producer._completion_layer_bound(count)
    assert count == layout.completions_per_chunk == 8 and bound == 9
    coverage = ChunkCoverage((0, 0, 32))
    for position in layout.rank_layer_ids:
        coverage.add_span(Completion(0, 0, 32, position, position + 1, 0), bound)
    assert coverage.is_complete(count)


def test_shortened_final_rank_keeps_global_ids():
    # The first three ranks cover positions 0–4. Skip the last coda position (6).
    split = [*SPLIT[:-1], (5, 1)]
    last = layer_completion_layout(split, 3, extra_layers=2, pass_schedule=SCHEDULE)
    assert (last.rank_first_record, last.rank_record_count) == (5, 3)
    assert last.rank_layer_ids == [5, 7, 8]
    assert last.completions_per_chunk == 8


def test_a_looped_layout_acks_every_position(expect_error):
    with expect_error(AssertionError, "a looped model acks every pass position"):
        layer_completion_layout(SPLIT, 0, kv_slot_layer_ids=[0, 1], pass_schedule=SCHEDULE)


@pytest.mark.parametrize("passes,extra,count", [(106, 0, 106), (106, 1, 107), (106, 4, 110), (105, 4, 109)])
def test_glm54_sc1_completion_ids(passes, extra, count):
    from models.demos.deepseek_v3_d_p.reference.glm_5_4.schedule import pass_schedule
    from models.demos.deepseek_v3_d_p.reference.glm_5_4_config import glm_5_4_hf_config

    layout = layer_completion_layout(
        [(0, passes)], 0, extra_layers=extra, pass_schedule=pass_schedule(glm_5_4_hf_config())
    )
    ids = layout.rank_layer_ids or list(range(count))
    assert layout.rank_record_count == layout.completions_per_chunk == count
    assert ids == list(range(passes)) + list(range(106, 106 + extra))
