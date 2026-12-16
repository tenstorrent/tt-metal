# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Which frames a stream's prompts encode and which store slots they take; host only."""

import ttnn
from models.experimental.alpamayo2_edge.tt.frame_store import FrameSlots, StoreShape, store_shape

# Two cameras, three frames each, oldest first; a tick adds one frame per camera.
FRAMES_PER_CAMERA = 3
FRAME_TOKENS = [91] * 3 + [180] * 3


def _keys(tick: int) -> list[tuple[int, int]]:
    return [(camera, tick + i) for camera in range(2) for i in range(FRAMES_PER_CAMERA)]


def _prefill(slots: FrameSlots, tick: int):
    """What a prefill of ``tick`` does to the slots."""
    plan = slots.plan(_keys(tick), FRAME_TOKENS)
    slots.prepare(plan)
    slots.record(plan)
    return plan


def test_first_prompt_encodes_every_frame():
    plan = FrameSlots().plan(_keys(0), FRAME_TOKENS)
    assert plan.new_frames == tuple(range(6))
    assert sorted(plan.frame_slots) == list(range(6))


def test_tick_encodes_each_cameras_newest_frame_into_a_dropped_frames_slot():
    slots = FrameSlots()
    first = _prefill(slots, 0)
    plan = slots.plan(_keys(1), FRAME_TOKENS)
    assert plan.new_frames == (2, 5)
    # The kept frames stay where they were; the new ones take the slots of the frames no longer listed.
    assert plan.frame_slots[0:2] == first.frame_slots[1:3] and plan.frame_slots[3:5] == first.frame_slots[4:6]
    assert {plan.frame_slots[2], plan.frame_slots[5]} == {first.frame_slots[0], first.frame_slots[3]}
    assert plan.first_row(2) == plan.frame_slots[2] * plan.shape.slot_rows


def test_plan_changes_nothing():
    slots = FrameSlots()
    _prefill(slots, 0)
    held = dict(slots.slot_keys)
    slots.plan(_keys(1), FRAME_TOKENS)
    assert slots.slot_keys == held
    assert slots.plan(_keys(1), FRAME_TOKENS).new_frames == (2, 5)


def test_a_skipped_tick_encodes_the_frames_it_missed():
    slots = FrameSlots()
    _prefill(slots, 0)
    assert slots.plan(_keys(2), FRAME_TOKENS).new_frames == (1, 2, 4, 5)


def test_a_prefill_that_never_runs_forgets_the_slots_it_would_write():
    slots = FrameSlots()
    _prefill(slots, 0)
    slots.prepare(slots.plan(_keys(1), FRAME_TOKENS))
    # The slots of frames (0, 0) and (1, 0) may hold the new frames' tokens now; (0, 0) is encoded again.
    assert slots.plan(_keys(0), FRAME_TOKENS).new_frames == (0, 3)


def test_a_stale_plan_is_rejected(expect_error):
    slots = FrameSlots()
    stale = slots.plan(_keys(1), FRAME_TOKENS)
    _prefill(slots, 0)
    with expect_error(ValueError, "predates"):
        slots.prepare(stale)


def test_another_store_shape_starts_empty():
    slots = FrameSlots()
    _prefill(slots, 0)
    assert slots.plan(_keys(0), [91] * 3 + [200] * 3).new_frames == tuple(range(6))


def test_any_hashable_key_including_none():
    plan = FrameSlots().plan([None, "front", 3], [91, 91, 91])
    assert plan.new_frames == (0, 1, 2)


def test_rejects_no_frames_repeated_and_missing_keys(expect_error):
    with expect_error(ValueError, "at least one frame"):
        FrameSlots().plan([], [])
    with expect_error(ValueError, "its own key"):
        FrameSlots().plan([(0, 0), (0, 0)], [91, 91])
    with expect_error(ValueError, "frame keys for"):
        FrameSlots().plan(_keys(0), FRAME_TOKENS[:5])


def test_store_shape_and_slot_table():
    assert store_shape(FRAME_TOKENS) == StoreShape(slots=6, slot_rows=192)
    slots = FrameSlots()
    _prefill(slots, 0)
    plan = slots.plan(_keys(1), FRAME_TOKENS)
    table = plan.host_slot_table()
    assert table.shape[-1] == 8
    assert ttnn.to_torch(table)[0, :2].tolist() == [plan.frame_slots[2], plan.frame_slots[5]]
