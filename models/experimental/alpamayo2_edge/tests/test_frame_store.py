# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Which frames a stream's prompts encode, which store slots they take and which captures a stream lists; host
only."""

import random

import ttnn
from models.experimental.alpamayo2_edge.tt.frame_store import FrameSlots, StoreShape, store_shape
from models.experimental.alpamayo2_edge.tt.model import FRAME_STORE_SLOTS
from models.experimental.alpamayo2_edge.validation.samples import (
    CAMERA_FRAME_COUNTS,
    CAMERA_FRAME_OFFSETS_US,
    CAPTURE_PERIOD_US,
    select_captures,
)

# Two cameras, each at offsets of 0, 1 and 3 ticks before its newest frame, oldest first.
OFFSETS = (-3, -1, 0)
FRAME_TOKENS = [91] * 3 + [180] * 3
# Every capture over the oldest offset, newest included, of both cameras.
SLOTS = 2 * 4


def _keys(tick: int) -> list[tuple[int, int]]:
    return [(camera, tick + offset) for camera in range(2) for offset in OFFSETS]


def _prefill(slots: FrameSlots, tick: int):
    """What a prefill of ``tick`` does to the slots."""
    plan = slots.plan(_keys(tick), FRAME_TOKENS)
    slots.prepare(plan)
    slots.record(plan)
    return plan


def test_first_prompt_encodes_every_frame():
    plan = FrameSlots(SLOTS).plan(_keys(0), FRAME_TOKENS)
    assert plan.new_frames == tuple(range(6))
    assert sorted(plan.frame_slots) == list(range(6))


def test_a_store_of_one_slot_per_frame_encodes_frames_it_listed_before():
    slots = FrameSlots(len(FRAME_TOKENS))
    _prefill(slots, 0)
    _prefill(slots, 1)
    _prefill(slots, 2)
    # Tick 3 lists tick 0's newest frames at offset 3; tick 2's frames took their slots.
    assert slots.plan(_keys(3), FRAME_TOKENS).new_frames == (0, 2, 3, 5)


def test_a_new_frame_takes_an_unused_slot_then_the_one_written_longest_ago():
    slots = FrameSlots(SLOTS)
    first = _prefill(slots, 0)
    second = slots.plan(_keys(1), FRAME_TOKENS)
    # Tick 1 lists frames 0 and -2 of each camera again and adds 1 and -2: the unused slots 6 and 7 first.
    assert second.new_frames == (0, 2, 3, 5)
    assert [second.frame_slots[f] for f in second.new_frames[:2]] == [6, 7]
    _prefill(slots, 1)
    # Tick 2 needs four slots; the store is full, so it takes those of tick 0's frames no prompt lists any more,
    # oldest first, and keeps the ones tick 2 lists.
    plan = slots.plan(_keys(2), FRAME_TOKENS)
    taken = {plan.frame_slots[f] for f in plan.new_frames}
    listed = {first.frame_slots[i] for i, key in enumerate(_keys(0)) if key in _keys(2)}
    assert len(taken) == len(plan.new_frames) and not taken & listed


def test_a_prompt_never_overwrites_a_frame_it_lists():
    slots = FrameSlots(len(FRAME_TOKENS))
    for tick in range(5):
        plan = slots.plan(_keys(tick), FRAME_TOKENS)
        kept = {plan.frame_slots[f] for f in range(6) if f not in plan.new_frames}
        assert not kept & {plan.frame_slots[f] for f in plan.new_frames}
        slots.prepare(plan)
        slots.record(plan)


def test_plan_changes_nothing():
    slots = FrameSlots(SLOTS)
    _prefill(slots, 0)
    held = dict(slots.slot_keys)
    slots.plan(_keys(1), FRAME_TOKENS)
    assert slots.slot_keys == held
    assert slots.plan(_keys(1), FRAME_TOKENS).new_frames == (0, 2, 3, 5)


def test_a_prefill_that_never_runs_forgets_the_slots_it_would_write():
    slots = FrameSlots(len(FRAME_TOKENS))
    _prefill(slots, 0)
    slots.prepare(slots.plan(_keys(1), FRAME_TOKENS))
    # Tick 1's new frames took the slots of tick 0's frames -3 and 1 of each camera, so tick 0 encodes them again.
    assert slots.plan(_keys(0), FRAME_TOKENS).new_frames == (0, 1, 3, 4)


def test_a_stale_plan_is_rejected(expect_error):
    slots = FrameSlots(SLOTS)
    stale = slots.plan(_keys(1), FRAME_TOKENS)
    _prefill(slots, 0)
    with expect_error(ValueError, "predates"):
        slots.prepare(stale)


def test_another_store_shape_starts_empty():
    slots = FrameSlots(SLOTS)
    _prefill(slots, 0)
    assert slots.plan(_keys(0), [91] * 3 + [200] * 3).new_frames == tuple(range(6))


def test_any_hashable_key_including_none():
    plan = FrameSlots(SLOTS).plan([None, "front", 3], [91, 91, 91])
    assert plan.new_frames == (0, 1, 2)


def test_rejects_no_frames_repeated_and_missing_keys(expect_error):
    with expect_error(ValueError, "at least one frame"):
        FrameSlots(SLOTS).plan([], [])
    with expect_error(ValueError, "its own key"):
        FrameSlots(SLOTS).plan([(0, 0), (0, 0)], [91, 91])
    with expect_error(ValueError, "frame keys for"):
        FrameSlots(SLOTS).plan(_keys(0), FRAME_TOKENS[:5])


def test_store_shape_and_slot_table():
    assert store_shape(FRAME_TOKENS, SLOTS) == StoreShape(slots=SLOTS, slot_rows=192)
    # Never fewer slots than a prompt's frames.
    assert store_shape(FRAME_TOKENS, 2).slots == len(FRAME_TOKENS)
    slots = FrameSlots(SLOTS)
    _prefill(slots, 0)
    plan = slots.plan(_keys(1), FRAME_TOKENS)
    table = plan.host_slot_table()
    assert table.shape[-1] == 8
    assert ttnn.to_torch(table)[0, :4].tolist() == [plan.frame_slots[f] for f in plan.new_frames]


OFFSETS_US = (-2_000_000, -1_000_000, -500_000, -100_000, 0)


def test_captures_at_the_offsets_while_the_store_holds_too_few():
    expected = [3_000_000, 4_000_000, 4_500_000, 4_900_000, 5_000_000]
    assert select_captures(5_000_000, OFFSETS_US, []) == expected
    # Captures at or past the newest one do not count.
    assert select_captures(5_000_000, OFFSETS_US, [4_000_000, 4_500_000, 4_900_000, 5_000_000]) == expected


def test_the_stored_captures_nearest_the_offsets_take_their_places():
    stored = [3_300_000, 3_900_000, 4_400_000, 4_700_000]
    assert select_captures(5_000_000, OFFSETS_US, stored) == [3_300_000, 3_900_000, 4_400_000, 4_700_000, 5_000_000]


def test_each_offset_lists_its_own_stored_capture_in_order():
    # 4.4 s is nearest both 4 s and 4.5 s; 3 s and 4.4 s are the pair nearest them.
    assert select_captures(5_000_000, (-1_000_000, -500_000, 0), [3_000_000, 4_400_000]) == [
        3_000_000,
        4_400_000,
        5_000_000,
    ]


def test_ties_take_the_earlier_capture():
    assert select_captures(5_000_000, (-1_000_000, 0), [4_100_000, 3_900_000]) == [3_900_000, 5_000_000]


def test_offsets_must_ascend_to_0(expect_error):
    for offsets in [(-1_000_000, -100_000), (-100_000, -1_000_000, 0), (-1_000_000, -1_000_000, 0)]:
        with expect_error(ValueError, "ascend to 0"):
            select_captures(5_000_000, offsets, [])


def test_a_stream_that_skips_captures_encodes_one_frame_per_camera_past_its_first_tick():
    slots = FrameSlots(FRAME_STORE_SLOTS)
    frame_tokens = [91] * sum(CAMERA_FRAME_COUNTS.values())
    gaps = random.Random(0)
    now, encoded, misses = 3_000_000, [], []
    for tick in range(100):
        keys = []
        for camera, offsets in enumerate(CAMERA_FRAME_OFFSETS_US.values()):
            stored = [capture for held, capture in slots.slot_keys.values() if held == camera]
            captures = select_captures(now, offsets, stored)
            keys += [(camera, capture) for capture in captures]
            if tick > 20:
                misses += [abs(capture - (now + offset)) for capture, offset in zip(captures, offsets)]
        plan = slots.plan(keys, frame_tokens)
        slots.prepare(plan)
        slots.record(plan)
        encoded.append(len(plan.new_frames))
        now += CAPTURE_PERIOD_US * gaps.choice((1, 2, 3))
    assert encoded[0] == len(frame_tokens) and encoded[1:] == [len(CAMERA_FRAME_COUNTS)] * 99
    # Each frame is within a tick's interval, up to 0.3 s, of its offset.
    assert max(misses) < 3 * CAPTURE_PERIOD_US
