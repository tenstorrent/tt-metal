# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0


from models.demos.qwen38_flash_next.tt.prefill_runtime import PrefillPositionTracker, PrefillRuntimePosition


def test_runtime_position_full_chunk():
    p = PrefillRuntimePosition(0, 2048, 2048)
    assert p.physical_end == 2048
    assert p.logical_end == 2048
    assert p.first_block == 0
    assert p.last_block == 512
    assert not p.is_partial


def test_runtime_position_partial_chunk():
    p = PrefillRuntimePosition(4096, 2048, 104)
    assert p.physical_end == 6144
    assert p.logical_end == 4200
    assert p.is_partial


def test_position_tracker_sequence():
    tracker = PrefillPositionTracker()
    tracker.advance(PrefillRuntimePosition(0, 2048, 2048))
    tracker.advance(PrefillRuntimePosition(2048, 2048, 2048))
    assert tracker.position == 4096
    assert tracker.chunks == 2


def test_position_tracker_rejects_skip(expect_error):
    tracker = PrefillPositionTracker()
    with expect_error(ValueError, ".*"):
        tracker.advance(PrefillRuntimePosition(2048, 2048, 2048))


def test_position_tracker_reset():
    tracker = PrefillPositionTracker()
    tracker.advance(PrefillRuntimePosition(0, 2048, 2048))
    tracker.reset()
    assert tracker.position == 0
    assert tracker.chunks == 0
