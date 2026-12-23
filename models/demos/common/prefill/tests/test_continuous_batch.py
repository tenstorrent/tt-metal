# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Request ownership across continuous prefill, with real completion reader events."""

from collections import deque

from models.demos.common.prefill.runners.continuous_batch import ContinuousBatch
from models.demos.common.prefill.runners.layer_completion_ring_reader import LayerCompletionRingReader


def test_late_ack_keeps_only_its_slot_busy(expect_error):
    batch = ContinuousBatch(num_slots=2, chunk_size=4, max_seq_len=16, width=2)
    batch.submit(1, [10])
    batch.submit(2, range(11))
    assert batch.issue() == [(0, 0, 0, 1, 1), (1, 0, 0, 4, 11)]
    assert batch.free_slot is None
    with expect_error(BufferError, "no free prefill slot"):
        batch.submit(3, [20])
    assert batch.issue() == [(1, 1, 4, 8, 11), (1, 2, 8, 11, 11)]
    assert batch.retire((1, 8, 11)) is None
    assert batch.retire((0, 0, 1)) == (1, "completed", 1)
    assert batch.submit(3, [20]) == 0
    assert batch.issue() == [(0, 0, 0, 1, 1)]
    assert batch.tokens(0) == (20,)
    assert batch.retire((1, 0, 4)) is None
    assert batch.retire((1, 4, 8)) == (2, "completed", 11)
    assert batch.retire((0, 0, 1)) == (3, "completed", 1)
    assert not batch.active


def test_cancellation_and_failure_drain_published_work(expect_error):
    batch = ContinuousBatch(1, 4, 16, 2)
    batch.submit(1, range(11))
    assert batch.cancel(1) == (1, "cancelled", 11)
    batch.submit(2, range(11))
    batch.issue()
    assert batch.cancel(2) is None
    assert not batch.issue()
    assert batch.retire((0, 0, 4)) is None
    assert batch.free_slot is None
    assert batch.retire((0, 4, 8)) == (2, "cancelled", 11)
    batch.submit(3, range(11))
    batch.issue()
    assert batch.retire((0, 0, 4), failed=True) is None
    assert not batch.issue()
    assert batch.retire((0, 4, 8)) == (3, "failed", 11)
    with expect_error(ValueError, "unexpected completion"):
        batch.retire((0, 4, 8))


def test_round_robin_and_backpressure(expect_error):
    batch = ContinuousBatch(3, 4, 12, 2)
    for bad in ([], range(13)):
        with expect_error(ValueError, "invalid request length"):
            batch.submit(1, bad)
    tokens = list(range(12))
    batch.submit(1, tokens)
    tokens[0] = 99
    assert batch.tokens(0)[0] == 0
    with expect_error(ValueError, "duplicate"):
        batch.submit(1, tokens)
    batch.submit(2, tokens)
    batch.submit(3, tokens)
    assert [[p.slot_id for p in batch.issue()] for _ in range(3)] == [[0, 1], [2, 0], [1, 2]]


def test_reader_evicts_before_reissuing_identical_key():
    batch = ContinuousBatch(1, 4, 8, 1)
    events = deque([(0, 0, 4, layer, layer + 1, 0, 0) for layer in (3, 0, 1, 0, 1, 3)])

    class Ring:
        def try_pop_with_flags(self):
            return events.popleft() if events else None

    finished = []

    def retire(key, coverage):
        assert key not in reader.chunks
        finished.append(batch.retire(key, coverage.failed))
        if len(finished) == 1:
            batch.submit(2, [2] * 4)
            batch.issue()

    reader = LayerCompletionRingReader(Ring(), num_layers=4, chunk_layers=3, on_chunk_complete=retire)
    batch.submit(1, [1] * 4)
    batch.issue()
    assert reader.wait_for(6, timeout_s=1) == 6
    assert finished == [(1, "completed", 4), (2, "completed", 4)]


def test_refill_owns_exact_edges_of_window_and_chunk():
    for size in (2560, 5120):
        batch = ContinuousBatch(1, size, size * 2, 2)
        for n in (127, 128, 129, size - 1, size, size + 1, size + 127, size + 128, size + 129):
            assert batch.submit(n, range(n)) == 0
            parts = batch.issue()
            expected = [(0, n)] if n <= size else [(0, size), (size, n)]
            assert [(part.actual_start, part.actual_end) for part in parts] == expected
            if len(expected) == 2:
                assert batch.retire((0, size, n)) is None
                assert batch.free_slot is None
            assert batch.retire((0, *expected[0])) == (n, "completed", n)
