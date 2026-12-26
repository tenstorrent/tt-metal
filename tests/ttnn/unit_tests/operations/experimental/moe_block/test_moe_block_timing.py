# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host checks for the shared MoE real-time profiler."""

from tt_py_test_utils_common.moe_block_op_checks import BLOCK_OPS, _block_times


def _records(rotate=False):
    # Two splits with a barrier each. Program IDs repeat on replay.
    for chip in (0, 1):
        freq = chip + 1
        for replay in (0, 1):
            for i, path in enumerate(["barrier", *BLOCK_OPS.values()] * 2):
                offset = i - 10 if rotate and i == 9 else i
                start = chip * 1000000 + freq * (1000 + 1000 * replay + 20 * offset)
                ns = 1 + i + replay + chip
                yield dict(
                    chip_id=chip,
                    runtime_id=i + 1,
                    start_timestamp=start,
                    end_timestamp=start + freq * ns,
                    frequency=freq,
                    duration_ns=ns,
                    kernel_sources=[path],
                )


def test_moe_profiler_pairs_replays_by_local_clock():
    spans, times, clock = _block_times(reversed(list(_records())), 2, 2, BLOCK_OPS)
    assert spans == [171, 172] and clock == 1
    assert times["moe_head"] == [3, 8, 4, 9]
    assert times["moe_tail"] == [6, 11, 7, 12]
    assert times["other"] == [2, 7, 3, 8]


def test_moe_profiler_rejects_stale_and_incomplete_replays(expect_error):
    records = list(_records())
    for rows in (records[:20], records[1:], records + records[:1], _records(rotate=True)):
        with expect_error(AssertionError, "MoE"):
            _block_times(rows, 2, 2, BLOCK_OPS)
