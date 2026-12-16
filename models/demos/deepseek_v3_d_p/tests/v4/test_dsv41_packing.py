# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Host-only packed prefill contracts."""

import pytest

from models.demos.common.prefill.prefill_chunk import PrefillChunk
from models.demos.deepseek_v3_d_p.tt.v4.dsv41_chunks import PAD_ID, PrefillReplayChunk
from models.demos.deepseek_v3_d_p.tt.v4.dsv41_packing import PackedPrefill, PrefillSegment


def request(slot, start, length, prefix=0):
    replay = PrefillReplayChunk(
        PrefillChunk(slot, start, start + length),
        chunk_size=length,
        num_users=10,
        max_seq_len=16384,
        cached_prefix=prefix,
        prev_token_ids=(42, 43, 44) if start else (PAD_ID,) * 3,
    )
    return PrefillSegment(replay, tuple(range(slot * 10000, slot * 10000 + length)))


@pytest.mark.parametrize("capacity", [6, 8])
def test_segment_limit(capacity, expect_error):
    requests = tuple(request(k, 4096, 640) for k in range(9))
    packed, rest = PackedPrefill.fill(requests, rows=8192, max_segments=capacity)
    assert packed.segments == requests[:capacity]
    assert rest == requests[capacity:]
    with expect_error(ValueError, f"1..{capacity} segments"):
        PackedPrefill(requests[: capacity + 1], rows=8192, max_segments=capacity)


def test_replay_split_carries_only_own_predecessors_and_protects_prefix():
    # The first slot leaves 95 rows. From start 32 the last boundary is 64, not 96.
    a, b, c = request(2, 0, 161), request(5, 32, 198, 160), request(0, 0, 40)
    packed, rest = PackedPrefill.fill((a, b, c), rows=256, max_segments=8)
    first = packed.segments[1]
    assert first.replay.positions == range(32, 64)
    assert first.replay.prev_token_ids == (42, 43, 44)
    assert not first.replay.history_writes(1)
    following, rest = PackedPrefill.fill(rest, rows=256, max_segments=8)
    continuation, last = following.segments
    assert last == c and not rest
    assert continuation.replay.chunk == PrefillChunk(5, 64, 230)
    assert continuation.replay.prev_token_ids == (50029, 50030, 50031)
    assert first.token_ids + continuation.token_ids == b.token_ids
    assert continuation.replay.cached_prefix == 160
    assert continuation.replay.history_writes(2) == range(160, 230, 2)
    assert not continuation.replay.window_carry
    assert last.replay.prev_token_ids == (PAD_ID,) * 3


def test_capped_model_ranges_exclude_each_tail_and_keep_slot_history_separate():
    a, b, c = request(7, 0, 77), request(4, 0, 40), request(2, 3968, 201, 4096)
    packed = PackedPrefill((a, b, c), rows=512, max_segments=6)
    (rows_a, first), (rows_c, last) = packed.capped_segments()
    assert rows_a == range(64) and first.token_ids == a.token_ids[:64]
    assert rows_c == range(64, 256) and last.token_ids == c.token_ids[:192]
    assert first.replay.history_writes(1) == range(64)
    assert last.replay.history_writes(1) == range(4096, 4160)
    assert last.replay.prev_token_ids == c.replay.prev_token_ids
    assert packed.segments == (a, b, c)


def test_no_block_fits_preserves_request():
    a, b = request(2, 0, 65), request(1, 0, 100)
    packed, rest = PackedPrefill.fill((a, b), rows=128, max_segments=6)
    assert packed.segments == (a,) and rest == (b,)


def test_invalid_pack(expect_error):
    a = request(0, 0, 64)
    with expect_error(ValueError, "distinct slots"):
        PackedPrefill((a, request(0, 64, 64)), rows=128, max_segments=6)
    with expect_error(ValueError, "row budget"):
        PackedPrefill((a,), rows=63, max_segments=6)
    with expect_error(ValueError, "capacity"):
        PackedPrefill((a,), rows=64, max_segments=7)
    with expect_error(ValueError, "one token ID"):
        PrefillSegment(a.replay, a.token_ids[:-1])
    with expect_error(ValueError, "without PAD_ID"):
        PrefillSegment(a.replay, (PAD_ID,) * 64)
