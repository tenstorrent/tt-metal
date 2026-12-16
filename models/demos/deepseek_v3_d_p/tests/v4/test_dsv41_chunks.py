# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Host-only serving boundaries for one logical V4.1 prefill chunk."""

import pytest

from models.demos.common.prefill.prefill_chunk import PrefillChunk
from models.demos.deepseek_v3_d_p.tt.v4.dsv41_chunks import PAD_ID, PrefillReplayChunk, replay_start


def describe(chunk, prefix, previous):
    return PrefillReplayChunk(
        chunk, chunk_size=5120, num_users=2, max_seq_len=10240, cached_prefix=prefix, prev_token_ids=previous
    )


def test_prefix_hit_protects_history_but_rebuilds_window():
    # Serving example: 5002 tokens with a 4096-token hit, decode takes over at 4864.
    assert replay_start(4096) == 3968
    hit = describe(PrefillChunk(1, 3968, 4864), 4096, (17, 0, 33))
    assert not hit.window_carry
    assert hit.positions == range(3968, 4864)
    assert hit.history_writes(1) == range(4096, 4864)
    assert hit.history_writes(2) == range(4096, 4864, 2)
    assert hit.padding == range(4864, 9088)


def test_short_hit_replay_only():
    assert replay_start(64) == 0
    hit = describe(PrefillChunk(0, 0, 64), 64, (PAD_ID,) * 3)
    assert hit.positions == range(64)
    assert not hit.history_writes(1)
    assert not hit.history_writes(2)


def test_pullback_retains_admission_prefix_and_uses_current_engram_tail():
    assert replay_start(2496) == 2368
    first = describe(PrefillChunk(1, 2368, 7488), 2496, (1, 2, 3))
    other = describe(PrefillChunk(0, 0, 1), 0, (PAD_ID,) * 3)
    last = describe(PrefillChunk(1, 5120, 10240), 2496, (4, 5, 6))
    assert first.prev_token_ids == (1, 2, 3)
    assert other.prev_token_ids == (PAD_ID,) * 3
    assert last.prev_token_ids == (4, 5, 6)
    assert last.chunk.slot_id == first.chunk.slot_id != other.chunk.slot_id
    assert last.window_carry == range(4993, 5120)
    assert last.history_writes(2) == range(5120, 10240, 2)
    assert not last.padding


def test_off_grid_continuation_omits_partial_pair_and_padding():
    chunk = describe(PrefillChunk(0, 32, 37), 32, (0, 7, 1))
    assert chunk.window_carry == range(32)
    assert list(chunk.history_writes(2)) == [32, 34]
    assert list(chunk.history_writes(1)) == [32, 33, 34, 35, 36]
    assert chunk.padding == range(37, 5152)


@pytest.mark.parametrize(
    "chunk,prefix,previous,error",
    [
        pytest.param(PrefillChunk(2, 32, 37), 0, (0, 1, 2), "slot", id="unknown-slot"),
        pytest.param(PrefillChunk(0, 32, 37), 33, (0, 1, 2), "cached_prefix", id="mid-pair-prefix"),
        pytest.param(PrefillChunk(0, 5152, 5153), 0, (0, 1, 2), "exceeds", id="padding-past-capacity"),
        pytest.param(PrefillChunk(0, 32, 37), 0, (0, 1), "three", id="short-history"),
        pytest.param(PrefillChunk(0, 32, 37), 0, (0, 1, PAD_ID), "PAD_ID", id="missing-token"),
        pytest.param(PrefillChunk(0, 0, 37), 0, (0, 1, 2), "PAD_ID", id="stale-history"),
    ],
)
def test_invalid_metadata(chunk, prefix, previous, error, expect_error):
    with expect_error(ValueError, error):
        describe(chunk, prefix, previous)
