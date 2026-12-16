# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import json
import os
from pathlib import Path
from unittest.mock import Mock, call

import pytest
import torch

from models.demos.common.prefill.prefill_chunk import PrefillChunk
from models.demos.common.prefill.runners.layer_completion_ring_writer import LayerCompletionSink
from models.demos.deepseek_v3_d_p.tt.v4.dsv41_chunks import PAD_ID, PrefillReplayChunk
from models.demos.deepseek_v3_d_p.tt.v4.dsv41_handoff import HistoryRows, LayerRows, PrefillHandoff
from models.demos.deepseek_v3_d_p.tt.v4.dsv41_packing import PackedPrefill, PrefillSegment


def _segment(slot, start, end, prefix=0):
    replay = PrefillReplayChunk(
        PrefillChunk(slot, start, end),
        chunk_size=512,
        num_users=3,
        max_seq_len=4096,
        cached_prefix=prefix,
        prev_token_ids=(1, 2, 3) if start else (PAD_ID,) * 3,
    )
    return PrefillSegment(replay, tuple(range(start, end)))


def _batch(*segments):
    return PackedPrefill(segments, rows=512, max_segments=6)


def _producer(offset=0):
    def produce(role, replay):
        layer = role.layer_id
        base = offset + layer + 100 * replay.chunk.slot_id
        window = None
        if layer < 20:
            window = (torch.tensor(replay.positions).float() + base)[:, None].expand(-1, 512)
        history = None
        if layer in (2, 8, 14, 20):
            start = max(replay.cached_prefix, replay.positions.start)
            positions = range(start, replay.positions.stop, 1 if layer == 20 else 2)
            if positions:
                values = (torch.tensor(positions) + base)[:, None]
                history = HistoryRows(positions, values.float().expand(-1, 512), values.byte().expand(-1, 192))
            elif layer == 20:
                pytest.fail("KV head ran on protected replay")
        return LayerRows(window, history)

    return produce


@pytest.mark.parametrize("checkpoint", [False, True], ids=["synthetic", "checkpoint"])
def test_publication_before_each_ack(text_config, checkpoint, expect_error):
    if checkpoint:
        root = os.getenv("DSV41_HF")
        if not root:
            pytest.skip("set DSV41_HF to the Flash checkpoint directory")
        text_config = json.loads((Path(root) / "config.json").read_text())["text_config"]
    cache = PrefillHandoff(text_config)
    sink = Mock(spec=LayerCompletionSink)
    batch = _batch(_segment(1, 0, 212), _segment(0, 0, 64), _segment(2, 0, 13))

    def inspect(layer, end, slot, start, stop):
        if slot == 2:
            return
        base = 100 * slot + layer
        if layer < 20:
            expected = list(range(128, 192)) + list(range(64, 128)) if slot else list(range(64))
            assert cache.snapshot(slot, layer)[:, 0].tolist() == [base + p for p in expected] + (
                [0] * 64 if not slot else []
            )
        if layer in (2, 8, 14, 20):
            expected = torch.arange(0, 192 if slot else 64, 1 if layer == 20 else 2) + base
            assert torch.equal(cache.compressed_kv(slot, layer)[:, 0], expected)
            assert torch.equal(cache.index_rows(slot, layer)[:, 0], expected.byte())

    sink.layers_completed.side_effect = inspect
    cache.publish(batch, _producer(), sink)
    assert sink.mock_calls == [
        call.layers_completed(i, i + 1, slot, 0, end) for i in range(40) for slot, end in [(1, 212), (0, 64), (2, 13)]
    ]
    with expect_error(KeyError, "2"):
        cache.snapshot(2, 0)
    for source, last in [(2, 7), (8, 13), (14, 19)]:
        for layer in range(source + 1, last + 1):
            assert cache.compressed_kv(1, layer) is cache.compressed_kv(1, source)
            assert cache.index_rows(1, layer) is cache.index_rows(1, source)
    for layer in (24, 28, 32, 36):
        assert cache.index_rows(1, layer) is cache.index_rows(1, 20)
        with expect_error(KeyError, str(layer)):
            cache.compressed_kv(1, layer)
    for layer in range(20, 40):
        with expect_error(KeyError, str(layer)):
            cache.snapshot(0, layer)


def test_replay_then_append_and_reuse(text_config):
    cache = PrefillHandoff(text_config)
    sink = Mock(spec=LayerCompletionSink)
    cache.publish(_batch(_segment(0, 0, 192)), _producer(), sink)
    old = cache.index_rows(0, 24)
    snapshot = cache.snapshot(0, 2)
    cache.publish(_batch(_segment(0, 64, 192, 192)), _producer(7), sink)
    assert cache.index_rows(0, 24) is old
    assert torch.equal(cache.snapshot(0, 2), snapshot + 7)
    sink.reset_mock()
    cache.publish(_batch(_segment(0, 64, 267, 192)), _producer(10), sink)
    assert sink.mock_calls == [call.layers_completed(i, i + 1, 0, 64, 267) for i in range(40)]
    for layer, step in [(2, 2), (8, 2), (14, 2), (20, 1)]:
        expected = torch.arange(0, 256, step) + layer
        expected[192 // step :] += 10
        assert torch.equal(cache.compressed_kv(0, layer)[:, 0], expected)
        assert torch.equal(cache.index_rows(0, layer)[:, 0], expected.byte())
    assert cache.index_rows(0, 24) is cache.index_rows(0, 20)

    def check_replacement(layer, *_):
        if layer == 20:
            assert cache.index_rows(0, 24)[0, 0] == 21
        elif layer == 2:
            assert cache.snapshot(0, 2)[64:].count_nonzero() == 0

    sink.layers_completed.side_effect = check_replacement
    cache.publish(_batch(_segment(0, 0, 64)), _producer(1), sink)
    assert cache.index_rows(0, 24).shape == (64, 192)
    assert cache.index_rows(0, 24)[0, 0] == 21
    assert cache.snapshot(0, 2)[64:].count_nonzero() == 0


@pytest.mark.parametrize("fault", ["prefix", "missing", "index", "sink"])
def test_failure_stops_completion_and_invalidates_only_affected_slots(text_config, fault, expect_error):
    cache = PrefillHandoff(text_config)
    sink = Mock(spec=LayerCompletionSink)
    cache.publish(_batch(_segment(0, 0, 128), _segment(1, 0, 128)), _producer(), sink)
    other = cache.index_rows(1, 24)
    sink.reset_mock()

    def produce(role, replay):
        if role.layer_id != 8:
            return _producer()(role, replay)
        rows = _producer()(role, replay)
        h = rows.history
        if fault == "prefix":
            return LayerRows(rows.window, HistoryRows(range(0, 64, 2), h.kv, h.index))
        if fault == "missing":
            return LayerRows(rows.window, None)
        if fault == "index":
            return LayerRows(rows.window, HistoryRows(h.positions, h.kv, h.index[:-1]))
        return rows

    def fail(layer, *_):
        if layer == 8:
            raise RuntimeError("injected sink failure")

    if fault == "sink":
        sink.layers_completed.side_effect = fail
    error = RuntimeError if fault == "sink" else ValueError
    with expect_error(error, "injected|Expected"):
        cache.publish(_batch(_segment(0, 0, 192, 128)), produce, sink)
    assert sink.mock_calls == [call.layers_completed(i, i + 1, 0, 0, 192) for i in range(8 + (fault == "sink"))]
    assert cache.index_rows(1, 24) is other
    with expect_error(KeyError, "0"):
        cache.snapshot(0, 0)
    with expect_error(KeyError, "0"):
        cache.index_rows(0, 24)
    sink.reset_mock()
    with expect_error(ValueError, "Missing cached prefix"):
        cache.publish(_batch(_segment(0, 64, 192, 128)), _producer(), sink)
    assert not sink.mock_calls


def test_final_ack_failure_keeps_already_completed_slot(text_config, expect_error):
    cache = PrefillHandoff(text_config)
    sink = Mock(spec=LayerCompletionSink)

    def fail(layer, end, slot, start, stop):
        if layer == 39 and slot == 0:
            raise RuntimeError("last completion failed")

    sink.layers_completed.side_effect = fail
    with expect_error(RuntimeError, "last completion failed"):
        cache.publish(_batch(_segment(1, 0, 64), _segment(0, 0, 64)), _producer(), sink)
    assert cache.index_rows(1, 36)[0, 0] == 120
    with expect_error(KeyError, "0"):
        cache.snapshot(0, 19)


@pytest.mark.parametrize("failed", [False, True], ids=["wrong-end", "invalidated"])
def test_tail_requires_live_snapshot_before_any_ack(text_config, expect_error, failed):
    cache = PrefillHandoff(text_config)
    sink = Mock(spec=LayerCompletionSink)
    if failed:
        sink.layers_completed.side_effect = RuntimeError("failed publication")
        with expect_error(RuntimeError, "failed publication"):
            cache.publish(_batch(_segment(0, 0, 128)), _producer(), sink)
    else:
        cache.publish(_batch(_segment(0, 0, 192)), _producer(), sink)
    sink.reset_mock(side_effect=True)
    with expect_error(ValueError, "snapshot at cap 128"):
        cache.publish(_batch(_segment(1, 0, 64), _segment(0, 128, 141)), _producer(), sink)
    assert not sink.mock_calls


def test_tail_continuation_and_cold_reuse(text_config, expect_error):
    cache = PrefillHandoff(text_config)
    sink = Mock(spec=LayerCompletionSink)
    cache.publish(_batch(_segment(0, 0, 128)), _producer(), sink)
    snapshot = cache.snapshot(0, 19)
    history = cache.index_rows(0, 36)
    unused = Mock(side_effect=AssertionError("tail ran producer"))
    sink.reset_mock()
    cache.publish(_batch(_segment(0, 128, 141)), unused, sink)
    assert sink.mock_calls == [call.layers_completed(i, i + 1, 0, 128, 141) for i in range(40)]
    assert torch.equal(cache.snapshot(0, 19), snapshot)
    assert cache.index_rows(0, 36) is history

    sink.reset_mock()
    cache.publish(_batch(_segment(0, 0, 13)), unused, sink)
    assert sink.mock_calls == [call.layers_completed(i, i + 1, 0, 0, 13) for i in range(40)]
    with expect_error(KeyError, "0"):
        cache.snapshot(0, 19)
    with expect_error(KeyError, "0"):
        cache.index_rows(0, 36)
    sink.reset_mock()
    with expect_error(ValueError, "Missing cached prefix"):
        cache.publish(_batch(_segment(0, 0, 192, 128)), _producer(), sink)
    assert not sink.mock_calls
