# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Check full-prefix generation and true request boundaries without device inference."""

from types import SimpleNamespace

import pytest
import torch

from models.demos.common.prefill.runners.layer_completion_ring_reader import Completion
from models.demos.nemochonk_flash_422b_a24b_preview.tests.pipeline import generate, latency
from models.demos.nemochonk_flash_422b_a24b_preview.tt.stage import CHUNK, DEPTH


@pytest.mark.parametrize(
    "length,location",
    [(1, (0, 0, 0)), (32, (0, 0, 31)), (33, (0, 32, 0)), (640, (0, 608, 31)), (641, (1, 0, 0)), (CHUNK, (3, 608, 31))],
)
def test_last_valid_token(length, location):
    assert generate.last_position(length) == location


def test_full_vocabulary_uses_active_row(monkeypatch, expect_error):
    # Padding has a different, larger top score. A stale tile may never be read twice.
    logits = torch.zeros(4, 32, 128)
    logits[-1, -1, 12] = 100
    logits[1, 15, 127] = 50
    reader = generate.LastToken.__new__(generate.LastToken)
    reader.head, reader.composer, reader.tile = lambda x: x, object(), logits
    reader.vocab = logits.shape[-1]
    monkeypatch.setattr(generate.ttnn, "to_torch", lambda tile, mesh_composer: tile)
    assert reader.predict(1, 15) == 127
    with expect_error(RuntimeError, "Missing"):
        reader.predict(1, 15)
    logits[1, 15, 0] = float("nan")
    reader.tile = logits
    with expect_error(ValueError, "Non-finite"):
        reader.predict(1, 15)


def test_generation_reinserts_only_predicted_tokens():
    seen = []

    def step(index, ids):
        seen.append(ids.copy())
        return [5, 7, 2][index]

    question = [1, 9]
    assert generate.generate(question, 2, 13, step) == ([5, 7], True)
    assert seen == [[1, 9], [1, 9, 5], [1, 9, 5, 7]]
    assert question == [1, 9]
    assert generate.generate(question, 2, 1, step) == ([5], False)
    assert generate.generate([0] * CHUNK, 2, 1, step) == ([5], False)


@pytest.mark.parametrize("length,limit", [(0, 1), (CHUNK, 2), (1, 0), (CHUNK + 1, 1)])
def test_prefix_overflow_before_device_call(length, limit, expect_error):
    with expect_error(ValueError, "fit one chunk"):
        generate.generate([0] * length, 2, limit, None)


@pytest.mark.parametrize(
    "text,expected",
    [("plain text", "plain text"), ("[THINK]private[/THINK] reply", "reply"), ("[THINK]unfinished", "")],
)
def test_only_visible_reply(text, expected):
    chat = generate.Chat.__new__(generate.Chat)
    chat.tokenizer = SimpleNamespace(decode=lambda ids, skip_special_tokens: text)
    assert chat.reply([1]) == expected


@pytest.mark.parametrize(
    "length,chunk_count,tail",
    [(1, 1, 1), (50000, 20, 1360), (51200, 20, 2560), (DEPTH, 410, 1536)],
)
def test_latency_preserves_the_exact_tail(length, chunk_count, tail):
    rows = latency.requests(length)
    assert len(rows) == chunk_count
    assert rows[-1].actual_end == length and rows[-1].actual_start == length - tail
    assert all(r.actual_isl == length and r.slot_id == 0 for r in rows)


def test_latency_uses_first_and_last_ack_and_rejects_bad_records(expect_error):
    events = [
        (100 + start + i, Completion(0, start, end, i, i + 1, 0))
        for start, end in ((0, CHUNK), (CHUNK, CHUNK + 1))
        for i in range(52)
    ]
    row = latency.latency(CHUNK + 1, 90, events)
    assert row["submit_s"] == CHUNK + 61 and row["ack_s"] == CHUNK + 51
    assert row["final_interval_s"] == CHUNK and row["completions"] == 104
    for bad in [events[:-1], events + [events[-1]], list(reversed(events)), events[52:] + events[:52]]:
        with expect_error(ValueError, "Missing|Out-of-order"):
            latency.latency(CHUNK + 1, 90, bad)
