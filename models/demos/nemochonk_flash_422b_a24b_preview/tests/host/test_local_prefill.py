# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Check full-prefix generation and true request boundaries without device inference."""

import hashlib
import json
from types import SimpleNamespace

import pytest
import torch

from models.demos.common.prefill.runners.layer_completion_ring_reader import Completion
from models.demos.nemochonk_flash_422b_a24b_preview.tests.pipeline import generate, latency
from models.demos.nemochonk_flash_422b_a24b_preview.tests.producer_inputs import flash_wire
from models.demos.nemochonk_flash_422b_a24b_preview.tt.model_config import FlashConfig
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
@pytest.mark.parametrize("width", [1, 4])
def test_latency_preserves_the_exact_tail(length, chunk_count, tail, width):
    with flash_wire(width):
        batches = latency.queued_forwards(length, 1, width)
    rows = [c for batch in batches for c in batch]
    assert [c.actual_start for c in rows] == list(range(0, length, CHUNK))
    assert [len(batch) for batch in batches] == [min(width, chunk_count - i) for i in range(0, chunk_count, width)]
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
    assert "layer_s" not in row["forwards"][0]
    traced = latency.latency(CHUNK + 1, 90, events, layer_times=True)
    assert traced["forwards"][1]["layer_s"] == [CHUNK + i + 10 for i in range(52)]
    for bad in [events[:-1], events + [events[-1]], list(reversed(events)), events[52:] + events[:52]]:
        with expect_error(ValueError, "Missing|Out-of-order"):
            latency.latency(CHUNK + 1, 90, bad)


@pytest.mark.parametrize("length,lanes", [(4 * CHUNK + 1, 1), (6 * CHUNK, 2), (8 * CHUNK - 1, 4), (8 * CHUNK, 4)])
def test_latency_times_whole_forwards_and_omits_empty_lanes(length, lanes, expect_error):
    starts = range(0, length, CHUNK)
    events = [
        (10 + 1000 * group + 10 * layer + lane, Completion(0, start, min(start + CHUNK, length), layer, layer + 1, 0))
        for group in range(2)
        for layer in range(52)
        for lane, start in enumerate(starts[4 * group : 4 * group + 4])
    ]
    row = latency.latency(length, 0, events, width=4)
    assert row["completions"] == 52 * (4 + lanes) and row["width"] == 4
    first, last = row["forwards"]
    assert (first["stage0_s"], first["stage1_s"]) == (263, 523)
    assert first["tokens"] == 4 * CHUNK and first["empty"] == 0
    assert last["tokens"] == length - 4 * CHUNK and last["empty"] == 4 - lanes
    assert last["stage1_s"] == row["submit_s"] == 1520 + lanes - 1
    assert row["final_interval_s"] == last["interval_s"] == 1000 + lanes - 4
    detailed = latency.latency(length, 0, events, width=4, layer_times=True)
    for index, (forward, live) in enumerate(zip(detailed["forwards"], [4, lanes], strict=True)):
        assert forward["layer_s"] == [1000 * index + 10 * (i + 1) + live - 1 for i in range(52)]
        assert forward["layer_s"][25] == forward["stage0_s"]
        assert forward["layer_s"][-1] == forward["stage1_s"]
    with expect_error(ValueError, "Nonmonotonic"):
        latency.latency(length, 0, [*events[:-1], (1, events[-1][1])], width=4)
    with expect_error(ValueError, "F1 or F4"):
        latency.latency(length, 0, events, width=2)


@pytest.mark.parametrize("users", [[], [0], [1, 1], [1, FlashConfig.MAX_USERS + 1]])
def test_latency_rejects_bad_queues_before_connecting(users, expect_error):
    with expect_error(ValueError, "distinct slot counts"):
        latency.measure(None, [], [], 1, users=users)


@pytest.mark.parametrize(
    "users,width",
    [
        (1, 1),
        (1, 4),
        (16, 1),
        (16, 4),
        (3, 4),
        ([1, 16, FlashConfig.MAX_USERS], 1),
        ([1, 16, FlashConfig.MAX_USERS], 4),
    ],
)
def test_latency_submits_in_worker_widths(monkeypatch, capsys, users, width):
    count, batches, waits = 0, [], []
    p = latency.producer
    length = 5 * CHUNK + 1
    tokens = list(range(length))

    def drain(channel, *, num_layers, chunk_layers, on_completion):
        assert num_layers == chunk_layers == 52
        assert not batches

        def push(service, size, batch):
            nonlocal count
            batches.append(len(batch))
            for c in batch:
                for layer in range(52):
                    on_completion(Completion(c.slot_id, c.actual_start, c.actual_end, layer, layer + 1, 0))
                    count += 1

        monkeypatch.setattr(p, "_push", push)

        def wait_for(target, timeout_s):
            assert target == count
            waits.append(target)
            return count

        return SimpleNamespace(wait_for=wait_for, stop=lambda: None)

    def payload(batch, pool):
        assert pool(0) is tokens
        return (batch,)

    monkeypatch.setattr(p, "FORWARD_CHUNKS", width)
    monkeypatch.setattr(p, "connect_layer_completion_channel", lambda timeout: object())
    monkeypatch.setattr(p, "_completion_layers_per_chunk", lambda _: 52)
    monkeypatch.setattr(p, "start_layer_completion_drain", drain)
    monkeypatch.setattr(p, "_forward_payload", payload)
    service = SimpleNamespace(payload_size_bytes=lambda: 42, barrier=lambda: None)
    with flash_wire(width):
        latency.measure(service, tokens, [length], 1, users=users)
    counts = [users] if isinstance(users, int) else users
    lines = capsys.readouterr().out.splitlines()
    rows = [json.loads(s.split(" ", 2)[2]) for s in lines if s.startswith(("Flash latency ", "Flash queue "))]
    medians = [json.loads(s.split(" ", 3)[3]) for s in lines if s.startswith("Flash median ")]
    assert [r["users"] for r in medians] == counts
    assert [(r.get("users", 1), r["run"]) for r in rows] == [(min(counts), -2)] + [
        (slots, run) for slots in counts for run in (-1, 0)
    ]
    digest = hashlib.sha256(b"".join(t.to_bytes(4, "little") for t in tokens)).hexdigest()
    expected = []
    assert len(waits) == len(rows)
    for row in rows:
        slots = row.get("users", 1)
        full, partial = divmod(6 * slots, width)
        expected.extend([width] * full + ([partial] if partial else []))
        assert row["completions"] == 6 * 52 * slots and row["tokens_sha256"] == digest
        if slots > 1:
            assert row["tokens"] == slots * length and row["tokens_per_user"] == length
            assert row["padding"] == row["forwards"] * width * CHUNK - slots * length
            assert len(row["slot_end_s"]) == slots and max(row["slot_end_s"]) == row["submit_s"]
            assert row["tps"] == slots * length / row["submit_s"]
    assert batches == expected


def test_queue_latency_counts_only_real_tokens(expect_error):
    events = [
        (2 + layer + lane / 2, Completion(slot, 0, 1, layer, layer + 1, 0))
        for layer in range(52)
        for lane, slot in enumerate((1, 0))
    ]
    kwargs = dict(width=4, users=2, forwards=1)
    row = latency.queue_latency(1, 1, events, **kwargs)
    assert row["slot_end_s"] == [52.5, 52.0] and row["tps"] == 2 / 52.5
    assert row["padding"] == 4 * CHUNK - 2
    for bad in (events[:-1], events + events[-1:]):
        with expect_error(ValueError, "Missing|Out-of-order"):
            latency.queue_latency(1, 1, bad, **kwargs)
    with expect_error(ValueError, "Nonmonotonic"):
        latency.queue_latency(1, 3, events, **kwargs)
    with expect_error(ValueError, "packing"):
        latency.queue_latency(1, 1, events, width=4, users=2, forwards=2)
    with expect_error(ValueError, "queue size"):
        latency.queued_forwards(1, FlashConfig.MAX_USERS + 1, 4)


@pytest.mark.parametrize("width", (1, 4))
def test_queue_follows_round_robin_forwards(width):
    with flash_wire(width):
        groups = latency.queued_forwards(20 * CHUNK, 16, width)
    assert len(groups) == 320 // width
    for i, batch in enumerate(groups):
        group, slot = divmod(i, 16)
        assert [p.slot_id for p in batch] == [slot] * width
        assert [p.actual_start for p in batch] == [(group * width + lane) * CHUNK for lane in range(width)]
