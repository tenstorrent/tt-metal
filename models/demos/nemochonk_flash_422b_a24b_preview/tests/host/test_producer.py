# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Check the shared producer's actual Flash wire layout without opening a mesh."""

import json
from math import ceil

import numpy as np
import pytest

from models.demos.common.prefill.chunk_layout import pack_forward_tokens
from models.demos.common.prefill.prefill_chunk import PrefillChunk
from models.demos.common.prefill.runners import prefill_producer as producer
from models.demos.nemochonk_flash_422b_a24b_preview.tests.producer_inputs import (
    BOUNDARY_LENGTHS,
    boundary_forwards,
    boundary_requests,
    check_boundary_completions,
    flash_wire,
    input_row,
    payload,
    prompt_forwards,
    slot_tokens,
)
from models.demos.nemochonk_flash_422b_a24b_preview.tt.stage import CHUNK, DEPTH

SLOTS = len(BOUNDARY_LENGTHS)
BOUNDARY_CHUNKS = sum(ceil(n / CHUNK) for n in BOUNDARY_LENGTHS)


@pytest.fixture(scope="module", params=[1, 4], ids=["f1", "f4"])
def wire(request):
    with flash_wire(request.param) as profile:
        yield profile


@pytest.mark.parametrize("width,n", [(0, 4), (2, 4), (4, 0), (4, 5)])
def test_prompt_rejects_wrong_width_empty_or_partial_chunks(expect_error, width, n):
    with expect_error(ValueError, "complete prompt chunks"):
        list(prompt_forwards([1] * n, 7, width, size=4))


def _boundary_tags():
    from models.demos.common.prefill.runners.layer_completion_ring_reader import Completion

    return [
        Completion(slot, start, min(n, start + CHUNK), layer, layer + 1, 0)
        for slot, n in enumerate(BOUNDARY_LENGTHS)
        for start in range(0, n, CHUNK)
        for layer in range(52)
    ]


def test_completion_order_allows_interleaved_users_and_packed_continuations():
    records = _boundary_tags()
    assert len(records) == BOUNDARY_CHUNKS * 52
    assert check_boundary_completions(records) == BOUNDARY_CHUNKS
    assert check_boundary_completions(sorted(records, key=lambda r: r.layer_start)) == BOUNDARY_CHUNKS


@pytest.mark.parametrize("fault", ["missing", "repeat", "padded", "span", "offset", "layer_order", "prefix_order"])
def test_completion_order_rejects_bad_records(fault, expect_error):
    records = _boundary_tags()
    if fault == "missing":
        records.pop()
    elif fault == "repeat":
        records[-1] = records[-2]
    elif fault == "padded":
        records.append(records[-1]._replace(slot_id=SLOTS))
    elif fault == "span":
        records[0] = records[0]._replace(layer_end=2)
    elif fault == "offset":
        records[0] = records[0]._replace(pos_end=2)
    elif fault == "layer_order":
        records[0], records[1] = records[1], records[0]
    else:
        records[-104:] = records[-52:] + records[-104:-52]
    with expect_error(ValueError, "boundary completion"):
        check_boundary_completions(records)


def _check_direct_input(chunks, rows):
    natural = [
        input_row([] if c.is_empty else slot_tokens(c.slot_id, np.arange(c.actual_start, c.actual_end)).tolist())
        for c in chunks
    ]
    packed = pack_forward_tokens(natural, [c.actual_start for c in chunks], 4)
    np.testing.assert_array_equal(np.asarray(packed, dtype=np.int32).view(np.uint32), rows.reshape(-1))


def test_reject_overlong_direct_input(expect_error):
    with expect_error(ValueError, "chunk size"):
        input_row([1] * (CHUNK + 1))


def test_mixed_first_continuation(wire):
    width, _ = wire
    forwards = boundary_forwards(wire)
    assert all(rows.shape == (4, 1, width * 640) and rows.dtype == np.uint32 for _, rows in forwards)
    for batch, rows in forwards:
        _check_direct_input(batch, rows)
    chunks = [c for forward, _ in forwards for c in forward if not c.is_empty]
    assert sum(c.actual_end - c.actual_start for c in chunks) == sum(BOUNDARY_LENGTHS)
    if width == 1:
        assert chunks == [
            PrefillChunk(i, start, min(start + CHUNK, n))
            for start in range(0, max(BOUNDARY_LENGTHS), CHUNK)
            for i, n in enumerate(BOUNDARY_LENGTHS)
            if start < n
        ]
    else:
        assert len(forwards) == ceil(BOUNDARY_CHUNKS / width)


@pytest.mark.parametrize("width", [1, 4])
def test_boundary_requests_preserve_explicit_prompts(width, tmp_path, monkeypatch):
    files = []
    for i, n in enumerate(BOUNDARY_LENGTHS):
        path = tmp_path / str(i)
        path.mkdir()
        # Deliberately different from the deterministic fallback, including
        # slot 12's continuation at position 2,560.
        (path / "metadata.json").write_text(json.dumps({"token_ids": [730 + i] * n}))
        files.append(str(path))
    monkeypatch.setenv("PREFILL_PRODUCER_SLOT_TRACES", ",".join(files))
    found = []
    for chunks, rows in boundary_requests(width):
        for lane, c in enumerate(chunks):
            if c.is_empty:
                continue
            found.append((c.slot_id, c.actual_start))
            assert rows[0, 0, lane * 640] == 730 + c.slot_id
    assert len(found) == BOUNDARY_CHUNKS and (12, CHUNK) in found


def test_boundary_prompts_from_traces(wire, tmp_path, expect_error):
    files = []
    for i, n in enumerate(BOUNDARY_LENGTHS):
        path = tmp_path / str(i)
        path.mkdir()
        (path / "metadata.json").write_text(json.dumps({"token_ids": slot_tokens(i, np.arange(n)).tolist()}))
        files.append(str(path))
    actual = boundary_forwards(wire, ",".join(files))
    for (chunks, rows), (expected_chunks, expected_rows) in zip(actual, boundary_forwards(wire), strict=True):
        assert chunks == expected_chunks
        np.testing.assert_array_equal(rows, expected_rows)
    with expect_error(ValueError, "boundary prompts"):
        boundary_forwards(wire, ",".join(reversed(files)))


def test_every_rotation(wire):
    width, _ = wire
    tokens = {i: slot_tokens(i, np.arange(3 * CHUNK)).tolist() for i in range(width)}
    for offset in range(0, CHUNK, 32):
        start = CHUNK + offset
        ends = [start + (i + 1 if i % 2 else CHUNK) for i in range(width)]
        pushes = [producer.ChunkPush(i, 0, start, end, end) for i, end in enumerate(ends)]
        chunks, rows = payload(wire, pushes, tokens, [dict.fromkeys(tokens, start) for _ in range(2)])
        _check_direct_input(chunks, rows.transpose(1, 0, 2))
        # Independent of rotate_chunk_tokens. Assign global positions to SP owners.
        positions = np.arange(start, start + CHUNK)
        ordered = np.concatenate([positions[(positions // 640) % 4 == chip] for chip in range(4)])
        for c, lane in zip(chunks, rows, strict=True):
            expected = np.where(ordered < c.actual_end, slot_tokens(c.slot_id, ordered), producer.MTP_PAD_TOKEN_ID)
            np.testing.assert_array_equal(lane.reshape(-1), expected)


@pytest.mark.parametrize("cut", [DEPTH, DEPTH - 64], ids=["direct", "handoff"])
def test_all_slots_to_exact_cut(wire, monkeypatch, cut):
    width, _ = wire
    monkeypatch.setenv("PREFILL_PRODUCER_SLOT_LENGTHS", ",".join([str(cut)] * SLOTS))
    cfg = producer._config_from_env()
    assert cfg.logical_context_tokens == DEPTH and cfg.requires_exact_prefix and cfg.num_users == SLOTS
    # Distinct views cover every owner without materializing 64 copies of a million tokens.
    pool = slot_tokens(0, np.arange(cut + SLOTS, dtype=np.uint32))
    tokens = {s: pool[s : s + cut] for s in range(SLOTS)}
    prefixes = [dict.fromkeys(tokens, 0) for _ in range(2)]

    from models.demos.common.prefill.tests.test_prefill_producer_forwards import run as collect_forwards

    batches, stats = collect_forwards(cfg)
    for pushes in batches:
        # Validate all 410 scheduled chunks per slot. Pack the first and last forwards, where
        # owner selection and the two different partial lengths affect the wire payload.
        if all(0 < p.actual_start and p.actual_end < cut for p in pushes):
            chunks = [PrefillChunk(p.slot_id, p.actual_start, p.actual_end) for p in pushes]
            for rank, stage in enumerate(wire[1]):
                prefixes[rank] = stage.validate_forward(chunks, prefix_lengths=prefixes[rank])
            continue
        chunks, rows = payload(wire, pushes, tokens, prefixes)
        for c, lane in zip(chunks, rows, strict=True):
            n = c.actual_end - c.actual_start
            assert c.actual_start % CHUNK == 0
            assert np.array_equal(lane.reshape(-1)[:n], tokens[c.slot_id][c.actual_start : c.actual_end])
            if n < CHUNK:
                assert c.actual_start == 1047040 and c.actual_end == cut
                assert np.all(lane.reshape(-1)[n:] == producer.MTP_PAD_TOKEN_ID)
    assert stats.completed == cfg.num_users and stats.total_chunks == cfg.num_users * 410
    assert stats.total_pushes == stats.total_chunks // width
    assert prefixes == [dict.fromkeys(tokens, cut)] * 2


def test_reject_padding_as_context(wire, monkeypatch, expect_error):
    monkeypatch.setenv("PREFILL_PRODUCER_WARMUP_CHUNKS", "410")
    with expect_error(ValueError, "Warmup exceeds"):
        producer._config_from_env()
    monkeypatch.delenv("PREFILL_PRODUCER_WARMUP_CHUNKS")
    monkeypatch.setenv("PREFILL_PRODUCER_SLOT_LENGTHS", str(DEPTH + 1))
    with expect_error(ValueError, "logical context"):
        producer._config_from_env()
