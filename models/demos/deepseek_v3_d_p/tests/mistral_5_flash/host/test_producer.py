# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Check the shared producer's actual Flash wire layout without opening a mesh."""

import json
import os
from math import ceil

import numpy as np
import pytest

from models.demos.common.prefill.chunk_layout import pack_forward_tokens, rotated_chunk_real_counts
from models.demos.common.prefill.prefill_chunk import PrefillChunk
from models.demos.common.prefill.runners import prefill_producer as producer
from models.demos.common.prefill.tests.producer_inputs import fixed_forwards
from models.demos.deepseek_v3_d_p.tests.mistral_5_flash.producer_inputs import (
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
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.stage import CHUNK, DEPTH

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


@pytest.mark.parametrize("custom", [False, True], ids=["generated", "explicit"])
def test_boundary_prompts_from_traces(wire, tmp_path, monkeypatch, expect_error, custom):
    width, _ = wire
    paths = []
    for slot, length in enumerate(BOUNDARY_LENGTHS):
        path = tmp_path / str(slot)
        path.mkdir()
        tokens = [730 + slot] * length if custom else slot_tokens(slot, np.arange(length)).tolist()
        (path / "metadata.json").write_text(json.dumps({"token_ids": tokens}))
        paths.append(str(path))
    monkeypatch.setenv("PREFILL_PRODUCER_SLOT_TRACES", ",".join(paths))
    actual = boundary_requests(width)
    for (chunks, rows), (expected, generated) in zip(actual, boundary_forwards(wire), strict=True):
        assert chunks == expected
        if not custom:
            np.testing.assert_array_equal(rows, generated)
        for lane, c in enumerate(chunks):
            if custom and not c.is_empty:
                assert rows[0, 0, lane * 640] == 730 + c.slot_id
    with expect_error(ValueError, "boundary prompts"):
        boundary_forwards(wire, ",".join(reversed(paths)))


def test_every_rotation(wire):
    """Compare stage validation, socket bytes and direct inputs with independent SP owners."""
    width, _ = wire
    tokens = {i: slot_tokens(i, np.arange(4 * CHUNK)).tolist() for i in range(width)}
    for offset in range(0, CHUNK, 32):
        starts = {i: CHUNK + offset + 32 * i for i in range(width)}
        for live in range(1, width + 1):
            lengths = [641] * live if live < width else [i + 1 if i % 2 else CHUNK for i in range(width)]
            pushes = [producer.ChunkPush(i, 0, starts[i], starts[i] + n, starts[i] + n) for i, n in enumerate(lengths)]
            prefixes = [starts.copy(), starts.copy()]
            chunks, rows = payload(wire, pushes, tokens, prefixes)
            assert prefixes == [{**starts, **{p.slot_id: p.actual_end for p in pushes}}] * 2
            _check_direct_input(chunks, rows.transpose(1, 0, 2))
            for c, lane in zip(chunks[:live], rows[:live], strict=True):
                positions = np.arange(c.actual_start, c.actual_start + CHUNK)
                owners = positions // 640 % 4
                counts = rotated_chunk_real_counts(c.actual_start, c.actual_end - c.actual_start, 4, 640)
                for chip in range(4):
                    pos = positions[owners == chip]
                    assert counts[chip] == int((pos < c.actual_end).sum())
                    expected = np.where(pos < c.actual_end, slot_tokens(c.slot_id, pos), producer.MTP_PAD_TOKEN_ID)
                    np.testing.assert_array_equal(lane[chip], expected)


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

    batches = fixed_forwards([cut] * SLOTS)
    assert len(batches) == SLOTS * 410 // width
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
    assert prefixes == [dict.fromkeys(tokens, cut)] * 2


def test_reject_padding_as_context(wire, monkeypatch, expect_error):
    monkeypatch.setenv("PREFILL_PRODUCER_WARMUP_CHUNKS", "410")
    with expect_error(ValueError, "Warmup exceeds"):
        producer._config_from_env()
    monkeypatch.delenv("PREFILL_PRODUCER_WARMUP_CHUNKS")
    monkeypatch.setenv("PREFILL_PRODUCER_SLOT_LENGTHS", str(DEPTH + 1))
    with expect_error(ValueError, "logical context"):
        producer._config_from_env()


def _descriptor(width, checkpoint):
    from models.demos.common.prefill.runners.layer_completion_ring_reader import scheduler_shm_name
    from models.demos.common.prefill.runners.model_descriptor import prefill_descriptor

    return prefill_descriptor(
        model_id=str(checkpoint),
        max_slots=SLOTS,
        kv_depth=1064960,
        num_layers=52,
        page_tokens=32,
        chunk_size=CHUNK,
        sp_factor=4,
        max_chunks_per_batch=width,
        num_mtp_tokens=0,
        service_id="dedicated",
        ack_shm_name=scheduler_shm_name("dedicated"),
    )


@pytest.mark.parametrize("width", [1, 4])
@pytest.mark.parametrize(
    "section,key,value",
    [
        (None, "role", "decode"),
        (None, "schema_version", True),
        ("model", "id", "/wrong/snapshot"),
        ("capacity", "max_slots", SLOTS + 1),
        ("capacity", "max_slots", 0),
        ("capacity", "kv_depth", DEPTH),
        ("kv", "layer_begin", 1),
        ("kv", "layer_end", 51),
        ("kv", "num_layers", 53),
        ("kv", "page_tokens", 128),
        ("prefill", "max_chunks_per_batch", 2),
        ("prefill", "max_chunks_per_batch", True),
        ("prefill", "chunk_size", 5120),
        ("prefill", "sp_factor", 8),
        ("prefill", "num_mtp_tokens", 1),
        ("io", "service_id", ""),
        ("io", "ack_shm_name", "/previous_worker"),
    ],
)
def test_worker_descriptor(tmp_path, expect_error, monkeypatch, width, section, key, value):
    from models.demos.deepseek_v3_d_p.tests.mistral_5_flash.producer_inputs import (
        check_worker_descriptor,
        flash_manifest,
    )

    doc = _descriptor(width, tmp_path)
    fields = doc if section is None else doc[section]
    path = tmp_path / "worker.json"
    monkeypatch.setenv("PREFILL_MODEL_DESCRIPTOR_PATH", str(path))
    monkeypatch.setenv("PREFILL_HF_MODEL", str(tmp_path))
    monkeypatch.setenv("PREFILL_H2D_SERVICE_ID", "dedicated")
    manifest = json.loads(flash_manifest(width).read_text())["env"]
    fields[key] = value
    for missing in (False, True):
        if missing:
            del fields[key]
        path.write_text(json.dumps(doc))
        with expect_error(ValueError, "worker descriptor"):
            check_worker_descriptor(width, manifest)


@pytest.mark.parametrize("width", [1, 4])
def test_reconnect_uses_flash_geometry(tmp_path, monkeypatch, expect_error, width):
    from models.demos.deepseek_v3_d_p.tests.mistral_5_flash.producer_inputs import configure_producer

    path = tmp_path / "worker.json"
    doc = _descriptor(width, tmp_path)
    path.write_text(json.dumps(doc))
    # The worker manifest is applied in another process. The producer cannot
    # assume its parent shell inherited SP4 or 2,560-token chunks.
    with monkeypatch.context() as env:
        for key in ("CHUNK_SIZE", "SP", "TP", "MAX_SEQ_LEN", "LAYER_ACK_D2H"):
            env.delenv(f"PREFILL_{key}", raising=False)
        env.setenv("PREFILL_MODEL", "mistral_5_flash")
        env.setenv("PREFILL_FORWARD_TOKENS_BUDGET", str(width * CHUNK))
        env.setenv("PREFILL_H2D_SERVICE_ID", "dedicated")
        env.setenv("PREFILL_MODEL_DESCRIPTOR_PATH", str(path))
        env.setenv("PREFILL_HF_MODEL", str(tmp_path))
        assert configure_producer(env) == width
        assert producer.prefill_chunk_tokens() == CHUNK
        assert os.environ["PREFILL_SP"] == os.environ["PREFILL_TP"] == "4"
        assert os.environ["PREFILL_MAX_SEQ_LEN"] == "1064960"
        assert os.environ["PREFILL_LAYER_ACK_D2H"] == "1"
        with monkeypatch.context() as stale:
            stale.setenv("PREFILL_H2D_SERVICE_ID", "replacement")
            with expect_error(ValueError, "io.service_id"):
                configure_producer(stale)
        doc["capacity"]["max_slots"] = SLOTS - 1
        path.write_text(json.dumps(doc))
        with expect_error(ValueError, "capacity.max_slots"):
            configure_producer(env)
        doc["capacity"]["max_slots"] = SLOTS
        doc["prefill"]["max_chunks_per_batch"] = 5 - width
        path.write_text(json.dumps(doc))
        with expect_error(ValueError, "live worker descriptor"):
            configure_producer(env)
        env.setenv("PREFILL_CHUNK_SIZE", "5120")
        with expect_error(ValueError, "PREFILL_CHUNK_SIZE"):
            configure_producer(env)
        env.setenv("PREFILL_FORWARD_TOKENS_BUDGET", str(CHUNK * 2))
        with expect_error(ValueError, "forward token budget"):
            configure_producer(env)
