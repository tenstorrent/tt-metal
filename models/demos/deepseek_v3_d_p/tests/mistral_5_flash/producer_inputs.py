# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Exercise Flash against the common producer without a socket or a second model."""

import json
import os
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np

from models.demos.common.prefill.prefill_chunk import PrefillChunk, decode_forward_metadata, pad_chunks
from models.demos.common.prefill.runners import model_descriptor
from models.demos.common.prefill.runners import prefill_producer as producer
from models.demos.common.prefill.tests.producer_inputs import fixed_forwards, manifest_producer
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.model_config import FlashConfig
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.stage import CHUNK, FlashStage
from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block import forward_words


def input_row(tokens, size=CHUNK):
    """Use the producer's pad words, viewed as int32 for the shared runtime's make_forward_input."""
    if len(tokens) > size:
        raise ValueError("A token row cannot exceed its chunk size")
    if len(tokens) == size:
        return tokens
    # Only live chunks carry an actual prompt length. Inactive lanes use token 1 throughout.
    words = producer._pool_slice(tokens, 0, size, len(tokens) if tokens else None)
    return np.asarray(words, dtype=np.uint32).view(np.int32).tolist()


def prompt_forwards(tokens, slot, width, *, size=CHUNK, allow_partial=False):
    """Keep archived reference replays chunk-aligned unless explicitly testing a short request."""
    if width not in (1, 4) or not tokens or (len(tokens) % size and not allow_partial):
        raise ValueError("Expected one or four lanes and complete prompt chunks")
    for begin in range(0, len(tokens), width * size):
        starts = range(begin, min(begin + width * size, len(tokens)), size)
        chunks = pad_chunks([PrefillChunk(slot, start, min(start + size, len(tokens))) for start in starts], width)
        rows = [input_row(tokens[c.actual_start : c.actual_end] if not c.is_empty else [], size) for c in chunks]
        yield chunks, rows


def flash_manifest(width):
    if width not in (1, 4):
        raise ValueError("Expected one or four chunks for Flash prefill")
    manifests = Path(__file__).resolve().parents[2] / "tt/runners/manifests"
    filename = "mistral_5_flash_4x4" + ("_packed" if width == 4 else "") + ".json"
    return manifests / filename


def check_worker_descriptor(width, env):
    """Match the dedicated worker before opening its producer and completion ring."""
    from models.demos.common.prefill.runners.layer_completion_ring_reader import scheduler_shm_name

    if not (path := os.getenv(model_descriptor.PATH_ENV)):
        return
    doc = json.loads(Path(path).read_text())
    service = os.environ["PREFILL_H2D_SERVICE_ID"]
    model = doc.get("model") if isinstance(doc, dict) else None
    name = model.get("id") if isinstance(model, dict) else None
    ckpt = os.getenv("PREFILL_HF_MODEL") or os.getenv("M5_CHECKPOINT")
    if not isinstance(name, str) or not name.strip() or (ckpt and Path(ckpt).resolve() != Path(name).resolve()):
        raise ValueError("Flash live worker descriptor mismatch at model.id")
    expected = {
        "": dict(schema_version=model_descriptor.SCHEMA_VERSION, role="prefill"),
        "capacity": dict(max_slots=int(env["PREFILL_NUM_USERS"]), kv_depth=int(env["PREFILL_MAX_SEQ_LEN"])),
        "kv": dict(num_layers=FlashConfig.NUM_LAYERS, layer_begin=0, layer_end=FlashConfig.NUM_LAYERS, page_tokens=32),
        "prefill": dict(
            chunk_size=CHUNK, sp_factor=int(env["PREFILL_SP"]), num_mtp_tokens=0, max_chunks_per_batch=width
        ),
        "io": dict(service_id=service, ack_shm_name=scheduler_shm_name(service)),
    }
    for section, fields in expected.items():
        values = doc.get(section) if section else doc
        for key, expected_value in fields.items():
            value = values.get(key) if isinstance(values, dict) else None
            if type(value) is not type(expected_value) or value != expected_value or value == "":
                raise ValueError(f"Flash live worker descriptor mismatch at {section}.{key}")


def configure_producer(monkeypatch):
    """Match the reconnect client to the worker before submitting any runtime requests."""
    budget = int(os.environ["PREFILL_FORWARD_TOKENS_BUDGET"])
    if budget not in (CHUNK, 4 * CHUNK):
        raise ValueError("Unexpected Flash forward token budget")
    width = budget // CHUNK
    env = json.loads(flash_manifest(width).read_text())["env"]
    for name in ("PREFILL_CHUNK_SIZE", "PREFILL_SP", "PREFILL_TP", "PREFILL_MAX_SEQ_LEN", "PREFILL_LAYER_ACK_D2H"):
        if os.environ.get(name, env[name]) != env[name]:
            raise ValueError(f"{name} does not match the Flash worker manifest")
        monkeypatch.setenv(name, env[name])
    check_worker_descriptor(width, env)
    return width


@contextmanager
def flash_wire(width, users=FlashConfig.MAX_USERS):
    tests = Path(__file__).resolve().parent
    with manifest_producer(
        flash_manifest(width),
        PREFILL_HF_MODEL=str(tests / "fixtures"),
        PREFILL_NUM_USERS=str(users),
        PREFILL_PRODUCER_MAX_REQUESTS=str(users),
        PREFILL_PRODUCER_INTERLEAVE="round_robin",
    ):
        config = vars(producer.ADAPTER.load_hf_config())
        assert producer.FORWARD_CHUNKS == width and producer.NUM_ACK_LAYERS == 52
        yield width, [FlashStage.build(config, rank, forward_chunks=width, users=users) for rank in range(2)]


def payload(wire, pushes, tokens, prefixes):
    width, stages = wire
    rows, mtp, raw = producer._forward_payload(pushes, tokens.__getitem__)
    assert mtp is None and rows.shape == (4, 1, width * 640)
    assert rows.nbytes == width * 10240 and len(raw) == (12 if width == 1 else 56)
    chunks = decode_forward_metadata(np.frombuffer(raw, dtype="<i4").tolist(), width)
    assert forward_words(chunks, width) == np.frombuffer(raw, dtype="<u4").tolist()
    assert sorted((c.slot_id, c.actual_start, c.actual_end) for c in chunks if not c.is_empty) == sorted(
        (p.slot_id, p.actual_start, p.actual_end) for p in pushes
    )
    for rank, stage in enumerate(stages):
        prefixes[rank] = stage.validate_forward(chunks, prefix_lengths=prefixes[rank])
    return chunks, rows.reshape(4, width, 640).transpose(1, 0, 2)


def slot_tokens(slot, positions):
    # A position- and slot-dependent pattern exposes cross-user and SP swaps.
    return (positions + 12457 * slot) % 98303 + 2


# Each group of 16 covers partials, full chunks and continuations. Slot IDs make the prompts distinct.
STAGE_LENGTHS = (1, 31, 32, 33, 127, 128, 129, 639, 640, 641, 2559, 2560, 2561, 5119, 5120, 7680)
BOUNDARY_LENGTHS = STAGE_LENGTHS * (FlashConfig.MAX_USERS // len(STAGE_LENGTHS))


def check_boundary_completions(records, *, lengths=BOUNDARY_LENGTHS):
    """Check both rank spans, slot ownership and ordering, including any packed continuations."""

    # A packed forward can interleave chunks or users. Each chunk must progress
    # through both ranks in order, and each layer must extend that slot's prefix.
    layers = FlashConfig.NUM_LAYERS
    ends = {(slot, start): min(start + CHUNK, n) for slot, n in enumerate(lengths) for start in range(0, n, CHUNK)}
    next_layer = dict.fromkeys(ends, 0)
    prefixes = [[0] * layers for _ in lengths]
    for event in records:
        slot, start, end = event.slot_id, event.pos_start, event.pos_end
        layer = event.layer_start
        if ends.get((slot, start)) != end:
            raise ValueError(f"Unexpected boundary completion range {event}")
        if not 0 <= layer < layers or event.layer_end != layer + 1:
            raise ValueError(f"Invalid boundary completion span {event}")
        if next_layer[slot, start] != layer or prefixes[slot][layer] != start:
            raise ValueError(f"Out-of-order boundary completion {event}")
        next_layer[slot, start] += 1
        prefixes[slot][layer] = end
    for chunk, layer in next_layer.items():
        if layer != layers:
            raise ValueError(f"Missing boundary completion for chunk {chunk} at layer {layer}")
    return len(ends)


def boundary_requests(width, lengths=BOUNDARY_LENGTHS):
    """Use explicit slot prompts if supplied, before flash_wire isolates the producer environment."""
    traces = os.environ.get("PREFILL_PRODUCER_SLOT_TRACES")
    with flash_wire(width, len(lengths)) as wire:
        return boundary_forwards(wire, traces, lengths)


def boundary_forwards(wire, traces=None, expected=BOUNDARY_LENGTHS):
    """Return the producer's actual records and uint32 rows in issue order."""
    if traces:
        cfg = producer._config_from_env()
        with patch.dict(os.environ, PREFILL_PRODUCER_SLOT_TRACES=traces):
            paths, lengths, pools = producer._resolve_slot_prompts(cfg)
        if tuple(lengths[i] for i in range(len(expected))) != expected:
            raise ValueError("Expected all boundary prompts in slot order")
        tokens = {i: pools[p] for i, p in paths.items()}
    else:
        tokens = {i: slot_tokens(i, np.arange(n)).tolist() for i, n in enumerate(expected)}
    forwards = []
    prefixes = [dict.fromkeys(tokens, 0) for _ in range(2)]
    for pushes in fixed_forwards(expected):
        chunks, rows = payload(wire, pushes, tokens, prefixes)
        for c, lane in zip(chunks, rows, strict=True):
            if c.is_empty:
                assert np.all(lane == 1)
                continue
            assert c.actual_start % CHUNK == 0
            n = c.actual_end - c.actual_start
            assert np.array_equal(lane.ravel()[:n], tokens[c.slot_id][c.actual_start : c.actual_end])
            assert np.all(lane.ravel()[n:] == producer.MTP_PAD_TOKEN_ID)
        # Restore the producer's [SP, 1, F * 640] payload, retaining the
        # UINT32_MAX pad word as sent to the embedding.
        forwards.append((chunks, rows.transpose(1, 0, 2).reshape(4, 1, -1)))
    assert prefixes == [dict(enumerate(expected))] * 2
    return forwards
