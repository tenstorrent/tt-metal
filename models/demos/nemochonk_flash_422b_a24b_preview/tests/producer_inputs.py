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
from models.demos.common.prefill.tests.test_prefill_producer_forwards import run as collect_forwards
from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block import forward_words
from models.demos.nemochonk_flash_422b_a24b_preview.tt.model_config import FlashConfig
from models.demos.nemochonk_flash_422b_a24b_preview.tt.stage import CHUNK, FlashStage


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
    manifests = Path(__file__).resolve().parents[2] / "deepseek_v3_d_p/tt/runners/manifests"
    filename = "mistral_5_flash_4x4" + ("_packed" if width == 4 else "") + ".json"
    return manifests / filename


def check_worker_descriptor(width, env):
    """The direct producer and timing probe must drain the same ring as the dedicated worker."""
    if path := os.getenv(model_descriptor.PATH_ENV):
        from models.demos.nemochonk_flash_422b_a24b_preview.scripts.audit_export import validate_descriptor

        validate_descriptor(
            json.loads(Path(path).read_text()),
            depth=int(env["PREFILL_MAX_SEQ_LEN"]),
            checkpoint=os.getenv("PREFILL_HF_MODEL") or os.getenv("M5_CHECKPOINT"),
            width=width,
            slots=int(env["PREFILL_NUM_USERS"]),
            service_id=os.environ["PREFILL_H2D_SERVICE_ID"],
        )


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
    try:
        with patch.dict(os.environ):
            for key in tuple(os.environ):
                if key.startswith("PREFILL_"):
                    del os.environ[key]
            os.environ.update(
                PREFILL_HF_MODEL=str(tests / "fixtures"),
                PREFILL_PRODUCER_MAX_REQUESTS=str(users),
                PREFILL_PRODUCER_INTERLEAVE="round_robin",
            )
            producer._apply_manifest_env(str(flash_manifest(width)))
            os.environ["PREFILL_NUM_USERS"] = str(users)
            producer._load_env_config()
            config = vars(producer.ADAPTER.load_hf_config())
            assert producer.FORWARD_CHUNKS == width and producer.NUM_ACK_LAYERS == 52
            stages = [FlashStage.build(config, rank, forward_chunks=width, users=users) for rank in range(2)]
            yield width, stages
    finally:
        producer._load_env_config(check_budget=False)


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
    cfg = producer._config_from_env()
    if traces:
        with patch.dict(os.environ, PREFILL_PRODUCER_SLOT_TRACES=traces):
            paths, lengths, pools = producer._resolve_slot_prompts(cfg)
        if tuple(lengths[i] for i in range(len(expected))) != expected:
            raise ValueError("Expected all boundary prompts in slot order")
        tokens = {i: pools[p] for i, p in paths.items()}
    else:
        tokens = {i: slot_tokens(i, np.arange(n)).tolist() for i, n in enumerate(expected)}
    cfg.slot_lengths = dict(enumerate(expected))
    forwards = []
    prefixes = [dict.fromkeys(tokens, 0) for _ in range(2)]

    batches, stats = collect_forwards(cfg)
    for pushes in batches:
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
    assert stats.completed == len(expected) and stats.total_chunks == sum((n + CHUNK - 1) // CHUNK for n in expected)
    assert prefixes == [cfg.slot_lengths] * 2
    return forwards
