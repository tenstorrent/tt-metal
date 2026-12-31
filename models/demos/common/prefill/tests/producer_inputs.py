# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Drive the Blaze producer in memory from an actual manifest or a test configuration."""

import json
import math
import os
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from models.demos.common.prefill.prefill_chunk import PrefillChunk, decode_forward_metadata
from models.demos.common.prefill.runners import model_descriptor
from models.demos.common.prefill.runners import prefill_producer as producer
from models.demos.deepseek_v3_d_p.tests.prefill_cases import get_case

# One 16-slot wave across tile, owner, chunk and continuation boundaries.
STAGE_LENGTHS = (1, 31, 32, 33, 127, 128, 129, 639, 640, 641, 2559, 2560, 2561, 5119, 5120, 7680)


def local_pages(mesh, table):
    """Use the serving reader and the actual local device identities for a published table."""
    from models.demos.common.prefill.runners.migration import local_device_map

    devices = local_device_map(mesh)

    def read(layer, slot, config_id, positions):
        return producer.read_chunks(table, devices, config_id, layer, slot, positions)

    return read


def resident_slot(monkeypatch, table, devices, trace, length, *, slot=0, rank=0, num_ranks=1):
    """Score a single resident slot, including the producer's rank-local result file."""
    monkeypatch.setattr(producer, "_read_device_map", lambda *args, **kwargs: devices)
    summary = trace / "verdicts"
    monkeypatch.setenv("PREFILL_PCC_SUMMARY_DIR", str(summary))
    for knob in ("PREFILL_PCC_GOLDEN_LEN", "PREFILL_KV_ERROR_BARS", "PREFILL_DUMP_KV_DIR"):
        monkeypatch.delenv(knob, raising=False)

    def verify():
        stats = SimpleNamespace(resident={slot: SimpleNamespace(real_len=length)})
        ok = producer._verify_resident_slots(table, stats, 0.99, {slot: trace}, rank=rank, num_ranks=num_ranks)
        verdict = json.loads((summary / f"rank{rank}.json").read_text())
        assert verdict["ok"] is ok and verdict["slots_checked"] == 1 and verdict["rank"] == rank
        return ok, verdict

    return verify


@contextmanager
def manifest_producer(manifest, **overrides):
    """Use the production manifest in isolation, restoring both the environment and producer globals."""
    try:
        with patch.dict(os.environ):
            for key in tuple(os.environ):
                if key.startswith("PREFILL_"):
                    del os.environ[key]
            os.environ.update(overrides)
            profile = producer._apply_manifest_env(str(manifest))
            producer._load_env_config()
            yield profile["env"]
    finally:
        producer._load_env_config(check_budget=False)


def run(cfg):
    forwards = []

    def push_fn(pushes):
        forwards.append(list(pushes))
        return 0.0

    stats = producer.run_schedule(cfg, push_fn=push_fn, now_fn=lambda: 0.0, sleep_fn=lambda s: None)
    return forwards, stats


def mixed_continuation(size):
    """Two chunks for one slot, a new user and room for an inactive fourth lane."""
    return [PrefillChunk(1, 0, size), PrefillChunk(1, size, size + 32), PrefillChunk(2, 0, 7)]


def checked_payload(pushes, tokens, width):
    """Check the token payload and decode the exact H2D bytes for both single and packed forwards."""
    rows, mtp, raw = producer._forward_payload(pushes, tokens.__getitem__)
    sp, size = producer.SP_FACTOR, producer.CHUNK_SIZE
    assert mtp is None and rows.shape == (sp, 1, width * size // sp)
    assert rows.dtype == np.uint32 and rows.nbytes == width * size * 4
    assert len(raw) == (12 if width == 1 else (2 + 3 * width) * 4)
    chunks = decode_forward_metadata(np.frombuffer(raw, dtype="<i4").tolist(), width)
    assert sorted((c.slot_id, c.actual_start, c.actual_end) for c in chunks if not c.is_empty) == sorted(
        (p.slot_id, p.actual_start, p.actual_end) for p in pushes
    )
    return chunks, rows, raw


def fixed_forwards(lengths):
    """Schedule one real request per slot for both host checks and worker probes."""
    cfg = replace(
        producer._config_from_env(),
        num_users=len(lengths),
        max_requests=len(lengths),
        duration_s=float("inf"),
        p_gap=0,
        p_burst=0,
        multi_turn_prob=0,
        interleave="round_robin",
        slot_lengths=dict(enumerate(lengths)),
    )
    batches, stats = run(cfg)
    chunks = sum(math.ceil(n / producer.CHUNK_SIZE) for n in lengths)
    assert stats.completed == len(lengths) and stats.total_chunks == chunks
    assert stats.total_pushes == len(batches)
    assert [stats.resident[i].real_len for i in range(len(lengths))] == list(lengths)
    return batches


def check_worker_descriptor(stage, width, env, checkpoint):
    """Match the dedicated worker before opening its producer and completion ring."""
    from models.demos.common.prefill.runners.layer_completion_ring_reader import scheduler_shm_name

    if not (path := os.getenv(model_descriptor.PATH_ENV)):
        return
    doc = json.loads(Path(path).read_text())
    service = os.environ["PREFILL_H2D_SERVICE_ID"]
    model = doc.get("model") if isinstance(doc, dict) else None
    name = model.get("id") if isinstance(model, dict) else None
    if (
        not isinstance(name, str)
        or not name.strip()
        or (checkpoint and Path(checkpoint).resolve() != Path(name).resolve())
    ):
        raise ValueError("live worker descriptor mismatch at model.id")
    expected = {
        "": dict(schema_version=model_descriptor.SCHEMA_VERSION, role="prefill"),
        "capacity": dict(max_slots=int(env["PREFILL_NUM_USERS"]), kv_depth=int(env["PREFILL_MAX_SEQ_LEN"])),
        "kv": dict(num_layers=sum(stage.layers), layer_begin=0, layer_end=sum(stage.layers), page_tokens=32),
        "prefill": dict(
            chunk_size=int(env["PREFILL_CHUNK_SIZE"]),
            sp_factor=int(env["PREFILL_SP"]),
            num_mtp_tokens=0,
            max_chunks_per_batch=width,
        ),
        "io": dict(service_id=service, ack_shm_name=scheduler_shm_name(service)),
    }
    for section, fields in expected.items():
        values = doc.get(section) if section else doc
        for key, expected_value in fields.items():
            value = values.get(key) if isinstance(values, dict) else None
            if type(value) is not type(expected_value) or value != expected_value or value == "":
                raise ValueError(f"live worker descriptor mismatch at {section}.{key}")


def configure_producer(monkeypatch, stage, checkpoint=None):
    """Match the reconnect client to the worker before submitting any runtime requests."""
    budget = int(os.environ["PREFILL_FORWARD_TOKENS_BUDGET"])
    width, tail = divmod(budget, int(stage.env()["PREFILL_CHUNK_SIZE"]))
    if tail or width not in stage.slots:
        raise ValueError(f"Unexpected {stage.name} forward token budget")
    env = stage.env(width)
    for suffix in ("CHUNK_SIZE", "SP", "TP", "MAX_SEQ_LEN", "LAYER_ACK_D2H", "NUM_USERS"):
        name = f"PREFILL_{suffix}"
        if os.environ.get(name, env[name]) != env[name]:
            raise ValueError(f"{name} does not match the worker manifest")
        monkeypatch.setenv(name, env[name])
    check_worker_descriptor(stage, width, env, os.getenv("PREFILL_HF_MODEL") or checkpoint)
    return width


CHUNK = 2560


def boundary_lengths(users):
    # Pick the last cases for a short wave so it still includes a multi-chunk continuation.
    return (STAGE_LENGTHS * math.ceil(users / len(STAGE_LENGTHS)))[-users:]


@contextmanager
def stage_wire(name, width, users=None):
    case = get_case(name)
    users = case.STAGE.slots[width] if users is None else users
    source = getattr(case, "CONFIG", None)
    with manifest_producer(
        case.STAGE.manifest(width),
        PREFILL_NUM_USERS=str(users),
        PREFILL_PRODUCER_MAX_REQUESTS=str(users),
        PREFILL_PRODUCER_INTERLEAVE="round_robin",
        **({"PREFILL_HF_MODEL": str(source)} if source else {}),
    ):
        assert producer.FORWARD_CHUNKS == width and producer.NUM_ACK_LAYERS == sum(case.STAGE.layers)
        assert producer._config_from_env().num_users == users
        factory = getattr(case, "forward_validators", None)
        yield width, factory(producer.ADAPTER, width, users) if factory else ()


def input_row(tokens, size=CHUNK):
    """Use the producer's pad words, viewed as int32 for the shared runtime's make_forward_input."""
    if len(tokens) > size:
        raise ValueError("A token row cannot exceed its chunk size")
    if len(tokens) == size:
        return tokens
    # Only live chunks carry an actual prompt length. Inactive lanes use token 1 throughout.
    words = producer._pool_slice(tokens, 0, size, len(tokens) if tokens else None)
    return np.asarray(words, dtype=np.uint32).view(np.int32).tolist()


def advance_prefixes(validators, chunks, prefixes):
    before = prefixes.copy()
    for c in chunks:
        if not c.is_empty:
            assert prefixes[c.slot_id] == c.actual_start < c.actual_end
            prefixes[c.slot_id] = c.actual_end
    for stage in validators:
        assert stage.validate_forward(chunks, prefix_lengths=before.copy()) == prefixes


def payload(wire, pushes, tokens, prefixes):
    from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block import forward_words

    width, stages = wire
    chunks, rows, raw = checked_payload(pushes, tokens, width)
    assert forward_words(chunks, width) == np.frombuffer(raw, dtype="<u4").tolist()
    advance_prefixes(stages, chunks, prefixes)
    return chunks, rows.reshape(4, width, 640).transpose(1, 0, 2)


def slot_tokens(slot, positions):
    # A position- and slot-dependent pattern exposes cross-user and SP swaps.
    return (positions + 12457 * slot) % 98303 + 2


def check_boundary_completions(records, lengths, layers):
    """Check both rank spans, slot ownership and ordering, including any packed continuations."""

    # A packed forward can interleave chunks or users. Each chunk must progress
    # through both ranks in order, and each layer must extend that slot's prefix.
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


def boundary_forwards(wire, expected, traces=None):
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
    prefixes = dict.fromkeys(tokens, 0)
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
    assert prefixes == dict(enumerate(expected))
    return forwards
