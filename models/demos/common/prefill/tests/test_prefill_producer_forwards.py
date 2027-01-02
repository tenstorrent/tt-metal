# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The reference producer's forward schedule and H2D payloads, at one chunk per forward (unchanged
pushes and bytes) and packed (every forward meets the order contract)."""

import json
import math
import os
import random
import struct
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from models.demos.common.prefill.chunk_layout import pack_forward_tokens, rotated_chunk_real_counts
from models.demos.common.prefill.media.stub_keys import stub_media_key
from models.demos.common.prefill.prefill_chunk import (
    EMPTY_CHUNK,
    MediaRef,
    PrefillChunk,
    decode_media_refs,
    metadata_size_bytes,
    pad_chunks,
    validate_chunks,
)
from models.demos.common.prefill.runners import prefill_producer as producer
from models.demos.common.prefill.tests.producer_inputs import (
    CHUNK,
    advance_prefixes,
    boundary_forwards,
    boundary_lengths,
    check_boundary_completions,
    checked_payload,
    configure_producer,
    fixed_forwards,
    input_row,
    manifest_producer,
    payload,
    run,
    slot_tokens,
    stage_wire,
)
from models.demos.deepseek_v3_d_p.tests.prefill_cases import TWO_STAGE_MODELS, get_case, stage_widths

C = 1024
MAX_SEQ_LEN = 8 * C


@pytest.fixture
def env(monkeypatch):
    def set_env(forward_chunks=1, sp=8):
        monkeypatch.setattr(producer, "CHUNK_SIZE", C)
        monkeypatch.setattr(producer, "MAX_SEQ_LEN", MAX_SEQ_LEN)
        monkeypatch.setattr(producer, "SP_FACTOR", sp)
        monkeypatch.setattr(producer, "MTP_LEVELS", 0)
        monkeypatch.setattr(producer, "FORWARD_CHUNKS", forward_chunks)

    return set_env


def make_cfg(**kw):
    base = dict(
        num_users=3,
        chunks_min=1,
        chunks_max=4,
        max_requests=6,
        duration_s=float("inf"),
        p_gap=0.0,
        p_burst=0.0,
        gap_ms=(200.0, 2000.0),
        mid_chunk_end_prob=0.0,
        seed=0,
        verify=False,
        pcc_threshold=0.9,
    )
    base.update(kw)
    return producer.ProducerConfig(**base)


# run_schedule pushes (slot, chunk_idx, start, end, actual_isl) recorded before packed forwards existed.
RECORDED = {
    "random_gap_burst_mid_multiturn": (
        dict(
            num_users=3,
            max_requests=6,
            p_gap=0.2,
            p_burst=0.3,
            mid_chunk_end_prob=0.5,
            multi_turn_prob=0.5,
            seed=7,
            interleave="random",
        ),
        [
            (0, 0, 0, 1024, 3072),
            (2, 0, 0, 1024, 1024),
            (2, 0, 0, 1024, 1024),
            (2, 0, 1024, 2048, 2192),
            (2, 1, 2048, 2192, 2192),
            (2, 0, 2176, 3200, 3663),
            (2, 1, 3200, 3663, 3663),
            (1, 0, 0, 1024, 4096),
            (1, 1, 1024, 2048, 4096),
            (1, 2, 2048, 3072, 4096),
            (0, 1, 1024, 2048, 3072),
            (0, 2, 2048, 3072, 3072),
            (1, 3, 3072, 4096, 4096),
        ],
    ),
    "round_robin_burst_mid": (
        dict(
            num_users=2,
            chunks_min=2,
            chunks_max=3,
            max_requests=4,
            p_burst=0.5,
            mid_chunk_end_prob=0.3,
            seed=1,
            interleave="round_robin",
        ),
        [
            (0, 0, 0, 1024, 2048),
            (1, 0, 0, 1024, 1540),
            (1, 1, 1024, 1540, 1540),
            (1, 0, 0, 1024, 2018),
            (0, 1, 1024, 2048, 2048),
            (1, 1, 1024, 2018, 2018),
            (0, 0, 0, 1024, 3072),
            (0, 1, 1024, 2048, 3072),
            (0, 2, 2048, 3072, 3072),
        ],
    ),
    "random_multiturn": (
        dict(
            num_users=4,
            chunks_max=3,
            max_requests=7,
            mid_chunk_end_prob=0.6,
            multi_turn_prob=0.7,
            seed=1234,
            interleave="random",
        ),
        [
            (2, 0, 0, 660, 660),
            (1, 0, 0, 1024, 2362),
            (0, 0, 0, 1024, 1955),
            (1, 1, 1024, 2048, 2362),
            (3, 0, 0, 13, 13),
            (0, 1, 1024, 1955, 1955),
            (1, 2, 2048, 2362, 2362),
            (3, 0, 0, 1024, 2479),
            (3, 1, 1024, 2048, 2479),
            (2, 0, 640, 1664, 2688),
            (2, 1, 1664, 2688, 2688),
            (0, 0, 1952, 2976, 4000),
            (3, 2, 2048, 2479, 2479),
            (0, 1, 2976, 4000, 4000),
        ],
    ),
}


@pytest.mark.parametrize("name", RECORDED)
def test_single_chunk_schedule_unchanged(env, name):
    env(forward_chunks=1)
    kw, expected = RECORDED[name]
    forwards, stats = run(make_cfg(**kw))
    assert all(len(f) == 1 for f in forwards)
    assert [tuple(f[0]) for f in forwards] == expected
    assert stats.total_pushes == stats.total_chunks == len(expected)


@pytest.mark.parametrize("start", [0, 2 * C, 2 * C + 96, 3 * C + 512])
def test_single_chunk_payload_unchanged(env, start):
    env(forward_chunks=1)
    pool = list(range(10, 10 + 5 * C))
    isl = start + C - 100
    rows, mtp, metadata = producer._forward_payload([producer.ChunkPush(2, 0, start, isl, isl)], lambda s: pool)
    assert np.array_equal(rows, producer._h2d_rows(producer._chunk_slice(pool, start, isl), start))
    assert mtp is None
    assert metadata == struct.pack("<3I", 2, start, isl)


def test_single_chunk_shutdown_unchanged(env):
    env(forward_chunks=1)
    rows, mtp, metadata = producer._shutdown_payload()
    assert np.array_equal(rows, producer._h2d_rows(producer._chunk_slice([], 0)))
    assert mtp is None
    assert metadata == struct.pack("<iii", -1, -1, -1)


def test_packed_payload(env):
    forward_chunks, sp = 4, 8
    env(forward_chunks=forward_chunks, sp=sp)
    pools = {0: list(range(100_000, 100_000 + 4 * C)), 1: list(range(200_000, 200_000 + 4 * C))}
    pushes = [
        producer.ChunkPush(1, 2, 2 * C + 96, 3 * C + 96, 3 * C + 500),
        producer.ChunkPush(1, 3, 3 * C + 96, 3 * C + 500, 3 * C + 500),
        producer.ChunkPush(0, 0, 0, C, 2 * C),
    ]
    chunks, rows, _ = checked_payload(pushes, pools, forward_chunks)
    # Runs ending in a partial chunk go last, whole, so its pad rows fall past the MoE dispatch loop's bound and each
    # slot's chunks stay one run.
    pushes = [pushes[2], pushes[0], pushes[1]]
    validate_chunks(chunks, chunk_size=C, forward_chunks=forward_chunks, num_users=2, max_seq_len=MAX_SEQ_LEN)
    assert chunks == [PrefillChunk(p.slot_id, p.actual_start, p.actual_end) for p in pushes] + [EMPTY_CHUNK]
    s = C // sp
    for k, p in enumerate(pushes):
        chunk = producer._h2d_rows(
            producer._chunk_slice(pools[p.slot_id], p.actual_start, p.actual_isl), p.actual_start
        )
        assert np.array_equal(rows[:, :, k * s : (k + 1) * s], chunk)
    assert np.all(rows[:, :, 3 * s :] == 1)

    rows, _, metadata = producer._shutdown_payload()
    assert rows.shape == (sp, 1, forward_chunks * C // sp)
    assert metadata == struct.pack(f"<{2 + 3 * forward_chunks}i", *[-1] * (2 + 3 * forward_chunks))


def check_packed_run(forwards, stats, cfg):
    f = cfg.forward_chunks
    last = {}  # slot -> its last ChunkPush
    for i, pushes in enumerate(forwards):
        assert 1 <= len(pushes) <= f
        chunks = pad_chunks([PrefillChunk(p.slot_id, p.actual_start, p.actual_end) for p in pushes], f)
        validate_chunks(chunks, chunk_size=C, forward_chunks=f, num_users=cfg.num_users, max_seq_len=MAX_SEQ_LEN)
        for p in pushes:
            prev = last.get(p.slot_id)
            if p.chunk_idx == 0:
                assert (
                    prev is None or prev.actual_end == prev.actual_isl
                ), f"forward {i}: {p} starts before {prev} ended"
                assert (
                    p.actual_start == 0 or p.actual_start == prev.actual_isl // 32 * 32
                ), f"forward {i}: {p} resumes off-tile"
            else:
                assert (p.chunk_idx, p.actual_start) == (
                    prev.chunk_idx + 1,
                    prev.actual_end,
                ), f"forward {i}: {p} after {prev}"
                assert p.actual_isl == prev.actual_isl
            assert p.actual_end == min(p.actual_start + C, p.actual_isl)
            last[p.slot_id] = p
        if len(pushes) < f:
            # Short only when no slot had more: each run ends its request and absent slots are idle for good.
            assert all(p.actual_end == p.actual_isl for p in pushes if p is last[p.slot_id])
            present = {p.slot_id for p in pushes}
            assert all(p.slot_id in present for later in forwards[i + 1 :] for p in later)
    assert {s: fill.real_len for s, fill in stats.resident.items()} == {s: p.actual_end for s, p in last.items()}
    assert stats.total_pushes == len(forwards)
    assert stats.total_chunks == sum(len(p) for p in forwards)


@pytest.mark.parametrize("forward_chunks", [1, 2])
def test_payload_lists_media(env, monkeypatch, forward_chunks):
    env(forward_chunks=forward_chunks)
    monkeypatch.setattr(producer, "MEDIA_MAX_REFS", 2)
    monkeypatch.setattr(producer, "MEDIA", [(1000, 100), (3000, 10)])
    pool = list(range(2 * C))
    pushes = [producer.ChunkPush(0, k, k * C, (k + 1) * C, 2 * C) for k in range(2)]
    image = (1000, 1100, stub_media_key(100, 0))
    if forward_chunks == 1:
        forwards = [([p], [MediaRef(0, *image)]) for p in pushes]
    else:
        forwards = [(pushes, [MediaRef(0, *image), MediaRef(1, *image)])]
    for forward, refs in forwards:
        _, _, metadata = producer._forward_payload(forward, lambda slot_id: pool)
        assert decode_media_refs(metadata, forward_chunks, 2) == refs


def test_payload_sends_the_engines_rope_offset(env, monkeypatch):
    """Each chunk's offset sums max(h, w) - h*w over the request's images ended before it, with the stub's grids."""
    env()
    monkeypatch.setattr(producer, "ROPE_OFFSET", True)
    monkeypatch.setattr(producer, "MEDIA_MAX_REFS", 2)
    monkeypatch.setattr(producer, "MEDIA", [(C - 576, 576), (C + 100, 10)])  # 24x24 ending where chunk 2 starts; 2x5
    pool = list(range(3 * C))
    pushes = [producer.ChunkPush(0, k, k * C, (k + 1) * C, 3 * C) for k in range(3)]
    metadata = [producer._forward_payload([p], lambda slot_id: pool)[2] for p in pushes]
    assert [struct.unpack_from("<4i", m)[3] for m in metadata] == [0, 24 - 576, 24 - 576 + 5 - 10]


def test_payload_refuses_overlapping_media(env, monkeypatch, expect_error):
    env()
    monkeypatch.setattr(producer, "MEDIA_MAX_REFS", 2)
    monkeypatch.setattr(producer, "MEDIA", [(100, 50), (120, 10)])
    with expect_error(ValueError, "overlaps"):
        producer._forward_payload([producer.ChunkPush(0, 0, 0, C, C)], lambda slot_id: list(range(C)))


@pytest.mark.parametrize("forward_chunks", [1, 2])
def test_media_metadata_keeps_its_size_without_images(env, monkeypatch, forward_chunks):
    """With media on, a forward with no image and the shutdown sentinel are as long as the runner's H2D metadata."""
    env(forward_chunks=forward_chunks)
    monkeypatch.setattr(producer, "MEDIA_MAX_REFS", 2)
    monkeypatch.setattr(producer, "MEDIA", [(3 * C, 10)])  # past this request's prompt
    _, _, metadata = producer._forward_payload([producer.ChunkPush(0, 0, 0, C, C)], lambda slot_id: list(range(C)))
    assert len(metadata) == len(producer._shutdown_payload()[2]) == metadata_size_bytes(forward_chunks, 2)


def test_payload_skips_media_past_the_prompt(env, monkeypatch):
    env()
    monkeypatch.setattr(producer, "MEDIA_MAX_REFS", 2)
    monkeypatch.setattr(producer, "MEDIA", [(100, 50), (C - 60, 100)])
    _, _, metadata = producer._forward_payload([producer.ChunkPush(0, 0, 0, C - 10, C - 10)], lambda s: list(range(C)))
    assert decode_media_refs(metadata, 1, 2) == [MediaRef(0, 100, 150, stub_media_key(50, 0))]


@pytest.mark.parametrize(
    "media, max_refs, message",
    [
        ("100", "2", "want start:num_tokens"),
        ("-5:10", "2", "want start:num_tokens"),
        ("100:0", "2", "want start:num_tokens"),
        ("300:10,100:10", "2", "sorted and not overlap"),
        ("100:50,120:10", "2", "sorted and not overlap"),
        ("1000:30", "2", "past PREFILL_MAX_SEQ_LEN"),
        ("100:10,200:10", "1", "PREFILL_MEDIA_MAX_REFS >= 2"),
    ],
)
def test_media_config_rejected_up_front(monkeypatch, expect_error, media, max_refs, message):
    for name in (
        "SP_FACTOR",
        "CHUNK_SIZE",
        "FORWARD_CHUNKS",
        "MAX_SEQ_LEN",
        "H2D_METADATA_SIZE_BYTES",
        "MEDIA",
        "MEDIA_MAX_REFS",
    ):
        monkeypatch.setattr(producer, name, getattr(producer, name))  # restored after the reload below
    monkeypatch.setenv("PREFILL_MAX_SEQ_LEN", "1024")
    monkeypatch.setenv("PREFILL_PRODUCER_MEDIA", media)
    monkeypatch.setenv("PREFILL_MEDIA_MAX_REFS", max_refs)
    with expect_error(AssertionError, message):
        producer._load_env_config(check_budget=False)


def test_media_config_needs_max_refs(monkeypatch, expect_error):
    for name in (
        "SP_FACTOR",
        "CHUNK_SIZE",
        "FORWARD_CHUNKS",
        "MAX_SEQ_LEN",
        "H2D_METADATA_SIZE_BYTES",
        "MEDIA",
        "MEDIA_MAX_REFS",
    ):
        monkeypatch.setattr(producer, name, getattr(producer, name))  # restored after the reload below
    monkeypatch.setenv("PREFILL_PRODUCER_MEDIA", "100:50")
    monkeypatch.delenv("PREFILL_MEDIA_MAX_REFS", raising=False)
    with expect_error(AssertionError, "PREFILL_MEDIA_MAX_REFS"):
        producer._load_env_config(check_budget=False)
    monkeypatch.setenv("PREFILL_MEDIA_MAX_REFS", "-1")
    with expect_error(AssertionError, "must be >= 0"):
        producer._load_env_config(check_budget=False)


@pytest.mark.parametrize("interleave", ["round_robin", "random"])
@pytest.mark.parametrize("forward_chunks", [2, 4])
def test_packed_schedule(env, forward_chunks, interleave):
    env(forward_chunks=forward_chunks)
    for seed in range(50):
        gen = torch.Generator().manual_seed(seed)
        num_users = int(torch.randint(3, 6, (1,), generator=gen))
        cfg = make_cfg(
            num_users=num_users,
            chunks_max=6,
            max_requests=num_users + int(torch.randint(0, 7, (1,), generator=gen)),
            p_gap=0.1,
            mid_chunk_end_prob=0.5,
            multi_turn_prob=0.5,
            seed=seed,
            interleave=interleave,
            forward_chunks=forward_chunks,
        )
        forwards, stats = run(cfg)
        check_packed_run(forwards, stats, cfg)
        assert stats.completed == cfg.max_requests


@pytest.mark.parametrize("interleave", ["round_robin", "random"])
@pytest.mark.parametrize("forward_chunks", [2, 3, 4, 8])
def test_packed_schedule_fills_forwards(env, forward_chunks, interleave):
    env(forward_chunks=forward_chunks)
    for seed in range(20):
        cfg = make_cfg(
            num_users=4,
            chunks_max=7,
            max_requests=4,
            mid_chunk_end_prob=0.5,
            seed=seed,
            interleave=interleave,
            forward_chunks=forward_chunks,
        )
        forwards, stats = run(cfg)
        check_packed_run(forwards, stats, cfg)
        assert len(forwards) == math.ceil(stats.total_chunks / forward_chunks)
        for pushes in forwards:
            ends = [p for i, p in enumerate(pushes) if i + 1 == len(pushes) or pushes[i + 1].slot_id != p.slot_id]
            partial = [p.actual_end < p.actual_start + C for p in ends]
            assert partial == sorted(partial), f"partial-ending run before a full-ending one: {pushes}"


def test_round_robin_rotates_first_slot(env):
    env(forward_chunks=2)
    cfg = make_cfg(num_users=3, chunks_min=6, chunks_max=6, max_requests=3, interleave="round_robin", forward_chunks=2)
    forwards, _ = run(cfg)
    assert [[p.slot_id for p in f] for f in forwards[:3]] == [[0, 0], [1, 1], [2, 2]]


@pytest.mark.parametrize("interleave", ["round_robin", "random"])
def test_packed_respects_max_requests(env, interleave):
    env(forward_chunks=4)
    cfg = make_cfg(num_users=3, chunks_max=1, max_requests=1, interleave=interleave, forward_chunks=4)
    forwards, stats = run(cfg)
    assert stats.completed == 1
    assert [[p.slot_id for p in f] for f in forwards] == [[0]]


def test_an_m_rope_model_with_media_sends_the_offset_word(monkeypatch):
    for name in (
        "FORWARD_CHUNKS",
        "H2D_METADATA_SIZE_BYTES",
        "MEDIA",
        "MEDIA_MAX_REFS",
        "ROPE_OFFSET",
        "ADAPTER",
        "PASS_SCHEDULE",
        "NUM_LAYERS",
        "NUM_ACK_LAYERS",
        "MTP_LEVELS",
        "MTP_DECODE_LEVELS",
    ):
        monkeypatch.setattr(producer, name, getattr(producer, name))  # restored after the reload below
    adapter = SimpleNamespace(supports_rope_offset=True, pipeline_schedule=lambda: None)
    adapter.model_config = SimpleNamespace(NUM_LAYERS=1)
    monkeypatch.setattr(producer, "selected_adapter", lambda: adapter)
    monkeypatch.setenv("PREFILL_MODEL", "glm_5_4")
    monkeypatch.setenv("PREFILL_MEDIA_MAX_REFS", "4")
    monkeypatch.delenv("PREFILL_FORWARD_TOKENS_BUDGET", raising=False)
    producer._load_env_config()
    assert producer.ROPE_OFFSET and producer.H2D_METADATA_SIZE_BYTES == metadata_size_bytes(1, 4, rope_offset=True)


def test_import_config_defers_budget_check(monkeypatch, expect_error):
    for name in (
        "SP_FACTOR",
        "CHUNK_SIZE",
        "MAX_SEQ_LEN",
        "FORWARD_CHUNKS",
        "H2D_METADATA_SIZE_BYTES",
        "MEDIA",
        "MEDIA_MAX_REFS",
    ):
        monkeypatch.setattr(producer, name, getattr(producer, name))  # restored after the reloads below
    monkeypatch.delenv("PREFILL_CHUNK_SIZE", raising=False)
    monkeypatch.setenv("PREFILL_MODEL", "glm_5_3")
    monkeypatch.setenv("PREFILL_FORWARD_TOKENS_BUDGET", str(8 * C))
    producer._load_env_config(check_budget=False)  # the import-time call, before a manifest sets the chunk size
    with expect_error(AssertionError, "PREFILL_FORWARD_TOKENS_BUDGET"):
        producer._load_env_config()
    monkeypatch.setenv("PREFILL_CHUNK_SIZE", str(2 * C))
    producer._load_env_config()
    assert producer.FORWARD_CHUNKS == 4


def test_packed_rejects_burst(env, expect_error):
    env(forward_chunks=2)
    with expect_error(AssertionError, "p_burst"):
        run(make_cfg(p_burst=0.5, forward_chunks=2))


def test_slot_lengths_from_env(monkeypatch, expect_error):
    monkeypatch.setattr(producer, "MAX_SEQ_LEN", 32768)
    monkeypatch.setattr(producer, "CHUNK_SIZE", 2048)
    monkeypatch.delenv("PREFILL_PRODUCER_SLOT_LENGTHS", raising=False)
    assert producer._slot_lengths_from_env(4, 16) is None
    monkeypatch.setenv("PREFILL_PRODUCER_SLOT_LENGTHS", "32768,2048")
    assert producer._slot_lengths_from_env(4, 16) == {0: 32768, 1: 2048}  # slots 2 and 3 keep random lengths
    # 32769: past 16 chunks; "²" is a Unicode digit int() rejects.
    for bad in ("1,2,3,4,5", "2048,abc", "2048,0", "2048,", "32769", "2048,²"):
        monkeypatch.setenv("PREFILL_PRODUCER_SLOT_LENGTHS", bad)
        with expect_error(ValueError, "PREFILL_PRODUCER_SLOT_LENGTHS"):
            producer._slot_lengths_from_env(4, 16)
    # The last chunk is padded: the cache holds only whole chunks, so the longest slot is a whole-chunk multiple.
    chunk, cache = 5 * C, 51 * 5 * C + 1  # 51 whole chunks plus a remainder the padded last chunk cannot use
    monkeypatch.setattr(producer, "CHUNK_SIZE", chunk)
    monkeypatch.setattr(producer, "MAX_SEQ_LEN", cache)
    monkeypatch.setenv("PREFILL_PRODUCER_SLOT_LENGTHS", str(51 * chunk))
    assert producer._slot_lengths_from_env(1, 51) == {0: 51 * chunk}
    monkeypatch.setenv("PREFILL_PRODUCER_SLOT_LENGTHS", str(51 * chunk + 1))
    with expect_error(ValueError, "PREFILL_PRODUCER_SLOT_LENGTHS"):
        producer._slot_lengths_from_env(1, 51)


def test_slot_lengths_next_turn_needs_whole_chunks(env):
    env()
    cfg = make_cfg(slot_lengths={0: 3 * C - 100})
    slot = producer._Slot(0)
    # 5C + 100 + (3C - 100) == MAX_SEQ_LEN, but the padded last chunk would end at 8C + 100: start over.
    producer._new_request(slot, 1, cfg, random.Random(0), prefix_len=5 * C + 100, turn_idx=1)
    assert (slot.prefix_len, slot.turn_idx, slot.target_chunks) == (0, 0, 3)
    producer._new_request(slot, 2, cfg, random.Random(0), prefix_len=5 * C, turn_idx=1)  # 3 whole chunks fit
    assert (slot.prefix_len, slot.turn_idx, slot.actual_isl) == (5 * C, 1, 8 * C - 100)


def test_resolve_slot_prompts_keeps_slot_lengths(env, monkeypatch, expect_error):
    env()
    cfg = make_cfg(slot_lengths={0: 2 * C})
    # migration_driver takes _resolve_slot_prompts' lengths as they are, so the shared-trace branch returns them.
    monkeypatch.delenv("PREFILL_PRODUCER_SLOT_TRACES", raising=False)
    monkeypatch.setattr(producer, "resolve_trace_dir", lambda d: d)
    monkeypatch.setattr(producer, "_load_token_pool", lambda trace, n: n)
    monkeypatch.setattr(producer, "load_trace_token_ids", lambda trace, n=None: [0] * (3 * C))
    assert producer._resolve_slot_prompts(cfg)[1] == {0: 2 * C}
    # Past the trace the pool would repeat it, with no golden for the repeated tokens.
    with expect_error(ValueError, "PREFILL_PRODUCER_SLOT_LENGTHS"):
        producer._resolve_slot_prompts(make_cfg(slot_lengths={0: 2 * C, 1: 3 * C + 1}))
    # Per-slot traces set each slot's length, so they would silently override PREFILL_PRODUCER_SLOT_LENGTHS.
    monkeypatch.setenv("PREFILL_PRODUCER_SLOT_TRACES", "/no/such/trace")
    with expect_error(ValueError, "PREFILL_PRODUCER_SLOT_TRACES"):
        producer._resolve_slot_prompts(cfg)


@pytest.mark.parametrize("forward_chunks", [1, 2, 4])
def test_packed_forward_mtp_blocks(env, monkeypatch, forward_chunks):
    """With MTP a forward's lookahead is one num_mtp_tokens block per chunk position after every chunk's ids: block k
    is what a one-chunk forward of chunk k sends, an empty position's is all pad, and one chunk per forward sends
    exactly today's block."""
    env(forward_chunks=forward_chunks)
    levels = 2
    monkeypatch.setattr(producer, "MTP_LEVELS", levels)
    sp, n_mtp = 8, producer.num_mtp_tokens(levels)
    pools = {s: list(range(1000 * (s + 1), 1000 * (s + 1) + MAX_SEQ_LEN)) for s in range(3)}
    # A full chunk whose prompt continues, a full chunk that ends its prompt one token later, a partial one.
    pushes = [
        producer.ChunkPush(0, 0, 0, C, 3 * C),
        producer.ChunkPush(1, 1, C, 2 * C, 2 * C + 1),
        producer.ChunkPush(2, 0, 0, 700, 700),
    ][:forward_chunks]
    rows, mtp, _ = producer._forward_payload(pushes, pools.get)
    assert rows.shape == (sp, 1, forward_chunks * C // sp)
    assert mtp.shape == (sp, 1, forward_chunks * n_mtp) and mtp.dtype == np.uint32
    ordered = producer._partial_runs_last(pushes)
    for k in range(forward_chunks):
        block = mtp[:, :, k * n_mtp : (k + 1) * n_mtp]
        if k < len(ordered):
            p = ordered[k]
            expected = producer._mtp_rows(pools[p.slot_id], p.actual_start, p.actual_isl, actual_end=p.actual_end)
            np.testing.assert_array_equal(block, expected)
        else:
            assert (block == producer.MTP_PAD_TOKEN_ID).all()
    if forward_chunks == 1:
        p = pushes[0]
        np.testing.assert_array_equal(
            mtp, producer._mtp_rows(pools[p.slot_id], p.actual_start, p.actual_isl, actual_end=p.actual_end)
        )


def test_packed_shutdown_payload_has_every_mtp_block(env, monkeypatch):
    env(forward_chunks=4)
    monkeypatch.setattr(producer, "MTP_LEVELS", 1)
    rows, mtp, _ = producer._shutdown_payload()
    assert mtp.shape == (8, 1, 4 * producer.num_mtp_tokens(1))


def test_glm54_multi_turn_resume_requires_valid_sliding_window_cache(env, monkeypatch, expect_error):
    from models.demos.deepseek_v3_d_p.tt.runners.adapters.glm_5_4 import GLM54Adapter

    env()
    monkeypatch.setattr(producer, "ADAPTER", GLM54Adapter())

    def turns(length):
        return run(make_cfg(num_users=1, max_requests=2, slot_lengths={0: length}, multi_turn_prob=1.0))[0]

    # At 159 the ring starts at 31. Resuming from 128 would read positions 1..30 from the wrong turn.
    with expect_error(ValueError, "cannot resume at 128 after 159 tokens"):
        turns(159)
    for length, resume in [(96, 96), (127, 96), (129, 128), (160, 160)]:
        assert turns(length)[1][0].actual_start == resume


@pytest.mark.parametrize(
    "profile,model,width",
    [
        ("glm53_4x4", "glm_5_3", 1),
        ("glm53_4x4_packed4", "glm_5_3", 4),
        ("kimi_k3_1", "kimi_k3_1", 1),
        ("kimi_k3_1_packed", "kimi_k3_1", 4),
        ("mistral_large_4_4x4", "mistral_large_4", 1),
        ("mistral_5_flash_4x4", "mistral_5_flash", 1),
        ("mistral_5_flash_4x4_packed", "mistral_5_flash", 4),
    ],
)
def test_4x4_producer(profile, model, width, expect_error, monkeypatch):
    """The 1M context and the decode handoff end at different cuts in the last physical chunk."""
    manifests = Path(__file__).resolve().parents[3] / "deepseek_v3_d_p/tt/runners/manifests"
    with manifest_producer(manifests / f"{profile}.json") as env:
        cfg = producer._config_from_env()
        assert producer.ADAPTER.name == model and cfg.forward_chunks == width
        assert producer.NUM_ACK_LAYERS == producer.ADAPTER.model_config.NUM_LAYERS
        assert producer.SP_FACTOR == int(env["PREFILL_TP"]) == 4
        assert "PREFILL_SP_AXIS" not in env and all(isinstance(v, str) for v in env.values())
        assert env["PREFILL_USE_TRACE"] == env["PREFILL_LAYER_ACK_D2H"] == env["PREFILL_TP_SHARD_KV"] == "1"
        # Align to a full 2,560-token chunk and to 16 chips x 32 tokens x 8 DRAM banks.
        assert producer.CHUNK_SIZE == 2560 and producer.MAX_SEQ_LEN == 1_064_960
        for length, count, tail in [
            (1, 1, 1),
            (50000, 20, 1360),
            (51200, 20, 2560),
            (1048512, 410, 1472),
            (1048576, 410, 1536),
        ]:
            forwards = fixed_forwards([length])
            chunks = [p for ps in forwards for p in ps]
            assert [len(ps) for ps in forwards] == [min(width, count - i) for i in range(0, count, width)]
            assert [p.actual_start for p in chunks] == list(range(0, length, 2560))
            assert all(p.actual_isl == length and p.slot_id == 0 for p in chunks)
            assert chunks[-1].actual_end == length and chunks[-1].actual_start == length - tail
        if cfg.logical_context_tokens:
            with expect_error(ValueError, "logical context"):
                fixed_forwards([cfg.logical_context_tokens + 1])
            # A physical cache can extend beyond the model's context. Neither a warm-up
            # nor a declared slot length may consume the alignment padding.
            with monkeypatch.context() as patch:
                patch.setenv(
                    "PREFILL_PRODUCER_WARMUP_CHUNKS", str(cfg.logical_context_tokens // producer.CHUNK_SIZE + 1)
                )
                with expect_error(ValueError, "Warmup exceeds"):
                    producer._config_from_env()
                patch.delenv("PREFILL_PRODUCER_WARMUP_CHUNKS")
                patch.setenv("PREFILL_PRODUCER_SLOT_LENGTHS", str(cfg.logical_context_tokens + 1))
                with expect_error(ValueError, "logical context"):
                    producer._config_from_env()


@pytest.mark.parametrize("forward_chunks", [1, 4])
def test_recurrent_turns_preserve_every_committed_token(env, forward_chunks, expect_error):
    env(forward_chunks)
    cfg = make_cfg(
        num_users=1,
        max_requests=24,
        forward_chunks=forward_chunks,
        chunks_min=1,
        chunks_max=2,
        multi_turn_prob=1.0,
        mid_chunk_end_prob=1.0,
        logical_context_tokens=4 * C + 128,
        requires_exact_prefix=True,
    )
    forwards, stats = run(cfg)
    previous = 0
    resumed = False
    for ps in forwards:
        for p in ps:
            assert p.actual_start in (0, previous)
            assert p.actual_start < p.actual_end <= cfg.logical_context_tokens
            assert p.actual_end % 32 == 0
            resumed |= p.actual_start > 0 and p.chunk_idx == 0
            previous = p.actual_end
    assert resumed and stats.completed == cfg.max_requests
    cfg.slot_lengths = {0: 2 * C + 32}
    forwards, _ = run(cfg)
    starts = [p.actual_start for ps in forwards for p in ps if p.chunk_idx == 0]
    assert starts[:3] == [0, 2 * C + 32, 0]
    # Physical padding fits a whole chunk when only half a chunk of context remains.
    cfg.logical_context_tokens = 4 * C
    cfg.slot_lengths = {0: C // 2}
    forwards, _ = run(cfg)
    assert [p.actual_start for ps in forwards for p in ps] == list(range(0, 4 * C, C // 2)) * 3
    cfg.slot_lengths = {0: C + 1}
    with expect_error(ValueError, "32-token boundary"):
        run(cfg)


def test_recurrent_validator_rejects_capped_prefix(monkeypatch, expect_error):
    from types import SimpleNamespace

    monkeypatch.setattr(producer, "ADAPTER", SimpleNamespace(requires_exact_prefix=True))
    monkeypatch.setenv("PREFILL_PCC_GOLDEN_LEN", "2560")
    with expect_error(ValueError, "cannot rewind"):
        producer._read_slot_kv_and_check_pcc(None, {}, 12, 2561, None)


@pytest.fixture(scope="module", params=stage_widths(), ids=lambda p: f"{p[0]}-F{p[1]}")
def wire(request):
    with stage_wire(*request.param) as profile:
        yield profile


def _check_direct_input(chunks, rows):
    natural = [
        input_row([] if c.is_empty else slot_tokens(c.slot_id, np.arange(c.actual_start, c.actual_end)).tolist())
        for c in chunks
    ]
    packed = pack_forward_tokens(natural, [c.actual_start for c in chunks], 4)
    np.testing.assert_array_equal(np.asarray(packed, dtype=np.int32).view(np.uint32), rows.reshape(-1))


def test_mixed_first_continuation(wire):
    width, _ = wire
    lengths = boundary_lengths(producer._config_from_env().num_users)
    forwards = boundary_forwards(wire, lengths)
    assert all(rows.shape == (4, 1, width * 640) and rows.dtype == np.uint32 for _, rows in forwards)
    for batch, rows in forwards:
        _check_direct_input(batch, rows)
    chunks = [c for forward, _ in forwards for c in forward if not c.is_empty]
    assert sum(c.actual_end - c.actual_start for c in chunks) == sum(lengths)
    if width == 1:
        assert chunks == [
            PrefillChunk(i, start, min(start + CHUNK, n))
            for start in range(0, max(lengths), CHUNK)
            for i, n in enumerate(lengths)
            if start < n
        ]
    else:
        assert len(forwards) == math.ceil(sum(math.ceil(n / CHUNK) for n in lengths) / width)


def _boundary_prompts(tmp_path, lengths, custom=False):
    paths = []
    for slot, length in enumerate(lengths):
        path = tmp_path / str(slot)
        path.mkdir()
        tokens = [730 + slot] * length if custom else slot_tokens(slot, np.arange(length)).tolist()
        (path / "metadata.json").write_text(json.dumps({"token_ids": tokens}))
        paths.append(str(path))
    return paths


@pytest.mark.parametrize("custom", [False, True], ids=["generated", "explicit"])
def test_boundary_prompts_from_traces(wire, tmp_path, expect_error, custom):
    lengths = boundary_lengths(producer._config_from_env().num_users)
    paths = _boundary_prompts(tmp_path, lengths, custom)
    actual = boundary_forwards(wire, lengths, ",".join(paths))
    for (chunks, rows), (expected, generated) in zip(actual, boundary_forwards(wire, lengths), strict=True):
        assert chunks == expected
        if not custom:
            np.testing.assert_array_equal(rows, generated)
        for lane, c in enumerate(chunks):
            if custom and not c.is_empty:
                assert rows[0, 0, lane * 640] == 730 + c.slot_id
    with expect_error(ValueError, "boundary prompts"):
        boundary_forwards(wire, lengths, ",".join(reversed(paths)))


def test_every_rotation(wire):
    """Compare stage validation, socket bytes and direct inputs with independent SP owners."""
    width, _ = wire
    tokens = {i: slot_tokens(i, np.arange(4 * CHUNK)).tolist() for i in range(width)}
    for offset in range(0, CHUNK, 32):
        starts = {i: CHUNK + offset + 32 * i for i in range(width)}
        for live in range(1, width + 1):
            lengths = [641] * live if live < width else [i + 1 if i % 2 else CHUNK for i in range(width)]
            pushes = [producer.ChunkPush(i, 0, starts[i], starts[i] + n, starts[i] + n) for i, n in enumerate(lengths)]
            prefixes = starts.copy()
            chunks, rows = payload(wire, pushes, tokens, prefixes)
            assert prefixes == {**starts, **{p.slot_id: p.actual_end for p in pushes}}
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


@pytest.mark.parametrize("cut", [1048576, 1048576 - 64], ids=["direct", "handoff"])
def test_all_slots_to_exact_cut(wire, monkeypatch, cut):
    width, validators = wire
    slots = producer._config_from_env().num_users
    monkeypatch.setenv("PREFILL_PRODUCER_SLOT_LENGTHS", ",".join([str(cut)] * slots))
    cfg = producer._config_from_env()
    assert cfg.num_users == slots
    if validators:
        assert cfg.logical_context_tokens == 1048576 and cfg.requires_exact_prefix
    # Distinct views cover every owner without materializing one copy per slot of a million tokens.
    pool = slot_tokens(0, np.arange(cut + slots, dtype=np.uint32))
    tokens = {s: pool[s : s + cut] for s in range(slots)}
    prefixes = dict.fromkeys(tokens, 0)

    batches = fixed_forwards([cut] * slots)
    assert len(batches) == math.ceil(slots * 410 / width)
    for pushes in batches:
        # Validate all 410 scheduled chunks per slot. Pack the first and last forwards, where
        # owner selection and the two different partial lengths affect the wire payload.
        if all(0 < p.actual_start and p.actual_end < cut for p in pushes):
            chunks = [PrefillChunk(p.slot_id, p.actual_start, p.actual_end) for p in pushes]
            advance_prefixes(validators, chunks, prefixes)
            continue
        chunks, rows = payload(wire, pushes, tokens, prefixes)
        for c, lane in zip(chunks, rows, strict=True):
            if c.is_empty:
                assert pushes is batches[-1] and c == EMPTY_CHUNK and np.all(lane == 1)
                continue
            n = c.actual_end - c.actual_start
            assert c.actual_start % CHUNK == 0
            assert np.array_equal(lane.reshape(-1)[:n], tokens[c.slot_id][c.actual_start : c.actual_end])
            if n < CHUNK:
                assert c.actual_start == 1047040 and c.actual_end == cut
                assert np.all(lane.reshape(-1)[n:] == producer.MTP_PAD_TOKEN_ID)
    assert prefixes == dict.fromkeys(tokens, cut)


def test_reject_overlong_direct_input(expect_error):
    with expect_error(ValueError, "chunk size"):
        input_row([1] * (CHUNK + 1))


@pytest.mark.parametrize(
    "name",
    [
        pytest.param(
            name,
            marks=pytest.mark.skipif(
                os.getenv("PREFILL_MODEL") in TWO_STAGE_MODELS and os.getenv("PREFILL_MODEL") != name,
                reason="a different worker is running",
            ),
        )
        for name in TWO_STAGE_MODELS
    ],
)
@pytest.mark.skipif(os.getenv("PREFILL_LIVE_BOUNDARIES") != "1", reason="requires a dedicated live worker")
@pytest.mark.timeout(3900)
def test_live_worker_boundaries(name, monkeypatch, tmp_path):
    """Check each layer completion on the production H2D and D2H channels."""
    if os.getenv("TT_METAL_MOCK_CLUSTER_DESC_PATH") or os.getenv("PREFILL_MODEL") not in TWO_STAGE_MODELS:
        pytest.fail("Select a real two-stage worker with PREFILL_MODEL")
    stage = get_case(name).STAGE
    width = configure_producer(monkeypatch, stage)
    lengths = boundary_lengths(stage.slots[width])
    traces = os.getenv("PREFILL_PRODUCER_SLOT_TRACES") or ",".join(_boundary_prompts(tmp_path, lengths))
    with stage_wire(name, width) as wire:
        batches = boundary_forwards(wire, lengths, traces)
    observed = []
    on_ack = producer._ChunkRetireClock.on_ack

    def record(self, completion):
        on_ack(self, completion)
        observed.append(completion)

    monkeypatch.setattr(producer._ChunkRetireClock, "on_ack", record)
    monkeypatch.setattr("sys.argv", ["prefill_producer"])
    for key, value in dict(
        NUM_USERS=stage.slots[width],
        PRODUCER_MAX_REQUESTS=stage.slots[width],
        PRODUCER_WARMUP_CHUNKS=0,
        PRODUCER_SLOT_TRACES=traces,
        PRODUCER_INTERLEAVE="round_robin",
        PRODUCER_CHUNKS="1,3",
        PRODUCER_CHECK_PCC=0,
        PRODUCER_DRAIN_ACKS=1,
        SEND_SHUTDOWN=1,
    ).items():
        monkeypatch.setenv("PREFILL_" + key, str(value))
    producer.main()
    chunks = check_boundary_completions(observed, lengths, sum(stage.layers))
    assert chunks == sum(not c.is_empty for forward, _ in batches for c in forward)
