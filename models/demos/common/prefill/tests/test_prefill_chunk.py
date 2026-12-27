# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host-only: packed-forward metadata codec, the order contract and the packed H2D token layout."""

import struct
from types import SimpleNamespace

import pytest
import torch

from models.demos.common.prefill.chunk_layout import pack_forward_tokens, rotate_chunk_tokens
from models.demos.common.prefill.prefill_chunk import (
    EMPTY_CHUNK,
    INVALID_SLOT,
    SHUTDOWN_WORD,
    WARMUP_WORD,
    MediaRef,
    PrefillChunk,
    decode_forward_metadata,
    decode_media_grids,
    decode_media_refs,
    forward_metadata_words,
    media_grid_word_count,
    media_grid_words,
    media_refs_capacity,
    metadata_size_bytes,
    pack_forward_metadata,
    packed_forward_capabilities,
    packed_forward_refusals,
    packed_warmup_plan,
    pad_chunks,
    partial_chunk_counts,
    sentinel_metadata,
    validate_chunks,
    validate_media_refs,
)

C, SP = 1024, 8
S = C // SP
EMPTY = EMPTY_CHUNK


def as_int32_words(metadata: bytes) -> list:
    return list(struct.unpack(f"<{len(metadata) // 4}i", metadata))


def test_metadata_size_bytes(expect_error):
    assert [metadata_size_bytes(f) for f in (1, 2, 4, 16, 32)] == [12, 32, 56, 200, 392]
    with expect_error(ValueError, "a forward of 0 chunks"):
        metadata_size_bytes(0)


def test_batched_layout_is_prefill_batch_metadata():
    chunks = [PrefillChunk(0, 0, C), PrefillChunk(1, C, 2 * C), PrefillChunk(1, 2 * C, 2500), EMPTY]
    expected = struct.pack("<11I", 3, 0, 0, 0, C, 1, C, 2 * C, 1, 2 * C, 2500)
    expected += struct.pack("<3I", INVALID_SLOT, 0, 0)
    assert pack_forward_metadata(chunks, 4) == expected
    assert decode_forward_metadata(as_int32_words(expected), 4) == chunks


def test_batched_layout_rejects_bad_counts(expect_error):
    words = as_int32_words(pack_forward_metadata([PrefillChunk(0, 0, C), EMPTY], 2))
    for n in (0, 3):
        with expect_error(ValueError, f"num_chunks={n} outside"):
            decode_forward_metadata([n] + words[1:], 2)
    with expect_error(ValueError, "empty chunks must come after"):
        pack_forward_metadata([EMPTY, PrefillChunk(0, 0, C)], 2)
    with expect_error(ValueError, "do not fit a forward of 2"):
        pack_forward_metadata([PrefillChunk(0, 0, C)] * 3, 2)


def test_batched_decode_rejects_a_single_chunk_record(expect_error):
    words = as_int32_words(pack_forward_metadata([PrefillChunk(0, 0, C), EMPTY], 2))
    with expect_error(ValueError, "reserved header word is 5"):
        decode_forward_metadata(words[:1] + [5] + words[2:], 2)
    with expect_error(ValueError, "record 1 past num_chunks=1"):
        decode_forward_metadata(words[:5] + [2, 0, 0], 2)
    # A record the header declares real must name a non-empty range; it is never read as an empty position.
    two = as_int32_words(pack_forward_metadata([PrefillChunk(0, 0, C), PrefillChunk(1, 0, C)], 2))
    for start, end in ((64, 64), (C, 0)):
        with expect_error(ValueError, "record 1 of num_chunks=2 .* a real chunk needs end > start"):
            decode_forward_metadata(two[:6] + [start, end], 2)
    # The 12 B record of a producer still at one chunk per forward, read by a runner at four.
    one_chunk = as_int32_words(pack_forward_metadata([PrefillChunk(3, C, 2 * C)], 1))
    with expect_error(ValueError, "outside|reserved|past num_chunks"):
        decode_forward_metadata(one_chunk + [0] * 11, 4)


def test_encoder_rejects_an_empty_forward(expect_error):
    with expect_error(ValueError, "at least one chunk"):
        forward_metadata_words([], 2)
    with expect_error(ValueError, "only empty chunks"):
        forward_metadata_words([EMPTY, EMPTY], 2)


def test_single_chunk_is_todays_metadata():
    assert pack_forward_metadata([PrefillChunk(3, 2048, 2900)], 1) == struct.pack("<3I", 3, 2048, 2900)
    assert sentinel_metadata(SHUTDOWN_WORD, 1) == struct.pack("<iii", -1, -1, -1)


def test_unpadded_chunk_takes_the_forward_layout():
    chunk = PrefillChunk(3, 2048, 2900)
    metadata = pack_forward_metadata([chunk], 4)
    assert len(metadata) == metadata_size_bytes(4)
    assert decode_forward_metadata(as_int32_words(metadata), 4) == pad_chunks([chunk], 4)


@pytest.mark.parametrize("forward_chunks", range(1, 9))
def test_roundtrip(forward_chunks):
    gen = torch.Generator().manual_seed(forward_chunks)

    def randint(lo, hi):  # inclusive
        return int(torch.randint(lo, hi + 1, (1,), generator=gen))

    for _ in range(50):
        chunks = []
        for _ in range(randint(1, forward_chunks)):
            start = 32 * randint(0, (1 << 20) // 32 - 1)
            chunks.append(PrefillChunk(randint(0, 63), start, start + randint(1, C)))
        chunks = pad_chunks(chunks, forward_chunks)
        metadata = pack_forward_metadata(chunks, forward_chunks)
        assert len(metadata) == metadata_size_bytes(forward_chunks)
        assert decode_forward_metadata(as_int32_words(metadata), forward_chunks) == chunks


@pytest.mark.parametrize("forward_chunks", [1, 3, 8, 16, 32])
@pytest.mark.parametrize("word", [SHUTDOWN_WORD, WARMUP_WORD])
def test_sentinels_fill_every_word(word, forward_chunks):
    metadata = sentinel_metadata(word, forward_chunks)
    assert len(metadata) == metadata_size_bytes(forward_chunks)
    assert as_int32_words(metadata) == [word] * (metadata_size_bytes(forward_chunks) // 4)
    chunks = decode_forward_metadata(as_int32_words(metadata), forward_chunks)
    assert chunks == [PrefillChunk(word, word, word)] * forward_chunks
    # A rank forwards the sentinel it decoded over D2D.
    assert forward_metadata_words(chunks, forward_chunks) == as_int32_words(metadata)


def test_decode_ignores_trailing_words_and_rejects_short(expect_error):
    words = as_int32_words(pack_forward_metadata([PrefillChunk(1, 0, C), PrefillChunk(2, 0, 7)], 2)) + [5]
    assert decode_forward_metadata(words, 2) == [PrefillChunk(1, 0, C), PrefillChunk(2, 0, 7)]
    with expect_error(ValueError, "needs 11"):
        decode_forward_metadata(words[:6], 3)


def test_pad_chunks(expect_error):
    assert pad_chunks([PrefillChunk(1, 0, C)], 3) == [PrefillChunk(1, 0, C), EMPTY, EMPTY]
    with expect_error(ValueError, "do not fit"):
        pad_chunks([PrefillChunk(1, 0, C)] * 3, 2)


GOOD = {
    "single": [PrefillChunk(0, 0, C)],
    "all_full": [
        PrefillChunk(0, 0, C),
        PrefillChunk(0, C, 2 * C),
        PrefillChunk(1, 5 * C, 6 * C),
        PrefillChunk(2, 0, C),
    ],
    "partial_last": [
        PrefillChunk(0, 0, C),
        PrefillChunk(1, 0, C),
        PrefillChunk(2, 2 * C, 3 * C),
        PrefillChunk(3, 0, 300),
    ],
    # A partial-ending run may precede another slot's full run: the order across slots is free.
    "partial_before_full": [
        PrefillChunk(0, 0, C),
        PrefillChunk(0, C, C + 700),
        PrefillChunk(1, 4 * C, 5 * C),
        PrefillChunk(2, 0, 300),
    ],
    "partial_first": [PrefillChunk(2, 0, 300), PrefillChunk(0, 0, C), PrefillChunk(1, 0, C), EMPTY],
    "empty_tail": [PrefillChunk(0, 2 * C, 3 * C), PrefillChunk(1, 0, 600), EMPTY, EMPTY],
    "mid_slab": [
        PrefillChunk(0, 2 * C + 96, 3 * C + 96),
        PrefillChunk(0, 3 * C + 96, 3 * C + 900),
        PrefillChunk(1, C + 512, 2 * C + 512),
        EMPTY,
    ],
    "empty_any_slot": [PrefillChunk(0, 0, C), PrefillChunk(9, 64, 64), EMPTY, EMPTY],
}


@pytest.mark.parametrize("name", GOOD)
def test_validate_accepts(name):
    chunks = GOOD[name]
    validate_chunks(chunks, chunk_size=C, forward_chunks=len(chunks), num_users=4, max_seq_len=8 * C)


BAD = {  # name -> (chunks, expected message)
    "wrong_count": ([PrefillChunk(0, 0, C)] * 3, "holds 4 chunks"),
    "split_run": (
        [PrefillChunk(0, 0, C), PrefillChunk(1, 0, C), PrefillChunk(0, C, 2 * C), EMPTY],
        "two separate runs",
    ),
    "partial_not_last": ([PrefillChunk(0, 0, 500), PrefillChunk(0, C, 2 * C), EMPTY, EMPTY], "must end its slot"),
    "gap_in_run": ([PrefillChunk(0, 0, C), PrefillChunk(0, 2 * C, 3 * C), EMPTY, EMPTY], "does not continue"),
    "repeated_chunk": (
        [PrefillChunk(0, 6 * C, 7 * C), PrefillChunk(0, 7 * C, 8 * C), PrefillChunk(0, 7 * C, 8 * C), EMPTY],
        "does not continue",
    ),
    # tenstorrent/tt-d-gen#430's clamp: a last chunk moved back to end at the cache end.
    "overlap_at_cache_end": (
        [PrefillChunk(0, 6 * C + 96, 7 * C + 96), PrefillChunk(0, 7 * C, 7 * C + 700), EMPTY, EMPTY],
        "does not continue",
    ),
    "overlap_not_at_cache_end": (
        [PrefillChunk(0, C + 96, 2 * C + 96), PrefillChunk(0, 2 * C, 3 * C), EMPTY, EMPTY],
        "does not continue",
    ),
    "empty_not_tail": ([PrefillChunk(0, 0, C), EMPTY, PrefillChunk(1, 0, C), EMPTY], "after an empty one"),
    "all_empty": ([EMPTY] * 4, "at least one non-empty chunk"),
    "negative_start": ([PrefillChunk(0, -32, 32), EMPTY, EMPTY, EMPTY], "negative start"),
    "misaligned_start": ([PrefillChunk(0, 100, 600), EMPTY, EMPTY, EMPTY], "multiple of 32"),
    "more_than_a_chunk": ([PrefillChunk(0, 0, C + 32), EMPTY, EMPTY, EMPTY], "more than one"),
    "end_before_start": ([PrefillChunk(0, 64, 32), EMPTY, EMPTY, EMPTY], "more than one"),
    "cache_overflow": ([PrefillChunk(0, 7 * C + 32, 7 * C + 64), EMPTY, EMPTY, EMPTY], "exceeds the per-user cache"),
    "slot_out_of_range": ([PrefillChunk(4, 0, C), EMPTY, EMPTY, EMPTY], "slot out of range"),
    "shutdown_sentinel": ([PrefillChunk(-1, -1, -1)] * 4, "at least one non-empty chunk"),
}


@pytest.mark.parametrize("name", BAD)
def test_validate_rejects(name, expect_error):
    chunks, message = BAD[name]
    with expect_error(ValueError, message):
        validate_chunks(chunks, chunk_size=C, forward_chunks=4, num_users=4, max_seq_len=8 * C)


@pytest.mark.parametrize("starts", [[0], [0, C, 3 * C, 0], [2 * C + 96, 3 * C + 96, C + 512, 0]])
def test_pack_forward_tokens(starts):
    chunks = [[1000 * k + i for i in range(C)] for k in range(len(starts))]
    packed = pack_forward_tokens(chunks, starts, SP)
    width = len(starts) * S
    for c in range(SP):
        chip = packed[c * width : (c + 1) * width]
        for k, (tokens, start) in enumerate(zip(chunks, starts)):
            assert chip[k * S : (k + 1) * S] == rotate_chunk_tokens(tokens, start, SP)[c * S : (c + 1) * S]
    if len(starts) == 1:
        assert packed == rotate_chunk_tokens(chunks[0], starts[0], SP)


def test_packed_forward_refusals():
    assert packed_forward_refusals(1, supports_packed_forward=False, mtp_levels=2, use_trace=True) == []
    assert packed_forward_refusals(4, supports_packed_forward=True) == []
    assert packed_forward_refusals(4, supports_packed_forward=False, d2h_acks=True) == []
    reasons = packed_forward_refusals(
        4,
        supports_packed_forward=True,
        mtp_levels=1,
        dflash=True,
        use_trace=True,
        d2h_acks=True,
        indexer_indices=True,
    )
    assert len(reasons) == 5
    for knob in ("MTP", "DFLASH", "USE_TRACE", "LAYER_ACK_D2H", "indexer indices"):
        assert any(knob in r for r in reasons), knob
    # An adapter's prefill_forward can lift the trace and D2H-ack refusals; MTP and DFlash stay refused.
    lifted = {"supports_packed_forward": True, "traced_forward": True, "forward_d2h_acks": True}
    assert packed_forward_refusals(4, use_trace=True, d2h_acks=True, **lifted) == []
    assert len(packed_forward_refusals(4, use_trace=True, d2h_acks=True, mtp_levels=1, dflash=True, **lifted)) == 2
    (reason,) = packed_forward_refusals(4, supports_packed_forward=True, use_trace=True, forward_d2h_acks=True)
    assert "USE_TRACE" in reason
    (reason,) = packed_forward_refusals(4, supports_packed_forward=True, d2h_acks=True, traced_forward=True)
    assert "LAYER_ACK_D2H" in reason
    # Without prefill_forward the runner runs chunks one by one, which is not traced.
    (reason,) = packed_forward_refusals(4, supports_packed_forward=False, use_trace=True, traced_forward=True)
    assert "USE_TRACE" in reason
    # Indices between ranks: lifted only by a prefill_forward that carries every chunk's (GLM-5.3).
    assert packed_forward_refusals(4, indexer_indices=True, forward_indexer_indices=True, **lifted) == []
    (reason,) = packed_forward_refusals(4, supports_packed_forward=True, indexer_indices=True)
    assert "indexer indices" in reason
    (reason,) = packed_forward_refusals(
        4, supports_packed_forward=False, indexer_indices=True, forward_indexer_indices=True
    )
    assert "indexer indices" in reason


def test_packed_forward_mtp_refusal():
    """MTP at F > 1 is lifted only by an adapter whose prefill_forward runs it (supports_packed_forward_mtp), eager or
    traced; tracing still needs supports_packed_forward_trace."""
    base = {"supports_packed_forward": True, "traced_forward": True, "forward_d2h_acks": True}
    (reason,) = packed_forward_refusals(4, mtp_levels=1, **base)
    assert "MTP" in reason
    (reason,) = packed_forward_refusals(4, mtp_levels=1, supports_packed_forward=False, forward_mtp=True)
    assert "MTP" in reason
    assert packed_forward_refusals(4, mtp_levels=1, d2h_acks=True, forward_mtp=True, **base) == []
    assert packed_forward_refusals(4, mtp_levels=1, use_trace=True, forward_mtp=True, **base) == []
    (reason,) = packed_forward_refusals(
        4, mtp_levels=1, use_trace=True, forward_mtp=True, **{**base, "traced_forward": False}
    )
    assert "USE_TRACE" in reason and "MTP" not in reason
    # One chunk per forward: nothing to lift.
    assert packed_forward_refusals(1, supports_packed_forward=False, mtp_levels=1, use_trace=True) == []


def test_packed_forward_capabilities_name_every_flag():
    adapter = SimpleNamespace(
        supports_packed_forward=True,
        supports_packed_forward_trace=True,
        supports_packed_forward_d2h_acks=False,
        supports_packed_forward_indexer_indices=True,
        supports_packed_forward_mtp=False,
    )
    caps = packed_forward_capabilities(adapter)
    assert caps == {
        "supports_packed_forward": True,
        "traced_forward": True,
        "forward_d2h_acks": False,
        "forward_indexer_indices": True,
        "forward_mtp": False,
        "forward_dflash": False,
    }
    (reason,) = packed_forward_refusals(4, use_trace=True, d2h_acks=True, indexer_indices=True, **caps)
    assert "LAYER_ACK_D2H" in reason


KEY = bytes(range(32))


def test_media_refs_example_bytes():
    ref = MediaRef(0, 100, 676, KEY)
    expected = struct.pack("<3I", 3, 0, C) + struct.pack("<I", 1) + struct.pack("<3I", 0, 100, 676) + KEY + bytes(44)
    raw = pack_forward_metadata([PrefillChunk(3, 0, C)], 1, [ref], max_media_refs=2)
    assert raw == expected
    assert len(raw) == metadata_size_bytes(1, max_refs=2) == 104
    assert decode_forward_metadata(as_int32_words(raw), 1) == [PrefillChunk(3, 0, C)]
    assert decode_media_refs(raw, 1, 2) == [ref]


def test_media_refs_capacity_fills_the_socket_page():
    assert media_refs_capacity(1, 512) == 11
    assert metadata_size_bytes(1, max_refs=11) <= 512 < metadata_size_bytes(1, max_refs=12)
    assert media_refs_capacity(8, 512) == 9
    assert media_refs_capacity(8, 64) == 0


def test_media_refs_off_keeps_the_bytes():
    chunks = [PrefillChunk(0, 0, C), PrefillChunk(1, C, 2 * C)]
    assert metadata_size_bytes(2, max_refs=0) == metadata_size_bytes(2)
    assert pack_forward_metadata(chunks, 2, max_media_refs=0) == pack_forward_metadata(chunks, 2)
    assert decode_media_refs(pack_forward_metadata(chunks, 2), 2, 0) == []


def test_media_refs_in_a_packed_forward():
    chunks = [PrefillChunk(0, C, 2 * C), PrefillChunk(1, 0, 500), EMPTY]
    refs = [MediaRef(0, 900, 1200, KEY), MediaRef(1, 10, 60, KEY), MediaRef(1, 100, 150, KEY)]
    raw = pack_forward_metadata(chunks, 3, refs, max_media_refs=4)
    assert decode_forward_metadata(as_int32_words(raw), 3) == chunks
    assert decode_media_refs(raw, 3, 4) == refs
    validate_media_refs(refs, chunks)


def test_media_refs_sentinel_fills_every_word():
    raw = sentinel_metadata(SHUTDOWN_WORD, 2, max_refs=3)
    assert raw == pack_forward_metadata(
        [PrefillChunk(SHUTDOWN_WORD, SHUTDOWN_WORD, SHUTDOWN_WORD)], 2, max_media_refs=3
    )
    assert as_int32_words(raw) == [SHUTDOWN_WORD] * (metadata_size_bytes(2, max_refs=3) // 4)


def test_media_refs_reject_bad_metadata(expect_error):
    chunks = [PrefillChunk(0, C, 2 * C), EMPTY]
    with expect_error(ValueError, "a sentinel carries no media refs"):
        pack_forward_metadata(
            [PrefillChunk(SHUTDOWN_WORD, SHUTDOWN_WORD, SHUTDOWN_WORD)], 2, [MediaRef(0, C, C + 1, KEY)], 1
        )
    with expect_error(ValueError, "2 media refs, the metadata holds 1"):
        pack_forward_metadata(chunks, 2, [MediaRef(0, C, C + 1, KEY)] * 2, max_media_refs=1)
    raw = bytearray(pack_forward_metadata(chunks, 2, max_media_refs=1))
    raw[metadata_size_bytes(2)] = 2
    with expect_error(ValueError, "n_refs=2"):
        decode_media_refs(bytes(raw), 2, 1)
    for ref, message in [
        (MediaRef(1, 0, 10, KEY), "no non-empty chunk 1"),
        (MediaRef(0, 0, C, KEY), "does not overlap"),
        (MediaRef(0, 2 * C, 2 * C + 10, KEY), "does not overlap"),
        (MediaRef(0, C + 10, C + 10, KEY), "does not overlap"),
    ]:
        with expect_error(ValueError, message):
            validate_media_refs([ref], chunks)
    with expect_error(ValueError, "overlaps"):
        validate_media_refs([MediaRef(0, C, C + 20, KEY), MediaRef(0, C + 10, C + 30, KEY)], chunks)
    with expect_error(ValueError, "overlaps or precedes"):
        validate_media_refs([MediaRef(0, C + 50, C + 60, KEY), MediaRef(0, C, C + 20, KEY)], chunks)
    packed = [PrefillChunk(0, C, 2 * C), PrefillChunk(1, 0, 500), EMPTY]
    with expect_error(ValueError, "comes after a ref of chunk 1"):
        validate_media_refs([MediaRef(1, 10, 60, KEY), MediaRef(0, 900 + C, 1200 + C, KEY)], packed)


def test_rope_offset_follows_the_chunk_record(expect_error):
    ref = MediaRef(0, 100, 676, KEY)
    raw = pack_forward_metadata([PrefillChunk(3, 512, C)], 1, [ref], max_media_refs=2, rope_offset=-240)
    assert as_int32_words(raw)[:5] == [3, 512, C, -240, 1]
    assert len(raw) == metadata_size_bytes(1, max_refs=2, rope_offset=True) == 108
    assert decode_media_refs(raw, 1, 2, rope_offset=True) == [ref]
    assert as_int32_words(sentinel_metadata(SHUTDOWN_WORD, 1, rope_offset=True)) == [SHUTDOWN_WORD] * 4
    with expect_error(ValueError, "one chunk per forward, not 2"):
        metadata_size_bytes(2, rope_offset=True)
    with expect_error(ValueError, "one chunk per forward, not 2"):
        pack_forward_metadata([PrefillChunk(3, 512, C)], 2, rope_offset=0)


def test_media_grid_words_round_trip(expect_error):
    grids = ((40, 2, 3), (900, 4, 4))
    words = media_grid_words(grids, 3)
    assert words == [2, 40, 2, 3, 900, 4, 4, 0, 0, 0] and len(words) == media_grid_word_count(3)
    assert decode_media_grids(words) == grids
    assert media_grid_words((), 0) == []
    with expect_error(ValueError, "2 image grids, the record holds 1"):
        media_grid_words(grids, 1)
    with expect_error(ValueError, "4 image grids, the record holds 3"):
        decode_media_grids([4] + words[1:])


@pytest.mark.parametrize(
    "model,width,indices,mtp",
    [
        ("glm_5_3", 2, True, True),
        ("glm_5_3", 4, True, True),
        ("kimi_k3_1", 2, False, False),
        ("kimi_k3_1", 4, False, False),
        ("mistral_5_flash", 4, False, False),
    ],
)
def test_packed_pipeline(model, width, indices, mtp):
    """GLM passes indexer results between stages. Kimi and Flash run their own indexer per layer."""
    from models.demos.common.prefill.adapter import get_adapter

    adapter = get_adapter(model)
    caps = packed_forward_capabilities(adapter)
    assert adapter.passes_indexer_indices is indices
    assert caps["supports_packed_forward"] and caps["forward_mtp"] is mtp
    assert not packed_forward_refusals(width, indexer_indices=indices, **caps)
    assert not packed_forward_refusals(width, indexer_indices=indices, use_trace=True, d2h_acks=True, **caps)
    for trace in (False, True):
        refusals = packed_forward_refusals(width, mtp_levels=1, d2h_acks=True, use_trace=trace, **caps)
        assert (not refusals) == mtp


def test_packed_dflash_needs_traced_adapter_and_excludes_mtp():
    from models.demos.deepseek_v3_d_p.tt.runners.adapters.kimi_k3_1 import KimiK31Adapter

    caps = packed_forward_capabilities(KimiK31Adapter)
    assert not packed_forward_refusals(2, dflash=True, use_trace=True, d2h_acks=True, **caps)
    assert packed_forward_refusals(2, dflash=True, **caps)
    assert packed_forward_refusals(2, dflash=True, use_trace=True, mtp_levels=1, **{**caps, "forward_mtp": True})
    assert packed_forward_refusals(2, dflash=True, use_trace=True, **{**caps, "forward_dflash": False})


@pytest.mark.parametrize(
    "capacity, users, per_slot, top", [(1, 1, 1, 1), (8, 1, 1, 1), (8, 2, 2, 4), (3, 2, 2, 3), (4, 1, 8, 4)]
)
def test_reachable_warmup_counts(capacity, users, per_slot, top):
    cfg = SimpleNamespace(forward_chunks=capacity, num_users=users, chunk_size=C, max_seq_len=per_slot * C)
    assert list(partial_chunk_counts(cfg)) == list(range(1, min(top + 1, capacity)))
    for specialize in (True, False):
        plan = packed_warmup_plan(cfg, specialize=specialize)
        assert len(plan) == len(set(map(tuple, plan)))
        for chunks in plan:
            validate_chunks(chunks, **vars(cfg))
        counts = {sum(not c.is_empty for c in chunks) for chunks in plan}
        assert counts == (set(range(1, top + 1)) if specialize else {1, top})
        assert any(chunks[0].actual_end - chunks[0].actual_start == C // 2 for chunks in plan)
        if per_slot >= 2:
            assert any(chunks[0].actual_start == C for chunks in plan)


def test_packed_residual_can_keep_more_rows_than_the_live_prefix(expect_error):
    from models.demos.common.prefill.packed_activations import PackedLayout

    chunks = [PrefillChunk(0, 0, C), PrefillChunk(1, 0, 1), EMPTY_CHUNK]
    eager = PackedLayout.for_forward(3, chunks=chunks)
    assert eager == PackedLayout.for_forward(3, chunks=None, active_chunks=2)
    assert eager.compact and eager.retained == 2
    assert PackedLayout.for_forward(3, chunks=chunks, compact=False) == PackedLayout(3, 2, 3)
    assert PackedLayout.for_forward(3, chunks=None) == PackedLayout(3, 3, 3)
    with expect_error(ValueError, "live prefix"):
        PackedLayout.for_forward(3, chunks=[chunks[0], EMPTY_CHUNK, chunks[1]])
    with expect_error(ValueError, "active_chunks=4 outside"):
        PackedLayout.for_forward(3, chunks=None, active_chunks=4)
