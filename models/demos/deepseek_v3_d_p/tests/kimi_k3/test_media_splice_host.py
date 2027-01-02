# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host checks for the Kimi image splice. No device, no encoder, no tokenizer."""

from __future__ import annotations

import json
import runpy
import struct
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest
import torch

from models.common.multimedia_store.reader import FetchRequest, Missing, StoreUnavailable
from models.demos.common.prefill.media.fetch import fetch_media, image_rows, media_rows, report_failed
from models.demos.common.prefill.media.plan import plan_media_splice
from models.demos.common.prefill.media.stub_keys import stub_media_key
from models.demos.common.prefill.media.stub_reader import StubEmbeddingReader
from models.demos.common.prefill.prefill_chunk import MediaRef, PrefillChunk
from models.demos.common.prefill.runners.runner_utils import SP_AXIS, TP_AXIS
from models.demos.deepseek_v3_d_p.tests.kimi_k3.media_helpers import (
    PLACEHOLDER_TOKEN_ID,
    assert_chip_major_placeholders,
    assert_placeholder_positions,
    chip_major_positions,
    forward_of_fullest_chunks,
)
from models.demos.deepseek_v3_d_p.tt.kimi_k3.media_splice import KimiMediaSplice
from models.experimental.kimi_k3_moonvit_v2.service import format as service_format

PLACEHOLDER = PLACEHOLDER_TOKEN_ID
# K3.1's 4x4 stage: SP=4 on mesh axis 0, TP=4 on axis 1.
SP = 4
MANIFESTS = Path(__file__).resolve().parents[2] / "tt" / "runners" / "manifests"
# kimi_k3_1_media.json is kimi_k3_1_packed.json (SP axis 0, four 2560-token chunks per forward, traced) with media
# on: the traced packed forward splices from buffers staged before each replay. The reader comes from the
# deployment's env (PREFILL_MEDIA_STORE_*, or PREFILL_MEDIA_STUB_EMBEDDINGS=1 for a stand-in), not from the manifest.
# Its 160 refs are four chunks of 40: a video is one ref per segment in each chunk it overlaps, and the smallest video
# the encoder service takes (200 px on its shorter edge, 64 tokens a segment) puts under 40 in a chunk.
MEDIA_MANIFEST_BASE = "kimi_k3_1_packed"
MEDIA_MANIFESTS = {"kimi_k3_1_media": 160}
MEDIA_MANIFEST_NAMES = pytest.mark.parametrize("name", MEDIA_MANIFESTS)
CHUNK_LOCAL = 32
SERVED_MIN_SEGMENT_TOKENS = 64


def _rows(ref):
    return np.zeros((ref.num_tokens, 8), np.uint16)


def test_placeholder_positions_a_ref_covers(expect_error):
    tokens = [1] * 16
    tokens[4:8] = [PLACEHOLDER] * 4
    refs = [MediaRef(0, 4, 8, stub_media_key(4, 0))]
    chunks = [PrefillChunk(0, 0, 16)]
    assert_placeholder_positions(tokens, refs, chunks)
    tokens[6] = 3
    with expect_error(ValueError, "position 6"):
        assert_placeholder_positions(tokens, refs, chunks)


def _manifest_env(name: str) -> dict:
    return json.loads((MANIFESTS / f"{name}.json").read_text())["env"]


@MEDIA_MANIFEST_NAMES
def test_media_manifest_is_kimi_k3_1_packed_with_media_on(name):
    """A media manifest follows kimi_k3_1_packed.json (forward budget included) and differs only by the media
    keys. Neither sets an SP axis: every stage runs SP on mesh axis 0."""
    base, media = _manifest_env(MEDIA_MANIFEST_BASE), _manifest_env(name)
    assert media == {**base, "PREFILL_MEDIA_MAX_REFS": str(MEDIA_MANIFESTS[name])}
    assert "PREFILL_SP_AXIS" not in media


def _page_bytes(env: dict) -> int:
    """The manifest's H2D page. make_h2d_spec(...).shape[-1] * TOKEN_ID_BYTES is how prefill_runner.py sizes it: with
    no MTP the row is h2d_row_len(budget, sp) uint32 ids. make_h2d_spec builds a ttnn.TensorSpec, so the host test
    takes the row length."""
    from models.demos.common.prefill.runners.runner_utils import h2d_row_len

    return h2d_row_len(int(env["PREFILL_FORWARD_TOKENS_BUDGET"]), int(env["PREFILL_SP"])) * 4


def _page_refs(env: dict) -> int:
    from models.demos.common.prefill.prefill_chunk import media_refs_capacity

    chunk, budget = int(env["PREFILL_CHUNK_SIZE"]), int(env["PREFILL_FORWARD_TOKENS_BUDGET"])
    return media_refs_capacity(budget // chunk, _page_bytes(env))


def test_media_manifest_serves_the_longest_video_of_the_smallest_served_segments(expect_error):
    """kimi_k3_1_media.json's refs serve every video the encoder service takes: a forward of four requests' fullest
    chunks, each the longest video of the smallest segments the service admits (200 px on the shorter edge, 64
    tokens), fits the refs and the H2D page, decodes to the same refs and plans every pad row. MoonViT's own
    minimum is smaller: one chunk of those segments (57 refs) fits, and four do not, so the engine holds chunks back
    from such a forward."""
    from models.demos.common.prefill.prefill_chunk import decode_media_refs, pack_forward_metadata, validate_media_refs
    from models.experimental.kimi_k3_moonvit_v2.tt.video_prep import MAX_FRAMES_PER_VIDEO, MIN_CHUNK_TOKENS

    env = _manifest_env("kimi_k3_1_media")
    chunk, budget, sp = (int(env[k]) for k in ("PREFILL_CHUNK_SIZE", "PREFILL_FORWARD_TOKENS_BUDGET", "PREFILL_SP"))
    forward_chunks, max_refs = budget // chunk, int(env["PREFILL_MEDIA_MAX_REFS"])
    assert max_refs == MEDIA_MANIFESTS["kimi_k3_1_media"] <= _page_refs(env) == 231
    blocks = MAX_FRAMES_PER_VIDEO // 4

    chunks, refs = forward_of_fullest_chunks(SERVED_MIN_SEGMENT_TOKENS, blocks, chunk, forward_chunks)
    assert len(refs) == 4 * 37 <= max_refs
    validate_media_refs(refs, chunks)
    raw = pack_forward_metadata(chunks, forward_chunks, refs, max_refs)
    assert len(raw) <= _page_bytes(env)
    assert decode_media_refs(raw, forward_chunks, max_refs) == refs
    hidden = 8
    kept, rows_of, failed = fetch_media(
        StubEmbeddingReader(service_format, hidden), refs, media_rows(service_format, hidden)
    )
    assert kept == refs and failed == {}
    plan = plan_media_splice(refs, chunks, rows_of, sp=sp, chunk_local=chunk // sp, by_position=True)
    pads_in_forward = sum(
        min(r.end_pos, chunks[r.chunk_index].actual_end) - max(r.start_pos, chunks[r.chunk_index].actual_start)
        for r in refs
    )
    assert int(plan.is_img.sum()) == pads_in_forward > 0

    chunks, refs = forward_of_fullest_chunks(MIN_CHUNK_TOKENS, blocks, chunk, 1)
    assert len(refs) == 57 <= max_refs
    pack_forward_metadata(chunks, forward_chunks, refs, max_refs)
    chunks, refs = forward_of_fullest_chunks(MIN_CHUNK_TOKENS, blocks, chunk, forward_chunks)
    with expect_error(ValueError, f"{4 * 57} media refs, the metadata holds {max_refs}"):
        pack_forward_metadata(chunks, forward_chunks, refs, max_refs)


@MEDIA_MANIFEST_NAMES
def test_media_manifest_passes_the_runner_gates(name):
    """What prefill_runner.py checks at import, for the media manifest: K3.1 takes media, traced, and packs with D2H
    acks, and the forward's media refs fit the first rank's one H2D page."""
    from models.demos.common.prefill.adapter import get_adapter
    from models.demos.common.prefill.prefill_chunk import packed_forward_capabilities, packed_forward_refusals

    env = _manifest_env(name)
    adapter = get_adapter(env["PREFILL_MODEL"])
    chunk, budget = int(env["PREFILL_CHUNK_SIZE"]), int(env["PREFILL_FORWARD_TOKENS_BUDGET"])
    forward_chunks, max_refs = budget // chunk, int(env["PREFILL_MEDIA_MAX_REFS"])
    assert (forward_chunks, int(env["PREFILL_SP"]), env["PREFILL_USE_TRACE"]) == (4, SP, "1")
    assert adapter.supports_media and adapter.supports_traced_media and max_refs > 0
    # The runner's traced-media gate also requires D2H acks, which the manifest runs with.
    assert env["PREFILL_LAYER_ACK_D2H"] == "1"
    refusals = packed_forward_refusals(
        forward_chunks,
        mtp_levels=0,
        dflash=False,
        use_trace=env["PREFILL_USE_TRACE"] == "1",
        d2h_acks=env["PREFILL_LAYER_ACK_D2H"] == "1",
        indexer_indices=False,
        **packed_forward_capabilities(adapter),
    )
    assert refusals == []
    assert max_refs <= _page_refs(env)


def _forward_of_image_requests(image_tokens, chunk: int, forward_chunks: int, text: int = 8) -> tuple:
    """A packed forward whose every chunk is the first chunk of another request: `text` tokens, then an image, for
    each entry of image_tokens. A ref's key carries its row count (a stub key)."""
    chunks = [PrefillChunk(slot, 0, chunk) for slot in range(forward_chunks)]
    refs = []
    for k in range(forward_chunks):
        position = 0
        for i, tokens in enumerate(image_tokens):
            position += text
            refs.append(MediaRef(k, position, position + tokens, stub_media_key(tokens, 100 * k + i)))
            position += tokens
        assert position <= chunk
    return chunks, refs


def test_media_manifest_holds_every_image_a_forward_can_carry(expect_error):
    """kimi_k3_1_media.json's refs hold a forward whose four chunks each carry every image of another request: 40
    of its 160, four times tt_encoder's default of 10 images a request (--max-images). The engine refuses a request with more
    images in one chunk than the refs, and holds chunks back from a forward that would pass them.

    The sign-off sets need more than the 4 this manifest had: 21 of MMMU-Pro's 1,730 samples (standard, 10 options)
    have five or more images, and in 19 of them every image falls in one chunk. test_Geography_252 has the most,
    seven images of 312 and six times 288 tokens."""
    from models.demos.common.prefill.prefill_chunk import decode_media_refs, pack_forward_metadata, validate_media_refs

    env = _manifest_env("kimi_k3_1_media")
    chunk, budget, sp = (int(env[k]) for k in ("PREFILL_CHUNK_SIZE", "PREFILL_FORWARD_TOKENS_BUDGET", "PREFILL_SP"))
    forward_chunks, max_refs = budget // chunk, int(env["PREFILL_MEDIA_MAX_REFS"])
    encoder_max_images = 10
    assert max_refs >= forward_chunks * encoder_max_images
    geography_252 = (312, 288, 288, 288, 288, 288, 288)

    for image_tokens in ((240,) * encoder_max_images, geography_252):
        chunks, refs = _forward_of_image_requests(image_tokens, chunk, forward_chunks)
        assert len(refs) == forward_chunks * len(image_tokens) <= max_refs
        validate_media_refs(refs, chunks)
        raw = pack_forward_metadata(chunks, forward_chunks, refs, max_refs)
        assert decode_media_refs(raw, forward_chunks, max_refs) == refs
        hidden = 8
        _, rows_of, failed = fetch_media(
            StubEmbeddingReader(service_format, hidden), refs, image_rows(service_format, hidden)
        )
        assert failed == {}
        plan = plan_media_splice(refs, chunks, rows_of, sp=sp, chunk_local=chunk // sp, by_position=True)
        assert int(plan.is_img.sum()) == forward_chunks * sum(image_tokens)

    chunks, refs = _forward_of_image_requests(geography_252, chunk, 1)
    with expect_error(ValueError, "7 media refs, the metadata holds 4"):
        pack_forward_metadata(chunks, forward_chunks, refs, 4)
    chunks, refs = _forward_of_image_requests((4,) * (max_refs + 1), chunk, 1)
    with expect_error(ValueError, f"{max_refs + 1} media refs, the metadata holds {max_refs}"):
        pack_forward_metadata(chunks, forward_chunks, refs, max_refs)


def test_k31_packed_forward_plans_refs_in_every_chunk_position():
    """A packed forward of four chunks from different slots, one starting mid-slab: each image row lands on the SP
    rank holding its position, in the forward's chip-major order (pack_forward_tokens)."""
    from models.demos.common.prefill.chunk_layout import pack_forward_tokens

    chunk = SP * CHUNK_LOCAL  # 128
    # Slot 0's first two chunks, then slot 1 from 0, then slot 2 starting mid-slab at 160 (rotated rows).
    chunks = [
        PrefillChunk(0, 0, chunk),
        PrefillChunk(0, chunk, 2 * chunk),
        PrefillChunk(1, 0, chunk),
        PrefillChunk(2, 160, 160 + chunk),
    ]
    span = stub_media_key(20, 1)
    refs = [
        MediaRef(0, 4, 12, stub_media_key(8, 0)),
        MediaRef(0, 120, 140, span),
        MediaRef(1, 120, 140, span),
        MediaRef(2, 30, 70, stub_media_key(40, 2)),
        MediaRef(3, 200, 260, stub_media_key(60, 3)),
    ]
    plan = plan_media_splice(refs, chunks, _rows, SP, CHUNK_LOCAL, by_position=True)
    assert plan.lookup.shape == (SP, CHUNK_LOCAL * len(chunks))

    # Mark each position in natural order, per chunk, then lay the marks out the way the runner packs tokens.
    marks = []
    for k, c in enumerate(chunks):
        m = [0] * chunk
        for ref in refs:
            if ref.chunk_index == k:
                for pos in range(max(ref.start_pos, c.actual_start), min(ref.end_pos, c.actual_end)):
                    m[pos - c.actual_start] = 1
        marks.append(m)
    packed = torch.tensor(pack_forward_tokens(marks, [c.actual_start for c in chunks], SP), dtype=torch.bool)
    assert int(packed.sum()) == 8 + 8 + 12 + 40 + 60
    assert torch.equal(plan.is_img, packed)
    assert torch.equal(plan.lookup != 0, packed.view(SP, -1))


def test_plan_places_several_refs_including_one_that_spans_a_chunk():
    """sp=4. by_position puts each image row on the SP rank that holds its position."""
    chunk = SP * CHUNK_LOCAL  # 128
    chunks = [PrefillChunk(0, 0, chunk), PrefillChunk(1, chunk, 2 * chunk)]
    # [10, 18) in chunk 0, [200, 208) in chunk 1, and [120, 140) crossing the boundary at 128.
    span_key = stub_media_key(20, 1)
    refs = [
        MediaRef(0, 10, 18, stub_media_key(8, 0)),
        MediaRef(0, 120, 140, span_key),
        MediaRef(1, 120, 140, span_key),
        MediaRef(1, 200, 208, stub_media_key(8, 2)),
    ]
    plan = plan_media_splice(refs, chunks, _rows, SP, CHUNK_LOCAL, by_position=True)
    positions = chip_major_positions(chunks, SP, CHUNK_LOCAL)
    chunk_of = torch.arange(len(chunks)).repeat_interleave(CHUNK_LOCAL).expand(SP, -1)
    covered = torch.zeros(positions.numel(), dtype=torch.bool)
    for ref in refs:
        c = chunks[ref.chunk_index]
        lo, hi = max(ref.start_pos, c.actual_start), min(ref.end_pos, c.actual_end)
        covered |= ((chunk_of == ref.chunk_index) & (positions >= lo) & (positions < hi)).reshape(-1)
    # 8 in chunk 0, 20 spanning the boundary, 8 in chunk 1. Each position belongs to one chunk.
    assert int(covered.sum()) == 8 + 20 + 8
    assert torch.equal(plan.is_img, covered)
    assert plan.lookup.shape == (SP, CHUNK_LOCAL * len(chunks))
    for row in range(SP):
        for i, pos in enumerate(positions[row].tolist()):
            on = bool(covered.view(SP, -1)[row, i])
            assert (int(plan.lookup[row, i]) != 0) == on


def test_4x4_device_test_setup_crosses_the_chunk_boundary():
    """test_media_splice_4x4.py's host setup (refs validated, chip-major ids checked), and its image really lands in
    both chunks."""
    from models.demos.deepseek_v3_d_p.tests.kimi_k3.test_media_splice_4x4 import PLACEHOLDER as PAD_4X4
    from models.demos.deepseek_v3_d_p.tests.kimi_k3.test_media_splice_4x4 import host_setup

    s = host_setup()
    plan = plan_media_splice(s.refs, s.chunks, _rows, s.sp, CHUNK_LOCAL, by_position=True)
    per_chunk = plan.is_img.view(s.sp, len(s.chunks), CHUNK_LOCAL).sum(dim=(0, 2)).tolist()
    assert per_chunk == [128 - s.lo, s.hi - 128] == [8, 12]
    assert torch.equal(plan.is_img.view(s.sp, -1), s.chip == PAD_4X4)


def test_stub_reader_matches_the_encoder_layout(expect_error):
    hidden = 16
    reader = StubEmbeddingReader(service_format, hidden)
    key = stub_media_key(4, 1)
    buf = reader.fetch(key)
    assert service_format.Header.read(buf).kind == "image"
    rows = service_format.embeddings(buf, hidden)
    assert rows.shape == (4, hidden) and rows.dtype == np.uint16
    # The stub writes the bytes the encoder service's format writes, not only the same decoded rows.
    service_buf = bytearray(service_format.stored_nbytes(4, hidden))
    service_format.Header("image").write(memoryview(service_buf))
    service_format.embeddings(memoryview(service_buf), hidden)[:] = rows
    assert bytes(buf) == bytes(service_buf)
    got = torch.from_numpy(np.copy(rows).view(np.int16)).view(torch.bfloat16)
    assert torch.isfinite(got.float()).all()
    assert reader.size(key) == len(buf)
    reader.close()
    with expect_error(StoreUnavailable, "closed"):
        reader.fetch(key)

    fresh = StubEmbeddingReader(service_format, hidden)
    bad = bytearray(16 + hidden * 2)
    struct.pack_into("<B15x", bad, 0, 255)
    foreign = SimpleNamespace(fetch_batch=lambda reqs: [memoryview(bad)])
    with expect_error(ValueError, "unknown media kind"):
        fetch_media(foreign, [MediaRef(0, 0, 1, b"k" * 32)], image_rows(service_format, hidden))
    # Every ref is checked against its value up front, not only the refs plan_media_splice asks for.
    with expect_error(ValueError, "stored value has 4 tokens"):
        fetch_media(fresh, [MediaRef(0, 0, 4, key), MediaRef(1, 0, 8, key)], image_rows(service_format, hidden))
    # Without a chunk failure sink, a key's error is raised.
    with expect_error(Missing, (b"k" * 32).hex()):
        fetch_media(fresh, [MediaRef(0, 0, 1, b"k" * 32)], image_rows(service_format, hidden))
    # The stub's fetch_batch fails only the request it can't serve.
    zero_tokens = stub_media_key(0, 2)
    got = fresh.fetch_batch([FetchRequest(key), FetchRequest(zero_tokens), FetchRequest(b"k" * 32)])
    assert [type(g) for g in got] == [memoryview, ValueError, Missing] and "no tokens" in str(got[1])


def test_chip_major_rows_must_be_the_placeholder_where_a_ref_covers_them(expect_error):
    sp, chunk_local = 4, 32
    chunks = [PrefillChunk(0, 0, sp * chunk_local)]
    ref = MediaRef(0, 10, 18, stub_media_key(8, 0))
    positions = chip_major_positions(chunks, sp, chunk_local)
    rows = torch.ones(sp, chunk_local, dtype=torch.int64)
    rows[(positions >= 10) & (positions < 18)] = PLACEHOLDER
    assert_chip_major_placeholders(rows, chunks, [ref])
    rows[0, 0] = 3  # position 0 is not in the ref
    assert_chip_major_placeholders(rows, chunks, [ref])
    covered = (positions >= 10) & (positions < 18)
    rows[covered] = 9
    with expect_error(ValueError, "not the media placeholder"):
        assert_chip_major_placeholders(rows, chunks, [ref])


def test_runtime_pops_media_refs_and_refuses_them_off_the_first_rank(monkeypatch, expect_error):
    from models.demos.deepseek_v3_d_p.tt.kimi_k3.runtime import TtKimiK3Runtime
    from models.demos.deepseek_v3_d_p.tt.tt_prefill_runtime import TtPrefillRuntime

    runtime = object.__new__(TtKimiK3Runtime)
    runtime.model = SimpleNamespace(media_refs_hook=None)
    runtime.media_embedding_reader = object()
    runtime.config = SimpleNamespace(is_first_rank=False, use_trace=False)
    with expect_error(ValueError, "non-first rank"):
        runtime._arm_media((object(),))
    runtime.config = SimpleNamespace(is_first_rank=True, use_trace=True)
    with expect_error(ValueError, "traced splice's buffers"):
        runtime._arm_media((object(),))

    seen = {}

    def shared(self, *args, **kwargs):
        assert "media_refs" not in kwargs
        seen["hook"] = self.model.media_refs_hook
        return "ok"

    monkeypatch.setattr(TtPrefillRuntime, "prefill_chunk", shared)
    monkeypatch.setattr(TtPrefillRuntime, "prefill_forward", shared)
    runtime.config = SimpleNamespace(
        is_first_rank=True,
        use_trace=False,
        chunk_size=32,
        forward_chunks=1,
        num_users=1,
        max_seq_len=64,
    )
    ref = MediaRef(0, 0, 4, stub_media_key(4, 0))
    assert runtime.prefill_chunk(object(), object(), 0, 0, 32, media_refs=(ref,)) == "ok"
    assert seen["hook"] == (ref,)
    assert runtime.model.media_refs_hook is None
    chunks = [PrefillChunk(0, 0, 32)]
    assert runtime.prefill_forward(object(), object(), chunks, media_refs=(ref,)) == "ok"
    assert runtime.model.media_refs_hook is None


def test_warm_media_splices_the_largest_load_once_without_a_device():
    from models.demos.deepseek_v3_d_p.tt.kimi_k3.runtime import TtKimiK3Runtime

    runtime = object.__new__(TtKimiK3Runtime)
    runtime.media_embedding_reader = object()
    calls = []

    class Model:
        def warm_media(self, refs, chunk, n):
            calls.append((list(refs), chunk, n))

    runtime.model = Model()
    # One chunk a forward, and the media manifest's packed shape of four: one warm either way, one image per chunk.
    for n_chunks in (1, 4):
        runtime.config = SimpleNamespace(
            is_first_rank=True, use_trace=False, sp_factor=SP, chunk_size=128, forward_chunks=n_chunks
        )
        calls.clear()
        runtime._warm_media()
        refs = [MediaRef(k, 0, CHUNK_LOCAL, stub_media_key(CHUNK_LOCAL, k)) for k in range(n_chunks)]
        assert calls == [(refs, 128, n_chunks)]
        # Every image row lands on the first SP rank, filling one slot per position it holds: the tallest table.
        chunks = [PrefillChunk(k, 0, 128) for k in range(n_chunks)]
        plan = plan_media_splice(refs, chunks, _rows, SP, CHUNK_LOCAL, by_position=True)
        s_local = n_chunks * CHUNK_LOCAL
        assert {rank for rank, _, _ in plan.runs} == {0}
        assert sum(len(rows) for _, _, rows in plan.runs) == s_local == int(plan.lookup.max())
        assert tuple(plan.lookup.shape) == (SP, s_local) and int(plan.is_img.sum()) == s_local
    # Traced (compile()'s warm passes cover its one table), off the first rank, or without a reader: no eager warm.
    for cfg, reader in (
        (SimpleNamespace(is_first_rank=True, use_trace=True, sp_factor=SP, chunk_size=128, forward_chunks=4), object()),
        (
            SimpleNamespace(is_first_rank=False, use_trace=False, sp_factor=SP, chunk_size=128, forward_chunks=4),
            object(),
        ),
        (SimpleNamespace(is_first_rank=True, use_trace=False, sp_factor=SP, chunk_size=128, forward_chunks=4), None),
    ):
        runtime.config, runtime.media_embedding_reader = cfg, reader
        calls.clear()
        runtime._warm_media()
        assert calls == []


def test_kimi_adapters_take_media():
    from models.demos.common.prefill.adapter import get_adapter

    assert get_adapter("kimi_k3").supports_media
    assert get_adapter("kimi_k3_1").supports_media


# --- The adapter opens the reader as MiniMax-M3's does, so a deployment's media settings carry over ---


def _reader_params(**overrides):
    return SimpleNamespace(**{"is_first_rank": True, "media_max_refs": 4, **overrides})


@pytest.mark.parametrize("params", [_reader_params(media_max_refs=0), _reader_params(is_first_rank=False)])
def test_adapter_opens_no_reader_without_media_or_off_the_first_rank(monkeypatch, params):
    from models.demos.deepseek_v3_d_p.tt.runners.adapters.kimi_k3 import KimiK3Adapter

    monkeypatch.setenv("PREFILL_MEDIA_STORE_MASTER", "master:50051")  # never read: no reader is opened
    assert KimiK3Adapter.supports_media
    assert KimiK3Adapter._open_media_reader(SimpleNamespace(hidden_size=64), params) is None


def test_adapter_opens_the_mooncake_reader_when_the_store_master_is_set(monkeypatch):
    import sys
    import types

    from models.common.multimedia_store.config import MediaEmbeddingStoreConfig
    from models.demos.deepseek_v3_d_p.tt.runners.adapters.kimi_k3 import KimiK3Adapter

    store_config = object()
    monkeypatch.setattr(MediaEmbeddingStoreConfig, "from_env", classmethod(lambda cls: store_config))
    opened = []
    fake = types.ModuleType("models.common.multimedia_store.mooncake_store")
    fake.MooncakeEmbeddingReader = SimpleNamespace(open=lambda cfg: opened.append(cfg) or "mooncake-reader")
    monkeypatch.setitem(sys.modules, "models.common.multimedia_store.mooncake_store", fake)
    monkeypatch.setenv("PREFILL_MEDIA_STUB_EMBEDDINGS", "1")  # the store wins over the stub
    reader = KimiK3Adapter._open_media_reader(SimpleNamespace(hidden_size=64), _reader_params())
    assert reader == "mooncake-reader" and opened == [store_config]


def test_adapter_falls_back_to_the_stub_reader_then_refuses(monkeypatch, expect_error):
    from models.demos.deepseek_v3_d_p.tt.runners.adapters.kimi_k3 import KimiK3Adapter

    monkeypatch.delenv("PREFILL_MEDIA_STORE_MASTER", raising=False)
    monkeypatch.setenv("PREFILL_MEDIA_STUB_EMBEDDINGS", "1")
    reader = KimiK3Adapter._open_media_reader(SimpleNamespace(hidden_size=64), _reader_params())
    assert isinstance(reader, StubEmbeddingReader) and reader.hidden == 64 and reader.media_format is service_format
    monkeypatch.delenv("PREFILL_MEDIA_STUB_EMBEDDINGS")
    with expect_error(ValueError, "PREFILL_MEDIA_STORE_MASTER"):
        KimiK3Adapter._open_media_reader(SimpleNamespace(hidden_size=64), _reader_params())


def test_build_runtime_hands_over_the_reader_and_closes_it_if_the_build_fails(monkeypatch, expect_error):
    from models.demos.deepseek_v3_d_p.tt import tt_ccl
    from models.demos.deepseek_v3_d_p.tt.kimi_k3 import runtime as k3_runtime
    from models.demos.deepseek_v3_d_p.tt.runners.adapters.kimi_k3 import KimiK3Adapter

    reader = Mock()
    monkeypatch.setattr(KimiK3Adapter, "_open_media_reader", staticmethod(lambda hf_config, params: reader))
    monkeypatch.setattr(tt_ccl, "per_axis_topology", lambda *args, **kwargs: (None, None))
    built = Mock()
    monkeypatch.setattr(k3_runtime, "TtKimiK3Runtime", built)
    adapter, params = KimiK3Adapter(), _media_run_params()
    adapter.build_runtime(mesh_device=None, hf_config=None, params=params)
    assert built.call_args.kwargs["media_embedding_reader"] is reader
    reader.close.assert_not_called()

    built.side_effect = RuntimeError("weights")
    with expect_error(RuntimeError, "weights"):
        adapter.build_runtime(mesh_device=None, hf_config=None, params=params)
    reader.close.assert_called_once()


def test_release_trace_closes_the_reader_once(monkeypatch):
    from models.demos.deepseek_v3_d_p.tt.kimi_k3.runtime import TtKimiK3Runtime
    from models.demos.deepseek_v3_d_p.tt.tt_prefill_runtime import TtPrefillRuntime

    monkeypatch.setattr(TtPrefillRuntime, "release_trace", lambda self: None)
    runtime = object.__new__(TtKimiK3Runtime)
    runtime.media_embedding_reader = reader = Mock()
    runtime.release_trace()
    runtime.release_trace()
    reader.close.assert_called_once()
    assert runtime.media_embedding_reader is None


def test_release_trace_logs_a_failed_reader_close(monkeypatch):
    from models.demos.deepseek_v3_d_p.tt.kimi_k3.runtime import TtKimiK3Runtime
    from models.demos.deepseek_v3_d_p.tt.tt_prefill_runtime import TtPrefillRuntime

    monkeypatch.setattr(TtPrefillRuntime, "release_trace", lambda self: None)
    runtime = object.__new__(TtKimiK3Runtime)
    runtime.media_embedding_reader = reader = Mock()
    reader.close.side_effect = OSError("store")
    runtime.release_trace()
    reader.close.assert_called_once()
    assert runtime.media_embedding_reader is None


def test_release_trace_closes_the_reader_when_the_traced_release_fails(monkeypatch, expect_error):
    from models.demos.deepseek_v3_d_p.tt.kimi_k3.runtime import TtKimiK3Runtime
    from models.demos.deepseek_v3_d_p.tt.tt_prefill_runtime import TtPrefillRuntime

    monkeypatch.setattr(TtPrefillRuntime, "release_trace", lambda self: None)
    runtime = object.__new__(TtKimiK3Runtime)
    runtime.model = Mock()
    runtime.model.traced_media.release.side_effect = RuntimeError("device")
    runtime.media_embedding_reader = reader = Mock()
    with expect_error(RuntimeError, "device"):
        runtime.release_trace()
    reader.close.assert_called_once()
    assert runtime.media_embedding_reader is None
    assert runtime.model.traced_media is None


def _media_run_params():
    from models.demos.common.prefill.adapter import PrefillRunParams

    return PrefillRunParams(
        mesh_shape=(4, 4),
        num_layers=12,
        first_layer_idx=0,
        is_first_rank=True,
        is_last_rank=False,
        max_seq_len=4 * 2560,
        chunk_size=2560,
        num_users=95,
        capacity_factor=8,
        num_links=2,
        gate_mode_name="DEVICE_FP32",
        kv_only_last_layer=False,
        weight_cache_path=None,
        sp_axis=SP_AXIS,
        tp_axis=TP_AXIS,
        use_trace=False,
        forward_chunks=2,
        media_max_refs=4,
    )


# --- The encoder service's stored value splices as-is ---


def test_the_encoder_stub_encode_decodes_to_its_bf16_rows():
    """The encoder's stub-embeddings encode (KimiK3Media.encode with stub_embeddings) writes format.Header("image")
    and bf16 rows, the layout the real encode writes; fetch_media hands those exact rows to the splice. The real
    encode needs the encoder weights and is not run here."""
    from models.experimental.kimi_k3_moonvit_v2.service.media import K3Image, KimiK3Media

    hidden = 64
    media = object.__new__(KimiK3Media)  # skips the tokenizer load; encode reads only these
    media.hidden, media._stub, media._traces, media._model = hidden, False, None, None
    media.placeholder_token_ids = {"image": PLACEHOLDER}
    media.load(None, "", "image", {"stub_embeddings": True})
    item = K3Image(pixels=np.full((56, 84, 3), 7, np.uint8), grid_h=2, grid_w=3, width=84, height=56)
    slot = bytearray(media.stored_nbytes(item))
    media.encode([item], [memoryview(slot)])

    key = b"k" * 32
    reader = SimpleNamespace(fetch_batch=lambda reqs: [memoryview(bytes(slot))])
    ref = MediaRef(0, 0, item.n_tokens, key)
    rows = fetch_media(reader, [ref], image_rows(service_format, hidden))[1](ref)
    assert rows.dtype == np.uint16 and rows.shape == (item.n_tokens, hidden)
    header = 16  # format.py: one kind byte, padded to 16 so the rows stay aligned
    expected = np.frombuffer(bytes(slot), np.uint16, offset=header).reshape(item.n_tokens, hidden)
    assert np.array_equal(rows, expected)
    as_bf16 = torch.from_numpy(rows.astype(np.int16)).view(torch.bfloat16)
    assert as_bf16.abs().max() > 0 and torch.isfinite(as_bf16.float()).all()


def _image_video_blocks_image(hidden: int) -> tuple:
    """An image, two video blocks separated by a timestamp, and an image, over two prefill chunks. The first video
    block crosses the chunk boundary: both of its refs name the same complete block, not two slices or the whole
    video. Returns the chunks, the stored values by key, the refs and the rows each position should get."""
    bounds = [(4, 8), (29, 35), (42, 48), (52, 58)]
    chunks = [PrefillChunk(0, 0, 32), PrefillChunk(0, 32, 64)]
    values, refs = {}, []
    expected = np.zeros((64, hidden), np.uint16)
    for i, ((lo, hi), kind) in enumerate(zip(bounds, ("image", "video", "video", "image")), 1):
        key = bytes([i]) * 32
        value = memoryview(bytearray(service_format.stored_nbytes(hi - lo, hidden)))
        service_format.Header(kind).write(value)
        expected[lo:hi] = 100 * i + np.arange((hi - lo) * hidden).reshape(-1, hidden)
        service_format.embeddings(value, hidden)[:] = expected[lo:hi]
        values[key] = value
        refs.extend(MediaRef(k, lo, hi, key) for k, c in enumerate(chunks) if lo < c.actual_end and hi > c.actual_start)
    return chunks, values, refs, expected


def _spliced_rows(plan, hidden: int) -> np.ndarray:
    """The rows a plan puts at each position of one SP rank: zeros where it splices nothing."""
    table = np.zeros((int(plan.lookup.max()) + 1, hidden), np.uint16)
    for _, slot, run in plan.runs:
        table[slot : slot + len(run)] = run
    return table[plan.lookup.numpy()[0]]


def _stored_video(ref, hidden=8):
    rows = np.arange(1, ref.num_tokens * hidden + 1, dtype=np.uint16).reshape(-1, hidden)
    value = memoryview(bytearray(service_format.stored_nbytes(ref.num_tokens, hidden)))
    service_format.Header("video").write(value)
    service_format.embeddings(value, hidden)[:] = rows
    return value, rows


def test_image_video_blocks_image_splice_in_prompt_order(expect_error):
    """Images and video blocks come back from one fetch and splice where their refs say, the block that crosses the
    chunk boundary into both chunks. A value of the wrong size is refused."""
    hidden = 8
    chunks, values, refs, expected = _image_video_blocks_image(hidden)

    def fetch(requests):
        assert [(r.media_key, r.offset, r.length) for r in requests] == [(key, 0, -1) for key in values]
        return list(values.values())

    kept, rows_of, failed = fetch_media(SimpleNamespace(fetch_batch=fetch), refs, media_rows(service_format, hidden))
    assert kept == refs and failed == {}
    plan = plan_media_splice(kept, chunks, rows_of, sp=1, chunk_local=32, by_position=True)
    np.testing.assert_array_equal(plan.is_img.numpy(), expected[:, 0] != 0)
    np.testing.assert_array_equal(_spliced_rows(plan, hidden), expected)

    # A value that holds two segments' rows for one pad run must still fail before staging.
    first, second = list(values.values())[1:3]
    aggregate = memoryview(bytes(first) + bytes(second[16:]))
    with expect_error(ValueError, "stored value has 12 tokens, the ref names 6"):
        fetch_media(SimpleNamespace(fetch_batch=lambda _: [aggregate]), [refs[1]], media_rows(service_format, hidden))


def test_a_missing_video_block_that_spans_two_chunks_fails_both():
    """The video block that crosses the chunk boundary is Missing: both chunks that hold its pads fail, each once,
    and nothing of theirs is spliced. A third chunk, another request's, still gets its image's rows."""
    hidden = 8
    chunks, values, refs, _ = _image_video_blocks_image(hidden)
    spanning = refs[1].media_key
    assert [r.chunk_index for r in refs if r.media_key == spanning] == [0, 1]
    other = bytes([9]) * 32
    values[other] = memoryview(bytearray(service_format.stored_nbytes(4, hidden)))
    service_format.Header("image").write(values[other])
    service_format.embeddings(values[other], hidden)[:] = 7
    chunks = [*chunks, PrefillChunk(3, 0, 32)]
    refs = [*refs, MediaRef(2, 10, 14, other)]

    def fetch(requests):
        return [Missing(r.media_key) if r.media_key == spanning else values[r.media_key] for r in requests]

    sink, failures = Mock(), Counter()
    kept, rows_of, failed = fetch_media(
        SimpleNamespace(fetch_batch=fetch), refs, media_rows(service_format, hidden), sink, failures
    )
    assert kept == [refs[-1]]
    assert list(failed) == [0, 1] and all(isinstance(e, Missing) for e in failed.values())
    report_failed(chunks, failed, sink, failures)
    assert sink.chunk_failed.call_args_list == [call(0, 0, 32), call(0, 32, 64)]
    assert failures == Counter({"Missing": 2})
    plan = plan_media_splice(kept, chunks, rows_of, sp=1, chunk_local=32, by_position=True)
    rows = _spliced_rows(plan, hidden)
    assert int(plan.is_img.sum()) == 4 and (rows[2 * 32 + 10 : 2 * 32 + 14] == 7).all()
    assert not rows[: 2 * 32].any()


# --- The one-shot hook, balanced layouts, and the warm-up's zero rows ---


def _bare_transformer(**attrs):
    from models.demos.deepseek_v3_d_p.tt.kimi_k3.transformer import TtKimiK3Transformer

    model = object.__new__(TtKimiK3Transformer)
    model.media_refs_hook, model.is_balanced, model.is_first_rank = None, False, True
    model.media_embedding_reader, model._media_splice = None, None
    model.chunk_failure_sink, model.media_failures = None, Counter()
    for name, value in attrs.items():
        setattr(model, name, value)
    return model


def test_a_refused_forward_does_not_leave_the_hook_armed(monkeypatch, expect_error):
    from models.demos.deepseek_v3_d_p.tt.kimi_k3.runtime import TtKimiK3Runtime
    from models.demos.deepseek_v3_d_p.tt.tt_prefill_runtime import TtPrefillRuntime

    ref = MediaRef(0, 0, 4, stub_media_key(4, 0))
    model = _bare_transformer(media_refs_hook=(ref,))
    with expect_error(ValueError, "argument and on the runtime hook"):
        model._take_media_hook((ref,))
    assert model.media_refs_hook is None
    assert model._take_media_hook(()) == ()

    def failing(self, *args, **kwargs):
        raise RuntimeError("device")

    monkeypatch.setattr(TtPrefillRuntime, "prefill_forward", failing)
    runtime = object.__new__(TtKimiK3Runtime)
    runtime.model = SimpleNamespace(media_refs_hook=None)
    runtime.media_embedding_reader = object()
    runtime.config = SimpleNamespace(
        is_first_rank=True, use_trace=False, chunk_size=32, forward_chunks=1, num_users=1, max_seq_len=64
    )
    with expect_error(RuntimeError, "device"):
        runtime.prefill_forward(object(), object(), [PrefillChunk(0, 0, 32)], media_refs=(ref,))
    assert runtime.model.media_refs_hook is None


def test_a_balanced_layout_refuses_media(expect_error):
    ref = MediaRef(0, 0, 4, stub_media_key(4, 0))
    _bare_transformer()._check_media((ref,))
    _bare_transformer(is_balanced=True)._check_media(())
    with expect_error(ValueError, "is_balanced=True"):
        _bare_transformer(is_balanced=True)._check_media((ref,))
    with expect_error(ValueError, "first rank"):
        _bare_transformer(is_first_rank=False)._check_media((ref,))


def test_the_warm_up_splices_given_rows_without_a_reader(monkeypatch):
    """warm_media passes zero rows through rows_of, as MiniMax-M3's warm-up does: no reader is read."""
    from models.demos.deepseek_v3_d_p.tt.kimi_k3 import media_splice as media_splice_module

    ref = MediaRef(0, 0, 4, stub_media_key(4, 0))
    splice = Mock()
    model = _bare_transformer(_media_splice=splice)
    rows_of = lambda r: np.zeros((r.num_tokens, 8), np.uint16)
    model._splice_media("hidden", ["chunk"], (ref,), rows_of=rows_of)
    splice.apply.assert_called_once_with("hidden", ["chunk"], (ref,), rows_of=rows_of)

    fetched = []
    reader = SimpleNamespace(fetch_batch=lambda reqs: fetched.append(reqs))
    kimi = KimiMediaSplice(None, hidden=8, sp=SP, mesh_shape=(4, 4), sp_axis=SP_AXIS, tp_axis=TP_AXIS, reader=reader)
    kimi.buffers = SimpleNamespace(refill=lambda plan: None)
    kimi._s_local = CHUNK_LOCAL
    monkeypatch.setattr(media_splice_module, "splice_media", lambda emb, buffers: emb)
    emb = SimpleNamespace(shape=(1, 1, CHUNK_LOCAL, 8))
    assert kimi.apply(emb, [PrefillChunk(0, 0, SP * CHUNK_LOCAL)], [ref], rows_of=rows_of) is emb
    assert fetched == []


# --- Traced splice (KimiMediaSplice with s_total): host-side staging, no device. ----------------------------------


TP = 2  # the traced splice's host tests run on a TP x SP mesh


class _DeviceTensor:
    """A device buffer on host: its value and declared topology. A copy into it replaces the topology, as ttnn's
    copy_host_to_device_tensor does."""

    def __init__(self, value, topology=None):
        self.value, self.topology = value, topology

    def tensor_topology(self):
        return self.topology

    def update_tensor_topology(self, topology):
        self.topology = topology


def _traced_splice(monkeypatch, hidden=8, s_total=4 * SP * CHUNK_LOCAL):
    """A traced KimiMediaSplice on a real MediaSpliceBuffers, with ttnn's transfers kept on host: per chip its table
    rows (unwritten rows hold 7s), plus the lookup and is_img. Returns it and the log of its writes."""
    import ttnn

    writes = []

    def allocate(shape, dtype, layout, mesh_device, memory_config):
        _, height, cols = shape
        return _DeviceTensor({c: np.full((height, cols), 7, np.int16) for c in np.ndindex(*mesh_device.shape)})

    def write_regions(table, regions):
        writes.append(("table", regions))
        for coord, offset, rows in regions:
            chip = table.value[coord]
            row, rest = divmod(offset, chip.shape[1] * 2)
            assert rest == 0 and rows.shape[1] == chip.shape[1]
            chip[row : row + len(rows)] = rows.view(np.int16)

    def copy(host, dst):
        writes.append((dst.name, host.value))
        dst.value, dst.topology = host.value, "replaced"

    monkeypatch.setattr(ttnn, "ShardTensor2dMesh", lambda mesh_device, dims, mesh_shape: dims)
    monkeypatch.setattr(ttnn, "from_torch", lambda t, mesh_mapper, **kwargs: _DeviceTensor(t.clone(), mesh_mapper))
    monkeypatch.setattr(ttnn, "Shape", list)
    monkeypatch.setattr(ttnn, "MeshCoordinate", lambda *coord: coord)
    monkeypatch.setattr(ttnn, "allocate_tensor_on_device", allocate)
    monkeypatch.setattr(ttnn, "copy_host_to_device_tensor_regions", write_regions)
    monkeypatch.setattr(ttnn, "copy_host_to_device_tensor", copy)
    monkeypatch.setattr(ttnn, "deallocate", lambda t: writes.append(("deallocate", t)))
    splice = KimiMediaSplice(
        SimpleNamespace(shape=(TP, SP)),
        hidden=hidden,
        sp=SP,
        mesh_shape=(TP, SP),
        sp_axis=1,
        tp_axis=0,
        reader=None,
        s_total=s_total,
    )
    b = splice.buffers
    b.lookup.name, b.is_img.name = "lookup", "is_img"
    writes.clear()  # the constructor's zero row
    return splice, writes


def _chip_view(splice):
    """Per SP rank, as a replay reads them: its table (the TP chips' columns side by side), lookup and is_img."""
    b = splice.buffers
    tables = [np.concatenate([b.table.value[t, r] for t in range(TP)], axis=1) for r in range(SP)]
    return tables, b.lookup.value.reshape(SP, -1), b.is_img.value.reshape(SP, -1).bool()


def test_traced_stage_writes_the_plan_into_the_persistent_buffers(monkeypatch):
    splice, writes = _traced_splice(monkeypatch)
    chunks = [PrefillChunk(k, 0, SP * CHUNK_LOCAL) for k in range(4)]

    def rows_of(ref):
        return np.arange(ref.num_tokens * 8, dtype=np.int16).reshape(-1, 8) + 1

    refs = [MediaRef(0, 4, 40, stub_media_key(36, 0)), MediaRef(2, 0, SP * CHUNK_LOCAL, stub_media_key(128, 1))]
    splice.stage(chunks, refs, rows_of=rows_of)
    assert [name for name, _ in writes] == ["table", "lookup", "is_img"]
    b = splice.buffers
    assert "replaced" not in (b.lookup.topology, b.is_img.topology)
    tables, lookup, is_img = _chip_view(splice)
    assert int(is_img.sum()) == 36 + SP * CHUNK_LOCAL
    # Every slot the lookup names holds its image row, its columns split over TP; row 0 stays zero.
    for sp_row, slot, run in splice.plan(chunks, refs, rows_of=rows_of).runs:
        np.testing.assert_array_equal(tables[sp_row][slot : slot + len(run)], run)
    for table in tables:
        assert len(table) == 160 and not table[0].any()  # 128 positions + the zero row, in whole tiles


def test_traced_stage_clears_is_img_once_after_a_spliced_forward(monkeypatch):
    splice, writes = _traced_splice(monkeypatch)
    chunks = [PrefillChunk(k, 0, SP * CHUNK_LOCAL) for k in range(4)]
    splice.stage(chunks, ())  # nothing staged before: nothing to clear
    assert writes == []
    refs = [MediaRef(1, 8, 16, stub_media_key(8, 0))]
    splice.stage(chunks, refs, rows_of=lambda ref: np.ones((ref.num_tokens, 8), np.int16))
    writes.clear()
    splice.stage(chunks, ())
    assert [name for name, _ in writes] == ["is_img"] and not writes[0][1].any()
    writes.clear()
    splice.stage(chunks, ())
    assert writes == []


def test_traced_runtime_stages_every_forward_and_hands_no_refs_on(monkeypatch, expect_error):
    from models.demos.deepseek_v3_d_p.tt.kimi_k3.runtime import TtKimiK3Runtime
    from models.demos.deepseek_v3_d_p.tt.tt_prefill_runtime import TtPrefillRuntime

    staged, seen = [], []
    ref = MediaRef(0, 0, 4, stub_media_key(4, 0))
    video, expected = _stored_video(ref)

    class Traced:
        hidden = 8

        def stage(self, chunks, refs, rows_of):
            if refs:
                np.testing.assert_array_equal(rows_of(refs[0]), expected)
            staged.append(tuple(refs))

    runtime = object.__new__(TtKimiK3Runtime)
    runtime.model = SimpleNamespace(
        media_refs_hook=None, traced_media=Traced(), chunk_failure_sink=None, media_failures=Counter()
    )
    runtime.media_embedding_reader = _reader({ref.media_key: video})
    runtime.config = SimpleNamespace(
        is_first_rank=True, use_trace=True, chunk_size=32, forward_chunks=2, num_users=2, max_seq_len=64
    )
    runtime._trace_metadata_msg = SimpleNamespace(shape=(1, 1, 1, 8))

    def shared(self, *args, **kwargs):
        assert "media_refs" not in kwargs and self.model.media_refs_hook is None
        seen.append(kwargs.get("metadata_msg"))
        return "ok"

    monkeypatch.setattr(TtPrefillRuntime, "prefill_forward", shared)
    monkeypatch.setattr(TtPrefillRuntime, "trace_metadata_msg", property(lambda self: self._trace_metadata_msg))
    chunks = [PrefillChunk(0, 0, 32), PrefillChunk(1, 0, 32)]
    record = SimpleNamespace(shape=(1, 1, 1, 8))
    assert runtime.prefill_forward(object(), object(), chunks, media_refs=(ref,), metadata_msg=record) == "ok"
    assert runtime.prefill_forward(object(), object(), chunks, metadata_msg=record) == "ok"
    assert staged == [(ref,), ()]
    # The H2D metadata with its refs is longer than the chunk record the traced D2D send forwards.
    with expect_error(ValueError, "without the refs"):
        runtime.prefill_forward(object(), object(), chunks, metadata_msg=SimpleNamespace(shape=(1, 1, 1, 40)))


def test_traced_runtime_stages_every_single_chunk_forward(monkeypatch, expect_error):
    """One chunk per forward, traced: prefill_chunk stages the chunk's refs (or clears) before the shared replay,
    hands no refs on, and passes the received metadata through whatever its width."""
    from models.demos.deepseek_v3_d_p.tt.kimi_k3.runtime import TtKimiK3Runtime
    from models.demos.deepseek_v3_d_p.tt.tt_prefill_runtime import TtPrefillRuntime

    staged, seen = [], []

    class Traced:
        hidden = 8

        def stage(self, chunks, refs, rows_of):
            staged.append((chunks, tuple(refs)))

    runtime = object.__new__(TtKimiK3Runtime)
    runtime.model = SimpleNamespace(
        media_refs_hook=None, traced_media=Traced(), chunk_failure_sink=None, media_failures=Counter()
    )
    runtime.media_embedding_reader = StubEmbeddingReader(service_format, 8)
    runtime.config = SimpleNamespace(
        is_first_rank=True, use_trace=True, chunk_size=32, forward_chunks=1, num_users=2, max_seq_len=64
    )

    def shared(self, input_tensor, kv_caches, slot_id, actual_start, actual_end, metadata_msg=None):
        assert self.model.media_refs_hook is None
        seen.append(metadata_msg)
        return "ok"

    monkeypatch.setattr(TtPrefillRuntime, "prefill_chunk", shared)
    ref = MediaRef(0, 32, 36, stub_media_key(4, 0))
    received = SimpleNamespace(shape=(1, 1, 1, 40))
    bounds = dict(slot_id=1, actual_start=32, actual_end=64)
    assert runtime.prefill_chunk(object(), object(), **bounds, metadata_msg=received, media_refs=(ref,)) == "ok"
    assert runtime.prefill_chunk(object(), object(), **bounds, metadata_msg=received) == "ok"
    assert runtime.prefill_chunk(object(), object(), None, None, None, metadata_msg=received) == "ok"
    assert staged == [([PrefillChunk(1, 32, 64)], (ref,)), (None, ()), (None, ())]
    assert seen == [received] * 3
    with expect_error(ValueError, "host slot and bounds"):
        runtime.prefill_chunk(object(), object(), None, None, None, metadata_msg=received, media_refs=(ref,))
    with expect_error(ValueError, "does not overlap"):
        runtime.prefill_chunk(object(), object(), **bounds, media_refs=(MediaRef(0, 80, 88, stub_media_key(8, 0)),))
    assert len(staged) == 3


def test_single_chunk_media_failure_requires_and_reports_the_host_slot(monkeypatch, expect_error):
    from models.demos.deepseek_v3_d_p.tt.kimi_k3.runtime import TtKimiK3Runtime
    from models.demos.deepseek_v3_d_p.tt.tt_prefill_runtime import TtPrefillRuntime

    runtime = object.__new__(TtKimiK3Runtime)
    runtime.config = SimpleNamespace(is_first_rank=True, use_trace=True)
    runtime.media_embedding_reader = Mock(wraps=StubEmbeddingReader(service_format, 8))
    sink, splice = Mock(), Mock(hidden=8)
    runtime.model = SimpleNamespace(traced_media=splice, chunk_failure_sink=sink, media_failures=Counter())
    replay = []

    def shared(self, input_tensor, kv_caches, slot_id, actual_start, actual_end, metadata_msg):
        replay.append(metadata_msg)

    monkeypatch.setattr(TtPrefillRuntime, "prefill_chunk", shared)
    received = object()
    media = dict(metadata_msg=received, media_refs=(MediaRef(0, 32, 36, b"m" * 32),))
    with expect_error(ValueError, "host slot and bounds"):
        runtime.prefill_chunk(object(), object(), None, 32, 64, **media)
    runtime.media_embedding_reader.fetch_batch.assert_not_called()
    splice.stage.assert_not_called()
    sink.chunk_failed.assert_not_called()
    assert not replay

    # A missing media item fails exactly the named request, including when slot zero is legitimate.
    for slot in (7, 0):
        runtime.prefill_chunk(object(), object(), slot, 32, 64, **media)
    assert sink.chunk_failed.call_args_list == [call(7, 32, 64), call(0, 32, 64)]
    assert replay == [received, received]


def test_traced_metadata_copy_takes_the_leading_chunk_record(monkeypatch, expect_error):
    """A traced first rank at one chunk per forward receives its chunk record followed by the media refs: the copy
    into the persistent record takes the leading words through one slice, freed after, and a message already the
    record's width is copied as it is. A message of any other width, or a wide one on a rank without media refs, is
    refused before any device op. The warm message is as wide as the received one, so the slice compiles before the
    capture. With rope_offset the record also holds the offset word, and a later rank's message also carries the image
    grids, which the copy leaves out."""
    from models.demos.common.prefill.prefill_chunk import media_grid_word_count, metadata_size_bytes
    from models.demos.deepseek_v3_d_p.tt import tt_prefill_runtime as shared

    ops = []

    def slice_(t, begin, end):
        ops.append(("slice", t.shape[-1], end[-1] - begin[-1]))
        return SimpleNamespace(shape=(1, 1, 1, end[-1] - begin[-1]), of=t)

    monkeypatch.setattr(shared.ttnn, "slice", slice_)
    monkeypatch.setattr(shared.ttnn, "copy", lambda src, dst: ops.append(("copy", src.shape[-1])))
    monkeypatch.setattr(shared.ttnn, "deallocate", lambda t: ops.append(("free", t.shape[-1])))
    runtime = object.__new__(shared.TtPrefillRuntime)
    runtime._trace_metadata_msg = SimpleNamespace(shape=(1, 1, 1, 3))
    runtime._trace_metadata = SimpleNamespace(scalars=())
    wide = metadata_size_bytes(1, 4) // 4
    runtime.config = SimpleNamespace(is_first_rank=True, media_max_refs=4, rope_offset=False)
    runtime._metadata_from_msg(SimpleNamespace(shape=(1, 1, 1, wide)))
    assert ops == [("slice", wide, 3), ("copy", 3), ("free", 3)]
    del ops[:]
    runtime._metadata_from_msg(SimpleNamespace(shape=(1, 1, 1, 3)))
    assert ops == [("copy", 3)]
    del ops[:]
    with expect_error(ValueError, f"metadata message of {wide + 1} words: the traced record holds 3"):
        runtime._metadata_from_msg(SimpleNamespace(shape=(1, 1, 1, wide + 1)))
    for first, refs in ((False, 4), (True, 0)):
        runtime.config = SimpleNamespace(is_first_rank=first, media_max_refs=refs, rope_offset=False)
        with expect_error(ValueError, f"metadata message of {wide} words: the traced record holds 3"):
            runtime._metadata_from_msg(SimpleNamespace(shape=(1, 1, 1, wide)))
    assert ops == []

    made = []
    monkeypatch.setattr(shared.TtPrefillRuntime, "_meta_words_dev", lambda self, vals: made.append(vals) or vals)
    for first, refs, want in ((True, 4, wide), (True, 0, 3), (False, 4, 3)):
        runtime.config = SimpleNamespace(is_first_rank=first, media_max_refs=refs, rope_offset=False)
        assert runtime._warm_metadata_msg((0, 0, 32)) == (0, 0, 32) + (0,) * (want - 3)

    # A later MTP rank's record: the chunk, the offset, the provided-levels word.
    runtime._trace_metadata_msg = SimpleNamespace(shape=(1, 1, 1, 5))
    runtime.config = SimpleNamespace(is_first_rank=False, media_max_refs=2, rope_offset=True)
    received = 5 + media_grid_word_count(2)
    assert runtime._warm_metadata_msg((0, 0, 32, 0, 0)) == (0, 0, 32, 0, 0) + (0,) * (received - 5)
    del ops[:]
    runtime._metadata_from_msg(SimpleNamespace(shape=(1, 1, 1, received)))
    assert ops == [("slice", received, 5), ("copy", 5), ("free", 5)]
    runtime._trace_metadata_msg = SimpleNamespace(shape=(1, 1, 1, 4))
    runtime.config = SimpleNamespace(is_first_rank=True, media_max_refs=2, rope_offset=True)
    assert len(runtime._warm_metadata_msg((0, 0, 32, 0))) == metadata_size_bytes(1, 2, True) // 4


def test_traced_media_is_allocated_before_the_shared_compile(monkeypatch, expect_error):
    from models.demos.deepseek_v3_d_p.tt.kimi_k3.runtime import TtKimiK3Runtime
    from models.demos.deepseek_v3_d_p.tt.tt_prefill_runtime import TtPrefillRuntime

    order = []

    class Model:
        has_kda_layers = False
        traced_media = None
        kda_states = None

        def warm_media(self, refs, chunk, n):
            order.append(("warm", n))

        def enable_traced_media(self, s_total):
            order.append(("enable", s_total))

    monkeypatch.setattr(TtPrefillRuntime, "compile", lambda self, kv: order.append(("compile", None)))
    runtime = object.__new__(TtKimiK3Runtime)
    runtime.model = Model()
    runtime.media_embedding_reader = object()
    runtime.config = SimpleNamespace(is_first_rank=True, use_trace=True, chunk_size=32, forward_chunks=2, sp_factor=SP)
    runtime.compile(SimpleNamespace(kda_states=None))
    assert order == [("enable", 64), ("compile", None)]
    # One chunk per forward: the same buffers, one chunk long.
    order.clear()
    runtime.config = SimpleNamespace(is_first_rank=True, use_trace=True, chunk_size=32, forward_chunks=1, sp_factor=SP)
    runtime.compile(SimpleNamespace(kda_states=None))
    assert order == [("enable", 32), ("compile", None)]
    # Eager, or off the first rank: nothing allocated. Eager warms the splice once, after the shared compile.
    order.clear()
    for cfg in (
        SimpleNamespace(is_first_rank=True, use_trace=False, chunk_size=32, forward_chunks=2, sp_factor=SP),
        SimpleNamespace(is_first_rank=False, use_trace=True, chunk_size=32, forward_chunks=2, sp_factor=SP),
    ):
        runtime.config = cfg
        runtime.compile(SimpleNamespace(kda_states=None))
    assert order == [("compile", None), ("warm", 2), ("compile", None)]


def test_only_k31_takes_traced_media():
    """K3.1's packed trace is runner-driven (supports_packed_forward_trace); K3's is not, so K3 stays eager."""
    from models.demos.common.prefill.adapter import get_adapter

    k31, k3 = get_adapter("kimi_k3_1"), get_adapter("kimi_k3")
    assert k31.supports_traced_media and k31.supports_packed_forward_trace and k31.supports_packed_forward_d2h_acks
    assert not getattr(k3, "supports_traced_media", False)


def test_traced_replays_match_a_fresh_splice_over_a_sequence_of_forwards(monkeypatch):
    """Simulate the capture on host: per SP rank, out = where(is_img, table[lookup], emb) from whatever the
    persistent buffers hold after stage(). Over forwards that move, shrink, drop and fill the images, each replay
    must equal splicing that forward alone: no stale slot, lookup or is_img leaks from the previous one."""
    from models.demos.deepseek_v3_d_p.tests.kimi_k3.media_helpers import chip_major_positions

    hidden = 8
    splice, _ = _traced_splice(monkeypatch, hidden=hidden, s_total=2 * SP * CHUNK_LOCAL)
    chunk = SP * CHUNK_LOCAL
    chunks = [PrefillChunk(0, 0, chunk), PrefillChunk(0, chunk, 2 * chunk)]
    positions = chip_major_positions(chunks, SP, CHUNK_LOCAL)
    emb = np.random.default_rng(0).integers(-1000, 1000, (2 * chunk, hidden)).astype(np.int16)

    def rows_for(tag):
        return lambda ref: (np.arange(ref.num_tokens * hidden, dtype=np.int16).reshape(-1, hidden) + 100 * tag)

    def replay():
        tables, lookup, is_img = _chip_view(splice)
        out = np.empty_like(emb)
        for r in range(SP):
            for i, pos in enumerate(positions[r].tolist()):
                out[pos] = tables[r][int(lookup[r, i])] if is_img[r, i] else emb[pos]
        return out

    for tag, spans in enumerate([[(3, 9), (chunk - 4, 10)], [(chunk + 1, 5)], [], [(0, 2 * chunk)], [(7, 3)]], 1):
        refs = []
        for i, (lo, n) in enumerate(spans):
            key = stub_media_key(n, tag * 8 + i)
            refs += [
                MediaRef(k, lo, lo + n, key)
                for k, c in enumerate(chunks)
                if lo < c.actual_end and lo + n > c.actual_start
            ]
        rows_of = rows_for(tag)
        splice.stage(chunks, refs, rows_of=rows_of)
        want = emb.copy()
        for ref in {r.media_key: r for r in refs}.values():
            want[ref.start_pos : ref.end_pos] = rows_of(ref)
        np.testing.assert_array_equal(replay(), want, err_msg=f"forward {tag}: {spans}")


def _stub_rows(hidden):
    """rows_of for the replay simulation: each key's rows depend on the key alone, so every chunk of one image
    (and a later forward resuming it) reads the same rows."""

    def rows_of(ref):
        seed = int.from_bytes(ref.media_key[:8], "little") % (1 << 32)
        rng = np.random.default_rng(seed)
        return rng.integers(1, 1 << 14, (ref.num_tokens, hidden)).astype(np.int16)

    return rows_of


def _refs(chunks, images):
    """MediaRefs for ``images`` [(slot, start, n_tokens, seed)]: one ref per chunk the image overlaps, in chunk
    then position order (validate_media_refs)."""
    refs = []
    for k, c in enumerate(chunks):
        if c.is_empty:
            continue
        for slot, lo, n, seed in sorted(images, key=lambda im: im[1]):
            if slot == c.slot_id and lo < c.actual_end and lo + n > c.actual_start:
                refs.append(MediaRef(k, lo, lo + n, stub_media_key(n, seed)))
    return refs


def _replay_sequence(monkeypatch, forwards, *, hidden=8, n_chunks=4):
    """Stage then simulate the captured apply() per SP rank, out = where(is_img, table[lookup], emb), for each
    forward of ``forwards`` [(chunks, images)] in turn, against the same persistent buffers. Each replay must equal
    splicing that forward alone (no slot, lookup or is_img leaks from an earlier one), and an empty chunk's
    positions are never spliced."""
    from models.demos.common.prefill.prefill_chunk import pad_chunks, validate_media_refs
    from models.demos.deepseek_v3_d_p.tests.kimi_k3.media_helpers import chip_major_positions

    s_local = n_chunks * CHUNK_LOCAL
    splice, _ = _traced_splice(monkeypatch, hidden=hidden, s_total=SP * s_local)
    rows_of = _stub_rows(hidden)
    rng = np.random.default_rng(1)
    spliced = []
    for f, (chunks, images) in enumerate(forwards):
        chunks = pad_chunks(chunks, n_chunks)
        refs = _refs(chunks, images)
        if refs:
            validate_media_refs(refs, chunks)
        splice.stage(chunks, refs, rows_of=rows_of)

        positions = chip_major_positions(chunks, SP, CHUNK_LOCAL)
        emb = rng.integers(-1000, 0, (SP, s_local, hidden)).astype(np.int16)
        tables, lookup, is_img = _chip_view(splice)
        got, want = emb.copy(), emb.copy()
        for r in range(SP):
            for i in range(s_local):
                k, pos = i // CHUNK_LOCAL, int(positions[r, i])
                if is_img[r, i]:
                    got[r, i] = tables[r][int(lookup[r, i])]
                if chunks[k].is_empty:
                    assert not is_img[r, i], f"forward {f}: empty chunk {k} spliced at SP rank {r}"
                    continue
                for ref in refs:
                    c = chunks[ref.chunk_index]
                    if ref.chunk_index == k and max(ref.start_pos, c.actual_start) <= pos < min(
                        ref.end_pos, c.actual_end
                    ):
                        want[r, i] = rows_of(ref)[pos - ref.start_pos]
        np.testing.assert_array_equal(got, want, err_msg=f"forward {f}: {chunks} {images}")
        spliced.append(int(is_img.sum()))
    return spliced


CH = SP * CHUNK_LOCAL  # 128 positions per chunk in the host simulation


def test_traced_replays_cover_packed_forward_shapes(monkeypatch):
    """Mid-slab chunk starts, a ref that starts before its chunk (resumed from the previous forward), two slots with
    images in one forward, an image crossing a chunk boundary, an empty tail, and full coverage."""
    forwards = [
        # Two slots, each with images; slot 0's 120..140 image crosses its chunk boundary; slot 2 starts mid-slab.
        (
            [
                PrefillChunk(0, 0, CH),
                PrefillChunk(0, CH, 2 * CH),
                PrefillChunk(1, 0, CH),
                PrefillChunk(2, 160, 160 + CH),
            ],
            [(0, 4, 8, 0), (0, 120, 20, 1), (1, 30, 40, 2), (2, 200, 60, 3)],
        ),
        # Slot 0 resumes at 256 inside an image that began at 240 (the ref starts before its chunk), then an image
        # filling chunk 1; the last two positions are an empty tail.
        ([PrefillChunk(0, 2 * CH, 3 * CH), PrefillChunk(0, 3 * CH, 4 * CH)], [(0, 240, 60, 4), (0, 3 * CH, CH, 5)]),
        # A mid-slab chunk whose image starts before it, alone, with three empty chunks after it.
        ([PrefillChunk(3, 96, 96 + CH)], [(3, 64, 100, 6)]),
        # Every position of every chunk is image: the table's full height per SP rank.
        ([PrefillChunk(4, k * CH, (k + 1) * CH) for k in range(4)], [(4, 0, 4 * CH, 7)]),
    ]
    spliced = _replay_sequence(monkeypatch, forwards)
    assert spliced == [8 + 20 + 40 + 60, (300 - 2 * CH) + CH, 164 - 96, 4 * CH]


def test_traced_replays_clear_the_mask_between_media_forwards(monkeypatch):
    """media -> text -> media -> text on the same buffers: a text forward splices nothing, and the next media
    forward's smaller image leaves no stale rows of the earlier, larger one."""
    chunks = [PrefillChunk(0, 0, CH), PrefillChunk(0, CH, 2 * CH)]
    forwards = [
        (chunks, [(0, 0, 2 * CH, 0)]),
        (chunks, []),
        (chunks, [(0, 50, 10, 1)]),
        ([PrefillChunk(1, 0, CH)], []),
    ]
    assert _replay_sequence(monkeypatch, forwards) == [2 * CH, 0, 10, 0]


def test_traced_plan_refuses_chunks_that_do_not_fill_the_buffers(monkeypatch, expect_error):
    from models.demos.deepseek_v3_d_p.tt.kimi_k3 import media_splice as media_splice_module

    splice, _ = _traced_splice(monkeypatch)
    rows_of = _stub_rows(splice.hidden)
    refs = [MediaRef(0, 0, 4, stub_media_key(4, 0))]
    with expect_error(ValueError, "at least one chunk"):
        splice.plan([], refs, rows_of=rows_of)
    chunks = [PrefillChunk(k, 0, CH) for k in range(3)]  # 3 does not divide 4 chunks' worth of positions
    with expect_error(ValueError, "do not split"):
        splice.plan(chunks, refs, rows_of=rows_of)
    chunks = [PrefillChunk(k, 0, CH) for k in range(4)]
    with expect_error(ValueError, "media_embedding_reader"):
        splice.plan(chunks, refs)
    s_local = 4 * CHUNK_LOCAL
    # Eager: a forward refused while planning allocates nothing, so a later forward may set the width.
    eager = KimiMediaSplice(None, hidden=8, sp=SP, mesh_shape=(TP, SP), sp_axis=1, tp_axis=0, reader=None)
    with expect_error(ValueError, "media_embedding_reader"):
        eager.apply(SimpleNamespace(shape=(1, 1, s_local, 4)), chunks, refs)
    assert eager.buffers is None
    with expect_error(ValueError, "TP group"):
        _traced_splice(monkeypatch, hidden=9)
    for lookup, error in [(torch.zeros(SP, s_local - 1), "covers"), (torch.full((SP, s_local), s_local + 1), "slot")]:
        monkeypatch.setattr(media_splice_module, "plan_media_splice", lambda *a, **k: SimpleNamespace(lookup=lookup))
        with expect_error(ValueError, error):
            splice.plan(chunks, refs, rows_of=rows_of)


def test_traced_release_frees_the_buffers(monkeypatch):
    splice, writes = _traced_splice(monkeypatch)
    b = splice.buffers
    splice.release()
    assert writes == [("deallocate", b.table), ("deallocate", b.lookup), ("deallocate", b.is_img)]
    assert splice.buffers is None


def test_traced_runtime_validates_before_staging(monkeypatch, expect_error):
    """A forward refused by validate_chunks or validate_media_refs stages nothing: the buffers keep what the last
    replay read."""
    from models.demos.deepseek_v3_d_p.tt.kimi_k3.runtime import TtKimiK3Runtime
    from models.demos.deepseek_v3_d_p.tt.tt_prefill_runtime import TtPrefillRuntime

    staged = []
    runtime = object.__new__(TtKimiK3Runtime)
    runtime.model = SimpleNamespace(
        media_refs_hook=None,
        traced_media=SimpleNamespace(stage=lambda c, r, rows_of: staged.append(r)),
        chunk_failure_sink=None,
        media_failures=Counter(),
    )
    runtime.media_embedding_reader = object()
    runtime.config = SimpleNamespace(
        is_first_rank=True, use_trace=True, chunk_size=32, forward_chunks=2, num_users=2, max_seq_len=128
    )
    monkeypatch.setattr(TtPrefillRuntime, "prefill_forward", lambda self, *a, **k: "ok")
    chunks = [PrefillChunk(0, 0, 32), PrefillChunk(1, 0, 32)]
    with expect_error(ValueError, "does not overlap"):
        runtime.prefill_forward(object(), object(), chunks, media_refs=(MediaRef(0, 40, 48, stub_media_key(8, 0)),))
    with expect_error(ValueError, "does not continue"):  # slot 0's chunks are not one run of consecutive chunks
        runtime.prefill_forward(object(), object(), [PrefillChunk(0, 0, 32), PrefillChunk(0, 64, 96)])
    assert staged == []


def test_enable_traced_media_hands_the_runtime_reader_to_the_model(monkeypatch):
    from models.demos.deepseek_v3_d_p.tt.kimi_k3.runtime import TtKimiK3Runtime

    reader = object()
    seen = []
    runtime = object.__new__(TtKimiK3Runtime)
    runtime.media_embedding_reader = reader
    runtime.config = SimpleNamespace(is_first_rank=True, use_trace=True, chunk_size=32, forward_chunks=2)

    class Model:
        media_embedding_reader = None

        def enable_traced_media(self, s_total):
            seen.append(self.media_embedding_reader)

    runtime.model = Model()
    runtime._enable_traced_media()
    assert seen == [reader]


def test_the_transformer_keeps_the_axes_its_media_splices_read(monkeypatch, expect_error):
    """Both splices are built from the model's sp_axis and tp_axis (_splice_media, enable_traced_media); __init__
    must store both. Stopped at the layer schedule, past the attributes, before any device work."""
    from models.demos.deepseek_v3_d_p.reference.kimi_k3_config import KimiK3Config, kimi_k3_hf_config
    from models.demos.deepseek_v3_d_p.tt.kimi_k3 import transformer

    class Stop(Exception):
        pass

    def stop(*args, **kwargs):
        raise Stop("past the attributes")

    monkeypatch.setattr(transformer.KimiK3LayerSchedule, "build", stop)
    model = object.__new__(transformer.TtKimiK3Transformer)
    with expect_error(Stop, "past the attributes"):
        model.__init__(
            None,
            kimi_k3_hf_config(),
            KimiK3Config,
            {},
            num_layers=1,
            seq_len=5120,
            topology=object(),
            sp_axis=SP_AXIS,
            tp_axis=TP_AXIS,
        )
    assert (model.sp_axis, model.tp_axis) == (SP_AXIS, TP_AXIS)


# --- The runner side: the import gate, and the first rank's ack record. ------------------------------------------


def _runner_gate(name):
    """The module-level assert in prefill_runner.py whose test names ``name``, compiled on its own, so the host test
    can evaluate it under any configuration without re-importing the runner."""
    import ast

    from models.demos.common.prefill.runners import prefill_runner as runner

    path = Path(runner.__file__)
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assert) and name in ast.unparse(node.test):
            return compile(ast.Expression(node.test), str(path), "eval")
    raise AssertionError(f"no prefill_runner.py import assert names {name}")


@pytest.mark.parametrize(
    "model, media, trace, forward_chunks, d2h, passes",
    [
        ("kimi_k3_1", 4, True, 4, "1", True),  # kimi_k3_1_media.json
        ("kimi_k3_1", 4, False, 4, "0", True),  # eager media
        ("kimi_k3_1", 0, True, 1, "0", True),  # traced text
        ("kimi_k3_1", 4, True, 1, "1", True),  # one chunk per forward: the runtime copies the leading chunk record
        ("kimi_k3_1", 4, True, 1, "0", False),  # one chunk per forward without D2H acks: refused as packed is
        ("kimi_k3_1", 4, True, 4, "0", False),  # no D2H acks: refused (the gate requires them)
        ("kimi_k3", 4, True, 4, "1", False),  # K3: no runner-driven packed trace
    ],
)
def test_runner_refuses_traced_media_misconfigs_at_import(model, media, trace, forward_chunks, d2h, passes):
    from models.demos.common.prefill.adapter import get_adapter

    env = {
        "MEDIA_MAX_REFS": media,
        "USE_TRACE": trace,
        "FORWARD_CHUNKS": forward_chunks,
        "ADAPTER": get_adapter(model),
        "os": SimpleNamespace(environ={"PREFILL_LAYER_ACK_D2H": d2h}),
    }
    assert bool(eval(_runner_gate("supports_traced_media"), env)) is passes


def _dflash_media_env(monkeypatch):
    monkeypatch.delenv("PREFILL_MANIFEST", raising=False)
    for key, value in _manifest_env("kimi_k3_1_dflash").items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("PREFILL_FORWARD_TOKENS_BUDGET", "2560")
    monkeypatch.setenv("PREFILL_MEDIA_MAX_REFS", "40")


def test_k31_dflash_media_keeps_refs_on_the_first_rank(monkeypatch):
    from models.demos.common.prefill.prefill_chunk import forward_metadata_words, pack_forward_metadata
    from models.demos.common.prefill.runners import prefill_runner as runner

    _dflash_media_env(monkeypatch)
    config = runpy.run_path(runner.__file__)
    assert config["DFLASH_ENABLED"] and config["USE_TRACE"] and config["FORWARD_CHUNKS"] == 1
    monkeypatch.setattr(runner.ttnn, "get_device_tensors", lambda tensor: [tensor])
    monkeypatch.setattr(runner.ttnn, "to_torch", lambda tensor: tensor)

    chunk = config["CHUNK_SIZE"]
    image = MediaRef(0, chunk - 32, chunk + 32, stub_media_key(64, 0))
    for i, refs in enumerate(([image], [image], [])):
        chunks = [PrefillChunk(1, i * chunk, (i + 1) * chunk)]
        raw = pack_forward_metadata(chunks, 1, refs, 40)
        assert len(raw) == config["H2D_METADATA_SIZE_BYTES"]
        received = torch.frombuffer(bytearray(raw), dtype=torch.int32)
        meta = config["_decode_metadata"](received, with_media=True)
        assert meta["media_refs"] == refs
        forwarded = config["_metadata_record_words"](meta)
        assert forwarded.flatten().tolist() == forward_metadata_words(chunks, 1)
        assert forwarded.nbytes == config["D2D_METADATA_SIZE_BYTES"] == config["CHUNK_METADATA_SIZE_BYTES"]


def test_k31_dflash_media_packs_chunks_under_trace(monkeypatch):
    """Kimi K3.1 supports packed traced DFlash forwards (#70379), so a two-chunk budget with media is accepted."""
    from models.demos.common.prefill.runners import prefill_runner as runner

    _dflash_media_env(monkeypatch)
    monkeypatch.setenv("PREFILL_FORWARD_TOKENS_BUDGET", "5120")
    config = runpy.run_path(runner.__file__)
    assert config["DFLASH_ENABLED"] and config["USE_TRACE"] and config["FORWARD_CHUNKS"] == 2


@pytest.mark.parametrize(
    "key, value, error, message",
    [
        ("PREFILL_USE_TRACE", "0", AssertionError, "PREFILL_DFLASH=1 requires PREFILL_USE_TRACE=1"),
        ("PREFILL_LAYER_ACK_D2H", "0", AssertionError, "PREFILL_LAYER_ACK_D2H=1"),
        ("PREFILL_MODEL", "kimi_k3", AssertionError, "splices under trace"),
    ],
)
def test_dflash_media_rejects_incompatible_forwards(monkeypatch, expect_error, key, value, error, message):
    from models.demos.common.prefill.runners import prefill_runner as runner

    _dflash_media_env(monkeypatch)
    monkeypatch.setenv(key, value)
    with expect_error(error, message):
        runpy.run_path(runner.__file__)


def test_a_traced_first_rank_refills_its_preallocated_ack_record(monkeypatch):
    """A traced packed first rank with media: its record, allocated before the capture (SocketBuffers(ack_record=...)),
    is refilled in place with the forward's chunk metadata (no refs: the size of the runtime's persistent record)
    every forward, and no device tensor is allocated after the capture. Without that record (eager packed) the
    received metadata passes through, as #67599 has it: the runtime builds its per-chunk acks."""
    from models.demos.common.prefill.prefill_chunk import forward_metadata_words, pad_chunks
    from models.demos.common.prefill.runners import prefill_runner as runner

    monkeypatch.setattr(runner, "MEDIA_MAX_REFS", 4)
    monkeypatch.setattr(runner, "FORWARD_CHUNKS", 4)
    filled = []
    monkeypatch.setattr(runner, "_fill_record", lambda record, words: filled.append((record, words.flatten().tolist())))

    def no_alloc(*a, **k):
        raise AssertionError("allocated a device record after the capture")

    monkeypatch.setattr(runner, "_device_record", no_alloc)
    record = SimpleNamespace(is_allocated=lambda: True)
    sockets = runner.SocketBuffers(metadata="received record with refs", ack_record=record)
    first = SimpleNamespace(config=SimpleNamespace(is_first_rank=True), mesh_device=None)
    for chunks in ([PrefillChunk(0, 0, 2560)], [PrefillChunk(1, 0, 2560), PrefillChunk(2, 0, 2560)]):
        chunks = pad_chunks(chunks, 4)
        assert runner._ack_metadata(first, sockets, {"chunks": chunks}, d2h_service=object()) is record
        assert filled[-1] == (record, forward_metadata_words(chunks, 4))
    assert runner._ack_metadata(first, sockets, {"chunks": chunks}, d2h_service=None) is record
    assert len(filled) == 3
    eager = runner.SocketBuffers(metadata="received record with refs")
    assert runner._ack_metadata(first, eager, {"chunks": chunks}, d2h_service=object()) == "received record with refs"


def test_a_traced_single_chunk_first_rank_passes_the_received_metadata(monkeypatch):
    """Traced at one chunk per forward with media: the runtime copies the received metadata's leading chunk record
    itself, so the runner hands it over as received and allocates or fills no record after the capture. Eager, the
    first rank still acks with its chunks-only record."""
    from models.demos.common.prefill.runners import prefill_runner as runner

    monkeypatch.setattr(runner, "MEDIA_MAX_REFS", 4)
    monkeypatch.setattr(runner, "FORWARD_CHUNKS", 1)
    monkeypatch.setattr(runner, "USE_TRACE", True)

    def no_device_work(*a, **k):
        raise AssertionError("touched a device record after the capture")

    monkeypatch.setattr(runner, "_device_record", no_device_work)
    monkeypatch.setattr(runner, "_fill_record", no_device_work)
    sockets = runner.SocketBuffers(metadata="received record with refs")
    first = SimpleNamespace(config=SimpleNamespace(is_first_rank=True), mesh_device=None)
    meta = {"chunks": [PrefillChunk(0, 0, 2560)]}
    assert runner._ack_metadata(first, sockets, meta, d2h_service=object()) == "received record with refs"
    assert sockets.ack_record is None
    monkeypatch.setattr(runner, "USE_TRACE", False)
    monkeypatch.setattr(runner, "_device_record", lambda words, device: "chunks-only record")
    assert runner._ack_metadata(first, sockets, meta, d2h_service=object()) == "chunks-only record"


# --- A chunk whose media can't be served fails alone (the chunk failure sink) ---

TWO_CHUNKS = [PrefillChunk(5, 0, SP * CHUNK_LOCAL), PrefillChunk(7, 32, 150)]
GOOD = [MediaRef(0, 8, 16, stub_media_key(8, 1)), MediaRef(1, 32, 36, stub_media_key(4, 2))]


def _unknown_kind(hidden=8):
    value = bytearray(16 + hidden * 2 * 4)
    struct.pack_into("<B15x", value, 0, 255)
    return memoryview(value)


def _reader(bad):
    """The stub reader, with bad[key] (an error or a stored value) in place of those keys' values."""
    stub = StubEmbeddingReader(service_format, 8)
    return SimpleNamespace(
        fetch_batch=lambda reqs: [bad[r.media_key] if r.media_key in bad else stub.fetch_batch([r])[0] for r in reqs]
    )


BAD_MEDIA = {
    "missing": (MediaRef(1, 40, 44, b"m" * 32), {}, "Missing"),
    "unavailable": (MediaRef(1, 40, 44, b"u" * 32), {b"u" * 32: StoreUnavailable("peer down")}, "StoreUnavailable"),
    "unknown_kind": (MediaRef(1, 40, 44, b"n" * 32), {b"n" * 32: _unknown_kind()}, "ValueError"),
    "token_count": (MediaRef(1, 40, 48, stub_media_key(4, 9)), {}, "ValueError"),
}


def _eager_model(monkeypatch, reader, sink):
    from models.demos.deepseek_v3_d_p.tt.kimi_k3 import media_splice as media_splice_module

    kimi = KimiMediaSplice(None, hidden=8, sp=SP, mesh_shape=(4, 4), sp_axis=1, tp_axis=0, reader=reader)
    plans = []
    kimi.buffers, kimi._s_local = SimpleNamespace(refill=plans.append), 2 * CHUNK_LOCAL
    monkeypatch.setattr(media_splice_module, "splice_media", lambda emb, buffers: "spliced")
    model = _bare_transformer(
        media_embedding_reader=reader,
        chunk_failure_sink=sink,
        media_failures=Counter(),
        embed=SimpleNamespace(emb_dim=8),
        _media_splice=kimi,
    )
    return model, plans


@pytest.mark.parametrize("caller", ["splice_plan", "transformer"])
def test_prefill_fetches_stored_video_rows(monkeypatch, caller):
    ref = GOOD[0]  # wholly on SP rank 0
    video, expected = _stored_video(ref)
    model, plans = _eager_model(monkeypatch, _reader({ref.media_key: video}), None)
    if caller == "splice_plan":
        plan = model._media_splice.plan(TWO_CHUNKS, [ref])
    else:
        emb = SimpleNamespace(shape=(1, 1, 2 * CHUNK_LOCAL, 8))
        assert model._splice_media(emb, TWO_CHUNKS, [ref]) == "spliced"
        (plan,) = plans
    ((rank, _, rows),) = plan.runs
    assert rank == 0
    np.testing.assert_array_equal(rows, expected)


@pytest.mark.parametrize("case", BAD_MEDIA)
def test_bad_media_fails_only_its_chunk(monkeypatch, case):
    bad_ref, bad, error = BAD_MEDIA[case]
    sink = Mock()
    model, plans = _eager_model(monkeypatch, _reader(bad), sink)
    sink.chunk_failed.side_effect = lambda *chunk: plans.append("chunk_failed")
    emb = SimpleNamespace(shape=(1, 1, 2 * CHUNK_LOCAL, 8))
    assert model._splice_media(emb, TWO_CHUNKS, GOOD + [bad_ref]) == "spliced"
    assert sink.chunk_failed.call_args_list == [call(7, 32, 150)]
    plan, reported = plans  # reported once the other chunk's rows are refilled
    assert reported == "chunk_failed"
    assert int(plan.is_img.sum()) == 8  # chunk 0's image only; chunk 1's good ref goes with its chunk
    assert model.media_failures == Counter({error: 1})


def test_a_batch_wide_store_error_fails_every_chunk_with_media(monkeypatch):
    def fetch_batch(reqs):
        raise StoreUnavailable("master down")

    sink = Mock()
    model, plans = _eager_model(monkeypatch, SimpleNamespace(fetch_batch=fetch_batch), sink)
    emb = SimpleNamespace(shape=(1, 1, 2 * CHUNK_LOCAL, 8))
    assert model._splice_media(emb, TWO_CHUNKS, GOOD) is emb
    assert sink.chunk_failed.call_args_list == [call(5, 0, SP * CHUNK_LOCAL), call(7, 32, 150)]
    assert plans == []
    assert model.media_failures == Counter({"batch_failed": 1, "StoreUnavailable": 2})


def test_traced_forwards_fail_only_their_chunks_and_clear_the_mask(monkeypatch, expect_error):
    """One bad key among several stages the other chunk's rows; a forward whose every chunk fails then clears the
    mask the previous forward staged, rather than replaying it."""
    from models.demos.deepseek_v3_d_p.tt.kimi_k3.runtime import TtKimiK3Runtime
    from models.demos.deepseek_v3_d_p.tt.tt_prefill_runtime import TtPrefillRuntime

    splice, writes = _traced_splice(monkeypatch, s_total=2 * SP * CHUNK_LOCAL)
    sink = Mock()
    sink.chunk_failed.side_effect = lambda *chunk: writes.append(("chunk_failed", chunk))
    runtime = object.__new__(TtKimiK3Runtime)
    runtime.model = SimpleNamespace(traced_media=splice, chunk_failure_sink=sink, media_failures=Counter())
    runtime.media_embedding_reader = _reader({})
    runtime.config = SimpleNamespace(
        is_first_rank=True, use_trace=True, chunk_size=SP * CHUNK_LOCAL, forward_chunks=2, num_users=8, max_seq_len=256
    )
    monkeypatch.setattr(TtPrefillRuntime, "prefill_forward", lambda self, *args, **kwargs: "ok")

    missing = MediaRef(1, 40, 44, b"m" * 32)
    assert runtime.prefill_forward(object(), object(), TWO_CHUNKS, media_refs=GOOD + [missing]) == "ok"
    assert [name for name, _ in writes] == ["table", "lookup", "is_img", "chunk_failed"]  # reported once staged
    assert int(writes[2][1].sum()) == 8
    writes.clear()
    every_chunk = [MediaRef(0, 8, 16, b"m" * 32), missing]
    assert runtime.prefill_forward(object(), object(), TWO_CHUNKS, media_refs=every_chunk) == "ok"
    assert [name for name, _ in writes] == ["is_img", "chunk_failed", "chunk_failed"] and not writes[0][1].any()
    assert sink.chunk_failed.call_args_list == [call(7, 32, 150), call(5, 0, SP * CHUNK_LOCAL), call(7, 32, 150)]
    assert runtime.model.media_failures == Counter({"Missing": 3})
    # Without a sink, the bad key raises before anything is staged.
    runtime.model.chunk_failure_sink = None
    writes.clear()
    with expect_error(Missing, (b"m" * 32).hex()):
        runtime.prefill_forward(object(), object(), TWO_CHUNKS, media_refs=GOOD + [missing])
    assert writes == []


def test_the_layer_completion_sink_also_takes_chunk_failures():
    from models.demos.deepseek_v3_d_p.tt.kimi_k3.runtime import TtKimiK3Runtime

    runtime = object.__new__(TtKimiK3Runtime)
    runtime.compiled, runtime.config = True, SimpleNamespace(use_trace=False)
    runtime.model = SimpleNamespace(chunk_failure_sink=None)
    sink, d2h_sink = Mock(), Mock()
    runtime.set_layer_completion_sink(sink)
    assert runtime._layer_completion_sink is sink and runtime.model.chunk_failure_sink is sink
    runtime.set_chunk_failure_sink(d2h_sink)
    assert runtime.model.chunk_failure_sink is d2h_sink


# --- Per-chip splice through the transformer, on 4x4 and on SP=4 x TP=2. No device. -------------------
#
# The traced host tests above run TP=2 with SP on mesh axis 1, and they do not shard lookup or is_img.
# These build the splice the way TtKimiK3Transformer does (eager _splice_media and traced
# enable_traced_media) and read each chip's shard. SP=4 x TP=2 is here because a square mesh hides a
# buffer sized by the TP count, or an SP count taken from the TP axis.


_MESHES = ((4, 4), (4, 2))  # (SP, TP) on axes (SP_AXIS, TP_AXIS); SP stays 4, matching CHUNK_LOCAL above
_HOST_HIDDEN = 16  # splits over both TP widths, and every column differs


class _ShardMapper:
    """What ShardTensor2dMesh returns: the shard dims and the mesh_shape the caller passed."""

    def __init__(self, dims, mesh_shape):
        self.dims, self.mesh_shape = tuple(dims), tuple(mesh_shape)


class _MeshTensor:
    """One tensor the way the mesh holds it: a shard per chip, plus the dims it was sharded with."""

    def __init__(self, shards, topology, name=""):
        self.shards, self.topology, self.name = shards, topology, name

    def tensor_topology(self):
        return self.topology

    def update_tensor_topology(self, topology):
        self.topology = topology


def _shard_over_mesh(tensor, mesh_shape, dims):
    """ShardTensor2dMesh: dims[axis] is the tensor dim split across mesh_shape[axis], or None to replicate."""
    chips = {}
    for coord in np.ndindex(*mesh_shape):
        sl = [slice(None)] * tensor.ndim
        for axis, dim in enumerate(dims):
            if dim is None:
                continue
            n = mesh_shape[axis]
            if tensor.shape[dim] % n:
                raise RuntimeError(f"dim {dim} of {tuple(tensor.shape)} does not split over {n} on mesh axis {axis}")
            step = tensor.shape[dim] // n
            sl[dim] = slice(coord[axis] * step, (coord[axis] + 1) * step)
        chips[coord] = tensor[tuple(sl)].contiguous().clone()
    return chips


def _install_mesh_ttnn(monkeypatch):
    """ttnn's mesh calls, kept on host. Sharding uses the mesh_shape ShardTensor2dMesh was given, and
    copy_host_to_device_tensor_regions snapshots the rows it is given."""
    import ttnn

    def shard_tensor_2d_mesh(mesh_device, dims, mesh_shape):
        return _ShardMapper(dims, mesh_shape)

    def from_torch(t, mesh_mapper, **kwargs):
        shards = _shard_over_mesh(t, mesh_mapper.mesh_shape, mesh_mapper.dims)
        return _MeshTensor(shards, mesh_mapper.dims)

    def allocate(shape, dtype, layout, mesh_device, memory_config):
        _, height, cols = shape
        shards = {c: np.full((height, cols), 7, np.int16) for c in np.ndindex(*mesh_device.shape)}
        return _MeshTensor(shards, None, "table")

    def write_regions(table, regions):
        for coord, offset, rows in regions:
            chip = table.shards[coord]
            row, rest = divmod(int(offset), chip.shape[1] * 2)
            if rest or rows.shape[1] != chip.shape[1]:
                raise AssertionError(f"region {coord} offset {offset} rows {rows.shape} chip {chip.shape}")
            # Snapshot, the way copy_host_to_device_tensor_regions does: rows may be a view of the reader's buffer.
            chip[row : row + len(rows)] = np.array(rows, copy=True).view(np.int16)

    def copy(host, dst):
        for coord, shard in host.shards.items():
            got, want = tuple(shard.shape), tuple(dst.shards[coord].shape)
            if got != want:
                raise RuntimeError(f"{dst.name} on chip {coord}: host shard {got} != buffer {want}")
            dst.shards[coord] = shard.clone()
        dst.topology = "replaced"  # copy_host_to_device_tensor drops the declared topology

    monkeypatch.setattr(ttnn, "ShardTensor2dMesh", shard_tensor_2d_mesh)
    monkeypatch.setattr(ttnn, "from_torch", from_torch)
    monkeypatch.setattr(ttnn, "Shape", list)
    monkeypatch.setattr(ttnn, "MeshCoordinate", lambda *coord: coord)
    monkeypatch.setattr(ttnn, "allocate_tensor_on_device", allocate)
    monkeypatch.setattr(ttnn, "copy_host_to_device_tensor_regions", write_regions)
    monkeypatch.setattr(ttnn, "copy_host_to_device_tensor", copy)
    monkeypatch.setattr(ttnn, "deallocate", lambda t: None)


def _splice_model(monkeypatch, mesh, reader=None):
    """A first-rank transformer whose _splice_media / enable_traced_media build the splice. ttnn stays on host."""
    from models.demos.deepseek_v3_d_p.tt.kimi_k3 import media_splice as media_splice_module

    _install_mesh_ttnn(monkeypatch)
    monkeypatch.setattr(media_splice_module, "splice_media", lambda emb, buffers: emb)
    return _bare_transformer(
        mesh_device=SimpleNamespace(shape=tuple(mesh)),
        sp_axis=SP_AXIS,
        tp_axis=TP_AXIS,
        embed=SimpleNamespace(emb_dim=_HOST_HIDDEN),
        media_embedding_reader=reader,
        chunk_failure_sink=None,
        media_failures=Counter(),
        traced_media=None,
    )


def _image_rows(hidden):
    """Distinct per key, row and column, so a swapped rank, a swapped TP slice or an off-by-one cannot match.

    A stub key starts with the same four magic bytes; the token count and the index follow them."""

    def rows_of(ref):
        seed = int.from_bytes(ref.media_key[4:12], "little") % 10007
        idx = np.arange(ref.num_tokens * hidden, dtype=np.int32)
        return ((idx + seed) % 20000 + 1).astype(np.int16).reshape(ref.num_tokens, hidden)

    return rows_of


def _assert_mesh_shards(splice, mesh, chunks, refs, rows_of, text):
    """Each chip's lookup, is_img and table columns, read on the production axes, against the rows the refs name.
    ``text`` is the token embeddings in chip-major order, [sp, s_local, hidden]. ``mesh`` is (SP, TP)."""
    import math

    import ttnn

    sp, tp = mesh
    b = splice.buffers
    s_local = len(chunks) * CHUNK_LOCAL
    cols = _HOST_HIDDEN // tp
    assert (splice.sp, splice.sp_axis, splice.tp_axis) == (sp, SP_AXIS, TP_AXIS)
    assert tuple(splice.mesh_shape) == mesh and b.tp == tp
    # by_position: lookup dim 0 and the is_img sequence dim are sharded on the SP axis.
    lookup_dims, is_img_dims = [None, None], [None, None]
    lookup_dims[SP_AXIS], is_img_dims[SP_AXIS] = 0, 2
    assert tuple(b.lookup.topology) == tuple(lookup_dims), b.lookup.topology
    assert tuple(b.is_img.topology) == tuple(is_img_dims), b.is_img.topology
    chips = set(np.ndindex(*mesh))
    assert set(b.lookup.shards) == chips and set(b.is_img.shards) == chips and set(b.table.shards) == chips
    for shard in b.lookup.shards.values():
        assert tuple(shard.shape) == (1, 1, s_local), tuple(shard.shape)
    for shard in b.is_img.shards.values():
        assert tuple(shard.shape) == (1, 1, s_local, 1), tuple(shard.shape)
    table_h = next(iter(b.table.shards.values())).shape[0]
    assert table_h == math.ceil((s_local + 1) / ttnn.TILE_SIZE) * ttnn.TILE_SIZE
    for chip in b.table.shards.values():
        assert not chip[0].any()  # row 0 is the zero row, on every chip

    def chip_at(sp_row, tp_col):
        coord = [0, 0]
        coord[SP_AXIS], coord[TP_AXIS] = sp_row, tp_col
        return tuple(coord)

    positions = chip_major_positions(chunks, sp, CHUNK_LOCAL)
    for r in range(sp):
        parts = []
        for t in range(tp):
            lookup = b.lookup.shards[chip_at(r, t)].reshape(-1)
            is_img = b.is_img.shards[chip_at(r, t)].reshape(-1)
            table = b.table.shards[chip_at(r, t)]
            out = np.empty((s_local, cols), np.int16)
            for i in range(s_local):
                out[i] = table[int(lookup[i])] if int(is_img[i]) else text[r, i, t * cols : (t + 1) * cols]
            parts.append(out)
        got = np.concatenate(parts, axis=1)
        for i in range(s_local):
            k, pos = i // CHUNK_LOCAL, int(positions[r, i])
            c = chunks[k]
            want = text[r, i]
            if not c.is_empty:
                for ref in refs:
                    if ref.chunk_index == k and max(ref.start_pos, c.actual_start) <= pos < min(
                        ref.end_pos, c.actual_end
                    ):
                        want = rows_of(ref)[pos - ref.start_pos]
                        break
            elif int(b.is_img.shards[chip_at(r, 0)].reshape(-1)[i]):
                raise AssertionError(f"empty chunk {k} spliced at SP rank {r}")
            np.testing.assert_array_equal(got[i], want, err_msg=f"SP rank {r} local {i} (chunk {k} pos {pos})")


def _four_chunk_forward():
    """Two chunks of slot 0 (an image crossing the boundary), slot 1 with its own image at overlapping positions,
    and an empty chunk that must stay text."""
    ch = SP * CHUNK_LOCAL
    chunks = [
        PrefillChunk(0, 0, ch),
        PrefillChunk(0, ch, 2 * ch),
        PrefillChunk(1, 0, ch),
        PrefillChunk(9, 0, 0),
    ]
    span = stub_media_key(20, 1)
    refs = [
        MediaRef(0, 10, 26, stub_media_key(16, 0)),
        MediaRef(0, 120, 140, span),
        MediaRef(1, 120, 140, span),
        MediaRef(2, 4, 12, stub_media_key(8, 3)),
    ]
    return chunks, refs


@pytest.mark.parametrize("mesh", _MESHES, ids=["4x4", "sp4xtp2"])
def test_transformer_splice_matches_each_chips_shard(monkeypatch, mesh):
    """Eager _splice_media and traced enable_traced_media. The buffers cover every SP rank, lookup and is_img are
    sharded on the SP axis, and each chip's columns are that chip's slice of the image row. A second, smaller eager
    forward must not keep the first forward's image positions."""
    chunks, refs = _four_chunk_forward()
    rows_of = _image_rows(_HOST_HIDDEN)
    s_local = len(chunks) * CHUNK_LOCAL
    text = np.random.default_rng(0).integers(-20000, -1, (mesh[SP_AXIS], s_local, _HOST_HIDDEN)).astype(np.int16)
    model = _splice_model(monkeypatch, mesh)
    emb = SimpleNamespace(shape=(1, 1, s_local, _HOST_HIDDEN // mesh[TP_AXIS]))
    assert model._splice_media(emb, chunks, refs, rows_of=rows_of) is emb
    _assert_mesh_shards(model._media_splice, mesh, chunks, refs, rows_of, text)

    # One image, eight tokens, on the same buffers: the other positions are text again.
    small = [MediaRef(0, 30, 38, stub_media_key(8, 5))]
    assert model._splice_media(emb, chunks, small, rows_of=rows_of) is emb
    _assert_mesh_shards(model._media_splice, mesh, chunks, small, rows_of, text)
    assert model._media_splice._s_local == s_local

    model.enable_traced_media(mesh[SP_AXIS] * s_local)
    model.traced_media.stage(chunks, refs, rows_of=rows_of)
    _assert_mesh_shards(model.traced_media, mesh, chunks, refs, rows_of, text)


def test_splice_media_places_the_decoded_stored_rows(monkeypatch):
    """_splice_media reads the stored image through the reader and places those rows. Reversing the decoded rows, or
    passing the wrong hidden to the fetch, leaves the wrong values in the table."""
    mesh = (SP, 2)
    hidden = _HOST_HIDDEN
    n = 8
    key = stub_media_key(n, 7)
    original = (np.arange(n * hidden, dtype=np.uint16) + 11).reshape(n, hidden)
    buf = bytearray(service_format.stored_nbytes(n, hidden))
    view = memoryview(buf)
    service_format.Header("image").write(view)
    service_format.embeddings(view, hidden)[:] = original

    def fetch_batch(reqs):
        return [memoryview(buf)]

    model = _splice_model(monkeypatch, mesh, reader=SimpleNamespace(fetch_batch=fetch_batch))
    chunks = [PrefillChunk(0, 0, SP * CHUNK_LOCAL)]
    ref = MediaRef(0, 8, 16, key)
    s_local = CHUNK_LOCAL
    text = np.random.default_rng(1).integers(-20000, -1, (mesh[SP_AXIS], s_local, hidden)).astype(np.int16)
    emb = SimpleNamespace(shape=(1, 1, s_local, hidden // mesh[TP_AXIS]))
    model._splice_media(emb, chunks, [ref])

    def rows_of(ref):
        return np.array(original, copy=True).view(np.int16)

    _assert_mesh_shards(model._media_splice, mesh, chunks, [ref], rows_of, text)
