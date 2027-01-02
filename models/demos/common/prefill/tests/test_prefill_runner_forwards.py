# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host-only: the runner's request loop over packed forwards, with the socket and runtime faked."""

import os
import runpy
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from models.demos.common.prefill.prefill_chunk import (
    SHUTDOWN_WORD,
    MediaRef,
    PrefillChunk,
    forward_metadata_words,
    media_grid_word_count,
    metadata_size_bytes,
    pack_forward_metadata,
    pad_chunks,
    sentinel_metadata,
    sentinel_words,
)
from models.demos.common.prefill.runners import prefill_runner as runner
from models.demos.common.prefill.runners.layer_completion_ring_reader import LayerCompletionRingReader
from models.demos.common.prefill.runners.stage_layout import StageLayout
from models.demos.common.prefill.tests.producer_inputs import mixed_continuation
from models.demos.deepseek_v3_d_p.tests.prefill_cases import get_case, stage_widths

C, SP, F = 1024, 8, 4


@pytest.mark.parametrize("transport", ["PREFILL_ENABLE_MIGRATION", "PREFILL_MIGRATION_EXPORT_TO_FILE"])
def test_glm53_bfp4_migration_startup(monkeypatch, transport):
    # The runner resolves the adapter and cache dtype once at startup. Leave the shared module untouched.
    monkeypatch.delenv("PREFILL_MANIFEST", raising=False)
    monkeypatch.setenv("PREFILL_MODEL", "glm_5_3")
    monkeypatch.setenv("PREFILL_ENABLE_MIGRATION", "0")
    monkeypatch.setenv("PREFILL_MIGRATION_EXPORT_TO_FILE", "0")
    monkeypatch.setenv(transport, "1")
    monkeypatch.setenv("PREFILL_INDEXER_CACHE_DTYPE", "bfloat4_b")
    assert runpy.run_path(runner.__file__)["INDEXER_CACHE_DTYPE"] == runner.ttnn.bfloat4_b


class _Tensor:
    def is_allocated(self):
        return True

    def device(self):
        return None


class _PackedRuntime:
    def __init__(self):
        self.config = SimpleNamespace(is_first_rank=True, is_last_rank=True, use_trace=False)
        self.mesh_device = None
        self.calls = []

    def prefill_forward(self, inp, kv, chunks, request_id=0, d2h_service=None, *, metadata_msg=None):
        self.calls.append((request_id, list(chunks)))


def _configure(monkeypatch, *, supports_packed_forward):
    monkeypatch.setattr(runner, "FORWARD_CHUNKS", F)
    monkeypatch.setattr(runner, "CHUNK_SIZE", C)
    monkeypatch.setattr(runner, "NUM_USERS", 8)
    monkeypatch.setattr(runner, "MAX_SEQ_LEN", 16 * C)
    monkeypatch.setattr(runner, "MTP_LEVELS", 0)
    monkeypatch.setattr(runner, "ADAPTER", SimpleNamespace(supports_packed_forward=supports_packed_forward))
    monkeypatch.setattr(runner, "PER_CHUNK_FORWARDS", F > 1 and not supports_packed_forward)
    monkeypatch.setattr(runner.ttnn, "deallocate", lambda t: None)
    monkeypatch.setattr(runner.ttnn, "synchronize_device", lambda d: None)


@pytest.fixture
def loop(monkeypatch):
    def run(runtime, forwards, *, supports_packed_forward, num_ranks=1, d2d_out=None):
        _configure(monkeypatch, supports_packed_forward=supports_packed_forward)
        words = [forward_metadata_words(pad_chunks(f, F), F) for f in forwards]
        words.append(sentinel_words(SHUTDOWN_WORD, F))
        it = iter(words)

        def socket_next(service, sockets, n_mtp=0, stage_metadata=None, before_read=None):
            return _Tensor(), None, runner._meta_from_words(next(it))

        monkeypatch.setattr(runner, "_socket_next", socket_next)
        return runner.run_request_loop(
            runtime,
            None,
            0,
            num_ranks,
            d2d_rows=0,
            d2d_width=0,
            h2d_service=object(),
            outbound=runner.D2DBoundary(activation=d2d_out),
            sockets=runner.SocketBuffers(metadata=None),
        )

    return run


FORWARDS = [
    [PrefillChunk(0, 0, C), PrefillChunk(0, C, 2 * C), PrefillChunk(1, 0, 500)],
    [PrefillChunk(2, 0, C)],
    [PrefillChunk(3, 0, C), PrefillChunk(4, 0, C), PrefillChunk(5, 0, C), PrefillChunk(6, 0, 40)],
]


def test_request_id_counts_forwards(loop):
    runtime = _PackedRuntime()
    loop(runtime, FORWARDS, supports_packed_forward=True)
    assert [(rid, [c for c in chunks if not c.is_empty]) for rid, chunks in runtime.calls] == [
        (0, FORWARDS[0]),
        (1, FORWARDS[1]),
        (2, FORWARDS[2]),
    ]


@pytest.mark.parametrize("model", ["glm_5_3", "kimi_k3_1", "mistral_large_4"])
def test_default_output_hook_keeps_last_kv_layer(model, monkeypatch, expect_error):
    from models.demos.common.prefill.adapter import get_adapter
    from models.demos.deepseek_v3_d_p.tt.runners import output_check

    kv = SimpleNamespace(storage=SimpleNamespace(shape=(6 * 16,)))
    calls = []
    monkeypatch.setattr(output_check, "check_output_finite", lambda *args, **kw: calls.append((args, kw)))
    get_adapter(model).check_output_finite(1, SimpleNamespace(kvpe=kv), "mesh", cache_num_users=16, slot_extents={})
    assert calls == [((1, kv, "mesh"), dict(layer=5, num_layers=6, slot_extents={}))]
    with expect_error(RuntimeError, "no chunk was served"):
        output_check.report_output_finite(1, 51, {}, 0, 0, 0.1)


@pytest.mark.parametrize(
    "forwards,expected",
    [
        (FORWARDS, {0: 2 * C, 1: 500, 2: C, 3: C, 4: C, 5: C, 6: 40}),
        ([mixed_continuation(C)], {1: C + 32, 2: 7}),
    ],
)
def test_request_loop_returns_each_slots_served_extent(loop, forwards, expected):
    # What the last rank's output check reads (tt/runners/output_check.py): every slot a real chunk reached, up to its
    # largest end; empty chunk positions of a packed forward reach none.
    assert loop(_PackedRuntime(), forwards, supports_packed_forward=True) == expected


MEDIA_REFS = [[MediaRef(0, 100, 150, bytes(32))], [MediaRef(0, 10, 20, bytes(range(32)))]]


class _MediaRuntime(_PackedRuntime):
    def __init__(self):
        super().__init__()
        self.mtp_tokens = []

    def prefill_forward(self, inp, kv, chunks, request_id=0, d2h_service=None, *, metadata_msg=None, **kw):
        self.calls.append(("prefill_forward", kw.get("media_refs"), metadata_msg))

    def prefill_chunk(self, inp, kv, *, metadata_msg=None, **kw):
        self.calls.append(("prefill_chunk", kw.get("media_refs"), metadata_msg))
        self.mtp_tokens.append(kw.get("mtp_tokens"))


def _run_media_loop(
    monkeypatch, forward_chunks, sources, *, supports_packed_forward=True, d2h_service=None, mtp_tokens=None
):
    """The first rank's request loop over ``sources``, forward k carrying MEDIA_REFS[k] in its H2D metadata bytes, and
    ``mtp_tokens`` as its MTP lookahead with one MTP level. Returns the runtime, the padded forwards, each forward's
    metadata bytes, the ack record and the ack words written into it."""
    _configure(monkeypatch, supports_packed_forward=supports_packed_forward)
    if mtp_tokens is not None:
        _configure_mtp(monkeypatch, forward_chunks, levels=1)
        monkeypatch.setattr(runner, "NUM_MTP_TOKENS", forward_chunks * runner.NUM_MTP_TOKENS_PER_CHUNK)
        monkeypatch.setattr(runner, "mtp_provided_levels", lambda tokens, meta: 1)
    monkeypatch.setattr(runner, "FORWARD_CHUNKS", forward_chunks)
    monkeypatch.setattr(runner, "MEDIA_MAX_REFS", 2)
    monkeypatch.setattr(runner, "CHUNK_METADATA_SIZE_BYTES", metadata_size_bytes(forward_chunks))
    monkeypatch.setattr(runner.ttnn, "get_device_tensors", lambda raw: [raw])
    monkeypatch.setattr(runner.ttnn, "to_torch", lambda raw: torch.frombuffer(bytearray(raw), dtype=torch.uint8))
    forwards = [pad_chunks(f, forward_chunks) for f in sources]
    raws = [pack_forward_metadata(chunks, forward_chunks, r, 2) for chunks, r in zip(forwards, MEDIA_REFS)]
    drained = iter(raws + [sentinel_metadata(SHUTDOWN_WORD, forward_chunks, 2)])
    lookahead = () if mtp_tokens is None else (mtp_tokens,)
    monkeypatch.setattr(runner, "_h2d_drain_op", lambda service, sockets, n_mtp: (_Tensor(), *lookahead, next(drained)))
    record, acks = _Tensor(), []

    def device_record(words, dev):
        acks.append(words.flatten().tolist())
        return record

    monkeypatch.setattr(runner, "_device_record", device_record)
    monkeypatch.setattr(runner, "_fill_record", lambda rec, words: acks.append(words.flatten().tolist()))
    runtime = _MediaRuntime()
    runner.run_request_loop(
        runtime,
        None,
        0,
        1,
        d2d_rows=0,
        d2d_width=0,
        h2d_service=object(),
        d2h_service=d2h_service,
        sockets=runner.SocketBuffers(metadata=None),
    )
    return runtime, forwards, raws, record, acks


def test_first_rank_with_media_acks_one_chunk_with_its_record(monkeypatch):
    """At one chunk per forward the request loop decodes each forward's refs from its H2D metadata bytes and passes
    them to prefill_chunk with the chunk's 12 B D2H ack record, built on the first forward and refilled after."""
    runtime, forwards, _, record, acks = _run_media_loop(
        monkeypatch, 1, [FORWARDS[0][:1], FORWARDS[1]], d2h_service=object()
    )
    assert runtime.calls == [("prefill_chunk", MEDIA_REFS[k], record) for k in range(2)]
    assert acks == [forward_metadata_words(chunks, 1) for chunks in forwards]
    assert all(len(words) == 3 for words in acks)


def test_first_rank_with_media_and_mtp_passes_both_to_prefill_chunk(monkeypatch):
    """GLM-5.4's case: one chunk per forward gets its media refs and its MTP lookahead in the same prefill_chunk."""
    mtp_tokens = _Tensor()
    runtime, _, _, record, _ = _run_media_loop(
        monkeypatch, 1, [FORWARDS[0][:1], FORWARDS[1]], d2h_service=object(), mtp_tokens=mtp_tokens
    )
    assert runtime.calls == [("prefill_chunk", MEDIA_REFS[k], record) for k in range(2)]
    assert runtime.mtp_tokens == [mtp_tokens, mtp_tokens]


@pytest.mark.parametrize(
    "forward_chunks, d2h_service",
    [(F, None), (F, object()), (1, None)],
    ids=["packed_host_acks", "packed_d2h_acks", "one_chunk_host_acks"],
)
def test_first_rank_with_media_passes_the_received_metadata(monkeypatch, forward_chunks, d2h_service):
    """Unless one chunk per forward is acked over D2H, the runtime gets each forward's refs with the metadata it
    received, and no ack record is built: a packed forward builds its per-chunk acks itself."""
    sources = FORWARDS[:2] if forward_chunks > 1 else [FORWARDS[0][:1], FORWARDS[1]]
    runtime, _, raws, _, acks = _run_media_loop(monkeypatch, forward_chunks, sources, d2h_service=d2h_service)
    entry = "prefill_forward" if forward_chunks > 1 else "prefill_chunk"
    assert runtime.calls == [(entry, MEDIA_REFS[k], raws[k]) for k in range(2)]
    assert acks == []


def test_per_chunk_forwards_pass_media_refs_from_the_loop(monkeypatch):
    """Without packed forwards the loop runs each chunk through prefill_chunk with that chunk's refs, as chunk 0."""
    monkeypatch.setattr(runner, "_chunk_rows", lambda inp, k, rows: _Tensor())
    monkeypatch.setattr(runner, "_chunk_record", lambda bufs, k, chunk, dev: "chunk record")
    runtime, *_ = _run_media_loop(monkeypatch, F, FORWARDS[:2], supports_packed_forward=False, d2h_service=object())
    refs = [MEDIA_REFS[0], None, None, MEDIA_REFS[1]]  # forward 0's chunks 0-2, then forward 1's chunk 0
    assert runtime.calls == [("prefill_chunk", r, "chunk record") for r in refs]


@pytest.mark.parametrize("forward_chunks", [1, F])
def test_first_rank_decodes_media_refs_from_the_metadata_bytes(monkeypatch, expect_error, forward_chunks):
    monkeypatch.setattr(runner, "FORWARD_CHUNKS", forward_chunks)
    monkeypatch.setattr(runner, "CHUNK_METADATA_SIZE_BYTES", metadata_size_bytes(forward_chunks))
    monkeypatch.setattr(runner, "MEDIA_MAX_REFS", 2)
    monkeypatch.setattr(runner.ttnn, "get_device_tensors", lambda raw: [raw])
    monkeypatch.setattr(runner.ttnn, "to_torch", lambda raw: torch.frombuffer(bytearray(raw), dtype=torch.uint8))
    chunks = pad_chunks([PrefillChunk(3, 0, C)], forward_chunks)

    def decode(refs):
        return runner._decode_metadata(pack_forward_metadata(chunks, forward_chunks, refs, 2), with_media=True)

    refs = [MediaRef(0, 100, 150, bytes(32)), MediaRef(0, 900, 1100, bytes(range(32)))]
    meta = decode(refs)
    assert (meta["chunks"], meta["media_refs"]) == (chunks, refs)
    assert "media_refs" not in runner._decode_metadata(
        sentinel_metadata(SHUTDOWN_WORD, forward_chunks, 2), with_media=True
    )
    with expect_error(ValueError, "does not overlap"):
        decode([MediaRef(0, C, C + 10, bytes(32))])
    raw = bytearray(pack_forward_metadata(chunks, forward_chunks, refs, 2))
    raw[metadata_size_bytes(forward_chunks)] = 3
    with expect_error(ValueError, "n_refs=3"):
        runner._decode_metadata(bytes(raw), with_media=True)


def test_only_the_first_rank_acks_with_a_chunks_only_record(monkeypatch):
    monkeypatch.setattr(runner, "MEDIA_MAX_REFS", 2)
    sockets = runner.SocketBuffers(metadata=None)
    sockets.metadata = "received record"
    later_rank = SimpleNamespace(config=SimpleNamespace(is_first_rank=False))
    assert runner._ack_metadata(later_rank, sockets, {}, d2h_service=object()) == "received record"


def _configure_rope_offset(monkeypatch, mtp: int):
    """One chunk per forward, ``mtp`` MTP levels, the offset word and room for two image grids."""
    for name, value in [
        ("FORWARD_CHUNKS", 1),
        ("USE_TRACE", False),
        ("PER_CHUNK_FORWARDS", False),
        ("MTP_LEVELS", mtp),
        ("MTP_LEVEL_WORDS", mtp),
        ("ROPE_OFFSET", True),
        ("MEDIA_MAX_REFS", 2),
        ("MEDIA_GRID_WORDS", media_grid_word_count(2)),
        ("CHUNK_METADATA_SIZE_BYTES", metadata_size_bytes(1, rope_offset=True)),
        ("D2D_METADATA_SIZE_BYTES", 16 + 4 * (mtp + media_grid_word_count(2))),
    ]:
        monkeypatch.setattr(runner, name, value)


@pytest.mark.parametrize("mtp", [0, 1])
def test_d2d_record_carries_the_rope_offset_and_grids_and_acks_without_the_grids(monkeypatch, mtp):
    _configure_rope_offset(monkeypatch, mtp)
    monkeypatch.setattr(runner.ttnn, "get_device_tensors", lambda raw: [raw])
    monkeypatch.setattr(runner.ttnn, "to_torch", lambda raw: torch.frombuffer(bytearray(raw), dtype=torch.uint8))
    monkeypatch.setattr(runner, "_device_record", lambda words, dev: words)
    levels = [2] * mtp
    meta = {**runner._meta_from_words([3, 512, C, -240]), "media_grids": ((400, 4, 8),), "provided_levels": 2}
    record = runner._metadata_record_words(meta)
    assert record.flatten().tolist() == [3, 512, C, -240, *levels, 1, 400, 4, 8, 0, 0, 0]
    received = runner._decode_metadata(record.numpy().tobytes(), with_provided_levels=bool(mtp), with_media_grids=True)
    assert (received["rope_offset"], received["media_grids"]) == (-240, ((400, 4, 8),))
    later_rank = SimpleNamespace(config=SimpleNamespace(is_first_rank=False), mesh_device=None)
    ack = runner._ack_metadata(later_rank, runner.SocketBuffers(metadata=None), received, d2h_service=object())
    assert ack.flatten().tolist() == [3, 512, C, -240, *levels]
    assert runner._layer_ack_record_bytes(False) == 16 + 4 * mtp
    monkeypatch.setattr(runner, "USE_TRACE", True)  # the traced runtime slices the received record itself
    sockets = runner.SocketBuffers(metadata=None)
    sockets.metadata = "received record"
    assert runner._ack_metadata(later_rank, sockets, received, d2h_service=object()) == "received record"


@pytest.mark.parametrize("mtp", [0, 1])
def test_first_rank_forwards_the_grids_its_forward_read(monkeypatch, mtp):
    """The first rank learns its chunk's grids from the stored values its forward reads, so it sends them after the
    forward; with grids every rank sends a host-filled record, which the send warm-up compiles at its width."""
    _configure_rope_offset(monkeypatch, mtp)
    monkeypatch.setattr(runner.ttnn, "deallocate", lambda t: None)
    sent, warm = [], []
    monkeypatch.setattr(runner, "_d2d_send", lambda *args, **kw: sent.append(runner._metadata_record_words(args[3])))

    class _Runtime:
        config = SimpleNamespace(is_first_rank=True, is_last_rank=False, use_trace=False)
        mesh_device = None

        def prefill_chunk(self, inp, kv, *, rope_offset, **kwargs):
            self.media_grids = ((400, 4, 8),)
            return inp

        def send_warmup_inputs(self, words):
            warm.append(words)

    runtime, outbound = _Runtime(), runner.D2DBoundary(activation=SimpleNamespace(release_fabric_links=lambda: None))
    meta = {**runner._meta_from_words([3, 512, C, -240]), "provided_levels": 2}
    runner._compute_and_send(runtime, None, 0, 0, "activation", meta, outbound, runner.SocketBuffers(metadata=None))
    assert sent[0].flatten().tolist() == [3, 512, C, -240, *[2] * mtp, 1, 400, 4, 8, 0, 0, 0]
    runner._forward_send_warmup(runtime, outbound, 0)
    assert len(warm[0]) == runner.D2D_METADATA_SIZE_BYTES // 4
    assert runner._sends_host_record(False)


@pytest.mark.parametrize("mtp", [0, 1])
def test_later_rank_passes_the_received_offset_and_grids_to_its_forward(monkeypatch, mtp):
    """The offset and grids a later rank decodes from the D2D record reach its prefill_chunk, as the first rank's
    stored values gave them."""
    _configure_rope_offset(monkeypatch, mtp)
    monkeypatch.setattr(runner.ttnn, "get_device_tensors", lambda raw: [raw])
    monkeypatch.setattr(runner.ttnn, "to_torch", lambda raw: torch.frombuffer(bytearray(raw), dtype=torch.uint8))
    monkeypatch.setattr(runner.ttnn, "deallocate", lambda t: None)
    monkeypatch.setattr(runner, "_d2d_send", lambda *args, **kw: None)
    seen = []

    class _Runtime:
        config = SimpleNamespace(is_first_rank=False, is_last_rank=False, use_trace=False)
        mesh_device = None

        def prefill_chunk(self, inp, kv, **kwargs):
            seen.append((kwargs["rope_offset"], kwargs["media_grids"]))
            return inp

    sent = {**runner._meta_from_words([3, 512, C, -240]), "media_grids": ((400, 4, 8),), "provided_levels": 2}
    raw = runner._metadata_record_words(sent).numpy().tobytes()
    meta = runner._decode_metadata(raw, with_provided_levels=bool(mtp), with_media_grids=True)
    outbound = runner.D2DBoundary(activation=SimpleNamespace(release_fabric_links=lambda: None))
    runner._compute_and_send(_Runtime(), None, 1, 0, "activation", meta, outbound, runner.SocketBuffers(metadata=None))
    assert seen == [(-240, ((400, 4, 8),))]


def test_first_rank_refuses_a_bad_forward(loop, expect_error):
    split = [PrefillChunk(0, 0, C), PrefillChunk(1, 0, C), PrefillChunk(0, C, 2 * C)]
    with expect_error(ValueError, "two separate runs"):
        loop(_PackedRuntime(), [split], supports_packed_forward=True)


@pytest.mark.parametrize(
    "is_last_rank, returns, message",
    [(False, None, "returned no activation"), (True, _Tensor(), "the last rank's prefill_chunk returned")],
)
def test_a_wrong_chunk_output_shuts_down_the_next_rank(loop, monkeypatch, expect_error, is_last_rank, returns, message):
    shutdowns = []
    monkeypatch.setattr(runner, "_lease_reclaim", lambda *a: None)
    monkeypatch.setattr(runner, "_forward_shutdown", lambda outbound, *a: shutdowns.append(outbound.activation))
    monkeypatch.setattr(runner, "_chunk_rows", lambda inp, k, rows: _Tensor())
    monkeypatch.setattr(runner, "_device_record", lambda words, dev: _Tensor())

    class _Wrong(_PerChunkRuntime):
        def prefill_chunk(self, inp, kv, **kwargs):
            super().prefill_chunk(inp, kv, **kwargs)
            return returns

    runtime = _Wrong()
    runtime.config.is_last_rank = is_last_rank
    d2d_out = object()
    with expect_error(AssertionError, message):
        loop(runtime, FORWARDS[:1], supports_packed_forward=False, num_ranks=2, d2d_out=d2d_out)
    assert shutdowns == [d2d_out]
    assert len(runtime.calls) == 1


def test_a_refused_forward_shuts_down_the_next_rank(loop, monkeypatch, expect_error):
    shutdowns = []
    monkeypatch.setattr(runner, "_lease_reclaim", lambda *a: None)
    monkeypatch.setattr(runner, "_forward_shutdown", lambda outbound, *a: shutdowns.append(outbound.activation))
    runtime = _PackedRuntime()
    runtime.config.is_last_rank = False
    d2d_out = object()
    split = [PrefillChunk(0, 0, C), PrefillChunk(1, 0, C), PrefillChunk(0, C, 2 * C)]
    with expect_error(ValueError, "two separate runs"):
        loop(runtime, [split], supports_packed_forward=True, num_ranks=2, d2d_out=d2d_out)
    assert shutdowns == [d2d_out]
    assert runtime.calls == []


def test_d2d_timing_stamps_bracket_the_read_the_fence_and_the_forward(monkeypatch):
    """PREFILL_D2D_TIMING on a fake clock: per chunk, post is stamped after the previous forward and its event, before
    the metadata read; recv after that read; free after the lease reclaim and its event, before the forward. The
    shutdown record's post ends the last forward. The summary's stage and boundary times are differences of these
    stamps (ci/summarize_ci_run.py), so a stamp in the wrong place gives wrong times without failing."""
    import re

    from loguru import logger

    _configure(monkeypatch, supports_packed_forward=True)
    monkeypatch.setattr(runner, "D2D_TIMING", True)
    now = [0]
    events = []  # (what, clock value when it happened)

    def perf_counter():
        now[0] += 1
        return float(now[0])

    monkeypatch.setattr(runner, "time", SimpleNamespace(perf_counter=perf_counter, time=lambda: 0.0))
    recorded, synced = [], []

    def record_event(device):
        recorded.append(object())
        return recorded[-1]

    monkeypatch.setattr(runner.ttnn, "record_event", record_event)
    monkeypatch.setattr(runner.ttnn, "event_synchronize", synced.append)
    monkeypatch.setattr(runner, "_lease_reclaim", lambda *a: events.append(("reclaim", now[0])))
    words = iter(
        [forward_metadata_words(pad_chunks(f, F), F) for f in FORWARDS[:2]] + [sentinel_words(SHUTDOWN_WORD, F)]
    )

    def socket_next(service, sockets, n_mtp=0, stage_metadata=None, before_read=None):
        before_read()
        events.append(("read", now[0]))
        return _Tensor(), None, runner._meta_from_words(next(words))

    monkeypatch.setattr(runner, "_socket_next", socket_next)

    class _Timed(_PackedRuntime):
        def prefill_forward(self, *args, **kwargs):
            events.append(("forward", now[0]))

    lines = []
    sink = logger.add(lambda m: lines.append(m.record["message"]), format="{message}")
    try:
        runner.run_request_loop(
            _Timed(),
            None,
            0,
            2,
            d2d_rows=0,
            d2d_width=0,
            h2d_service=object(),
            sockets=runner.SocketBuffers(metadata=None),
        )
    finally:
        logger.remove(sink)

    stamps = [
        tuple(float(v) for v in m.groups())
        for m in (re.search(r"D2D_TIMING c=\d+ .* post=(\S+) recv=(\S+) free=(\S+)", line) for line in lines)
        if m
    ]
    at = {kind: [t for k, t in events if k == kind] for kind in ("read", "reclaim", "forward")}
    assert len(stamps) == 3 and len(at["read"]) == 3 and len(at["forward"]) == 2  # two forwards, then shutdown
    for c, (post, recv, free) in enumerate(stamps):
        if c:
            assert at["forward"][c - 1] < post, f"chunk {c}: post stamped before the previous forward"
        assert post <= at["read"][c] < recv <= at["reclaim"][c] < free, f"chunk {c}: stamps out of order"
        if c < 2:
            assert free <= at["forward"][c], f"chunk {c}: free stamped after the forward started"
    # Each wait synchronizes on the event it means: post on the one recorded at the loop top, free on a fresh one.
    assert synced == recorded and len(recorded) == 6


@pytest.mark.parametrize(
    "capacity,chunk,sp,expected", [(1, 2560, 4, 1), (3, 2560, 4, 3), (8, 1024, 8, 8), (4, 320, 4, 1)]
)
def test_d2d_live_prefix_follows_local_tile_layout(monkeypatch, capacity, chunk, sp, expected):
    monkeypatch.setattr(runner, "ADAPTER", None)
    monkeypatch.setattr(runner, "FORWARD_CHUNKS", capacity)
    monkeypatch.setattr(runner, "CHUNK_SIZE", chunk)
    monkeypatch.setattr(runner, "_sp", sp)
    assert runner._d2d_packed_chunks() == expected


def test_indexer_top_k_rides_the_activation_service_with_the_d2d_metadata(monkeypatch):
    made = []

    def record(**kw):
        made.append((kw["metadata_size_bytes"], [spec for spec, _ in kw["extra_tensors"]]))

    services = SimpleNamespace(create_receiver=record, create_sender=record)
    monkeypatch.setattr(runner.ttnn, "D2DStreamService", services)
    monkeypatch.setattr(runner.ttnn, "create_mesh_mapper", lambda *a: None)
    monkeypatch.setattr(runner, "d2d_worker_cores", lambda dev: None)
    monkeypatch.setattr(runner, "activation_global_spec", lambda *a: None)
    monkeypatch.setattr(runner, "D2D_METADATA_SIZE_BYTES", 16)
    tail = (("idx", runner.INDEX_MAPPER_CONFIG),)
    runner.build_d2d_pipeline_endpoints(
        None, StageLayout.single_host(3), 1, 32, 64, extra_specs=("ids",), inbound_tail=tail, outbound_tail=()
    )
    assert made == [(16, ["ids", "idx"]), (16, ["ids"])]


# Only a middle stage builds a sender after its receiver, so only its receivers keep a relay link free for it.
@pytest.mark.parametrize("rank, reserve", [(1, True), (2, False)])
def test_receivers_reserve_links_only_when_a_sender_follows(monkeypatch, rank, reserve):
    reserved = []
    services = SimpleNamespace(
        create_receiver=lambda **kw: reserved.append(kw["reserve_links_for_later_service"]),
        create_sender=lambda **kw: None,
    )
    monkeypatch.setattr(runner.ttnn, "D2DStreamService", services)
    monkeypatch.setattr(runner.ttnn, "create_mesh_mapper", lambda *a: None)
    monkeypatch.setattr(runner, "d2d_worker_cores", lambda *a: None)
    monkeypatch.setattr(runner, "activation_global_spec", lambda *a: None)
    runner.build_d2d_pipeline_endpoints(None, StageLayout.single_host(3), rank, 32, 64)
    assert reserved == [reserve]


def _request_ids(forwards):
    return [c * F + k for c, f in enumerate(forwards) for k in range(len(f))]


class _PerChunkRuntime(_PackedRuntime):
    def prefill_chunk(
        self, inp, kv, *, slot_id, actual_start, actual_end, request_id=0, d2h_service=None, metadata_msg=None
    ):
        assert not self.calls or request_id > self.calls[-1][0], "request_id must increase"
        self.calls.append((request_id, PrefillChunk(slot_id, actual_start, actual_end)))


# Above one chunk per forward every ack names one chunk (12 B), whether the runner or prefill_forward runs the chunks.
@pytest.mark.parametrize("forward_chunks, first, size", [(4, True, 12), (4, False, 12), (1, True, 12), (1, False, 16)])
def test_layer_ack_record_size(monkeypatch, forward_chunks, first, size):
    monkeypatch.setattr(runner, "FORWARD_CHUNKS", forward_chunks)
    monkeypatch.setattr(runner, "CHUNK_METADATA_SIZE_BYTES", 56 if forward_chunks > 1 else 12)
    monkeypatch.setattr(runner, "D2D_METADATA_SIZE_BYTES", 60 if forward_chunks > 1 else 16)
    assert runner._layer_ack_record_bytes(first) == size


@pytest.mark.parametrize(
    "use_trace, packed, size",
    [(False, True, 4096), (True, False, 4096), (True, True, 16384)],  # 60 records x 64 B: 3840 -> 4 KiB; x4 -> 16 KiB
)
def test_layer_ack_fifo_holds_the_warm_pass(monkeypatch, use_trace, packed, size):
    monkeypatch.setattr(runner, "FORWARD_CHUNKS", 4)
    monkeypatch.setattr(runner, "LAYER_ACK_FIFO_SIZE_BYTES", 4096)
    monkeypatch.setattr(runner, "ADAPTER", SimpleNamespace(supports_packed_forward=packed))
    assert runner._layer_ack_fifo_bytes(60, use_trace) == size


def test_per_chunk_forwards_run_each_chunk_once(loop, monkeypatch):
    monkeypatch.setattr(runner, "_chunk_rows", lambda inp, k, rows: _Tensor())
    monkeypatch.setattr(runner, "_device_record", lambda words, dev: _Tensor())
    monkeypatch.setattr(runner, "_fill_record", lambda record, words: None)
    runtime = _PerChunkRuntime()
    loop(runtime, FORWARDS, supports_packed_forward=False)
    assert runtime.calls == list(zip(_request_ids(FORWARDS), (c for f in FORWARDS for c in f)))


@pytest.mark.parametrize(
    "max_refs, first_rank, has_hook, attached",
    [(2, True, True, True), (0, True, True, False), (2, False, True, False), (2, True, False, False)],
    ids=["first_rank_with_media", "no_media", "later_rank", "runtime_without_hook"],
)
def test_d2h_first_rank_with_media_gets_a_failure_sink(monkeypatch, max_refs, first_rank, has_hook, attached):
    monkeypatch.setattr(runner, "MEDIA_MAX_REFS", max_refs)
    sinks = []
    runtime = SimpleNamespace(config=SimpleNamespace(is_first_rank=first_rank))
    if has_hook:
        runtime.set_chunk_failure_sink = sinks.append
    producer = runner._attach_media_failure_sink(runtime, lambda: "producer")
    assert [type(s) for s in sinks] == ([runner.LayerCompletionRingWriter] if attached else [])
    assert producer == ("producer" if attached else None)


def test_d2h_failed_record_and_device_acks_share_the_ring(monkeypatch):
    """With D2H acks, stage 0's ring has two producers: the device's layer acks (LayerAckService) and the host writer
    _attach_media_failure_sink connects, whose failed-chunk record goes before the forward's first layer. The reader
    completes the failed chunk as failed with all its layers, and the other chunk as it is."""
    from ttnn._experimental.layer_completion import LayerCompletionQueue

    monkeypatch.setattr(runner, "MEDIA_MAX_REFS", 2)
    name = f"/tt_lcq_failure_sink_test_{os.getpid()}"
    if os.path.exists(f"/dev/shm{name}"):  # left by a killed run
        os.remove(f"/dev/shm{name}")
    queues = [LayerCompletionQueue.create(name, 4)]
    ring = queues[0]
    sinks = []
    runtime = SimpleNamespace(config=SimpleNamespace(is_first_rank=True), set_chunk_failure_sink=sinks.append)

    def connect():
        queues.append(LayerCompletionQueue.connect(name, connect_timeout_ms=1000))
        return queues[-1]

    try:
        runner._attach_media_failure_sink(runtime, connect)
        device = connect()
        sinks[0].chunk_failed(slot_id=5, pos_start=0, pos_end=C)
        for layer in range(4):
            for slot_id in (5, 6):
                assert device.try_push(slot_id=slot_id, pos_start=0, pos_end=C, layer_start=layer, layer_end=layer + 1)
        completed = []
        reader = LayerCompletionRingReader(
            ring, num_layers=4, on_chunk_complete=lambda key, cov: completed.append((key, cov.failed))
        )
        while reader.step():
            pass
    finally:
        for queue in reversed(queues):  # the owner, shut down last, unlinks the segment
            queue.shutdown()
    assert completed == [((5, 0, C), True), ((6, 0, C), False)]


def test_per_chunk_forwards_pass_each_chunk_its_media_refs(monkeypatch):
    _configure(monkeypatch, supports_packed_forward=False)
    monkeypatch.setattr(runner, "_chunk_rows", lambda inp, k, rows: _Tensor())
    monkeypatch.setattr(runner, "_chunk_record", lambda bufs, k, chunk, dev: None)
    image = MediaRef(0, C - 10, C + 20, bytes(32))

    class MediaRuntime(_PackedRuntime):
        def prefill_chunk(self, inp, kv, *, media_refs=None, **kw):
            self.calls.append(media_refs)

    runtime = MediaRuntime()
    chunks = pad_chunks([PrefillChunk(0, 0, C), PrefillChunk(0, C, 2 * C), PrefillChunk(1, 0, 40)], F)
    refs = [image, replace(image, chunk_index=1)]
    runner._prefill_chunks(runtime, None, _Tensor(), chunks, 0, runner.PerChunkBuffers(), media_refs=refs)
    assert runtime.calls == [[image], [image], None]


class _Act:
    dtype = layout = None

    def __init__(self, shape, origin=None):
        self.shape = list(shape)
        self.origin = origin

    def device(self):
        return None

    def is_allocated(self):
        return True


class _D2D:
    def get_backing_tensor(self):
        return _Act([])

    def get_backing_tensors(self):
        return [_Act([])]

    def wait_for_fabric_links(self):
        pass

    def release_fabric_links(self):
        pass


class _EchoRuntime(_PackedRuntime):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(is_first_rank=False, is_last_rank=False, use_trace=False)
        self.records = []

    def prefill_chunk(
        self, inp, kv, *, slot_id, actual_start, actual_end, request_id=0, d2h_service=None, metadata_msg=None
    ):
        self.calls.append((request_id, PrefillChunk(slot_id, actual_start, actual_end)))
        self.records.append(metadata_msg.origin.flatten().tolist())
        return inp


@pytest.mark.parametrize("packed_chunks", [1, F])
def test_downstream_rank_writes_chunks_into_one_buffer_and_forwards_the_metadata(monkeypatch, packed_chunks):
    monkeypatch.setattr(runner, "_d2d_packed_chunks", lambda: packed_chunks)
    _configure(monkeypatch, supports_packed_forward=False)
    monkeypatch.setattr(runner, "_sp", SP)
    rows, hidden = C // SP, 64
    zeros, writes, fills, sent = [], [], [], []

    def make_zeros(shape, **kw):
        zeros.append(list(shape))
        return _Act(shape)

    def fill_cache(cache, act, batch_idx, update_idx):
        assert batch_idx == 0
        writes.append((cache, "zero" if act.origin is None else act.origin, update_idx))

    def copy_host_to_device_tensor(src, dst):
        fills.append(dst)
        dst.origin = src.origin

    def outbound(service, activation, metadata):
        sent.append((activation, metadata.origin.flatten().tolist()))

    monkeypatch.setattr(
        runner.ttnn, "slice", lambda t, s, e, memory_config=None: _Act([1, 1, e[2] - s[2], hidden], s[2])
    )
    monkeypatch.setattr(runner.ttnn, "zeros", make_zeros)
    monkeypatch.setattr(runner.ttnn, "fill_cache", fill_cache)
    monkeypatch.setattr(runner.ttnn, "from_torch", lambda t, **kw: _Act(t.shape, t))
    monkeypatch.setattr(runner.ttnn, "copy_host_to_device_tensor", copy_host_to_device_tensor)
    monkeypatch.setattr(runner.ttnn, "create_mesh_mapper", lambda *a: None)
    monkeypatch.setattr(runner.ttnn, "ReplicateTensorToMesh", lambda dev: None)
    monkeypatch.setattr(runner.ttnn.experimental.deepseek_prefill, "outbound_socket_service_sync", outbound)
    words = [forward_metadata_words(pad_chunks(f, F), F) for f in FORWARDS] + [sentinel_words(SHUTDOWN_WORD, F)]
    it = iter(words)
    monkeypatch.setattr(
        runner,
        "_d2d_recv",
        lambda d2d_in, sockets, stage_metadata=None, before_read=None: (
            _Act([1, 1, F * rows, hidden]),
            [],
            runner._meta_from_words(next(it)),
        ),
    )

    runtime = _EchoRuntime()
    sockets = runner.SocketBuffers(metadata=None)
    runner.run_request_loop(
        runtime,
        None,
        1,
        3,
        d2d_rows=0,
        d2d_width=0,
        inbound=runner.D2DBoundary(activation=_D2D()),
        outbound=runner.D2DBoundary(activation=_D2D()),
        sockets=sockets,
    )

    chunks = [c for f in FORWARDS for c in f]
    assert runtime.calls == list(zip(_request_ids(FORWARDS), chunks))
    assert runtime.records == [[c.slot_id, c.actual_start, c.actual_end] for c in chunks]
    assert len(sockets.per_chunk.records) == F and len(fills) == 4
    out = sockets.per_chunk.out
    # Only full transfers need to clear the two stale slots on the 3 -> 1 transition.
    clear = packed_chunks == 1
    assert zeros == ([[1, 1, rows, hidden]] if clear else []) + [[1, 1, F * rows, hidden]]
    own = [(out, k * rows, k * rows) for k in range(F)]
    stale = [(out, "zero", rows), (out, "zero", 2 * rows)] if clear else []
    assert writes == own[:3] + own[:1] + stale + own
    assert all(a is out for a, _ in sent[:-1])
    assert [w for _, w in sent] == words


def test_packed_forward_takes_the_upstream_indexer_indices(monkeypatch):
    """A rank starting on a GLM-5.3 "shared" layer gets the upstream rank's indices for every chunk of the forward
    in one packed tensor, through prefill_forward; a rank that receives none gets no keyword at all."""
    _configure(monkeypatch, supports_packed_forward=True)
    seen = []

    class _Downstream(_PackedRuntime):
        def prefill_forward(self, inp, kv, chunks, request_id=0, d2h_service=None, *, metadata_msg=None, **kwargs):
            seen.append(kwargs)

    runtime = _Downstream()
    meta = runner._meta_from_words(forward_metadata_words(pad_chunks(FORWARDS[0], F), F))
    sockets = runner.SocketBuffers(metadata=None)
    indices = _Tensor()
    runner._compute_and_send(runtime, None, 1, 0, _Tensor(), meta, runner.D2DBoundary(), sockets, indices=indices)
    runner._compute_and_send(runtime, None, 1, 1, _Tensor(), meta, runner.D2DBoundary(), sockets)
    assert seen == [{"indexer_indices": indices}, {}]


def _configure_mtp(monkeypatch, forward_chunks, levels=2):
    monkeypatch.setattr(runner, "FORWARD_CHUNKS", forward_chunks)
    monkeypatch.setattr(runner, "CHUNK_SIZE", C)
    monkeypatch.setattr(runner, "_sp", SP)
    monkeypatch.setattr(runner, "MTP_LEVELS", levels)
    monkeypatch.setattr(runner, "MTP_LEVEL_WORDS", forward_chunks)
    monkeypatch.setattr(runner, "NUM_MTP_TOKENS_PER_CHUNK", runner.num_mtp_tokens(levels))


@pytest.mark.parametrize("forward_chunks", [1, F])
def test_mtp_record_carries_one_provided_levels_word_per_chunk(monkeypatch, forward_chunks):
    """The D2D record is the chunk metadata, then one provided-levels word per chunk; at one chunk per forward that
    is today's single word."""
    _configure_mtp(monkeypatch, forward_chunks)
    chunks = pad_chunks([PrefillChunk(0, 0, C), PrefillChunk(1, C, C + 40)][:forward_chunks], forward_chunks)
    meta = runner._meta_from_words(forward_metadata_words(chunks, forward_chunks))
    meta["provided_levels"] = runner.provided_levels_from_words([2, 0, 0, 0][:forward_chunks])
    words = runner._metadata_record_words(meta).flatten().tolist()
    chunk_words = forward_metadata_words(chunks, forward_chunks)
    assert words == chunk_words + [2, 0, 0, 0][:forward_chunks]
    if forward_chunks == 1:
        assert meta["provided_levels"] == 2  # an int, as before
        assert words == [0, 0, C, 2]
    else:
        assert meta["provided_levels"] == (2, 0, 0, 0)
    assert runner.provided_levels_from_words(words[len(chunk_words) :]) == meta["provided_levels"]
    sentinel = runner._no_provided_levels()
    assert sentinel == (0 if forward_chunks == 1 else (0,) * forward_chunks)


def test_chunk_provided_levels_reads_each_chunks_own_block(monkeypatch):
    """Each chunk's provided levels come from its own lookahead block on the chip holding its last position."""
    import torch

    from models.demos.deepseek_v3_d_p.tt.mla.utils import mtp_lookahead_positions

    levels = 2
    _configure_mtp(monkeypatch, F, levels)
    n_mtp = runner.NUM_MTP_TOKENS_PER_CHUNK
    pad = runner._MTP_PAD_AS_INT32
    chunks = [PrefillChunk(0, 0, C), PrefillChunk(1, 2 * C, 3 * C), PrefillChunk(2, 0, 500), PrefillChunk(0, 0, 0)]
    real_by_block = {0: 2, 1: 1}  # chunk 0: both lookahead ids real; chunk 1: its prompt ends after one more token

    def chip_ids(chip):
        row = torch.full((F * n_mtp,), pad, dtype=torch.int32)
        for k, real in real_by_block.items():
            c = chunks[k]
            slots = mtp_lookahead_positions(c.actual_start, SP, C // SP, c.actual_end, levels)[chip]
            if slots[0] == c.actual_end:
                row[k * n_mtp : k * n_mtp + real] = 7
        return row

    got = [0 if c.is_empty else runner.chunk_provided_levels(c, chip_ids, k) for k, c in enumerate(chunks)]
    assert got == [2, 1, 0, 0]


def test_packed_forward_passes_each_chunks_mtp_input(loop, monkeypatch):
    """With MTP the runner hands prefill_forward the forward's lookahead blocks and one provided-levels count per
    chunk, and sends them on in the D2D record."""

    class _MtpRuntime(_PackedRuntime):
        def prefill_forward(self, inp, kv, chunks, request_id=0, d2h_service=None, *, metadata_msg=None, **mtp):
            self.calls.append((request_id, list(chunks), mtp))

    mtp_tokens = _Tensor()
    runtime = _MtpRuntime()
    forwards = FORWARDS[:2]
    levels_by_forward = iter([(1, 1, 0, 0), (1, 0, 0, 0)])

    def socket_next(service, sockets, n_mtp=0, stage_metadata=None, before_read=None):
        return _Tensor(), mtp_tokens, runner._meta_from_words(next(words))

    _configure(monkeypatch, supports_packed_forward=True)
    _configure_mtp(monkeypatch, F, levels=1)
    words = iter([forward_metadata_words(pad_chunks(f, F), F) for f in forwards] + [sentinel_words(SHUTDOWN_WORD, F)])
    monkeypatch.setattr(runner, "_socket_next", socket_next)
    monkeypatch.setattr(runner, "mtp_provided_levels", lambda tokens, meta: next(levels_by_forward))
    runner.run_request_loop(
        runtime,
        None,
        0,
        1,
        d2d_rows=0,
        d2d_width=0,
        h2d_service=object(),
        outbound=runner.D2DBoundary(),
        sockets=runner.SocketBuffers(metadata=None),
    )
    # The first rank has no inbound D2D id segments.
    assert all(not m.pop("mtp_id_segments") for _, _, m in runtime.calls)
    assert [m for _, _, m in runtime.calls] == [
        {"mtp_tokens": mtp_tokens, "provided_levels": (1, 1, 0, 0)},
        {"mtp_tokens": mtp_tokens, "provided_levels": (1, 0, 0, 0)},
    ]


def _failing_release():
    raise RuntimeError("release failed")


def test_a_failed_serve_still_releases_the_trace_and_logs_a_failed_release(monkeypatch, expect_error):
    logged = []
    monkeypatch.setattr(runner, "logger", SimpleNamespace(exception=logged.append))

    def serve(*args):
        raise RuntimeError("serve failed")

    monkeypatch.setattr(runner, "_serve_request", serve)
    with expect_error(RuntimeError, "serve failed"):
        runner._serve_then_release(SimpleNamespace(release_trace=_failing_release), None, None, None, None, 0, True)
    assert logged == ["[prefill] release_trace after a failed serve"]


def test_a_served_runtime_releases_the_trace_it_has_after_serving(monkeypatch):
    released = []

    def serve(runtime, *args):
        runtime.release_trace = lambda: released.append(True)

    monkeypatch.setattr(runner, "_serve_request", serve)
    runner._serve_then_release(SimpleNamespace(), None, None, None, None, 0, True)
    assert released == [True]


def test_a_failed_release_after_a_served_runtime_raises(monkeypatch, expect_error):
    monkeypatch.setattr(runner, "_serve_request", lambda *args: None)
    with expect_error(RuntimeError, "release failed"):
        runner._serve_then_release(SimpleNamespace(release_trace=_failing_release), None, None, None, None, 0, True)


@pytest.mark.parametrize(
    "rdma_enabled, startup_fails, expected_events",
    [
        (False, False, ["disable", "close"]),
        (True, False, ["stop", "disable", "close"]),
        (False, True, []),
        (True, True, ["stop"]),
    ],
)
def test_runner_mesh_teardown(monkeypatch, tmp_path, expect_error, rdma_enabled, startup_fails, expected_events):
    events = []
    mesh = object()
    handle = SimpleNamespace(chips=lambda: [], describe=lambda: "", stop=lambda: events.append("stop"))
    if rdma_enabled:
        monkeypatch.setenv("TT_METAL_HOST_RDMA_MAP_DIR", str(tmp_path))
        monkeypatch.setenv("TT_METAL_ENABLE_FABRIC_HOST_RDMA", "1")
    else:
        monkeypatch.delenv("TT_METAL_HOST_RDMA_MAP_DIR", raising=False)
        monkeypatch.delenv("TT_METAL_ENABLE_FABRIC_HOST_RDMA", raising=False)
    monkeypatch.setattr(runner, "open_mesh_device", lambda *args, **kwargs: mesh)
    monkeypatch.setattr(runner.ttnn._ttnn.fabric, "start_host_rdma_services", lambda *args: handle)
    monkeypatch.setattr(runner.ttnn, "set_fabric_config", lambda config: events.append("disable"))
    monkeypatch.setattr(runner.ttnn, "close_mesh_device", lambda device: events.append("close"))
    with expect_error(ValueError, "model startup failed") if startup_fails else nullcontext():
        with runner._runner_mesh(0, 2) as opened:
            assert opened is mesh
            assert bool(list(tmp_path.glob("*.r0.json"))) == rdma_enabled
            if startup_fails:
                raise ValueError("model startup failed")
    assert events == expected_events
    assert not list(tmp_path.iterdir())


def test_ranks_with_different_host_rdma_seats_stop_before_launch(monkeypatch, expect_error):
    monkeypatch.setattr(runner, "ADAPTER", SimpleNamespace(name="minimax_m3", default_sparse_kv_cache_format=None))
    monkeypatch.setenv("TT_METAL_HOST_RDMA_MAP_DIR", "/rank0")
    monkeypatch.delenv("TT_METAL_DRAM_KERNEL_SEATS", raising=False)
    rank0 = []
    monkeypatch.setattr(runner.ttnn, "distributed_context_allgather_int", lambda d: rank0.append(d) or [d, d])
    runner._assert_ranks_agree_on_config(0, 2)
    monkeypatch.setattr(runner.ttnn, "distributed_context_allgather_int", lambda d: [rank0[0], d])
    monkeypatch.setenv("TT_METAL_HOST_RDMA_MAP_DIR", "/rank1")
    runner._assert_ranks_agree_on_config(1, 2)
    monkeypatch.setenv("TT_METAL_DRAM_KERNEL_SEATS", "3:1")
    with expect_error(RuntimeError, "DIFFERENT prefill configs"):
        runner._assert_ranks_agree_on_config(1, 2)


def test_ranks_with_different_media_max_refs_stop_the_run(monkeypatch, expect_error):
    monkeypatch.setattr(runner, "ADAPTER", SimpleNamespace(name="minimax_m3", default_sparse_kv_cache_format=None))
    monkeypatch.setattr(runner, "MEDIA_MAX_REFS", 8)
    rank0 = []
    monkeypatch.setattr(runner.ttnn, "distributed_context_allgather_int", lambda d: rank0.append(d) or [d, d])
    runner._assert_ranks_agree_on_config(0, 2)
    monkeypatch.setattr(runner, "MEDIA_MAX_REFS", 0)
    monkeypatch.setattr(runner.ttnn, "distributed_context_allgather_int", lambda d: [rank0[0], d])
    with expect_error(RuntimeError, "DIFFERENT prefill configs"):
        runner._assert_ranks_agree_on_config(1, 2)


def test_media_needs_the_first_stage_on_one_host(monkeypatch, expect_error):
    monkeypatch.setattr(runner, "MEDIA_MAX_REFS", 4)
    runner._check_media_first_stage_hosts(StageLayout((1, 2)))
    with expect_error(RuntimeError, "needs the first stage on one host, not 2"):
        runner._check_media_first_stage_hosts(StageLayout((2, 1)))
    monkeypatch.setattr(runner, "MEDIA_MAX_REFS", 0)
    runner._check_media_first_stage_hosts(StageLayout((2, 1)))


@pytest.mark.parametrize(
    "model,width,field",
    [(name, width, field) for name, width in stage_widths() for field in (None, *get_case(name).OUTPUT_FIELDS)],
)
def test_worker_output(model, width, field, monkeypatch, capsys, expect_error):
    """The adapter must fail the worker and report the same CI verdict on each bad output."""
    from models.demos.common.prefill.adapter import get_adapter
    from models.demos.deepseek_v3_d_p.tt.runners import output_check

    case = get_case(model)
    extents = {case.STAGE.slots[width] - 1: 1}
    if field is None:
        extents[0] = 2561  # A full chunk and a one-token continuation beside the last user slot.
    state, slots, seen, expected, messages = case.worker_probe(monkeypatch, field, extents, width)
    error = expect_error(RuntimeError, "are not finite") if field else nullcontext()
    with np.errstate(over="ignore"), error:
        get_adapter(model).check_output_finite(
            1,
            state,
            SimpleNamespace(shape=(4, 4)),
            cache_num_users=slots,
            slot_extents=extents,
            chunk_size=2560,
            sp_axis=0,
            tp_axis=1,
        )
    out = capsys.readouterr().out
    assert f"[pp rank 1] {output_check.VERDICT} {'FAIL' if field else 'ok'}" in out
    assert f"slots={dict(sorted(extents.items()))} " in out
    assert seen == expected
    for message in messages:
        assert message in out


def test_output_extents(expect_error):
    from models.demos.deepseek_v3_d_p.tt.runners.output_check import validated_extents

    extents = {15: 51_200}
    # Models without resident-prefix tracking and a shorter replacement of the same slot.
    assert validated_extents(object(), extents) == extents
    assert validated_extents(SimpleNamespace(live_prefixes={15: 1}), extents) == extents
    for live in ({}, {15: 0}, {15: 51_201}, {14: 50_000}, {15: 50_000, 16: 1}):
        with expect_error(ValueError, "live prefixes"):
            validated_extents(SimpleNamespace(live_prefixes=live), extents)
