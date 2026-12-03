# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host checks for the Kimi image splice. No device, no encoder, no tokenizer."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, create_autospec

import numpy as np
import pytest
import torch

from models.common.multimedia_store.reader import StoreUnavailable
from models.demos.common.prefill.media.plan import plan_media_splice, warm_media_refs
from models.demos.common.prefill.media.stub_keys import stub_media_key
from models.demos.common.prefill.prefill_chunk import MediaRef, PrefillChunk
from models.demos.deepseek_v3_d_p.tests.kimi_k3.media_helpers import (
    PLACEHOLDER_TOKEN_ID,
    assert_chip_major_placeholders,
    assert_placeholder_positions,
    chip_major_positions,
)
from models.demos.deepseek_v3_d_p.tt.kimi_k3.media_splice import KimiMediaSplice, media_rows_of
from models.demos.deepseek_v3_d_p.tt.kimi_k3.media_stub_reader import StubEmbeddingReader
from models.experimental.kimi_k3_moonvit_v2.service import format as service_format

PLACEHOLDER = PLACEHOLDER_TOKEN_ID
# K3.1's 4x4 stage: SP=4 on one mesh axis, TP=4 on the other. The host plan does not depend on which mesh axis
# carries SP.
SP_AXES = (0, 1)
SP = 4
MANIFESTS = Path(__file__).resolve().parents[2] / "tt" / "runners" / "manifests"
# kimi_k3_1_media.json is kimi_k3_1_packed.json (SP axis 1, four 2560-token chunks per forward, traced) with media
# on. The reader comes from the deployment's env (PREFILL_MEDIA_STORE_*, or PREFILL_MEDIA_STUB_EMBEDDINGS=1 for a
# stand-in), not from the manifest.
MEDIA_MANIFEST_BASE = "kimi_k3_1_packed"
MEDIA_MANIFEST_DELTA = {"PREFILL_MEDIA_MAX_REFS": "4"}
CHUNK_LOCAL = 32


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


def test_media_manifest_is_kimi_k3_1_packed_with_media_on():
    """kimi_k3_1_media.json follows kimi_k3_1_packed.json (SP axis and forward budget included) and differs only by
    the media keys."""
    base, media = _manifest_env(MEDIA_MANIFEST_BASE), _manifest_env("kimi_k3_1_media")
    assert media == {**base, **MEDIA_MANIFEST_DELTA}
    assert int(media["PREFILL_SP_AXIS"]) in SP_AXES


def test_media_manifest_passes_the_runner_gates():
    """What prefill_runner.py checks at import, for the media manifest: K3.1 takes media under trace and packs with
    D2H acks, and the forward's media refs fit the first rank's one H2D page."""
    from models.demos.common.prefill.adapter import get_adapter
    from models.demos.common.prefill.prefill_chunk import (
        media_refs_capacity,
        packed_forward_capabilities,
        packed_forward_refusals,
    )
    from models.demos.common.prefill.runners.runner_utils import h2d_row_len

    env = _manifest_env("kimi_k3_1_media")
    adapter = get_adapter(env["PREFILL_MODEL"])
    chunk, budget = int(env["PREFILL_CHUNK_SIZE"]), int(env["PREFILL_FORWARD_TOKENS_BUDGET"])
    forward_chunks, max_refs = budget // chunk, int(env["PREFILL_MEDIA_MAX_REFS"])
    assert (forward_chunks, int(env["PREFILL_SP"]), env["PREFILL_USE_TRACE"]) == (4, SP, "1")
    assert adapter.supports_media and adapter.supports_media_trace and max_refs > 0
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
    # make_h2d_spec(...).shape[-1] * TOKEN_ID_BYTES, as prefill_runner.py sizes the page: with no MTP the row is
    # h2d_row_len(budget, sp) uint32 ids. make_h2d_spec builds a ttnn.TensorSpec, so the host test takes the row length.
    page_bytes = h2d_row_len(budget, int(env["PREFILL_SP"])) * 4
    assert max_refs <= media_refs_capacity(forward_chunks, page_bytes)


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


@pytest.mark.parametrize("sp_axis", SP_AXES, ids=[f"sp{a}" for a in SP_AXES])
def test_4x4_device_test_setup_crosses_the_chunk_boundary(sp_axis):
    """test_media_splice_4x4.py's host setup (refs validated, chip-major ids checked) on both SP axes, and its
    image really lands in both chunks."""
    from models.demos.deepseek_v3_d_p.tests.kimi_k3.test_media_splice_4x4 import PLACEHOLDER as PAD_4X4
    from models.demos.deepseek_v3_d_p.tests.kimi_k3.test_media_splice_4x4 import host_setup

    s = host_setup(sp_axis)
    plan = plan_media_splice(s.refs, s.chunks, _rows, s.sp, CHUNK_LOCAL, by_position=True)
    per_chunk = plan.is_img.view(s.sp, len(s.chunks), CHUNK_LOCAL).sum(dim=(0, 2)).tolist()
    assert per_chunk == [128 - s.lo, s.hi - 128] == [8, 12]
    assert torch.equal(plan.is_img.view(s.sp, -1), s.chip == PAD_4X4)


def test_stub_reader_matches_the_encoder_layout(expect_error):
    hidden = 16
    reader = StubEmbeddingReader(hidden)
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

    fresh = StubEmbeddingReader(hidden)
    bad = bytearray(16 + hidden * 2)
    struct.pack_into("<B15x", bad, 0, 1)
    foreign = SimpleNamespace(fetch_batch=lambda reqs: [memoryview(bad)])
    with expect_error(ValueError, "unknown media kind"):
        media_rows_of(foreign, hidden, [MediaRef(0, 0, 1, b"k" * 32)])
    # Every ref is checked against its value up front, not only the refs plan_media_splice asks for.
    with expect_error(ValueError, "stored value has 4 tokens"):
        media_rows_of(fresh, hidden, [MediaRef(0, 0, 4, key), MediaRef(1, 0, 8, key)])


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
    runtime.model = SimpleNamespace(media_refs_hook=None, traces_media=False)
    runtime.media_embedding_reader = object()
    runtime.config = SimpleNamespace(is_first_rank=False, use_trace=False)
    with expect_error(ValueError, "non-first rank"):
        runtime._arm_media((object(),), [])
    runtime.config = SimpleNamespace(is_first_rank=True, use_trace=True)
    with expect_error(ValueError, "PREFILL_USE_TRACE"):
        runtime._arm_media((object(),), [])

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


def test_traced_runtime_stages_every_forward_and_arms_no_hook(monkeypatch):
    """Under trace the refs, or none, go into the captured splice's buffers before the replay; no hook is armed."""
    from models.demos.deepseek_v3_d_p.tt.kimi_k3.runtime import TtKimiK3Runtime
    from models.demos.deepseek_v3_d_p.tt.tt_prefill_runtime import TtPrefillRuntime

    staged = []
    runtime = object.__new__(TtKimiK3Runtime)
    runtime.model = SimpleNamespace(
        media_refs_hook=None, traces_media=True, stage_traced_media=lambda chunks, refs: staged.append((chunks, refs))
    )
    runtime.config = SimpleNamespace(
        is_first_rank=True, use_trace=True, chunk_size=32, forward_chunks=1, num_users=1, max_seq_len=64
    )
    # Autospec keeps the shared signature, which prefill_chunk reads the host bounds from.
    monkeypatch.setattr(TtPrefillRuntime, "prefill_chunk", create_autospec(TtPrefillRuntime.prefill_chunk))
    monkeypatch.setattr(TtPrefillRuntime, "prefill_forward", create_autospec(TtPrefillRuntime.prefill_forward))
    ref = MediaRef(0, 0, 4, stub_media_key(4, 0))
    runtime.prefill_chunk(object(), object(), 0, 0, 32, media_refs=(ref,))
    runtime.prefill_chunk(object(), object(), 0, 32, 64)
    chunks = [PrefillChunk(0, 0, 32)]
    runtime.prefill_forward(object(), object(), chunks, media_refs=(ref,))
    assert staged == [([PrefillChunk(0, 0, 32)], (ref,)), ([PrefillChunk(0, 32, 64)], ()), (chunks, (ref,))]
    assert runtime.model.media_refs_hook is None


def test_warm_media_walks_every_table_height_without_a_device():
    from models.demos.deepseek_v3_d_p.tt.kimi_k3.runtime import TtKimiK3Runtime

    runtime = object.__new__(TtKimiK3Runtime)
    runtime.config = SimpleNamespace(
        is_first_rank=True, use_trace=False, sp_factor=SP, chunk_size=128, forward_chunks=1
    )
    runtime.hf_config = SimpleNamespace(hidden_size=16)
    runtime.media_embedding_reader = object()
    calls = []

    class Model:
        media_embedding_reader = None
        _media_splice = None

        def warm_media(self, refs, chunk, n):
            calls.append(len(refs))

    runtime.model = Model()
    runtime._warm_media()
    heights = [h for h, _ in warm_media_refs(SP, 128, 1, True)]
    assert len(calls) == len(heights) > 0
    # The media manifest's packed shape: four chunks a forward, so more heights, up to a table that holds a whole
    # SP rank's image rows plus the zero row.
    runtime.config = SimpleNamespace(
        is_first_rank=True, use_trace=False, sp_factor=SP, chunk_size=128, forward_chunks=4
    )
    calls.clear()
    runtime._warm_media()
    packed_heights = [h for h, _ in warm_media_refs(SP, 128, 4, True)]
    assert len(calls) == len(packed_heights) > len(heights)
    assert packed_heights[-1] >= 4 * CHUNK_LOCAL + 1
    runtime.config = SimpleNamespace(is_first_rank=True, use_trace=True, sp_factor=SP, chunk_size=128, forward_chunks=1)
    calls.clear()
    runtime._warm_media()
    assert calls == []


def test_kimi_adapters_take_media():
    from models.demos.common.prefill.adapter import get_adapter

    assert get_adapter("kimi_k3").supports_media
    assert get_adapter("kimi_k3_1").supports_media
    assert not get_adapter("kimi_k2_7").supports_media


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
    assert isinstance(reader, StubEmbeddingReader) and reader.hidden == 64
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
        sp_axis=1,
        tp_axis=0,
        use_trace=False,
        forward_chunks=2,
        media_max_refs=4,
    )


# --- The encoder service's stored value splices as-is ---


def test_the_encoder_stub_encode_decodes_to_its_bf16_rows():
    """The encoder's stub-embeddings encode (KimiK3Media.encode with stub_embeddings) writes format.Header("image")
    and bf16 rows, the layout the real encode writes; media_rows_of hands those exact rows to the splice. The real
    encode needs the encoder weights and is not run here."""
    from models.experimental.kimi_k3_moonvit_v2.service.media import K3Image, KimiK3Media

    hidden = 64
    media = object.__new__(KimiK3Media)  # skips the tokenizer load; encode reads only these
    media.hidden, media._stub, media._trace, media._model = hidden, False, None, None
    media.placeholder_token_ids = {"image": PLACEHOLDER}
    media.load(None, "", "image", {"stub_embeddings": True})
    item = K3Image(pixels=np.full((56, 84, 3), 7, np.uint8), grid_h=2, grid_w=3, width=84, height=56)
    slot = bytearray(media.stored_nbytes(item))
    media.encode([item], [memoryview(slot)])

    key = b"k" * 32
    reader = SimpleNamespace(fetch_batch=lambda reqs: [memoryview(bytes(slot))])
    rows = media_rows_of(reader, hidden, [MediaRef(0, 0, item.n_tokens, key)])(MediaRef(0, 0, item.n_tokens, key))
    assert rows.dtype == np.uint16 and rows.shape == (item.n_tokens, hidden)
    header = 16  # format.py: one kind byte, padded to 16 so the rows stay aligned
    expected = np.frombuffer(bytes(slot), np.uint16, offset=header).reshape(item.n_tokens, hidden)
    assert np.array_equal(rows, expected)
    as_bf16 = torch.from_numpy(rows.astype(np.int16)).view(torch.bfloat16)
    assert as_bf16.abs().max() > 0 and torch.isfinite(as_bf16.float()).all()


# --- The one-shot hook, balanced layouts, and the warm-up's zero rows ---


def _bare_transformer(**attrs):
    from models.demos.deepseek_v3_d_p.tt.kimi_k3.transformer import TtKimiK3Transformer

    model = object.__new__(TtKimiK3Transformer)
    model.media_refs_hook, model.is_balanced, model.is_first_rank = None, False, True
    model.media_embedding_reader, model._media_splice = None, None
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
    runtime.model = SimpleNamespace(media_refs_hook=None, traces_media=False)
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
    kimi = KimiMediaSplice(None, hidden=8, sp=SP, mesh_shape=(4, 4), sp_axis=1, tp_axis=0, reader=reader)
    kimi.buffers = SimpleNamespace(refill=lambda plan: None)
    kimi._s_local = CHUNK_LOCAL
    monkeypatch.setattr(media_splice_module, "splice_media", lambda emb, buffers: emb)
    emb = SimpleNamespace(shape=(1, 1, CHUNK_LOCAL, 8))
    assert kimi.apply(emb, [PrefillChunk(0, 0, SP * CHUNK_LOCAL)], [ref], rows_of=rows_of) is emb
    assert fetched == []
