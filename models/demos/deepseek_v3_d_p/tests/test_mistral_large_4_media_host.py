# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host checks for Mistral Large 4's image splice (tt/media_splice.py on TtPrefillTransformer, TtMediaPrefillRuntime,
the adapter's reader). No device, no encoder, no checkpoint.

    pytest models/demos/deepseek_v3_d_p/tests/test_mistral_large_4_media_host.py
"""

from __future__ import annotations

import importlib.util
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from models.demos.common.prefill.adapter import PrefillRunParams, get_adapter
from models.demos.common.prefill.media.fetch import fetch_media, image_rows
from models.demos.common.prefill.media.plan import plan_media_splice
from models.demos.common.prefill.media.stub_keys import stub_media_key
from models.demos.common.prefill.media.stub_reader import StubEmbeddingReader
from models.demos.common.prefill.prefill_chunk import MediaRef, PrefillChunk, validate_media_refs
from models.demos.deepseek_v3_d_p.reference.mistral_large_4_config import MistralLarge4Config
from models.demos.deepseek_v3_d_p.tests.mistral_large_4_media import (
    IMG,
    IMG_BREAK,
    IMG_END,
    MAX_IMAGE_TOKENS_A_SIDE,
    DictReader,
    emulate_splice,
    hf_reference,
    pixtral_image_tokens,
    pixtral_stored_rows,
    stored_value,
)
from models.demos.deepseek_v3_d_p.tt.runners.adapters.mistral_large_4 import (
    MAX_CHUNK_SIZE,
    STAGE_MESH_SHAPE,
    STAGE_SP_AXIS,
    MistralLarge4Adapter,
)
from models.experimental.kimi_k3_moonvit_v2.service import format as media_format

HIDDEN = MistralLarge4Config.EMB_SIZE
SP = STAGE_MESH_SHAPE[STAGE_SP_AXIS]  # 4
CHUNK = MAX_CHUNK_SIZE  # 2560, the manifest's chunk
CHUNK_LOCAL = CHUNK // SP  # 640
MANIFEST = Path(__file__).resolve().parents[1] / "tt" / "runners" / "manifests" / "mistral_large_4_4x4.json"


def _rows(ref, hidden=HIDDEN):
    return np.zeros((ref.num_tokens, hidden), np.uint16)


# --- The Pixtral image layout and what one ref per image must store ------------------------------------------------


def test_the_image_layout_is_pixtrals():
    """pixtral_image_tokens is transformers' PixtralProcessor.replace_image_token (the processor MistralLarge4 maps
    to), run on its own code with the checkpoint's patch and merge sizes."""
    processing = pytest.importorskip("transformers.models.pixtral.processing_pixtral")
    names = {IMG: "[IMG]", IMG_BREAK: "[IMG_BREAK]", IMG_END: "[IMG_END]"}
    proc = SimpleNamespace(
        patch_size=14,
        spatial_merge_size=2,
        image_token=names[IMG],
        image_break_token=names[IMG_BREAK],
        image_end_token=names[IMG_END],
    )
    for rows, cols in ((1, 1), (2, 3), (MAX_IMAGE_TOKENS_A_SIDE, MAX_IMAGE_TOKENS_A_SIDE)):
        text = processing.PixtralProcessor.replace_image_token(proc, {"image_sizes": [(rows * 28, cols * 28)]}, 0)
        assert text == "".join(names[t] for t in pixtral_image_tokens(rows, cols))
        assert len(pixtral_image_tokens(rows, cols)) == rows * (cols + 1)


def test_the_largest_image_spans_two_chunks():
    """A 1540-pixel image is 55 x 55 [IMG] tokens, 3080 positions with its breaks: more than one 2560-token chunk, so
    its rows always cross a chunk boundary and two chunks' refs name it."""
    span = len(pixtral_image_tokens(MAX_IMAGE_TOKENS_A_SIDE, MAX_IMAGE_TOKENS_A_SIDE))
    assert (MAX_IMAGE_TOKENS_A_SIDE, span) == (55, 3080) and span > CHUNK


def test_a_ref_over_the_whole_image_matches_the_models_img_only_scatter(expect_error):
    """The model scatters the projector rows over the [IMG] positions only. One ref over the image's whole span, its
    stored value holding [IMG_BREAK] / [IMG_END]'s token embeddings at their positions, gives the same embedding,
    bit for bit, through the by-position plan at the stage's SP and chunk size. A value with any other row there
    does not."""
    hidden, vocab = 64, 32
    g = torch.Generator().manual_seed(0)
    table = (torch.randn(vocab, hidden, generator=g) * 0.02).to(torch.bfloat16)
    chunks = [PrefillChunk(0, 0, CHUNK), PrefillChunk(0, CHUNK, 2 * CHUNK)]
    seq = torch.randint(IMG_END + 1, vocab, (2 * CHUNK,), generator=g)
    images = [(100, 4, 6), (2000, MAX_IMAGE_TOKENS_A_SIDE, MAX_IMAGE_TOKENS_A_SIDE)]
    refs, values, features = [], {}, []
    for i, (start, rows, cols) in enumerate(images):
        span = rows * (cols + 1)
        seq[start : start + span] = torch.tensor(pixtral_image_tokens(rows, cols))
        image = (torch.randn(rows * cols, hidden, generator=g) * 0.02).to(torch.bfloat16)
        features.append(image)
        key = bytes([i + 1]) * 32
        values[key] = stored_value(pixtral_stored_rows(image, rows, cols, table))
        refs += [
            MediaRef(k, start, start + span, key)
            for k, c in enumerate(chunks)
            if start < c.actual_end and start + span > c.actual_start
        ]
    validate_media_refs(refs, chunks)
    assert [r.chunk_index for r in refs] == [0, 0, 1]
    refs, rows_of, failed = fetch_media(DictReader(values), refs, image_rows(media_format, hidden))
    assert not failed
    want = hf_reference(table, seq, torch.cat(features))
    got = emulate_splice(table[seq.long()], refs, chunks, rows_of, SP, CHUNK_LOCAL)
    assert torch.equal(got.view(torch.int16), want.view(torch.int16))

    # Stored [IMG]-rows-only values (no break / end rows) do not fit the ref: the token count is refused up front.
    rows, cols = images[0][1:]
    short = {bytes([1]) * 32: stored_value(features[0])}
    with expect_error(ValueError, "stored value has 24 tokens, the ref names 28"):
        ref = MediaRef(0, 100, 100 + rows * (cols + 1), bytes([1]) * 32)
        fetch_media(DictReader(short), [ref], image_rows(media_format, hidden))


# --- The by-position plan at Mistral Large 4's stage shape --------------------------------------------------------


def test_plan_places_an_image_across_the_chunk_boundary_on_the_stage():
    """SP 4, 2560-token chunks, hidden 6144: the largest image from position 2000 fills chunk 0's tail and chunk 1's
    head; each SP rank gets exactly the image positions it holds, in consecutive slots."""
    chunks = [PrefillChunk(0, 0, CHUNK), PrefillChunk(0, CHUNK, 2 * CHUNK)]
    span = MAX_IMAGE_TOKENS_A_SIDE * (MAX_IMAGE_TOKENS_A_SIDE + 1)
    key = stub_media_key(span, 0)
    refs = [MediaRef(0, 2000, 2000 + span, key), MediaRef(1, 2000, 2000 + span, key)]
    validate_media_refs(refs, chunks)
    plan = plan_media_splice(refs, chunks, _rows, SP, CHUNK_LOCAL, by_position=True)
    assert tuple(plan.lookup.shape) == (SP, 2 * CHUNK_LOCAL)
    assert int(plan.is_img.sum()) == span
    per_rank = Counter()
    for rank, slot, rows in plan.runs:
        assert rows.shape[1] == HIDDEN
        per_rank[rank] += len(rows)
    assert sum(per_rank.values()) == span
    # Each rank's slots are 1..count, so its lookup's largest slot is its image-row count.
    for rank in range(SP):
        assert int(plan.lookup[rank].max()) == per_rank[rank]


def test_the_warm_up_load_is_the_tallest_table_one_rank_can_need():
    """TtMediaPrefillRuntime._warm_media's refs (one image per chunk over the first SP rank's positions) fill that
    rank's every position: the most table rows a forward of the stage can use."""
    from models.demos.deepseek_v3_d_p.tt.media_prefill_runtime import TtMediaPrefillRuntime

    runtime = object.__new__(TtMediaPrefillRuntime)
    runtime.media_embedding_reader = object()
    runtime.config = SimpleNamespace(
        is_first_rank=True, use_trace=False, sp_factor=SP, chunk_size=CHUNK, forward_chunks=1
    )
    calls = []
    runtime.model = SimpleNamespace(warm_media=lambda refs, chunk, n: calls.append((list(refs), chunk, n)))
    runtime._warm_media()
    ((refs, chunk, n),) = calls
    assert (refs, chunk, n) == ([MediaRef(0, 0, CHUNK_LOCAL, stub_media_key(CHUNK_LOCAL, 0))], CHUNK, 1)
    plan = plan_media_splice(refs, [PrefillChunk(0, 0, CHUNK)], _rows, SP, CHUNK_LOCAL, by_position=True)
    assert {rank for rank, _, _ in plan.runs} == {0}
    assert int(plan.lookup.max()) == CHUNK_LOCAL == int(plan.is_img.sum())

    # Traced, off the first rank, or without a reader: no eager warm.
    for cfg, reader in (
        (SimpleNamespace(is_first_rank=True, use_trace=True, sp_factor=SP, chunk_size=CHUNK, forward_chunks=1), 1),
        (SimpleNamespace(is_first_rank=False, use_trace=False, sp_factor=SP, chunk_size=CHUNK, forward_chunks=1), 1),
        (SimpleNamespace(is_first_rank=True, use_trace=False, sp_factor=SP, chunk_size=CHUNK, forward_chunks=1), None),
    ):
        runtime.config, runtime.media_embedding_reader = cfg, reader
        calls.clear()
        runtime._warm_media()
        assert calls == []


# --- The adapter: media on, traced media off, the reader ------------------------------------------------------------


def test_mistral_large_4_takes_media_eagerly_only():
    adapter = get_adapter("mistral_large_4")
    assert adapter.supports_media
    assert not getattr(adapter, "supports_traced_media", False)
    # The other MLA models keep the plain runtime and refuse media.
    for name in ("glm_5_3", "deepseek_v3_d_p", "mistral_small_4"):
        assert not get_adapter(name).supports_media, name


def _runner_gate(name):
    """The module-level assert in prefill_runner.py whose test names ``name``, compiled on its own (the runner itself
    needs a device to import)."""
    import ast

    path = Path(importlib.util.find_spec("models.demos.common.prefill.runners.prefill_runner").origin)
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assert) and name in ast.unparse(node.test):
            return compile(ast.Expression(node.test), str(path), "eval")
    raise AssertionError(f"no prefill_runner.py import assert names {name}")


@pytest.mark.parametrize(
    "media, trace, passes",
    [(0, True, True), (4, False, True), (4, True, False)],
)
def test_runner_takes_media_eagerly_and_refuses_it_traced(media, trace, passes):
    """The runner's import gates, for this model at its one chunk a forward: media refs pass, media with trace is
    refused (supports_traced_media is off, and traced media needs packed forwards)."""
    env = {
        "MEDIA_MAX_REFS": media,
        "USE_TRACE": trace,
        "FORWARD_CHUNKS": 1,
        "ADAPTER": get_adapter("mistral_large_4"),
        "os": SimpleNamespace(environ={"PREFILL_LAYER_ACK_D2H": "1"}),
    }
    assert eval(_runner_gate("ADAPTER.supports_media"), env)
    assert bool(eval(_runner_gate("supports_traced_media"), env)) is passes


def test_the_traced_manifest_refuses_media():
    """KV sharing keeps this model at one chunk a forward (TtPrefillTransformer refuses forward_chunks > 1), so its
    media is spliced per chunk through prefill_chunk. The manifest runs traced, so media needs PREFILL_USE_TRACE=0 on
    top of PREFILL_MEDIA_MAX_REFS: the runner refuses the two together for this model."""
    env = json.loads(MANIFEST.read_text())["env"]
    budget = int(env.get("PREFILL_FORWARD_TOKENS_BUDGET", env["PREFILL_CHUNK_SIZE"]))
    assert budget == int(env["PREFILL_CHUNK_SIZE"]) == CHUNK
    assert not MistralLarge4Adapter.supports_packed_forward
    assert env["PREFILL_USE_TRACE"] == "1"
    gate = {
        "MEDIA_MAX_REFS": 4,
        "USE_TRACE": True,
        "FORWARD_CHUNKS": 1,
        "ADAPTER": get_adapter(env["PREFILL_MODEL"]),
        "os": SimpleNamespace(environ={"PREFILL_LAYER_ACK_D2H": env.get("PREFILL_LAYER_ACK_D2H", "0")}),
    }
    assert not eval(_runner_gate("supports_traced_media"), gate)


def _params(**overrides):
    return SimpleNamespace(**{"is_first_rank": True, "media_max_refs": 4, **overrides})


@pytest.mark.parametrize("params", [_params(media_max_refs=0), _params(is_first_rank=False)])
def test_adapter_opens_no_reader_without_media_or_off_the_first_rank(monkeypatch, params):
    monkeypatch.setenv("PREFILL_MEDIA_STORE_MASTER", "master:50051")  # never read: no reader is opened
    assert MistralLarge4Adapter._open_media_reader(SimpleNamespace(hidden_size=HIDDEN), params) is None


def test_adapter_opens_the_mooncake_reader_when_the_store_master_is_set(monkeypatch):
    import sys
    import types

    from models.common.multimedia_store.config import MediaEmbeddingStoreConfig

    store_config = object()
    monkeypatch.setattr(MediaEmbeddingStoreConfig, "from_env", classmethod(lambda cls: store_config))
    opened = []
    fake = types.ModuleType("models.common.multimedia_store.mooncake_store")
    fake.MooncakeEmbeddingReader = SimpleNamespace(open=lambda cfg: opened.append(cfg) or "mooncake-reader")
    monkeypatch.setitem(sys.modules, "models.common.multimedia_store.mooncake_store", fake)
    monkeypatch.setenv("PREFILL_MEDIA_STUB_EMBEDDINGS", "1")  # the store wins over the stub
    reader = MistralLarge4Adapter._open_media_reader(SimpleNamespace(hidden_size=HIDDEN), _params())
    assert reader == "mooncake-reader" and opened == [store_config]


def test_adapter_falls_back_to_the_stub_reader_then_refuses(monkeypatch, expect_error):
    from models.demos.deepseek_v3_d_p.reference.mistral_large_4_config import mistral_large_4_hf_config

    monkeypatch.delenv("PREFILL_MEDIA_STORE_MASTER", raising=False)
    monkeypatch.setenv("PREFILL_MEDIA_STUB_EMBEDDINGS", "1")
    reader = MistralLarge4Adapter._open_media_reader(mistral_large_4_hf_config(), _params())
    assert isinstance(reader, StubEmbeddingReader) and reader.hidden == HIDDEN == 6144
    key = stub_media_key(3, 0)
    refs, rows_of, _ = fetch_media(reader, [MediaRef(0, 0, 3, key)], image_rows(media_format, HIDDEN))
    assert rows_of(refs[0]).shape == (3, HIDDEN)
    monkeypatch.delenv("PREFILL_MEDIA_STUB_EMBEDDINGS")
    with expect_error(ValueError, "PREFILL_MEDIA_STORE_MASTER"):
        MistralLarge4Adapter._open_media_reader(SimpleNamespace(hidden_size=HIDDEN), _params())


def test_new_runtime_hands_over_the_reader_and_closes_it_if_the_build_fails(monkeypatch, expect_error):
    from models.demos.deepseek_v3_d_p.tt import media_prefill_runtime

    reader = Mock()
    monkeypatch.setattr(MistralLarge4Adapter, "_open_media_reader", staticmethod(lambda hf_config, params: reader))
    built = Mock()
    monkeypatch.setattr(media_prefill_runtime, "TtMediaPrefillRuntime", built)
    adapter = MistralLarge4Adapter()
    params = PrefillRunParams(
        mesh_shape=STAGE_MESH_SHAPE,
        num_layers=35,
        first_layer_idx=0,
        is_first_rank=True,
        is_last_rank=False,
        max_seq_len=CHUNK,
        chunk_size=CHUNK,
        num_users=1,
        capacity_factor=2,
        num_links=1,
        gate_mode_name="GPT_DEVICE",
        kv_only_last_layer=False,
        weight_cache_path=None,
        sp_axis=0,
        tp_axis=1,
        media_max_refs=4,
    )
    adapter._new_runtime(mesh_device=None, hf_config=None, params=params, runtime_config="cfg")
    assert built.call_args.kwargs["media_embedding_reader"] is reader
    assert built.call_args.kwargs["config"] == "cfg"
    reader.close.assert_not_called()

    built.side_effect = RuntimeError("weights")
    with expect_error(RuntimeError, "weights"):
        adapter._new_runtime(mesh_device=None, hf_config=None, params=params, runtime_config="cfg")
    reader.close.assert_called_once()


# --- The runtime: refs popped into the model's hook, refused where they cannot splice, the reader closed -----------


def _runtime(**config):
    from models.demos.deepseek_v3_d_p.tt.media_prefill_runtime import TtMediaPrefillRuntime

    runtime = object.__new__(TtMediaPrefillRuntime)
    runtime.model = SimpleNamespace(media_refs_hook=None, chunk_failure_sink=None)
    runtime.media_embedding_reader = object()
    runtime.config = SimpleNamespace(**{"is_first_rank": True, "use_trace": False, **config})
    return runtime


def test_runtime_pops_media_refs_into_the_hook_and_refuses_them_where_they_cannot_splice(monkeypatch, expect_error):
    from models.demos.deepseek_v3_d_p.tt.tt_prefill_runtime import TtPrefillRuntime

    ref = MediaRef(0, 0, 4, stub_media_key(4, 0))
    runtime = _runtime(is_first_rank=False)
    with expect_error(ValueError, "non-first rank"):
        runtime._arm_media((ref,))
    runtime = _runtime(use_trace=True)
    with expect_error(ValueError, "eagerly only"):
        runtime._arm_media((ref,))
    runtime = _runtime()
    runtime.media_embedding_reader = None
    with expect_error(ValueError, "media_embedding_reader"):
        runtime._arm_media((ref,))
    assert runtime._arm_media(()) is False

    seen = {}

    def shared(self, *args, **kwargs):
        assert "media_refs" not in kwargs
        seen["hook"] = self.model.media_refs_hook
        return "ok"

    monkeypatch.setattr(TtPrefillRuntime, "prefill_chunk", shared)
    monkeypatch.setattr(TtPrefillRuntime, "prefill_forward", shared)
    runtime = _runtime()
    assert runtime.prefill_chunk(object(), object(), 0, 0, 32, media_refs=(ref,)) == "ok"
    assert seen["hook"] == (ref,) and runtime.model.media_refs_hook is None
    assert runtime.prefill_forward(object(), object(), [PrefillChunk(0, 0, 32)], media_refs=(ref,)) == "ok"
    assert seen["hook"] == (ref,) and runtime.model.media_refs_hook is None
    assert runtime.prefill_chunk(object(), object(), 0, 0, 32) == "ok"
    assert seen["hook"] is None

    def failing(self, *args, **kwargs):
        raise RuntimeError("device")

    monkeypatch.setattr(TtPrefillRuntime, "prefill_chunk", failing)
    with expect_error(RuntimeError, "device"):
        runtime.prefill_chunk(object(), object(), 0, 0, 32, media_refs=(ref,))
    assert runtime.model.media_refs_hook is None


def test_release_trace_closes_the_reader_once_and_logs_a_failed_close(monkeypatch):
    from models.demos.deepseek_v3_d_p.tt.tt_prefill_runtime import TtPrefillRuntime

    monkeypatch.setattr(TtPrefillRuntime, "release_trace", lambda self: None)
    runtime = _runtime()
    runtime.media_embedding_reader = reader = Mock()
    runtime.release_trace()
    runtime.release_trace()
    reader.close.assert_called_once()
    assert runtime.media_embedding_reader is None

    runtime.media_embedding_reader = reader = Mock()
    reader.close.side_effect = RuntimeError("close")
    runtime.release_trace()  # logged, not raised
    assert runtime.media_embedding_reader is None


def test_the_completion_sink_also_takes_chunk_failures(monkeypatch):
    from models.demos.deepseek_v3_d_p.tt.tt_prefill_runtime import TtPrefillRuntime

    monkeypatch.setattr(TtPrefillRuntime, "set_layer_completion_sink", lambda self, sink: None)
    runtime = _runtime()
    sink, d2h_sink = Mock(), Mock()
    runtime.set_layer_completion_sink(sink)
    assert runtime.model.chunk_failure_sink is sink
    runtime.set_chunk_failure_sink(d2h_sink)
    assert runtime.model.chunk_failure_sink is d2h_sink


# --- The transformer: refs refused before any device work; no refs, no change ---------------------------------------


def _bare_transformer(**attrs):
    from models.demos.deepseek_v3_d_p.tt.tt_prefill_transformer import TtPrefillTransformer

    model = object.__new__(TtPrefillTransformer)
    model.is_first_rank, model.is_balanced = True, False
    model._init_media_splicing()
    for name, value in attrs.items():
        setattr(model, name, value)
    return model


def test_a_transformer_without_media_takes_no_refs_and_changes_nothing():
    """A model built without __init__ (as GLM's host tests build them) still reads the class defaults: no hook, no
    reader, nothing to splice."""
    from models.demos.deepseek_v3_d_p.tt.tt_prefill_transformer import TtPrefillTransformer

    model = object.__new__(TtPrefillTransformer)
    assert model._take_media_hook(()) == ()
    assert model.media_embedding_reader is None and model._media_splice is None
    assert model._splice_media("hidden", ["chunk"], ()) == "hidden"


@pytest.mark.parametrize(
    "attrs, kwargs, message",
    [
        ({"is_first_rank": False}, {}, "first rank only"),
        ({"is_balanced": True}, {}, "is_balanced=True"),
        ({}, {"metadata": object()}, "traced forward takes no media refs"),
        ({}, {"input_is_embedded": True}, "input_is_embedded"),
        ({}, {"actual_start": None, "actual_end": None}, "host bounds"),
    ],
)
def test_forward_refuses_media_it_cannot_splice_before_any_device_work(attrs, kwargs, message, expect_error):
    """forward() checks the refs before it embeds: the bare model has no embedding or layers, so reaching device work
    would fail differently. The hook is cleared either way."""
    ref = MediaRef(0, 0, 4, stub_media_key(4, 0))
    model = _bare_transformer(**attrs)
    model.media_refs_hook = (ref,)
    call = {"actual_start": 0, "actual_end": 32, **kwargs}
    with expect_error(ValueError, message):
        model.forward(None, None, actual_isl=32, **call)
    assert model.media_refs_hook is None


def test_forward_packed_refuses_traced_media(expect_error):
    ref = MediaRef(0, 0, 4, stub_media_key(4, 0))
    model = _bare_transformer(is_chunked=True)
    model.media_refs_hook = (ref,)
    with expect_error(ValueError, "traced forward takes no media refs"):
        model.forward_packed(None, None, None, metadata=[object()])
    assert model.media_refs_hook is None


def test_the_splice_reads_the_reader_and_reports_a_bad_chunk(monkeypatch):
    """_splice_media on TtPrefillTransformer: one bad key fails its chunk alone through the sink, after the other
    chunk's rows are refilled; the splice is built at the embedding's width."""
    from models.demos.deepseek_v3_d_p.tt import media_splice as media_splice_module

    plans = []
    monkeypatch.setattr(
        media_splice_module.KimiMediaSplice,
        "apply",
        lambda self, emb, chunks, refs, rows_of=None: plans.append((self.hidden, list(refs))) or "spliced",
    )
    sink = Mock()
    sink.chunk_failed.side_effect = lambda *chunk: plans.append("chunk_failed")
    hidden = 8
    reader = StubEmbeddingReader(media_format, hidden)
    model = _bare_transformer(
        mesh_device=SimpleNamespace(shape=(SP, 4)),
        sp_axis=0,
        tp_axis=1,
        embed=SimpleNamespace(emb_dim=hidden),
        media_embedding_reader=reader,
        chunk_failure_sink=sink,
    )
    chunks = [PrefillChunk(5, 0, 128), PrefillChunk(7, 32, 150)]
    good = MediaRef(0, 8, 16, stub_media_key(8, 0))
    bad = MediaRef(1, 40, 44, b"m" * 32)
    assert model._splice_media("emb", chunks, [good, bad]) == "spliced"
    assert plans == [(hidden, [good]), "chunk_failed"]
    sink.chunk_failed.assert_called_once_with(7, 32, 150)
    assert model.media_failures == Counter({"Missing": 1})


def test_the_device_test_setup_matches_the_models_scatter():
    """test_mistral_large_4_media_splice.py's cases, built and spliced on host: the Pixtral-layout case equals the
    model's [IMG]-only scatter, the stub case writes the stub's rows over every position its refs cover."""
    from models.demos.deepseek_v3_d_p.tests import test_mistral_large_4_media_splice as device_test

    for mesh in ((1, 1), (4, 4)):
        for pixtral in (False, True):
            s = device_test.host_setup(mesh, pixtral)
            refs, rows_of, failed = fetch_media(s.reader, s.refs, image_rows(media_format, device_test.HIDDEN))
            assert not failed
            natural = s.table[s.seq.long()]
            got = emulate_splice(natural, refs, s.chunks, rows_of, s.sp, s.chunk_local)
            assert torch.equal(got.view(torch.int16), s.want.view(torch.int16)), (mesh, pixtral)
            # The ids the device would read, chip-major, are the image tokens wherever a ref covers them.
            covered = torch.zeros_like(s.seq, dtype=torch.bool)
            for ref in s.refs:
                covered[ref.start_pos : ref.end_pos] = True
            image_ids = torch.tensor([IMG, IMG_BREAK, IMG_END])
            assert bool(torch.isin(s.seq[covered], image_ids).all())
            assert not bool(torch.isin(s.seq[~covered], image_ids).any())
