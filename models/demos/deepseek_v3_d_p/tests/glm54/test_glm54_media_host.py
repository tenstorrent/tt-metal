# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.4 media, host only: which adapter takes media, the reader it opens, the runtime's and the transformer's
refusals, the traced splice's staging, and a chunk whose rows cannot be served failing alone. No device."""

from __future__ import annotations

import importlib.util
import json
import runpy
import sys
import types
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from models.demos.common.prefill.media.stub_keys import stub_media_key
from models.demos.common.prefill.media.stub_reader import StubEmbeddingReader
from models.demos.common.prefill.prefill_chunk import MediaRef, PrefillChunk, metadata_size_bytes
from models.demos.deepseek_v3_d_p.tt.glm54 import runtime as glm54_runtime
from models.demos.deepseek_v3_d_p.tt.glm54 import transformer as glm54_transformer
from models.demos.deepseek_v3_d_p.tt.glm54.mrope import MediaGrid, MediaPositions
from models.demos.deepseek_v3_d_p.tt.glm54.runtime import TtGlm54Runtime
from models.demos.deepseek_v3_d_p.tt.glm54.transformer import TtGlm54Transformer
from models.demos.deepseek_v3_d_p.tt.runners.adapters import glm_5_4
from models.demos.deepseek_v3_d_p.tt.runners.adapters.glm_5_3 import GLM53Adapter
from models.demos.deepseek_v3_d_p.tt.runners.adapters.glm_5_4 import GLM54Adapter
from models.demos.deepseek_v3_d_p.tt.tt_prefill_runtime import TtPrefillRuntime
from models.demos.deepseek_v3_d_p.tt.tt_prefill_transformer import TtPrefillTransformer
from models.demos.glm53_flash.multimodal import format as media_format

REF = MediaRef(0, 4, 6, stub_media_key(2, 0))


def _params(**overrides):
    return SimpleNamespace(**{"is_first_rank": True, "media_max_refs": 4, **overrides})


def test_only_glm54_takes_media():
    assert GLM54Adapter.supports_media
    assert not GLM53Adapter.supports_media


def _runner_globals(monkeypatch, tmp_path, **env):
    from models.demos.common.prefill import adapter as prefill_adapter

    for key in ("PREFILL_MANIFEST", "GLM54_HF_MODEL", "PREFILL_HF_MODEL"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(prefill_adapter, "_ADAPTER_INSTANCES", {})
    monkeypatch.setattr(prefill_adapter, "_ADAPTERS_OF_CONFIG", {})
    env = {
        "PREFILL_TTNN_CACHE": "",
        "TT_METAL_FABRIC_DISABLE_INTERMESH_VC": "1",
        "PREFILL_MODEL": "glm_5_4",
        "GLM53_HF_MODEL": str(tmp_path),
        "PREFILL_MTP_LEVELS": "1",
        "PREFILL_MEDIA_MAX_REFS": "4",
        **env,
    }
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    return runpy.run_path(importlib.util.find_spec("models.demos.common.prefill.runners.prefill_runner").origin)


@pytest.mark.parametrize("mtp_levels", [0, 1])
def test_runner_starts_glm54_with_media(monkeypatch, tmp_path, mtp_levels):
    runner = _runner_globals(monkeypatch, tmp_path, PREFILL_MTP_LEVELS=str(mtp_levels))
    assert (runner["MTP_LEVELS"], runner["MEDIA_MAX_REFS"]) == (mtp_levels, 4)
    assert runner["ROPE_OFFSET"] and runner["H2D_METADATA_SIZE_BYTES"] == metadata_size_bytes(1, 4, rope_offset=True)
    assert runner["ADAPTER"]._release_path is None


def test_runner_starts_glm54_from_its_media_manifest(monkeypatch, tmp_path):
    """The media manifest is the production one plus media refs, and passes the runner's import-time checks."""
    manifests = Path(__file__).resolve().parents[2] / "tt" / "runners" / "manifests"
    base, media = (
        json.loads((manifests / f"{name}.json").read_text())["env"]
        for name in ("glm54_mtp_kv_share", "glm54_mtp_kv_share_media")
    )
    max_refs = media.pop("PREFILL_MEDIA_MAX_REFS")
    assert media == base
    runner = _runner_globals(monkeypatch, tmp_path, **media, PREFILL_MEDIA_MAX_REFS=max_refs)
    assert (runner["MEDIA_MAX_REFS"], runner["ROPE_OFFSET"], runner["USE_TRACE"]) == (int(max_refs), True, True)


@pytest.mark.parametrize("params", [_params(media_max_refs=0), _params(is_first_rank=False)])
def test_no_reader_without_media_or_off_the_first_rank(monkeypatch, params):
    monkeypatch.setenv("PREFILL_MEDIA_STORE_MASTER", "master:50051")  # never read: no reader is opened
    assert glm_5_4._open_media_reader(SimpleNamespace(hidden_size=64), params) is None


def test_reader_is_mooncake_then_the_stub_then_refused(monkeypatch, expect_error):
    from models.common.multimedia_store.config import MediaEmbeddingStoreConfig

    fake = types.ModuleType("models.common.multimedia_store.mooncake_store")
    fake.MooncakeEmbeddingReader = SimpleNamespace(open=lambda cfg: ("mooncake", cfg))
    monkeypatch.setitem(sys.modules, fake.__name__, fake)
    monkeypatch.setattr(MediaEmbeddingStoreConfig, "from_env", classmethod(lambda cls: "store-config"))
    assert glm_5_4._open_media_reader(SimpleNamespace(hidden_size=64), _params()) == ("mooncake", "store-config")

    monkeypatch.setattr(MediaEmbeddingStoreConfig, "from_env", classmethod(lambda cls: None))
    monkeypatch.setenv("PREFILL_MEDIA_STUB_EMBEDDINGS", "1")
    reader = glm_5_4._open_media_reader(SimpleNamespace(hidden_size=64), _params())
    assert isinstance(reader, StubEmbeddingReader) and reader.hidden == 64 and reader.media_format is media_format

    monkeypatch.delenv("PREFILL_MEDIA_STUB_EMBEDDINGS")
    with expect_error(ValueError, "PREFILL_MEDIA_STORE_MASTER"):
        glm_5_4._open_media_reader(SimpleNamespace(hidden_size=64), _params())


def test_new_runtime_takes_the_reader_and_closes_it_if_the_build_fails(monkeypatch, tmp_path, expect_error):
    for key in ("GLM54_HF_MODEL", "PREFILL_HF_MODEL", "GLM53_HF_MODEL"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("GLM54_HF_MODEL", str(tmp_path))
    reader, built = Mock(), Mock()
    monkeypatch.setattr(glm_5_4, "_open_media_reader", lambda hf_config, params: reader)
    monkeypatch.setattr(glm54_runtime, "TtGlm54Runtime", built)
    monkeypatch.setattr(glm54_runtime.TtGlm54RuntimeConfig, "extend", classmethod(lambda cls, base, **kw: base))
    monkeypatch.setattr(GLM54Adapter, "loop_gate_weights", lambda self, hf_config: [])
    params = _params(loop_passes=None)
    kw = dict(mesh_device=None, hf_config=None, params=params, runtime_config=None)
    GLM54Adapter()._new_runtime(**kw)
    assert built.call_args.kwargs["media_embedding_reader"] is reader
    reader.close.assert_not_called()

    built.side_effect = RuntimeError("weights")
    with expect_error(RuntimeError, "weights"):
        GLM54Adapter()._new_runtime(**kw)
    reader.close.assert_called_once()


def _runtime(reader=True, **config):
    runtime = object.__new__(TtGlm54Runtime)
    runtime.config = SimpleNamespace(
        **{"is_first_rank": True, "use_trace": False, "mtp_levels": 0, "chunk_size": 64, "sp_factor": 2, **config}
    )
    runtime.media_embedding_reader = Mock() if reader else None
    runtime._media_tables = None
    runtime.model = Mock(
        receives_loop_handoff=False, sends_loop_handoff=False, media_refs_hook=None, traces_media=False
    )
    runtime.model.fetch_images.side_effect = lambda chunks, refs: (refs, "rows_of", ())
    return runtime


@pytest.mark.parametrize(
    "config, match",
    [
        ({"is_first_rank": False}, "first rank only"),
        ({"reader": False}, "media_embedding_reader"),
        ({"use_trace": True}, "splice compiled into the trace"),
    ],
)
def test_runtime_refuses_media_refs_it_cannot_splice(expect_error, config, match):
    runtime = _runtime(**config)
    with expect_error(ValueError, match):
        runtime.prefill_chunk(None, None, 0, 0, 32, media_refs=[REF])
    runtime.model.fetch_images.assert_not_called()


@pytest.mark.parametrize(
    "config, warms",
    [
        ({"reader": False}, False),
        ({"is_first_rank": False}, False),
        ({"use_trace": True}, False),
        ({"mtp_levels": 1}, True),
        ({}, True),
    ],
)
def test_runtime_warms_the_splice_only_where_it_splices(config, warms):
    runtime = _runtime(**config)
    runtime._warm_media()
    if warms:  # one image over a whole SP rank's 32 positions
        runtime.model.warm_media.assert_called_once_with([MediaRef(0, 0, 32, stub_media_key(32, 0))], 64)
    else:
        runtime.model.warm_media.assert_not_called()


def test_runtime_sends_chunk_failures_to_either_sink(monkeypatch):
    layer_sinks = []
    monkeypatch.setattr(TtPrefillRuntime, "set_layer_completion_sink", lambda self, sink: layer_sinks.append(sink))
    runtime = _runtime()
    runtime.set_layer_completion_sink("host acks")
    assert runtime.model.chunk_failure_sink == "host acks" and layer_sinks == ["host acks"]
    runtime.set_chunk_failure_sink("d2h acks")
    assert runtime.model.chunk_failure_sink == "d2h acks"


@pytest.mark.parametrize("failing", ["none", "close", "release_media"])
def test_release_trace_closes_the_reader_once(monkeypatch, expect_error, failing):
    released = []
    monkeypatch.setattr(TtPrefillRuntime, "release_trace", lambda self: released.append(self))
    runtime = _runtime()
    reader = runtime.media_embedding_reader
    if failing == "close":
        reader.close.side_effect = OSError("store")  # logged, not raised
    if failing == "release_media":
        runtime.model.release_media.side_effect = RuntimeError("device")
        with expect_error(RuntimeError, "device"):
            runtime.release_trace()
        runtime.model.release_media.side_effect = None
    else:
        runtime.release_trace()
    runtime.release_trace()
    reader.close.assert_called_once()
    assert runtime.media_embedding_reader is None and runtime.model.media_embedding_reader is None
    assert released == [runtime, runtime]


def test_build_runtime_gives_the_runtime_media_max_refs(monkeypatch):
    from models.demos.common.prefill.adapter import PrefillRunParams
    from models.demos.deepseek_v3_d_p.tt import tt_ccl

    configs = []
    monkeypatch.setattr(tt_ccl, "per_axis_topology", lambda *args, **kwargs: (None, None))
    monkeypatch.setattr(GLM54Adapter, "_new_runtime", lambda self, **kw: configs.append(kw["runtime_config"]))
    params = PrefillRunParams(
        mesh_shape=(2, 4),
        num_layers=1,
        first_layer_idx=0,
        is_first_rank=True,
        is_last_rank=False,
        max_seq_len=4096,
        chunk_size=1024,
        num_users=1,
        capacity_factor=8,
        num_links=1,
        gate_mode_name="DEVICE_FP32",
        kv_only_last_layer=False,
        weight_cache_path=None,
        sp_axis=0,
        tp_axis=1,
        use_trace=True,
        media_max_refs=4,
    )
    GLM54Adapter().build_runtime(mesh_device=None, hf_config=None, params=params)
    assert configs[0].media_max_refs == 4


@pytest.mark.parametrize(
    "config, traces",
    [
        ({"use_trace": True}, True),
        ({}, False),
        ({"use_trace": True, "reader": False}, False),
        ({"use_trace": True, "is_first_rank": False}, False),
    ],
)
def test_runtime_allocates_the_traced_splice_before_the_capture(monkeypatch, config, traces):
    calls = []
    monkeypatch.setattr(TtPrefillRuntime, "compile", lambda self, kv_caches: calls.append("compile"))
    runtime = _runtime(**config)
    runtime._build_loop_handoff = Mock()
    runtime.model.enable_traced_media.side_effect = lambda s_total: calls.append(s_total)
    runtime.compile(None)
    assert calls == ([64, "compile"] if traces else ["compile"])


def test_traced_chunks_stage_their_refs_before_the_replay(monkeypatch):
    replays = []
    monkeypatch.setattr(TtPrefillRuntime, "prefill_chunk", lambda self, *a, **kw: replays.append(len(staged)))
    runtime = _runtime(use_trace=True)
    runtime.model.traces_media = True
    staged = runtime.model.stage_media.call_args_list
    ref = MediaRef(0, 40, 42, stub_media_key(2, 0))
    runtime.prefill_chunk(None, None, 3, 32, 64, media_refs=[ref])
    runtime.prefill_chunk(None, None, 3, 64, 96)
    assert [c.args for c in staged] == [
        ([PrefillChunk(3, 32, 64)], [ref], "rows_of"),
        ([PrefillChunk(3, 64, 96)], (), None),
    ]
    assert replays == [1, 2] and runtime.model.media_refs_hook is None


def test_a_traced_rank_without_media_stages_nothing(monkeypatch):
    monkeypatch.setattr(TtPrefillRuntime, "prefill_chunk", lambda self, *a, **kw: None)
    runtime = _runtime(use_trace=True, is_first_rank=False)
    runtime.prefill_chunk(None, None, 3, 64, 96)
    runtime.model.stage_media.assert_not_called()


@pytest.mark.parametrize("use_trace", [False, True])
def test_media_refs_need_the_host_bounds(expect_error, use_trace):
    runtime = _runtime(use_trace=use_trace)
    runtime.model.traces_media = use_trace
    with expect_error(ValueError, "host slot and bounds"):
        runtime.prefill_chunk(None, None, None, None, None, media_refs=[REF])
    runtime.model.fetch_images.assert_not_called()


@pytest.mark.parametrize("mtp_levels", [0, 1])
def test_runtime_arms_the_refs_for_one_forward(monkeypatch, expect_error, mtp_levels):
    runtime = _runtime(mtp_levels=mtp_levels)
    seen = []

    def forward(self, *args, **kwargs):
        seen.append(self.model.media_refs_hook)
        raise RuntimeError("device")

    monkeypatch.setattr(TtPrefillRuntime, "prefill_chunk", forward)
    with expect_error(RuntimeError, "device"):
        runtime.prefill_chunk(None, None, 0, 0, 32, media_refs=[REF])
    assert seen == [((REF,), "rows_of")] and runtime.model.media_refs_hook is None


@pytest.mark.parametrize("first", [True, False])
def test_rope_offset_and_grids_give_the_chunk_positions(monkeypatch, expect_error, first):
    monkeypatch.setattr(TtPrefillRuntime, "prefill_chunk", lambda self, *a, **kw: None)
    runtime = _runtime(is_first_rank=first)
    grid = (40, 4, 8)  # tokens [40, 72): across the chunks [32, 64) and [64, 96)
    runtime.model.fetch_images.side_effect = lambda chunks, refs: (refs, "rows_of", (grid,))
    staged = []
    runtime._stage_media_positions = lambda *args: staged.append(args)
    kwargs = {"media_refs": [REF]} if first else {"media_grids": (grid,)}
    for start in (32, 64):
        runtime.prefill_chunk(None, None, 3, start, start + 32, rope_offset=-6, **kwargs)
        assert staged[-1] == (3, start, start + 32, MediaPositions(-6, (MediaGrid(*grid),)))
        assert runtime.media_grids == (grid,)
    runtime.model.fetch_images.side_effect = lambda chunks, refs: ([], None, ())  # every fetch failed
    runtime.prefill_chunk(None, None, 3, 96, 128, rope_offset=0, **({"media_refs": [REF]} if first else {}))
    assert len(staged) == 2 and runtime.media_grids == ()
    runtime.media_grids = (grid,)
    runtime.model.fetch_images.side_effect = ValueError("store")
    with expect_error(ValueError, "store") if first else nullcontext():  # no stale grids, whatever happens after
        runtime.prefill_chunk(None, None, 3, 128, 160, **({"media_refs": [REF]} if first else {}))
    assert runtime.media_grids == ()


def _transformer(**attrs):
    model = object.__new__(TtGlm54Transformer)
    model.__dict__.update(
        {
            "is_first_rank": True,
            "is_balanced": False,
            "traces_media": False,
            "media_refs_hook": ((REF,), "rows_of"),
            **attrs,
        }
    )
    return model


@pytest.mark.parametrize(
    "attrs, match", [({"is_first_rank": False}, "first rank only"), ({"is_balanced": True}, "block-cyclic")]
)
def test_transformer_refuses_media_refs_before_any_device_work(expect_error, attrs, match):
    model = _transformer(**attrs)
    with expect_error(ValueError, match):
        model.forward(None, None, actual_start=0, actual_end=32)
    assert model.media_refs_hook is None


def test_transformer_splices_the_mtp_trunk_it_is_given(monkeypatch):
    layers, spliced = {}, []
    monkeypatch.setattr(TtPrefillTransformer, "forward", lambda self, h, **kwargs: layers.update(h=h, **kwargs))
    model = _transformer(embed=Mock())
    model._splice_media = lambda emb, chunks, refs, rows_of: spliced.append((emb, chunks, refs, rows_of)) or "spliced"
    model.forward("trunk", actual_start=0, actual_end=32, input_is_embedded=True)
    model.embed.assert_not_called()
    assert spliced == [("trunk", [PrefillChunk(0, 0, 32)], (REF,), "rows_of")]
    assert layers["h"] == "spliced" and layers["input_is_embedded"]


@pytest.mark.parametrize("input_is_embedded", [False, True], ids=["tokens", "mtp_trunk"])
def test_a_traced_forward_splices_the_staged_rows(monkeypatch, input_is_embedded):
    layers, spliced = {}, []
    monkeypatch.setattr(TtPrefillTransformer, "forward", lambda self, h, **kwargs: layers.update(h=h, **kwargs))
    monkeypatch.setattr(glm54_transformer.ttnn, "unsqueeze_to_4D", lambda t: t)
    monkeypatch.setattr(glm54_transformer, "splice_media", lambda emb, b: spliced.append((emb, b)) or "spliced")
    model = _transformer(traces_media=True, media_refs_hook=None, embed=Mock(return_value="embedded"))
    model._media_buffers = "buffers"
    model.forward("trunk" if input_is_embedded else "ids", input_is_embedded=input_is_embedded)
    assert spliced == [("trunk" if input_is_embedded else "embedded", "buffers")]
    assert layers["h"] == "spliced" and layers["input_is_embedded"]


def test_traced_media_lives_from_enable_to_release():
    buffers = Mock()
    model = _transformer(mesh_device=SimpleNamespace(shape=(2, 4)), sp_axis=0, _media_buffers=None)
    model._new_media_buffers = lambda s_total: buffers
    model.enable_traced_media(128)
    assert model.traces_media and model._media_rows == 64 and model._media_buffers is buffers
    model.release_media()
    buffers.release.assert_called_once()
    assert not model.traces_media and model._media_buffers is None


def test_staging_a_chunk_without_rows_clears_the_last_ones():
    buffers = Mock()
    model = _transformer(_media_buffers=buffers)
    assert not model.stage_media([PrefillChunk(0, 0, 32)], (), None)
    buffers.clear.assert_called_once()
    buffers.refill.assert_not_called()


def _stored(grid, tokens=6, hidden=8):
    buf = memoryview(bytearray(media_format.stored_nbytes(tokens, hidden)))
    media_format.Header("image", grid).write(buf)
    return buf


def test_fetch_images_takes_each_grid_from_its_stored_value():
    refs = [MediaRef(0, 4, 10, stub_media_key(6, 0)), MediaRef(0, 20, 26, stub_media_key(6, 1))]
    chunks = [PrefillChunk(0, 0, 32)]

    def model(*values):
        reader = Mock(fetch_batch=lambda requests: list(values))
        return _transformer(
            embed=SimpleNamespace(emb_dim=8),
            media_embedding_reader=reader,
            chunk_failure_sink=Mock(),
            media_failures=Counter(),
        )

    stub = StubEmbeddingReader(media_format, 8, token_grid=True).fetch(stub_media_key(6, 0))
    kept, _, grids = model(_stored((3, 2)), stub).fetch_images(chunks, refs)
    assert kept == refs and grids == ((4, 3, 2), (20, 2, 3))
    for values in [(_stored((2, 3)), _stored(None)), (_stored((2, 2)), stub)]:  # no grid; a 2x2 grid for 6 tokens
        bad = model(*values)
        assert bad.fetch_images(chunks, refs)[0] == []
        bad.chunk_failure_sink.chunk_failed.assert_called_once_with(0, 0, 32)


def test_splice_refuses_a_forward_its_buffers_were_not_built_for(expect_error):
    model = _transformer(_media_buffers=Mock(), _media_rows=32)
    with expect_error(ValueError, "built for 32 rows per chip, not 64"):
        model._splice_media(SimpleNamespace(shape=(1, 1, 64, 8)), [PrefillChunk(0, 0, 64)], [REF], "rows_of")


def test_a_chunk_whose_rows_cannot_be_served_fails_alone(monkeypatch):
    hidden = 8
    sink, planned = Mock(), []
    monkeypatch.setattr(glm54_transformer, "plan_media_splice", lambda refs, *args, **kwargs: planned.append(refs))
    monkeypatch.setattr(glm54_transformer, "splice_media", lambda emb, buffers: emb)
    model = _transformer(
        embed=SimpleNamespace(emb_dim=hidden),
        media_embedding_reader=StubEmbeddingReader(media_format, hidden, token_grid=True),
        chunk_failure_sink=sink,
        media_failures=Counter(),
        mesh_device=SimpleNamespace(shape=(2, 4)),
        sp_axis=0,
        _media_buffers=Mock(),
        _media_rows=32,
    )
    chunks = [PrefillChunk(0, 0, 32), PrefillChunk(1, 0, 32)]
    bad = MediaRef(1, 4, 7, stub_media_key(2, 1))  # the ref names 3 tokens; the stored value has 2
    refs, rows_of, _ = model.fetch_images(chunks, [REF, bad])
    model._splice_media(SimpleNamespace(shape=(1, 1, 32, hidden)), chunks, refs, rows_of)
    assert planned == [[REF]]
    sink.chunk_failed.assert_called_once_with(1, 0, 32)
