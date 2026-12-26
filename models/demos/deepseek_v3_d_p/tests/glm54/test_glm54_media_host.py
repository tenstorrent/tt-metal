# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.4 media, host only: which adapter takes media, the reader it opens, the runtime's and the transformer's
refusals, and a chunk whose rows cannot be served failing alone. No device."""

from __future__ import annotations

import importlib.util
import runpy
import sys
import types
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from models.common.multimedia_store.reader import Missing, StoreUnavailable
from models.demos.common.prefill.media.fetch import image_rows
from models.demos.common.prefill.media.stub_keys import stub_media_key
from models.demos.common.prefill.media.stub_reader import StubEmbeddingReader
from models.demos.common.prefill.prefill_chunk import MediaRef, PrefillChunk
from models.demos.deepseek_v3_d_p.tt.glm54 import runtime as glm54_runtime
from models.demos.deepseek_v3_d_p.tt.glm54 import transformer as glm54_transformer
from models.demos.deepseek_v3_d_p.tt.glm54.runtime import TtGlm54Runtime
from models.demos.deepseek_v3_d_p.tt.glm54.transformer import TtGlm54Transformer, mtp_lookahead_media_positions
from models.demos.deepseek_v3_d_p.tt.runners.adapters import glm_5_4
from models.demos.deepseek_v3_d_p.tt.runners.adapters.glm_5_3 import GLM53Adapter
from models.demos.deepseek_v3_d_p.tt.runners.adapters.glm_5_4 import GLM54Adapter
from models.demos.deepseek_v3_d_p.tt.tt_prefill_runtime import TtPrefillRuntime
from models.demos.deepseek_v3_d_p.tt.tt_prefill_transformer import TtPrefillTransformer
from models.demos.glm53_flash.multimodal import format as media_format

REF = MediaRef(0, 4, 6, stub_media_key(2, 0))
LATER_LAST_RANK = {"is_first_rank": False, "is_last_rank": True, "mtp_media_rows": True}


def _params(**overrides):
    return SimpleNamespace(
        **{"is_first_rank": True, "is_last_rank": True, "media_max_refs": 4, "mtp_media_rows": False, **overrides}
    )


def test_only_glm54_takes_media():
    assert GLM54Adapter.supports_media and GLM54Adapter.supports_mtp_media_rows
    assert not GLM53Adapter.supports_media and not GLM53Adapter.supports_mtp_media_rows


def _runner_globals(monkeypatch, tmp_path, **env):
    from models.demos.common.prefill import adapter as prefill_adapter

    for key in ("PREFILL_MANIFEST", "GLM54_HF_MODEL", "PREFILL_HF_MODEL"):
        monkeypatch.delenv(key, raising=False)
    # a fresh adapter that reads this environment, not one an earlier test cached
    monkeypatch.setattr(prefill_adapter, "_ADAPTER_INSTANCES", {})
    monkeypatch.setattr(prefill_adapter, "_ADAPTERS_OF_CONFIG", {})
    env = {
        "PREFILL_TTNN_CACHE": "",  # the runner's defaults, set here so the test undoes them
        "TT_METAL_FABRIC_DISABLE_INTERMESH_VC": "1",
        "PREFILL_MODEL": "glm_5_4",
        "GLM53_HF_MODEL": str(tmp_path),  # the legacy checkpoint: the released one takes no media
        "PREFILL_MTP_LEVELS": "1",
        "PREFILL_MEDIA_MAX_REFS": "4",
        "PREFILL_USE_TRACE": "0",
        "PREFILL_MTP_MEDIA_ROWS": "1",
        **env,
    }
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    # the path only: importing the runner would run its module code under the caller's environment
    return runpy.run_path(importlib.util.find_spec("models.demos.common.prefill.runners.prefill_runner").origin)


def test_runner_starts_glm54_with_media_and_mtp(monkeypatch, tmp_path):
    runner = _runner_globals(monkeypatch, tmp_path, PREFILL_MTP_MEDIA_ROWS="0")
    assert (runner["MTP_LEVELS"], runner["MEDIA_MAX_REFS"]) == (1, 4)
    assert runner["ADAPTER"]._release_path is None


def test_runner_takes_mtp_media_rows_only_with_mtp_and_media(monkeypatch, tmp_path, expect_error):
    assert _runner_globals(monkeypatch, tmp_path)["MTP_MEDIA_ROWS"]
    for off in ("PREFILL_MTP_LEVELS", "PREFILL_MEDIA_MAX_REFS"):
        with expect_error(AssertionError, "PREFILL_MTP_MEDIA_ROWS=1 needs"):
            _runner_globals(monkeypatch, tmp_path, **{off: "0"})


def test_only_mtp_media_rows_grows_the_d2d_record_not_its_ack(monkeypatch, tmp_path):
    off = _runner_globals(monkeypatch, tmp_path, PREFILL_MTP_MEDIA_ROWS="0")
    on = _runner_globals(monkeypatch, tmp_path)
    assert off["D2D_METADATA_SIZE_BYTES"] == 16  # the chunk record and one provided-levels word
    assert on["D2D_METADATA_SIZE_BYTES"] == 16 + 4 + 4 * 44  # n_refs and 4 refs
    assert off["_layer_ack_record_bytes"](1) == on["_layer_ack_record_bytes"](1) == 16


@pytest.mark.parametrize("env", ["GLM54_HF_MODEL", "PREFILL_HF_MODEL", None])
def test_released_checkpoint_refuses_media(monkeypatch, tmp_path, expect_error, env):
    for key in ("GLM54_HF_MODEL", "PREFILL_HF_MODEL", "GLM53_HF_MODEL"):
        monkeypatch.delenv(key, raising=False)
    if env:
        (tmp_path / "config.json").write_text('{"model_type": "glm_loop"}')
        monkeypatch.setenv(env, str(tmp_path))
    with expect_error(ValueError, "released checkpoint takes no media"):
        GLM54Adapter()._new_runtime(mesh_device=None, hf_config=None, params=_params(), runtime_config=None)


@pytest.mark.parametrize(
    "params",
    [
        _params(media_max_refs=0),
        _params(is_first_rank=False),
        _params(**{**LATER_LAST_RANK, "is_last_rank": False}),
        _params(**{**LATER_LAST_RANK, "media_max_refs": 0}),
    ],
)
def test_no_reader_without_media_or_off_the_first_and_mtp_last_rank(monkeypatch, params):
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


def test_last_rank_reads_in_pull_mode_with_mtp_media_rows(monkeypatch):
    from models.common.multimedia_store.config import MediaEmbeddingStoreConfig

    fake = types.ModuleType("models.common.multimedia_store.mooncake_store")
    fake.MooncakeEmbeddingReader = SimpleNamespace(open=lambda cfg: cfg)
    monkeypatch.setitem(sys.modules, fake.__name__, fake)
    push = MediaEmbeddingStoreConfig("master:50051", "host:12345", 1 << 30, "http://master:8080/metadata")
    monkeypatch.setattr(MediaEmbeddingStoreConfig, "from_env", classmethod(lambda cls: push))
    hf_config = SimpleNamespace(hidden_size=64)
    assert glm_5_4._open_media_reader(hf_config, _params(mtp_media_rows=True)) == push
    assert glm_5_4._open_media_reader(hf_config, _params(**LATER_LAST_RANK)) == replace(push, segment_bytes=0)


@pytest.mark.parametrize("release, max_refs", [(False, 4), (True, 0)])
def test_new_runtime_takes_the_reader_and_closes_it_if_the_build_fails(
    monkeypatch, tmp_path, expect_error, release, max_refs
):
    for key in ("GLM54_HF_MODEL", "PREFILL_HF_MODEL", "GLM53_HF_MODEL"):
        monkeypatch.delenv(key, raising=False)
    if release:
        monkeypatch.setenv("GLM54_HF_MODEL", str(tmp_path))
    else:
        (tmp_path / "config.json").write_text('{"model_type": "glm_moe_dsa"}')
        monkeypatch.setenv("PREFILL_HF_MODEL", str(tmp_path))
    reader, built = Mock(), Mock()
    monkeypatch.setattr(glm_5_4, "_open_media_reader", lambda hf_config, params: reader)
    monkeypatch.setattr(glm54_runtime, "TtGlm54Runtime", built)
    monkeypatch.setattr(glm54_runtime.TtGlm54RuntimeConfig, "extend", classmethod(lambda cls, base, **kw: base))
    monkeypatch.setattr(GLM54Adapter, "loop_gate_weights", lambda self, hf_config: [])
    params = _params(loop_passes=None, media_max_refs=max_refs, mtp_media_rows=False)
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
    runtime.model = Mock(receives_loop_handoff=False, sends_loop_handoff=False, media_refs_hook=None)
    return runtime


@pytest.mark.parametrize(
    "config, match",
    [
        ({"is_first_rank": False}, "first rank only"),
        ({"reader": False}, "media_embedding_reader"),
        ({"use_trace": True}, "eagerly only"),
    ],
)
def test_runtime_refuses_media_refs_it_cannot_splice(expect_error, config, match):
    with expect_error(ValueError, match):
        _runtime(**config).prefill_chunk(None, None, 0, 0, 32, media_refs=[REF])


@pytest.mark.parametrize("override", [{"use_trace": True}, {"mtp_levels": 0}])
def test_runtime_refuses_mtp_media_rows_off_an_eager_runtime_with_mtp(expect_error, override):
    config = {"mtp_media_rows": True, "mtp_levels": 1, "use_trace": False}
    with expect_error(ValueError, "eager runtime with MTP only"):
        TtGlm54Runtime(None, None, {}, SimpleNamespace(**{**config, **override}))


@pytest.mark.parametrize("override", [{"is_first_rank": True}, {"is_last_rank": False}, {"mtp_media_rows": False}])
def test_runtime_takes_mtp_media_refs_on_a_later_last_rank_only(expect_error, override):
    with expect_error(ValueError, "mtp_media_refs go to a pipeline's last rank"):
        _runtime(**{**LATER_LAST_RANK, **override}).prefill_chunk(None, None, 0, 0, 32, mtp_media_refs=[REF])


@pytest.mark.parametrize(
    "config, warms",
    [
        ({"reader": False}, False),
        ({"use_trace": True}, False),
        (LATER_LAST_RANK, True),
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


@pytest.mark.parametrize(
    "config, keyword",
    [({}, "media_refs"), ({"mtp_levels": 1}, "media_refs"), ({**LATER_LAST_RANK, "mtp_levels": 1}, "mtp_media_refs")],
)
def test_runtime_arms_the_refs_for_one_forward(monkeypatch, expect_error, config, keyword):
    runtime = _runtime(**config)
    seen = []

    def forward(self, *args, **kwargs):
        seen.append(self.model.media_refs_hook)
        raise RuntimeError("device")

    monkeypatch.setattr(TtPrefillRuntime, "prefill_chunk", forward)
    with expect_error(RuntimeError, "device"):
        runtime.prefill_chunk(None, None, 0, 0, 32, **{keyword: [REF]})
    assert seen == [(REF,)] and runtime.model.media_refs_hook is None


def _transformer(**attrs):
    model = object.__new__(TtGlm54Transformer)
    model.__dict__.update(
        {
            "is_first_rank": True,
            "is_balanced": False,
            "mtp_media_rows": False,
            "media_refs_hook": (REF,),
            "_mtp_store_down_until": 0.0,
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
    model._splice_media = lambda emb, chunks, refs: spliced.append((emb, chunks, refs)) or "spliced"
    model.forward("trunk", actual_start=0, actual_end=32, input_is_embedded=True)
    model.embed.assert_not_called()
    assert spliced == [("trunk", [PrefillChunk(0, 0, 32)], (REF,))]
    assert layers["h"] == "spliced" and layers["input_is_embedded"]


@pytest.mark.parametrize("mtp_media_rows", [False, True])
def test_transformer_splices_the_mtp_union_only_with_mtp_media_rows(monkeypatch, mtp_media_rows):
    spliced = []
    monkeypatch.setattr(TtPrefillTransformer, "forward", lambda self, h, **kwargs: None)
    model = _transformer(mtp_media_rows=mtp_media_rows)
    model._splice_media = lambda emb, chunks, refs, **mtp: spliced.append(mtp)
    model.forward("trunk", actual_start=0, actual_end=32, input_is_embedded=True, mtp_union="union", provided_levels=1)
    assert spliced == [{"union": "union", "provided_levels": 1} if mtp_media_rows else {}]


def test_a_later_rank_splices_the_union_after_its_layers_with_the_rows_read_meanwhile(monkeypatch):
    events, layers = [], {}

    def forward(self, h, **kwargs):
        layers.update(h=h, **kwargs)
        events.append("layers")
        self.run_mtp(h, union=kwargs["mtp_union"], provided_levels=kwargs["provided_levels"])

    monkeypatch.setattr(TtPrefillTransformer, "forward", forward)
    monkeypatch.setattr(TtPrefillTransformer, "run_mtp", lambda self, h, **kwargs: events.append("mtp"))
    model = _transformer(
        is_first_rank=False,
        mtp_media_rows=True,
        media_embedding_reader=object(),
        embed=SimpleNamespace(emb_dim=8),
        _mtp_fetcher=None,
        _media_buffers=None,
        _mtp_media_buffers=None,
    )
    model._fetch_mtp_rows = lambda chunk, refs, decode: (refs, "rows_of")
    model._splice_media = lambda emb, chunks, refs, rows_of, **mtp: events.append((emb, chunks, refs, rows_of, mtp))
    union = SimpleNamespace(trunk="union trunk")
    model.forward("activation", actual_start=0, actual_end=32, mtp_union=union, provided_levels=1)
    spliced = ("union trunk", [PrefillChunk(0, 0, 32)], (REF,), "rows_of", {"union": union, "provided_levels": 1})
    assert events == ["layers", spliced, "mtp"]
    assert layers["h"] == "activation" and "input_is_embedded" not in layers and model._mtp_fetch is None
    model.release_media()
    assert model._mtp_fetcher is None


@pytest.mark.parametrize(
    "start, end, provided_levels, want",
    [
        (0, 128, 2, [[64, 65], [128, 129]]),
        (0, 128, 1, [[64, 65], [128, -1]]),  # the next chunk provides one token
        (32, 160, 2, [[160, 161], [128, 129]]),  # chip 0 holds 32..63 and 128..159
        (32, 100, 0, [[64, 65], [-1, -1]]),  # chip 0's second run starts past the end: chip 1's first positions
    ],
)
def test_mtp_lookahead_takes_image_rows_at_its_prompt_positions(start, end, provided_levels, want):
    positions = mtp_lookahead_media_positions(PrefillChunk(0, start, end), 2, 64, 2, 4, provided_levels)
    assert positions.tolist() == [row + [-1, -1] for row in want]


def test_warm_media_splices_an_mtp_union_with_mtp_media_rows(monkeypatch):
    union, built, spliced = Mock(trunk="trunk"), [], []
    monkeypatch.setattr(glm54_transformer.ttnn, "from_torch", lambda t, **kwargs: t.shape[-1])
    monkeypatch.setattr(glm54_transformer.ttnn, "ShardTensor2dMesh", Mock())
    monkeypatch.setattr(glm54_transformer.ttnn, "deallocate", Mock())
    monkeypatch.setattr(
        glm54_transformer.MTPUnionEmbedding,
        "from_ids",
        lambda ids, mtp_ids, embed_fn, **kw: built.append((ids, mtp_ids, kw)) or union,
    )
    model = _transformer(
        mtp_media_rows=True,
        num_mtp_levels=1,
        mesh_device=SimpleNamespace(shape=(2, 4)),
        sp_axis=0,
        embed=SimpleNamespace(emb_dim=8),
    )
    model._splice_media = lambda emb, chunks, refs, rows_of, **mtp: spliced.append((emb, chunks, mtp))
    model.warm_media([REF], 64)
    assert built == [(32, 32, {"num_levels": 1})]  # one chip's 32 trunk ids, one 32-row lookahead block
    assert spliced == [("trunk", [PrefillChunk(0, 0, 64)], {"union": union})]
    union.deallocate.assert_called_once()


def test_splice_refuses_a_forward_its_buffers_were_not_built_for(expect_error):
    reader = Mock()
    model = _transformer(media_embedding_reader=reader, _media_buffers=Mock(), _media_rows=32)
    with expect_error(ValueError, "built for 32 rows per chip, not 64"):
        model._splice_media(SimpleNamespace(shape=(1, 1, 64, 8)), [PrefillChunk(0, 0, 64)], [REF])
    reader.fetch_batch.assert_not_called()


def test_a_chunk_whose_rows_cannot_be_served_fails_alone(monkeypatch):
    hidden = 8
    sink, planned = Mock(), []
    monkeypatch.setattr(glm54_transformer, "plan_media_splice", lambda refs, *args, **kwargs: planned.append(refs))
    monkeypatch.setattr(glm54_transformer, "splice_media", lambda emb, buffers: emb)
    model = _transformer(
        embed=SimpleNamespace(emb_dim=hidden),
        media_embedding_reader=StubEmbeddingReader(media_format, hidden),
        chunk_failure_sink=sink,
        media_failures=Counter(),
        mesh_device=SimpleNamespace(shape=(2, 4)),
        sp_axis=0,
        _media_buffers=Mock(),
        _media_rows=32,
    )
    chunks = [PrefillChunk(0, 0, 32), PrefillChunk(1, 0, 32)]
    bad = MediaRef(1, 4, 7, stub_media_key(2, 1))  # the ref names 3 tokens; the stored value has 2
    model._splice_media(SimpleNamespace(shape=(1, 1, 32, hidden)), chunks, [REF, bad])
    assert planned == [[REF]]
    sink.chunk_failed.assert_called_once_with(1, 0, 32)


def test_a_later_rank_splices_the_served_rows_into_the_mtp_union(monkeypatch):
    monkeypatch.setattr(glm54_transformer, "splice_media", lambda emb, buffers: "spliced")
    union = Mock(window_len=32, num_levels=1, num_mtp_tokens=32, parts=["trunk", "lookahead"])
    model = _transformer(
        is_first_rank=False,
        embed=SimpleNamespace(emb_dim=8),
        media_embedding_reader=StubEmbeddingReader(media_format, 8),
        chunk_failure_sink=Mock(),
        media_failures=Counter(),
        mesh_device=SimpleNamespace(shape=(2, 4)),
        sp_axis=0,
        _media_buffers=Mock(),
        _media_rows=32,
        _mtp_media_buffers=Mock(),
    )
    chunk = PrefillChunk(0, 0, 32)
    refs, rows_of = model._fetch_mtp_rows(chunk, [REF], image_rows(media_format, 8))
    trunk = SimpleNamespace(shape=(1, 1, 32, 8))
    assert model._splice_media(trunk, [chunk], refs, rows_of, union=union, provided_levels=1) == "spliced"
    assert union.replace_part.call_args_list == [((0, "spliced"),), ((1, "spliced"),)]
    assert model._media_buffers.refill.call_args.args[0].is_img.sum() == REF.num_tokens
    assert not model.media_failures


@pytest.mark.parametrize(
    "fetch_batch, counted",
    [
        (lambda requests: [Missing("gone")], {"mtp_Missing": 2}),
        (Mock(side_effect=StoreUnavailable("down")), {"batch_failed": 1, "mtp_StoreUnavailable": 1, "mtp_skipped": 1}),
    ],
)
def test_a_later_rank_keeps_the_token_embeddings_when_rows_cannot_be_served(fetch_batch, counted):
    model = _transformer(media_embedding_reader=SimpleNamespace(fetch_batch=fetch_batch), media_failures=Counter())
    for _ in range(2):  # an outage skips the store on the next chunk
        assert model._fetch_mtp_rows(PrefillChunk(0, 0, 32), [REF], image_rows(media_format, 8)) == ([], None)
    assert model.media_failures == counted
