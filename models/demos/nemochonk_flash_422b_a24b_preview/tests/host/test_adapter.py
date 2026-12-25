# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Exercise Blaze selection, metadata validation and completion transport without a device."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

import ttnn
from models.demos.common.prefill.adapter import get_adapter
from models.demos.common.prefill.prefill_chunk import EMPTY_CHUNK, PrefillChunk, forward_metadata_words
from models.demos.common.prefill.runners.runner_utils import compute_layer_split
from models.demos.nemochonk_flash_422b_a24b_preview.tests.mesh import stage_params
from models.demos.nemochonk_flash_422b_a24b_preview.tt.runtime import FlashRuntime


@pytest.fixture
def adapter(monkeypatch):
    monkeypatch.setenv("PREFILL_HF_MODEL", str(Path(__file__).resolve().parents[1] / "fixtures"))
    monkeypatch.delenv("PREFILL_PP_LAYER_COUNTS", raising=False)
    return get_adapter("mistral_5_flash")


def test_contract(adapter, expect_error):
    hf = adapter.load_hf_config()
    assert adapter.verify_layer_completions and adapter.dense_layer_acks and adapter.tagged_layer_acks
    assert adapter.supports_packed_forward_trace and adapter.supports_packed_forward_d2h_acks
    assert adapter.pipeline_activation_planes(26) == 3
    assert adapter.d2d_relay_default
    assert compute_layer_split(52, 2, adapter.layer_split_boundaries(52)) == [(0, 26), (26, 26)]
    assert adapter.fabric_payload_size() == 7232 and adapter.l1_small_size == 12288
    assert [adapter.cache_kind(i) for i in range(4)] == ["kvpe", "index", "kda_recurrent", "kda_convolution"]
    assert [adapter.cache_head_dim(i) for i in range(4)] == [576, 128, None, None]
    assert adapter.layer_position_range(27, 32) == (0, 32)
    assert adapter.layer_position_range(28, 32) == (0, 28160)
    for rank in (0, 1):
        adapter.stage_for(hf, replace(stage_params(rank, 1), use_trace=True))
        p = stage_params(rank, 4)
        stage = adapter.stage_for(hf, p)
        assert adapter.stage_for(hf, replace(p, use_trace=True)).token_slots() == stage.token_slots()
        for i in stage.layout.layers:
            configs = stage.completion(i % 26)[1]
            assert [c for c in range(4) if i in adapter.cache_layer_rows(c, 52)] == list(configs)
        for changes, reason in [
            (dict(sp_axis=1, tp_axis=0), "26-layer"),
            (dict(first_layer_idx=25), "boundary"),
            (dict(num_links=1), "two fabric links"),
            (dict(tp_shard_kv=False), "TP-sharded"),
            (dict(max_seq_len=1048576), "padded"),
        ]:
            with expect_error(ValueError, reason):
                adapter.stage_for(hf, replace(p, **changes))


@pytest.mark.parametrize("width", [1, 4])
@pytest.mark.parametrize("conversion", [None, "projected"])
def test_serving_terminal_state(adapter, monkeypatch, expect_error, width, conversion):
    from models.demos.nemochonk_flash_422b_a24b_preview.tt import decoder
    from models.demos.nemochonk_flash_422b_a24b_preview.tt.layer import FlashLayer

    cfg = adapter.load_hf_config()
    with expect_error(ValueError, "Only the final"):
        adapter.stage_for(cfg, replace(stage_params(0, width), kv_only_last_layer=True))
    events = []
    residual = SimpleNamespace(dtype=ttnn.bfloat16, shape=(1, 1, 640 * width, 4224))
    record = object() if width == 1 else None
    chunks = [PrefillChunk(1, 0, 2560), PrefillChunk(1, 2560, 2592), PrefillChunk(2, 0, 7), EMPTY_CHUNK][:width]

    def write(x, state, *, layer, slot, start, length, record, state_only):
        events.append(("write", layer, slot, start, length, record, state_only))
        return None if state_only else x

    class EarlierLayer:
        def __init__(self, idx):
            self.layer = idx

        def __call__(self, x, state, *, state_only, **kwargs):
            assert not state_only
            return x

    def build_layer(mesh, cfg, stage, layer, weights, *, routed_conversion, balance_experts):
        assert routed_conversion == conversion
        assert balance_experts is (width == 1 and conversion == "projected")
        if layer != 51:
            return EarlierLayer(layer)
        last = object.__new__(FlashLayer)
        last.stage, last.layer, last.dsa, last.local, last.ffn = (
            stage,
            layer,
            False,
            stage.layout.gdp.index(layer),
            "dense",
        )
        last.before = last.ffn_read = lambda x: x
        last.after = last.ffn_write = lambda x, y: x
        last.attention = SimpleNamespace(forward_slot=write)
        last.feed_forward = lambda x: events.append("dense") or x
        return last

    monkeypatch.setattr(decoder, "FlashLayer", build_layer)
    monkeypatch.setattr(ttnn, "slice", lambda x, *args: x)
    monkeypatch.setattr(ttnn, "concat", lambda parts, dim: events.append("concat") or residual)
    monkeypatch.setattr(ttnn, "zeros_like", lambda x: x)
    ref = SimpleNamespace(cfg=vars(cfg), w=dict.fromkeys(range(26, 52)))
    model = decoder.FlashDecoderStage(
        object(), ref, 1, users=4, forward_chunks=width, kv_only_last_layer=True, routed_conversion=conversion
    )
    for observe in (False, True):
        events.clear()
        seen = []
        out, updated = model.forward(
            residual,
            object(),
            chunks=chunks,
            prefix_lengths={1: 0, 2: 0},
            device_chunks=[(None, record)] if width == 1 else None,
            on_write=lambda *args: events.append(("ack", *args)),
            after_layer=(lambda *args: seen.append(args)) if observe else None,
        )
        assert updated == ({1: 2560, 2: 0} if width == 1 else {1: 2592, 2: 7})
        assert out is (residual if observe else None)
        assert seen == ([(*model.stage.completion(i), residual) for i in range(26)] if observe else [])
        expected = []
        for i, c in enumerate(chunks):
            if not c.is_empty:
                expected.extend(
                    [
                        ("write", 19, c.slot_id, c.actual_start, c.actual_end - c.actual_start, record, not observe),
                        ("ack", 51, i, c),
                    ]
                )
        if observe:
            if width == 4:
                expected.append("concat")
            expected.append("dense")
        assert events == expected


@pytest.mark.parametrize("width", [1, 4])
def test_completions(adapter, monkeypatch, expect_error, width):
    from models.demos.nemochonk_flash_422b_a24b_preview.tt import runtime

    cfg = adapter.load_hf_config()
    p = stage_params(0, width)
    stage = adapter.stage_for(cfg, p)
    events = []

    moe_metadata_seen = []

    def forward(x, state, *, chunks, prefix_lengths, on_write, after_layer, moe_metadata):
        moe_metadata_seen.append(moe_metadata)
        next_lengths = stage.validate_forward(chunks, prefix_lengths=prefix_lengths)
        for i in stage.layout.layers:
            for lane, c in enumerate(chunks):
                if not c.is_empty:
                    events.append(("write", i, lane))
                    if on_write:
                        on_write(i, lane, c)
        return x, next_lengths

    def build(self, _):
        self.model = SimpleNamespace(stage=stage, forward=forward)
        self._prefixes = {}

    monkeypatch.setattr(FlashRuntime, "_build_model", build)
    monkeypatch.setattr(FlashRuntime, "_packed_warm_input", lambda *args: None)
    monkeypatch.setattr(runtime, "to_planes", lambda x: x)
    monkeypatch.setattr(ttnn, "synchronize_device", lambda mesh: events.append("sync"))
    mesh = object()
    monkeypatch.setattr(ttnn, "get_fabric_config", lambda _: ttnn.FabricConfig.FABRIC_2D)
    with expect_error(ValueError, "Y line and X ring"):
        adapter.build_runtime(mesh_device=mesh, hf_config=cfg, params=p)
    monkeypatch.setattr(ttnn, "get_fabric_config", lambda _: ttnn.FabricConfig.FABRIC_2D_TORUS_X)
    rt = adapter.build_runtime(mesh_device=mesh, hf_config=cfg, params=p)
    assert rt.config.topology == (ttnn.Topology.Linear, ttnn.Topology.Ring)
    assert rt.config.routed_expert_weights_dtype == ttnn.bfloat4_b
    assert rt.config.routed_expert_activations_dtype == ttnn.bfloat8_b
    assert rt.config.shared_expert_weights_dtype == ttnn.bfloat8_b
    assert rt.config.sparse_kv_cache_format == adapter.default_sparse_kv_cache_format
    assert rt.config.gate_fallback_mode.name == "DEVICE_FP32"
    rt.compile(None)
    assert not rt._prefixes
    events.clear()
    rt.set_layer_completion_sink(SimpleNamespace(layers_completed=lambda *args: events.append(args)))
    chunks = [PrefillChunk(1, 0, 2560), PrefillChunk(1, 2560, 2592), PrefillChunk(2, 0, 7), EMPTY_CHUNK][:width]
    rt.prefill_forward(None, None, chunks)
    expected = []
    for i in range(26):
        for lane, c in enumerate(chunks):
            if not c.is_empty:
                expected.extend([("write", i, lane), "sync", (i, i + 1, c.slot_id, c.actual_start, c.actual_end)])
    assert events == expected
    with expect_error(ValueError, "Unowned slot"):
        rt.prefill_forward(None, None, [PrefillChunk(1, 32, 64)] + [EMPTY_CHUNK] * (width - 1))
    assert events == expected
    with expect_error(ValueError, "completion transport"):
        rt.prefill_forward(None, None, chunks, d2h_service=object())
    assert events == expected
    rt.set_layer_completion_sink(None)
    monkeypatch.setattr(rt, "_ensure_packed_ack_records", lambda: None)
    monkeypatch.setattr(rt, "_write_packed_ack_records", lambda c: setattr(rt, "_packed_ack_records", list(c)))
    monkeypatch.setattr(
        ttnn.experimental.deepseek_prefill,
        "outbound_socket_service_sync",
        lambda service, metadata, ack_layer: events.append((ack_layer, metadata)),
    )
    events.clear()
    rt.prefill_forward(None, None, chunks, d2h_service=object(), metadata_msg=chunks[0])
    assert moe_metadata_seen[-1] is chunks[0]
    assert events == [
        item
        for i in range(26)
        for lane, c in enumerate(chunks)
        if not c.is_empty
        for item in (("write", i, lane), (i, c))
    ]


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("width", [1, 4])
def test_trace_warms_padded_head_before_full_capture(monkeypatch, rank, width):
    rt = FlashRuntime.__new__(FlashRuntime)
    rt.config = replace(stage_params(rank, width), use_trace=True)
    rt.model = SimpleNamespace(warm_rotated_gathers=lambda state: events.append("rotated"))
    rt.mesh_device = object()
    rt.compiled = False
    rt._prefixes = {}
    events = []
    record = object()

    expected = [PrefillChunk(0, i * 2560, (i + 1) * 2560 - int(i == width - 1)) for i in range(width)]

    def metadata(words):
        assert words == tuple(forward_metadata_words(expected, width))
        return record

    def warm(x, state, chunks, service, msg):
        assert state is caches and x == chunks == expected
        assert msg is record and service is None
        rt._prefixes[0] = chunks[0].actual_end
        events.append("partial")

    caches = object()
    monkeypatch.setattr(rt, "_meta_words_dev", metadata)
    monkeypatch.setattr(rt, "_packed_warm_input", lambda chunks: chunks)
    monkeypatch.setattr(rt, "_run", warm)
    monkeypatch.setattr(ttnn, "synchronize_device", lambda mesh: events.append("sync"))
    prepare = "_prepare_trace" if width == 1 else "_prepare_trace_packed"
    monkeypatch.setattr(rt, prepare, lambda state: events.append("full"))
    rt.compile(caches)
    rt.compile(caches)
    assert events == ["partial", "rotated", "sync", "full"]
    assert not rt._prefixes and rt.compiled


def test_trace_accepts_only_its_registered_ack_service(adapter, monkeypatch, expect_error):
    from models.demos.deepseek_v3_d_p.tt.tt_prefill_runtime import TtPrefillRuntime

    params = replace(stage_params(0, 1), use_trace=True)
    runtime = FlashRuntime.__new__(FlashRuntime)
    runtime.model = SimpleNamespace(stage=adapter.stage_for(adapter.load_hf_config(), params))
    runtime.config = params
    runtime.compiled = runtime._trace_captured = True
    runtime._prefixes = {}
    service = runtime._trace_d2h_service = object()
    persistent = runtime._trace_metadata_msg = object()
    runtime._trace_input = object()
    runtime._trace_output = None
    record, events = object(), []

    def replay(self, tensor, caches, **kwargs):
        events.append(("replay", kwargs["d2h_service"], kwargs["metadata_msg"]))

    monkeypatch.setattr(TtPrefillRuntime, "prefill_chunk", replay)
    monkeypatch.setattr(runtime, "_stage_chunk", lambda x, msg, *_: events.append(("stage", msg)))
    monkeypatch.setattr(runtime, "_run", lambda x, kv, chunks, d2h, msg: events.append(("eager", d2h, msg)))
    for end in (2560, 31):
        pos = dict(slot_id=1, actual_start=0, actual_end=end)
        with expect_error(ValueError, "pre-registered completion transport"):
            runtime.prefill_chunk(None, None, **pos, d2h_service=object(), metadata_msg=record)
        with expect_error(ValueError, "socket metadata"):
            runtime.prefill_chunk(None, None, **pos, d2h_service=service)
        runtime.prefill_chunk(None, None, **pos, d2h_service=service, metadata_msg=record)
    assert events == [("replay", service, record), ("stage", record), ("eager", service, persistent)]


@pytest.mark.parametrize("with_service", [False, True])
def test_packed_trace_uses_blaze_replay_for_whole_lanes(adapter, monkeypatch, expect_error, with_service):
    from models.demos.deepseek_v3_d_p.tt.tt_prefill_runtime import TtPrefillRuntime

    rt = FlashRuntime.__new__(FlashRuntime)
    rt.config = replace(stage_params(0, 4), use_trace=True)
    rt.model = SimpleNamespace(stage=adapter.stage_for(adapter.load_hf_config(), rt.config))
    rt.compiled = rt._trace_captured = True
    rt._prefixes = {}
    service = rt._trace_d2h_service = object() if with_service else None
    rt._trace_input, rt._trace_metadata_msg, rt._trace_output = object(), object(), None
    events = []
    record = object()

    def replay(self, x, state, chunks, request, destination, *, metadata_msg):
        assert destination is service and metadata_msg is record
        events.append(("replay", chunks))

    def eager(x, state, chunks, destination, page):
        assert x is rt._trace_input and destination is service and page is rt._trace_metadata_msg
        _, rt._prefixes = rt._validated_prefixes(chunks)
        events.append(("tail", chunks))

    monkeypatch.setattr(TtPrefillRuntime, "prefill_forward", replay)
    monkeypatch.setattr(rt, "_write_packed_ack_records", lambda chunks: events.append(("state", chunks)))
    monkeypatch.setattr(rt, "_stage_packed", lambda x, chunks, msg: events.append(("stage", msg)))
    monkeypatch.setattr(rt, "_run", eager)

    def run(chunks, *, msg=record, dst=service):
        rt.prefill_forward(None, None, chunks, metadata_msg=msg, d2h_service=dst)

    full = [PrefillChunk(1, 0, 2560), PrefillChunk(1, 2560, 5120), PrefillChunk(2, 0, 2560), EMPTY_CHUNK]
    for chunks in (full, [PrefillChunk(1, 0, 31)] + [EMPTY_CHUNK] * 3):
        with expect_error(ValueError, "pre-registered completion transport"):
            run(chunks, dst=object())
        with expect_error(ValueError, "socket metadata"):
            run(chunks, msg=None)
    with expect_error(ValueError, "Forward width"):
        run(full[:1])
    assert not events and not rt._prefixes
    run(full)
    assert rt._prefixes == {1: 5120, 2: 2560}
    assert events == ([] if with_service else [("state", full)]) + [("replay", full)]
    with expect_error(ValueError, "multiple of 32"):
        run([PrefillChunk(1, 5121, 7681)] + [EMPTY_CHUNK] * 3)
    assert rt._prefixes == {1: 5120, 2: 2560}
    for lane in (PrefillChunk(1, 5120, 5152), PrefillChunk(1, 5152, 7712)):
        events.clear()
        chunks = [lane] + [EMPTY_CHUNK] * 3
        run(chunks)
        assert events == [("stage", record), ("tail", chunks)]


def test_capture_uses_same_lane_for_state_and_completion(monkeypatch):
    from models.demos.nemochonk_flash_422b_a24b_preview.tt import runtime

    rt = FlashRuntime.__new__(FlashRuntime)
    rt.config = replace(stage_params(0, 4), use_trace=True)
    rt.mesh_device = object()
    rt._trace_input = object()
    rt._controller = object()
    rt._trace_d2h_service = object()
    rt._packed_metadata = [SimpleNamespace(scalars=object()) for _ in range(4)]
    rt._packed_padding = SimpleNamespace(forward_metadata=object())
    rt._packed_ack_records = [object() for _ in range(4)]
    sent = []
    monkeypatch.setattr(runtime, "send_layer_ack", lambda **kwargs: sent.append(kwargs["metadata_msg"]))
    monkeypatch.setattr(runtime, "to_planes", lambda y: y)

    def forward(x, kv, *, chunks, prefix_lengths, device_chunks, moe_metadata, on_write):
        assert x is rt._trace_input and moe_metadata is rt._packed_padding.forward_metadata
        assert len(chunks) == len(device_chunks) == 4
        for lane, record in enumerate(device_chunks):
            assert record == (rt._packed_metadata[lane].scalars, rt._packed_ack_records[lane])
            on_write(2, lane, chunks[lane])
        return x, {}

    rt.model = SimpleNamespace(forward=forward)
    assert rt._forward_traced(None) is rt._trace_input
    assert sent == rt._packed_ack_records


def _socket_record(width, **override):
    record = dict(
        storage_type=lambda: ttnn.DEVICE_STORAGE_TYPE,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        shape=(1, 1, 1, 3 if width == 1 else 14),
        memory_config=lambda: ttnn.DRAM_MEMORY_CONFIG,
    )
    return SimpleNamespace(**dict(record, **override))


@pytest.mark.parametrize(
    "chunks",
    [
        [PrefillChunk(12, 2560, 2561)],
        [PrefillChunk(15, 1047040, 1048512)],
        [PrefillChunk(1, 0, 2560), PrefillChunk(1, 2560, 2561), EMPTY_CHUNK, EMPTY_CHUNK],
        [PrefillChunk(0, 0, 31), PrefillChunk(1, 0, 2560), PrefillChunk(2, 0, 33), PrefillChunk(3, 0, 639)],
        [PrefillChunk(0, 2560 * n, 2560 * (n + 1)) for n in range(4)],
    ],
)
def test_moe_consumes_the_exact_socket_record(chunks):
    from models.demos.common.prefill.prefill_chunk import forward_metadata_words
    from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block import forward_words
    from models.demos.nemochonk_flash_422b_a24b_preview.tt.moe import moe_forward_kwargs

    width = len(chunks)
    words = [word & 0xFFFFFFFF for word in forward_metadata_words(chunks, width)]
    assert words == forward_words(chunks, width)
    record = _socket_record(width)
    assert len(words) == record.shape[-1]
    assert moe_forward_kwargs(chunks, record) == dict(forward_chunks=width, forward_metadata=record)
    for incompatible in (
        None,
        _socket_record(width, storage_type=lambda: None),
        _socket_record(width, shape=(1, 1, 1, 1)),
        _socket_record(width, dtype=ttnn.bfloat16),
        _socket_record(width, layout=ttnn.TILE_LAYOUT),
        _socket_record(width, memory_config=lambda: ttnn.L1_MEMORY_CONFIG),
    ):
        assert moe_forward_kwargs(chunks, incompatible) == dict(forward_chunks=width, chunks=chunks)


def test_moe_stage_reuses_one_record_then_clears_it_for_full_f1(adapter):
    from models.demos.nemochonk_flash_422b_a24b_preview.tt.decoder import FlashDecoderStage

    seen = []

    def layer(streams, state, **kwargs):
        seen.append(kwargs["moe_kwargs"])
        return streams

    dec = FlashDecoderStage.__new__(FlashDecoderStage)
    dec.embedding = None
    dec.kv_only_last_layer = False
    dec.residual_dtype = ttnn.bfloat16
    dec.stage = adapter.stage_for(adapter.load_hf_config(), stage_params(0, 1))
    dec.layers = [layer] * 26
    record = _socket_record(1)
    for slot, start, end in ((12, 2560, 2561), (2, 0, 2560), (4, 2560, 5120)):
        seen.clear()
        dec.forward(
            SimpleNamespace(dtype=ttnn.bfloat16),
            None,
            chunks=[PrefillChunk(slot, start, end)],
            prefix_lengths={slot: start},
            moe_metadata=record,
        )
        assert len(seen) == 26 and all(kwargs is seen[0] for kwargs in seen)
        assert seen[0] == ({} if end - start == 2560 else dict(forward_chunks=1, forward_metadata=record))
