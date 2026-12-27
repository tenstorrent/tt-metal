# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Exercise Blaze selection, metadata validation and completion transport without a device."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

import ttnn
from models.demos.common.prefill.adapter import get_adapter
from models.demos.common.prefill.prefill_chunk import EMPTY_CHUNK, PrefillChunk, forward_metadata_words
from models.demos.common.prefill.runners.runner_utils import compute_layer_split
from models.demos.nemochonk_flash_422b_a24b_preview.tests.mesh import stage_params
from models.demos.nemochonk_flash_422b_a24b_preview.tt.kv_cache import StageState
from models.demos.nemochonk_flash_422b_a24b_preview.tt.runtime import FlashRuntime


@pytest.fixture
def adapter(monkeypatch):
    monkeypatch.setenv("PREFILL_HF_MODEL", str(Path(__file__).resolve().parents[1] / "fixtures"))
    monkeypatch.delenv("PREFILL_PP_LAYER_COUNTS", raising=False)
    return get_adapter("mistral_5_flash")


@pytest.mark.parametrize(
    "key",
    [
        "hidden_size",
        "intermediate_size",
        "n_routed_experts",
        "num_experts_per_tok",
        "moe_latent_size",
        "moe_intermediate_size",
        "routed_scaling_factor",
        "activation_tanh_clamp_scale",
        "linear_decay_lower_bound",
        "index_topk",
        "router_bias_space",
        "moe_shortcut_position",
        "ffn_layer_types",
        "indexer_types",
    ],
)
def test_converted_geometry(adapter, tmp_path, monkeypatch, expect_error, key):
    cfg = vars(adapter.load_hf_config())
    cfg[key] = None
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    monkeypatch.setenv("PREFILL_HF_MODEL", str(tmp_path))
    with expect_error(ValueError, key):
        adapter.load_hf_config()


def test_contract(adapter, expect_error):
    hf = adapter.load_hf_config()
    assert adapter.verify_layer_completions and adapter.tagged_layer_acks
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
            configs = (0, 1) if i in stage.layout.dsa else (2, 3)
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
def test_serving_terminal_state(adapter, monkeypatch, expect_error, width):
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

    def build_layer(mesh, cfg, stage, layer, weights, *, cache_path):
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
    monkeypatch.setattr(
        decoder, "activation_prefix", lambda x, rows: SimpleNamespace(dtype=x.dtype, shape=(1, 1, rows, 4224))
    )
    monkeypatch.setattr(ttnn, "slice", lambda x, *args: x)
    monkeypatch.setattr(ttnn, "concat", lambda parts, dim: events.append("concat") or residual)
    monkeypatch.setattr(ttnn, "zeros_like", lambda x: x)
    ref = SimpleNamespace(cfg=vars(cfg), layer=lambda _: None)
    model = decoder.FlashDecoderStage(object(), ref, 1, users=4, forward_chunks=width, kv_only_last_layer=True)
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
        assert seen == ([(i, residual) for i in model.stage.layout.layers] if observe else [])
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
    state = StageState(None, None)
    rt.compile(state)
    assert rt._state is state and not state.live_prefixes
    other = StageState(None, None)
    with expect_error(ValueError, "different cache"):
        rt.compile(other)
    with expect_error(ValueError, "different cache"):
        rt.prefill_forward(None, other, [EMPTY_CHUNK] * width)
    events.clear()
    rt.set_layer_completion_sink(SimpleNamespace(layers_completed=lambda *args: events.append(args)))
    chunks = [PrefillChunk(1, 0, 2560), PrefillChunk(1, 2560, 2592), PrefillChunk(2, 0, 7), EMPTY_CHUNK][:width]
    rt.prefill_forward(None, state, chunks)
    assert state.live_prefixes == {c.slot_id: c.actual_end for c in chunks if not c.is_empty}
    expected = []
    for i in range(26):
        for lane, c in enumerate(chunks):
            if not c.is_empty:
                expected.extend([("write", i, lane), "sync", (i, i + 1, c.slot_id, c.actual_start, c.actual_end)])
    assert events == expected
    with expect_error(ValueError, "Unowned slot"):
        rt.prefill_forward(None, state, [PrefillChunk(1, 32, 64)] + [EMPTY_CHUNK] * (width - 1))
    assert events == expected
    with expect_error(ValueError, "completion transport"):
        rt.prefill_forward(None, state, chunks, d2h_service=object())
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
    rt.prefill_forward(None, state, chunks, d2h_service=object(), metadata_msg=chunks[0])
    assert moe_metadata_seen[-1] is chunks[0]
    assert events == [
        item
        for i in range(26)
        for lane, c in enumerate(chunks)
        if not c.is_empty
        for item in (("write", i, lane), (i, c))
    ]
    # A new request can retire at a shorter prefix without altering other slots.
    previous = dict(state.live_prefixes)
    replacement = [PrefillChunk(1, 0, 1)] + [EMPTY_CHUNK] * (width - 1)
    rt.prefill_forward(None, state, replacement)
    assert state.live_prefixes == {**previous, 1: 1}


@pytest.mark.parametrize("rank", [0, 1])
def test_warm_rotated_cache_writers_for_each_local_dsa(rank):
    from models.demos.nemochonk_flash_422b_a24b_preview.tt.decoder import FlashDecoderStage
    from models.demos.nemochonk_flash_422b_a24b_preview.tt.model_config import FlashConfig

    state = SimpleNamespace(dsa=object())
    warmed = []
    stage = FlashDecoderStage.__new__(FlashDecoderStage)
    stage.layers = [
        SimpleNamespace(
            dsa=i in FlashConfig.DSA_LAYERS,
            attention=SimpleNamespace(warm_eager_transport=lambda cache, idx=i: warmed.append((idx, cache))),
        )
        for i in range(26 * rank, 26 * (rank + 1))
    ]
    stage.warm_eager_transport(state)
    assert warmed == [(i, state.dsa) for i in FlashConfig.DSA_LAYERS if i // 26 == rank]


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("width", [1, 4])
def test_trace_warms_padded_head_before_full_capture(monkeypatch, rank, width):
    rt = FlashRuntime.__new__(FlashRuntime)
    rt.config = replace(stage_params(rank, width), use_trace=True)
    rt.model = SimpleNamespace(warm_eager_transport=lambda state: events.append("transport"))
    rt.mesh_device = object()
    rt.compiled = False
    events = []
    record = object()

    expected = [PrefillChunk(0, i * 2560, (i + 1) * 2560 - int(i == width - 1)) for i in range(width)]

    def metadata(words):
        assert words == tuple(forward_metadata_words(expected, width))
        return record

    def warm(x, state, chunks, service, msg):
        assert state is caches and x == chunks == expected
        assert msg is record and service is None
        state.live_prefixes[0] = chunks[0].actual_end
        events.append("partial")

    caches = StageState(None, None)
    monkeypatch.setattr(rt, "_meta_words_dev", metadata)
    monkeypatch.setattr(rt, "_packed_warm_input", lambda chunks: chunks)
    monkeypatch.setattr(rt, "_run", warm)
    monkeypatch.setattr(ttnn, "synchronize_device", lambda mesh: events.append("sync"))
    prepare = "_prepare_trace" if width == 1 else "_prepare_trace_packed"
    monkeypatch.setattr(rt, prepare, lambda state: events.append("full"))
    monkeypatch.setattr(rt, "_tail_forward", lambda state, capture: events.append(("tail", capture)))
    rt.compile(caches)
    rt.compile(caches)
    tails = width == 1
    assert rt._use_tail_trace == tails
    extra = [("tail", False), "sync"] if tails else []
    assert events == ["partial", "transport", "sync", "full", *extra]
    assert rt._state is caches and not caches.live_prefixes and rt.compiled


@pytest.mark.parametrize("mode", ["limited", "gather", "both", "miss", "failed"])
def test_f1_tail_capture_lifecycle(monkeypatch, mode, expect_error):
    """Keep full replays on low space. Failed captures release both sets of traces."""
    from models.demos.nemochonk_flash_422b_a24b_preview.tt import runtime

    rt = FlashRuntime.__new__(FlashRuntime)
    rt.config = replace(stage_params(0, 1), use_trace=True)
    rt._use_tail_trace = True
    rt._trace_captured = False
    rt._controllers_by_real_count = {}
    rt._on_layer_complete = rt._trace_output = None
    rt._full_layers_from = 5120
    rt._full_layer_gather_buffer_bounded = lambda: True
    rt._trace_room = lambda: 124 if mode == "limited" else 125
    rt._set_full_layers_dispatch = lambda flag: switches.append(flag)
    rt.model = SimpleNamespace(set_trace_controller=lambda controller: restored.append(controller))
    released, restored, switches, forwards = [], [], [], []
    full = rt._controller = SimpleNamespace(
        trace_bytes=lambda: 100 if rt._trace_captured else 0, release=lambda: released.append("full")
    )
    dispatch = SimpleNamespace(release=lambda: released.append("dispatch"))
    rt._dispatch_captures = None if mode == "gather" else (dispatch, {})
    monkeypatch.setattr(
        runtime.TtPrefillRuntime, "_capture_trace_chunk", lambda self, kv: setattr(self, "_trace_captured", True)
    )

    tails = []

    def controller(mesh):
        name = "short-dispatch" if tails else "short-gather"
        tails.append(SimpleNamespace(release=lambda: released.append(name)))
        return tails[-1]

    monkeypatch.setattr(runtime, "SubDeviceTraceController", controller)
    rt.mesh_device = SimpleNamespace(num_program_cache_entries=lambda: int(mode == "miss" and len(forwards) == 2))

    def capture(ctrl, forward):
        forward()
        if mode == "failed" and len(forwards) == 2:
            raise RuntimeError("capture failed")

    rt._capture_into = capture
    rt._tail_forward = lambda kv, capture: forwards.append((rt._controller, capture))

    if mode in ("miss", "failed"):
        with expect_error(RuntimeError, "compiled a new program" if mode == "miss" else "capture failed"):
            rt.capture_trace(None)
        assert not rt._trace_captured and rt._tail_traces is rt._dispatch_captures is None
        assert released == ["short-gather", "short-dispatch", "dispatch", "full"]
        assert rt._controller is full and restored == [full, full] and switches == [True, False]
        return

    rt.capture_trace(None)
    assert rt._trace_captured and rt._controller is full
    assert forwards == [(controller, True) for controller in tails]
    assert rt._chunk_trace_controller(0, 2560) is full
    assert rt._chunk_trace_controller(32, 64) is full
    assert rt._chunk_trace_controller(0, None) is full
    deep = full if mode == "gather" else dispatch
    assert rt._chunk_trace_controller(None, None) is deep
    assert rt._chunk_trace_controller(5120, 7680) is deep
    if mode == "limited":
        assert not tails and not rt._tail_traces and rt._chunk_trace_controller(0, 1) is full
    else:
        assert len(tails) == (1 if mode == "gather" else 2)
        assert rt._chunk_trace_controller(0, 1) is tails[0]
        assert rt._chunk_trace_controller(5120, 5121) is tails[-1]
        assert switches == ([] if mode == "gather" else [True, False])
        assert restored == [full] * len(tails)
    rt.release_captures()
    assert rt._tail_traces is None and not rt._trace_captured
    assert len(released) == len(tails) + 1 + int(mode != "gather")


def test_trace_accepts_only_its_registered_ack_service(adapter, monkeypatch, expect_error):
    from models.demos.deepseek_v3_d_p.tt.tt_prefill_runtime import TtPrefillRuntime

    params = replace(stage_params(0, 1), use_trace=True)
    runtime = FlashRuntime.__new__(FlashRuntime)
    runtime.model = SimpleNamespace(stage=adapter.stage_for(adapter.load_hf_config(), params))
    runtime.config = params
    runtime.compiled = runtime._trace_captured = True
    runtime._state = state = StageState(None, None)
    ends = state.live_prefixes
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
            runtime.prefill_chunk(None, state, **pos, d2h_service=object(), metadata_msg=record)
        with expect_error(ValueError, "socket metadata"):
            runtime.prefill_chunk(None, state, **pos, d2h_service=service)
        runtime.prefill_chunk(None, state, **pos, d2h_service=service, metadata_msg=record)
    # Only the whole-chunk trace updates the prefix here. The eager control is stubbed.
    assert state.live_prefixes is ends and ends == {1: 2560}
    assert events == [("replay", service, record), ("stage", record), ("eager", service, persistent)]


@pytest.mark.parametrize("with_service", [False, True])
def test_packed_trace_replays_chunk_aligned_lanes(adapter, monkeypatch, expect_error, with_service):
    from models.demos.deepseek_v3_d_p.tt.tt_prefill_runtime import TtPrefillRuntime

    rt = FlashRuntime.__new__(FlashRuntime)
    rt.config = replace(stage_params(0, 4), use_trace=True)
    rt.model = SimpleNamespace(stage=adapter.stage_for(adapter.load_hf_config(), rt.config))
    rt.compiled = rt._trace_captured = True
    rt._state = state = StageState(None, None)
    service = rt._trace_d2h_service = object() if with_service else None
    rt._trace_input, rt._trace_metadata_msg, rt._trace_output = object(), object(), None
    events = []
    record = object()

    def replay(self, x, state, chunks, request, destination, *, metadata_msg):
        assert destination is service and metadata_msg is record
        events.append(("replay", chunks))

    def eager(x, state, chunks, destination, page):
        assert x is rt._trace_input and destination is service and page is rt._trace_metadata_msg
        _, updated = rt._validated_prefixes(chunks)
        state.live_prefixes.update(updated)
        events.append(("tail", chunks))

    monkeypatch.setattr(TtPrefillRuntime, "prefill_forward", replay)
    monkeypatch.setattr(rt, "_write_packed_ack_records", lambda chunks: events.append(("state", chunks)))
    monkeypatch.setattr(rt, "_stage_packed", lambda x, chunks, msg: events.append(("stage", msg)))
    monkeypatch.setattr(rt, "_run", eager)

    def run(chunks, *, msg=record, dst=service):
        rt.prefill_forward(None, state, chunks, metadata_msg=msg, d2h_service=dst)

    full = [PrefillChunk(1, 0, 2560), PrefillChunk(1, 2560, 5120), PrefillChunk(2, 0, 2560), EMPTY_CHUNK]
    for chunks in (full, [PrefillChunk(1, 0, 31)] + [EMPTY_CHUNK] * 3):
        with expect_error(ValueError, "pre-registered completion transport"):
            run(chunks, dst=object())
        with expect_error(ValueError, "socket metadata"):
            run(chunks, msg=None)
    with expect_error(ValueError, "Forward width"):
        run(full[:1])
    assert not events and not state.live_prefixes
    ends = state.live_prefixes
    run(full)
    assert state.live_prefixes is ends and ends == {1: 5120, 2: 2560}
    assert events == ([] if with_service else [("state", full)]) + [("replay", full)]
    with expect_error(ValueError, "multiple of 32"):
        run([PrefillChunk(1, 5121, 7681)] + [EMPTY_CHUNK] * 3)
    assert state.live_prefixes == {1: 5120, 2: 2560}
    events.clear()
    short = [PrefillChunk(1, 5120, 5152)] + [EMPTY_CHUNK] * 3
    run(short)
    assert events == ([] if with_service else [("state", short)]) + [("replay", short)]
    events.clear()
    inside = [PrefillChunk(1, 5152, 7712)] + [EMPTY_CHUNK] * 3
    run(inside)
    assert events == [("stage", record), ("tail", inside)]


@pytest.mark.parametrize("tail", [False, True])
def test_traced_f1_acks_start_at_capture(monkeypatch, tail):
    from models.demos.nemochonk_flash_422b_a24b_preview.tt import runtime

    rt = FlashRuntime.__new__(FlashRuntime)
    rt.config = replace(stage_params(0, 1), use_trace=True)
    rt.compiled = rt._trace_captured = False
    rt.mesh_device = object()
    rt._trace_input = object()
    rt._trace_metadata = SimpleNamespace(scalars=object())
    rt._trace_metadata_msg = object()
    rt._controller = SimpleNamespace(has_layer_ack=lambda: False)
    rt._on_layer_complete = None
    service = object()
    rt.set_d2h_ack_service(service)
    sent = []
    monkeypatch.setattr(runtime, "send_layer_ack", lambda **kw: sent.append((kw["d2h_service"], kw["metadata_msg"])))
    monkeypatch.setattr(runtime, "to_planes", lambda y: y)

    def forward(x, kv, *, chunks, device_chunks, on_write, moe_metadata, **kwargs):
        assert device_chunks == [(rt._trace_metadata.scalars, rt._trace_metadata_msg)]
        assert chunks == [PrefillChunk(0, 0, 2559 if tail else 2560)]
        assert moe_metadata is (rt._trace_metadata_msg if tail else None)
        if on_write is not None:
            on_write(0, 0, chunks[0])
        return x, {}

    rt.model = SimpleNamespace(forward=forward)
    rt._forward_flash(None, 1, tail=tail)
    assert not sent
    rt.compiled = True
    rt._forward_flash(None, 1, tail=tail)
    assert sent == [(service, rt._trace_metadata_msg)]


@pytest.mark.parametrize("real", [1, 2, 3, 4])
def test_capture_uses_same_lane_for_state_and_completion(monkeypatch, real, expect_error):
    from models.demos.nemochonk_flash_422b_a24b_preview.tt import runtime

    rt = FlashRuntime.__new__(FlashRuntime)
    rt.config = replace(stage_params(0, 4), use_trace=True)
    rt.mesh_device = object()
    rt._trace_input = object()
    rt._controller = object()
    rt._trace_d2h_service = object()
    rt.compiled = True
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
            assert chunks[lane].is_empty == (lane >= real)
            if lane < real:
                on_write(2, lane, chunks[lane])
        return x, {}

    rt.model = SimpleNamespace(
        forward=forward, packed_trace_skips_empty_positions=runtime.FlashDecoderStage.packed_trace_skips_empty_positions
    )
    assert rt._real_counts_with_empty_tail() == [1, 2, 3]
    if real == 4:
        result = rt._forward_traced(None)
    else:
        result = rt._forward_traced_packed(None, active_chunks=real)
    assert result is rt._trace_input
    assert sent == rt._packed_ack_records[:real]
    for bad in (0, 5):
        with expect_error(ValueError, "live chunks"):
            rt._forward_traced_packed(None, active_chunks=bad)
    assert sent == rt._packed_ack_records[:real]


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
def test_moe_consumes_the_exact_socket_record(chunks, expect_error):
    from models.demos.common.prefill.prefill_chunk import forward_metadata_words
    from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block import forward_words
    from models.demos.nemochonk_flash_422b_a24b_preview.tt.moe import moe_forward_kwargs

    width = len(chunks)
    words = [word & 0xFFFFFFFF for word in forward_metadata_words(chunks, width)]
    assert words == forward_words(chunks, width)
    record = _socket_record(width)
    assert len(words) == record.shape[-1]
    assert moe_forward_kwargs(chunks, record) == dict(forward_chunks=width, forward_metadata=record)
    assert moe_forward_kwargs(chunks) == dict(forward_chunks=width, chunks=chunks)
    for incompatible in (
        _socket_record(width, storage_type=lambda: None),
        _socket_record(width, shape=(1, 1, 1, 1)),
        _socket_record(width, dtype=ttnn.bfloat16),
        _socket_record(width, layout=ttnn.TILE_LAYOUT),
        _socket_record(width, memory_config=lambda: ttnn.L1_MEMORY_CONFIG),
    ):
        with expect_error(ValueError, "MoE metadata"):
            moe_forward_kwargs(chunks, incompatible)


def test_moe_stage_reuses_one_record_then_clears_it_for_full_f1(adapter):
    from models.demos.nemochonk_flash_422b_a24b_preview.tt.decoder import FlashDecoderStage

    seen = []

    def layer(streams, state, **kwargs):
        seen.append(kwargs["moe_kwargs"])
        return streams

    dec = FlashDecoderStage.__new__(FlashDecoderStage)
    dec.embedding = None
    dec.kv_only_last_layer = False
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


@pytest.mark.parametrize("live", [1, 2, 3, 4])
@pytest.mark.parametrize("tap", [False, True])
def test_compact_forward_keeps_the_wire_and_user_map(adapter, monkeypatch, live, tap):
    from models.demos.nemochonk_flash_422b_a24b_preview.tt import decoder

    dec = decoder.FlashDecoderStage.__new__(decoder.FlashDecoderStage)
    dec.embedding = None
    dec.kv_only_last_layer = False
    dec.stage = adapter.stage_for(adapter.load_hf_config(), stage_params(0, 4))
    height = 4 if tap else live
    streams = SimpleNamespace(dtype=ttnn.bfloat16, shape=(1, 1, 4 * 640, 4224))
    prefix = SimpleNamespace(dtype=ttnn.bfloat16, shape=(1, 1, height * 640, 4224))
    moves = []

    def crop(x, rows):
        assert x is streams and rows == height * 640
        moves.append("crop")
        return prefix

    def restore(x, rows):
        assert x is prefix and rows == 4 * 640
        moves.append("pad")
        return streams

    monkeypatch.setattr(decoder, "activation_prefix", crop)
    monkeypatch.setattr(decoder, "pad_activation", restore)

    chunks = [PrefillChunk(i, 0, 2560 if i < live - 1 else 13) for i in range(live)] + [EMPTY_CHUNK] * (4 - live)
    metadata = _socket_record(4)

    def observe(x, state, **kwargs):
        assert kwargs["chunks"] == chunks[:height]
        assert x is (prefix if height < 4 else streams)
        ffn = kwargs["moe_kwargs"]
        assert ffn["forward_metadata"] is metadata
        assert ffn["forward_chunks"] == 4
        assert ffn.get("active_chunks", 4) == live
        assert ffn.get("residual_chunks", 4) == height
        return x

    dec.layers = [observe] * 26
    taps = []
    output, offsets = dec.forward(
        streams,
        None,
        chunks=chunks,
        prefix_lengths={15: 2560, **dict.fromkeys(range(live), 0)},
        moe_metadata=metadata,
        after_layer=(lambda i, h: taps.append(h)) if tap else None,
    )
    assert output is streams
    assert offsets == {15: 2560, **{c.slot_id: c.actual_end for c in chunks[:live]}}
    assert moves == (["crop", "pad"] if height < 4 else [])
    assert taps == ([streams] * 26 if tap else [])
