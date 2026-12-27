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
from models.demos.deepseek_v3_d_p.tests.mistral_5_flash.mesh import stage_params
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash import runtime
from models.demos.deepseek_v3_d_p.tt.runners.kv_caches import HybridKvCaches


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
    assert adapter.pipeline_activation_planes(26) == 3
    assert adapter.d2d_relay_default
    assert compute_layer_split(52, 2, adapter.layer_split_boundaries(52)) == [(0, 26), (26, 26)]
    assert adapter.fabric_payload_size() == 7232 and adapter.l1_small_size == 12288
    for rank in (0, 1):
        adapter.stage_for(hf, replace(stage_params(rank, 1), use_trace=True))
        p = stage_params(rank, 4)
        stage = adapter.stage_for(hf, p)
        assert adapter.stage_for(hf, replace(p, use_trace=True)).token_slots() == stage.token_slots()
        for changes, reason in [
            (dict(sp_axis=1, tp_axis=0), "26-layer"),
            (dict(first_layer_idx=25), "boundary"),
            (dict(num_links=1), "two fabric links"),
            (dict(tp_shard_kv=False), "TP-sharded"),
            (dict(indexer_cache_dtype=ttnn.bfloat16), "BFP8_B"),
            (dict(mtp_levels=1), "text prefill"),
            (dict(max_seq_len=1048576), "padded"),
        ]:
            with expect_error(ValueError, reason):
                adapter.stage_for(hf, replace(p, **changes))

    with expect_error(ValueError, "Only the final"):
        adapter.stage_for(hf, replace(stage_params(0, 4), kv_only_last_layer=True))


@pytest.fixture
def build(adapter, monkeypatch):
    """Keep Blaze's constructor and stage checks. Stub only the device and layer weights."""
    hf = adapter.load_hf_config()
    monkeypatch.setattr(ttnn, "get_fabric_config", lambda _: ttnn.FabricConfig.FABRIC_2D_TORUS_X)

    def make(width, *, trace=False):
        params = replace(stage_params(0, width), use_trace=trace)
        model = SimpleNamespace(stage=adapter.stage_for(hf, params))
        from models.demos.deepseek_v3_d_p.utils.weight_cache_dump import weight_cache_dump_mode

        def make_stage(mesh, weights, rank, *, users, forward_chunks, kv_only_last_layer, cache_path):
            assert weight_cache_dump_mode() == ttnn.DumpTensorMode.LOCAL
            assert weights is hf and rank == 0 and users == params.num_users and forward_chunks == width
            return model

        monkeypatch.setattr(runtime, "FlashWeights", lambda path: hf)
        monkeypatch.setattr(runtime.FlashRuntime, "MODEL_CLS", staticmethod(make_stage))
        return adapter.build_runtime(mesh_device=object(), hf_config=hf, params=params)

    return make


@pytest.mark.parametrize("width", [1, 4])
def test_runtime_contract(build, adapter, width, monkeypatch, expect_error):
    rt = build(width)
    assert rt.config.topology == (ttnn.Topology.Linear, ttnn.Topology.Ring)
    assert rt.config.forward_chunks == width and rt.config.moe_impl == "block"
    assert rt.config.tp_shard_kv and not rt.config.build_missing_cache
    assert rt.config.routed_expert_weights_dtype == ttnn.bfloat4_b
    assert rt.config.routed_expert_activations_dtype == ttnn.bfloat8_b
    assert rt.config.shared_expert_weights_dtype == ttnn.bfloat8_b
    assert rt.config.sparse_kv_cache_format == adapter.default_sparse_kv_cache_format
    assert rt.config.gate_fallback_mode.name == "DEVICE_FP32"
    monkeypatch.setattr(ttnn, "get_fabric_config", lambda _: ttnn.FabricConfig.FABRIC_2D)
    with expect_error(ValueError, "Y line and X ring"):
        build(width)


@pytest.mark.parametrize("width", [1, 4])
def test_rejects_unbound_replay(build, expect_error, width):
    rt = build(width, trace=True)
    rt._state = state = HybridKvCaches(None, None)
    rt.compiled = rt._trace_captured = True
    rt._trace_d2h_service = object()
    chunks = [PrefillChunk(1, 0, 31)] + [EMPTY_CHUNK] * (width - 1)
    with expect_error(ValueError, "different cache"):
        rt.prefill_forward(None, HybridKvCaches(None, None), chunks)
    with expect_error(ValueError, "pre-registered completion transport"):
        rt.prefill_forward(None, state, chunks, d2h_service=object(), metadata_msg=object())
    with expect_error(ValueError, "socket metadata"):
        rt.prefill_forward(None, state, chunks)
    with expect_error(ValueError, "Forward width"):
        rt.prefill_forward(None, state, chunks[:-1], metadata_msg=object())
    assert not state.live_prefixes


@pytest.mark.parametrize("width", [1, 4])
def test_eager_ack_records(build, width, monkeypatch, expect_error):
    rt = build(width)
    rt._state = state = HybridKvCaches(None, None)
    rt.compiled = True
    chunks = [PrefillChunk(1, 0, 2560), PrefillChunk(1, 2560, 2592), PrefillChunk(2, 0, 7), EMPTY_CHUNK][:width]
    events = []

    def forward(x, state, *, chunks, prefix_lengths, on_write, **kwargs):
        next_lengths = rt.model.stage.validate_forward(chunks, prefix_lengths=prefix_lengths)
        for lane, chunk in enumerate(chunks):
            if not chunk.is_empty:
                events.append(("write", lane))
                on_write(3, lane, chunk)
        return x, next_lengths

    rt.model.forward = forward
    service = object()
    monkeypatch.setattr(ttnn, "synchronize_device", lambda _: events.append("sync"))
    rt.set_layer_completion_sink(SimpleNamespace(layers_completed=lambda *args: events.append(args)))
    with expect_error(ValueError, "completion transport"):
        rt.prefill_forward(None, state, chunks, d2h_service=service)
    with expect_error(ValueError, "Unowned slot"):
        rt.prefill_forward(None, state, [PrefillChunk(1, 32, 64)] + [EMPTY_CHUNK] * (width - 1))
    assert not events and not state.live_prefixes
    rt.prefill_forward(None, state, chunks)
    live = [c for c in chunks if not c.is_empty]
    assert events == [
        event
        for i, c in enumerate(live)
        for event in (("write", i), "sync", (3, 4, c.slot_id, c.actual_start, c.actual_end))
    ]
    assert state.live_prefixes == {c.slot_id: c.actual_end for c in live}

    events.clear()
    rt.set_layer_completion_sink(None)
    monkeypatch.setattr(rt, "_ensure_packed_ack_records", lambda: None)
    monkeypatch.setattr(rt, "_write_packed_ack_records", lambda batch: setattr(rt, "_packed_ack_records", batch))
    monkeypatch.setattr(
        ttnn.experimental.deepseek_prefill,
        "outbound_socket_service_sync",
        lambda dst, metadata, ack_layer: events.append((dst, metadata, ack_layer)),
    )
    rt.prefill_forward(None, state, chunks, d2h_service=service, metadata_msg=chunks[0])
    assert events == [event for i, c in enumerate(live) for event in (("write", i), (service, c, 3))]


@pytest.mark.parametrize("width,live", [(1, 1), (4, 1), (4, 2), (4, 3), (4, 4)])
def test_capture_uses_same_lane_for_state_and_completion(build, monkeypatch, width, live, expect_error):
    rt = build(width, trace=True)
    rt._trace_input, rt._trace_metadata_msg = object(), object()
    service = object()
    if width == 1:
        rt.set_d2h_ack_service(service)
    else:
        with expect_error(AssertionError, "AFTER compile"):
            rt.set_d2h_ack_service(service)
    rt._controller = SimpleNamespace(has_layer_ack=lambda: False)
    sent = []
    monkeypatch.setattr(runtime, "send_layer_ack", lambda **kw: sent.append((kw["d2h_service"], kw["metadata_msg"])))
    if width == 1:
        rt._trace_metadata = SimpleNamespace(scalars=object())
        metadata = [rt._trace_metadata]
        records = [rt._trace_metadata_msg]
        padding = rt._trace_metadata_msg
    else:
        rt.model.packed_trace_skips_empty_positions = runtime.FlashDecoderStage.packed_trace_skips_empty_positions
        metadata = rt._packed_metadata = [SimpleNamespace(scalars=object()) for _ in range(width)]
        records = rt._packed_ack_records = [object() for _ in range(width)]
        rt._packed_padding = SimpleNamespace(forward_metadata=object())
        padding = rt._packed_padding.forward_metadata
        assert rt._real_counts_with_empty_tail() == [1, 2, 3]

    def forward(x, kv, *, chunks, prefix_lengths, device_chunks, moe_metadata, on_write, **kwargs):
        assert x is rt._trace_input and moe_metadata is padding
        assert device_chunks == [(meta.scalars, msg) for meta, msg in zip(metadata, records, strict=True)]
        assert len(chunks) == width
        if width == 1:
            assert chunks == [PrefillChunk(0, 0, 2559)]
        for lane, chunk in enumerate(chunks):
            assert chunk.is_empty == (lane >= live)
            if lane < live and on_write:
                on_write(2, lane, chunk)
        return x, {}

    rt.model.forward = forward

    def run():
        return rt._forward_traced(None) if live == width else rt._forward_traced_packed(None, active_chunks=live)

    run()
    assert not sent
    rt.compiled = True
    if width == 4:
        rt.set_d2h_ack_service(service)
    assert run() is rt._trace_input
    if width == 4:
        for bad in (0, 5):
            with expect_error(ValueError, "live chunks"):
                rt._forward_traced_packed(None, active_chunks=bad)
    assert sent == [(service, msg) for msg in records[:live]]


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
    from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.moe import moe_forward_kwargs
    from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block import forward_words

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
