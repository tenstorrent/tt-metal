# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Exercise Blaze selection, metadata validation and completion transport without a device."""

import json
from types import SimpleNamespace

import pytest

import ttnn
from models.demos.common.prefill.adapter import get_adapter
from models.demos.common.prefill.prefill_chunk import EMPTY_CHUNK, PrefillChunk
from models.demos.deepseek_v3_d_p.tests.prefill_cases.mistral_5_flash import (
    CONFIG,
    STAGE,
    build_runtime,
    completion_layer,
)
from models.demos.deepseek_v3_d_p.tt.runners.kv_caches import HybridKvCaches


@pytest.fixture
def adapter(monkeypatch):
    monkeypatch.setenv("PREFILL_HF_MODEL", str(CONFIG))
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


@pytest.fixture
def build(adapter, monkeypatch):
    monkeypatch.setattr(ttnn, "get_fabric_config", lambda _: ttnn.FabricConfig.FABRIC_2D_TORUS_X)

    def make(width, *, trace=False):
        return build_runtime(adapter, STAGE.params(0, width, num_users=16, use_trace=trace), monkeypatch)[0]

    return make


@pytest.mark.parametrize("width", [1, 4])
def test_rejects_unwrapped_fabric(build, width, monkeypatch, expect_error):
    monkeypatch.setattr(ttnn, "get_fabric_config", lambda _: ttnn.FabricConfig.FABRIC_2D)
    with expect_error(ValueError, "Y line and X ring"):
        build(width)


@pytest.mark.parametrize("width", [1, 4])
def test_rejects_unbound_replay(build, expect_error, width):
    rt = build(width, trace=True)
    rt._bind_cache(HybridKvCaches(None, None))
    assert rt._compiled_cache() is None
    state = HybridKvCaches(None, None)
    rt._bind_cache(state)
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
    assert not rt.live_prefixes and not hasattr(state, "live_prefixes")


@pytest.mark.parametrize("width", [1, 4])
def test_rejects_unowned_slots_and_ambiguous_completion(build, width, expect_error):
    rt = build(width)
    state = HybridKvCaches(None, None)
    log = SimpleNamespace(events=[])
    rt.model = completion_layer(rt, state, log)
    rt.compiled = True
    rt.set_layer_completion_sink(object())
    with expect_error(ValueError, "completion transport"):
        rt.prefill_forward(None, state, [PrefillChunk(1, 0, 31)] + [EMPTY_CHUNK] * (width - 1), d2h_service=object())
    with expect_error(ValueError, "Unowned slot"):
        rt.prefill_forward(None, state, [PrefillChunk(1, 32, 64)] + [EMPTY_CHUNK] * (width - 1))
    assert not log.events and not rt.live_prefixes
    if width > 1:
        for n in (0, width + 1):
            with expect_error(ValueError, "live chunks"):
                rt._forward_traced_packed(state, active_chunks=n)
