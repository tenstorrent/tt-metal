# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host-only regression checks for explicit prefill selection and lazy adapter imports."""

import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from models.demos.common.prefill.adapter import ADAPTER_PATHS, get_adapter, selected_adapter, validate_manifest_model
from models.demos.deepseek_v3_d_p.tests.prefill_cases import TWO_STAGE_MODELS

SUPPORTED = {
    "glm_5_3",
    "glm_5_4",
    "kimi_k3",
    "kimi_k3_1",
    "mistral_5_flash",
    "mistral_large_4",
    "llama_3p1_8b",
    "gpt_oss_d_p",
    "minimax_m3",
}
DEMOS = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize("model", TWO_STAGE_MODELS)
def test_two_stage_profile(model, monkeypatch, expect_error):
    """Drive both ranks through the real manifest, binding and runtime configuration without weights."""
    import ttnn
    from models.demos.common.prefill.runners.runner_utils import compute_layer_split
    from models.demos.deepseek_v3_d_p.tests.prefill_cases import get_case
    from models.demos.deepseek_v3_d_p.tt.moe_impl import moe_block_fabric_payload_size

    monkeypatch.delenv("MOE_BLOCK_SPLIT_ROWS", raising=False)
    case = get_case(model)
    spec = case.STAGE
    if config := getattr(case, "CONFIG", None):
        monkeypatch.setenv("PREFILL_HF_MODEL", str(config))
    adapter = get_adapter(model)
    assert adapter.model_config.NUM_LAYERS == sum(spec.layers)
    assert adapter.pipeline_activation_planes(spec.layers[0]) == spec.planes
    assert adapter.d2d_relay_default is spec.relay and adapter.verify_layer_completions is spec.verify
    assert adapter.fabric_payload_size() == spec.payload
    assert adapter.l1_small_size == spec.small_l1
    packet = moe_block_fabric_payload_size(adapter.model_config, spec.payload)
    device = spec.device_params()
    assert device["fabric_config"] == ttnn.FabricConfig.FABRIC_2D_TORUS_X
    assert device["fabric_router_config"].max_packet_payload_size_bytes == packet
    for width in spec.slots:
        env = spec.env(width)
        assert all(isinstance(v, str) for v in env.values())
        assert env["PREFILL_MODEL"] == model and env["PREFILL_LAYER_ACK_D2H"] == "1"
        assert "PREFILL_SP_AXIS" not in env
        assert int(env.get("PREFILL_FORWARD_TOKENS_BUDGET", env["PREFILL_CHUNK_SIZE"])) == 2560 * width
        monkeypatch.setenv("PREFILL_PP_LAYER_COUNTS", env["PREFILL_PP_LAYER_COUNTS"])
        monkeypatch.setattr(ttnn, "get_fabric_config", lambda _: ttnn.FabricConfig.FABRIC_2D_TORUS_X)
        depth = sum(spec.layers)
        assert compute_layer_split(depth, 2, adapter.layer_split_boundaries(depth)) == [
            (0, spec.layers[0]),
            (spec.layers[0], spec.layers[1]),
        ]
        for rank in (0, 1):
            params = spec.params(rank, width)
            assert params.mesh_shape == (4, 4) and params.num_users == spec.slots[width]
            assert params.use_trace and params.chunk_size == 2560 and params.max_seq_len == 1_064_960
            hf = adapter.load_hf_config()
            eager = replace(params, use_trace=False)
            assert case.stage_slots(adapter, hf, params) == case.stage_slots(adapter, hf, eager)
            for changes, reason in case.invalid_stage_params(params):
                with expect_error(ValueError, reason):
                    case.stage_slots(adapter, hf, replace(eager, **changes))
            rt, calls, expected = case.build_runtime(adapter, params, monkeypatch)
            assert calls == expected
            c = rt.config
            assert c.topology == (ttnn.Topology.Linear, ttnn.Topology.Ring) and c.forward_chunks == width
            assert c.tp_shard_kv and not c.build_missing_cache
            assert c.routed_expert_weights_dtype == ttnn.bfloat4_b
            assert c.routed_expert_activations_dtype == c.shared_expert_weights_dtype == ttnn.bfloat8_b
            assert c.sparse_kv_cache_format == adapter.default_sparse_kv_cache_format
            assert c.gate_fallback_mode.name == spec.gate
            assert adapter.moe_impl == "block" and c.moe_impl == case.RUNTIME_MOE_IMPL


def test_serving_inventory(monkeypatch, expect_error):
    monkeypatch.delenv("PREFILL_MODEL", raising=False)
    with expect_error(ValueError, "Set PREFILL_MODEL"):
        selected_adapter()
    assert set(ADAPTER_PATHS) == SUPPORTED
    manifests = sorted((DEMOS / "deepseek_v3_d_p/tt/runners/manifests").glob("*.json"))
    assert manifests
    for path in manifests:
        manifest = json.loads(path.read_text())
        assert manifest["env"]["PREFILL_MODEL"] in SUPPORTED, path
        validate_manifest_model(manifest)


@pytest.mark.parametrize("name", sorted(SUPPORTED))
def test_clean_adapter_import(name):
    env = {k: v for k, v in os.environ.items() if k not in ("PREFILL_MANIFEST", "PREFILL_MODEL")}
    subprocess.run(
        [
            sys.executable,
            "-c",
            "from models.demos.common.prefill.adapter import get_adapter; "
            "import sys; assert get_adapter(sys.argv[1]).name == sys.argv[1]",
            name,
        ],
        cwd=DEMOS.parents[1],
        env=env,
        check=True,
        timeout=90,
    )


@pytest.mark.parametrize(
    "name",
    [
        "deepseek_v3_d_p",
        "deepseek_v32",
        "deepseek_v4_flash",
        "deepseek_v4_pro",
        "gemma4_d_p",
        "glm_5_2",
        "kimi_k2_7",
        "kimi_k2_6",
        "minimax_m2_7",
    ],
)
def test_retired_models_fail_before_loading_weights(monkeypatch, name, expect_error):
    monkeypatch.delenv("PREFILL_MODEL", raising=False)
    with expect_error(KeyError, "Unknown PREFILL_MODEL"):
        get_adapter(name)
    with expect_error(ValueError, "Unknown PREFILL_MODEL"):
        validate_manifest_model({"env": {"PREFILL_MODEL": name}})
    with expect_error(ValueError, "Unknown PREFILL_MODEL"):
        validate_manifest_model({"model": {"variant": name}})


def test_explicit_model_must_match_manifest(monkeypatch, expect_error):
    monkeypatch.setenv("PREFILL_MODEL", "kimi_k3")
    with expect_error(ValueError, "Conflicting PREFILL_MODEL"):
        validate_manifest_model({"env": {"PREFILL_MODEL": "glm_5_3"}})
    validate_manifest_model({"model": {"variant": "kimi_k3"}})


def test_drafter_taps_come_from_the_checkpoint(expect_error):
    from types import SimpleNamespace

    from models.demos.deepseek_v3_d_p.tt.dflash_prefill.dflash_drafter_config import DFlashDrafterConfig

    config = SimpleNamespace(
        architectures=["DSparkDraftModel"],
        hidden_size=256,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=5,
        num_target_layers=93,
        rms_norm_eps=1e-6,
    )
    with expect_error(ValueError, "target_layer_ids"):
        DFlashDrafterConfig.from_hf_config(config)
    config.dflash_config = {"target_layer_ids": [7, 23, 51, 67, 83]}
    drafter = DFlashDrafterConfig.from_hf_config(config)
    assert drafter.is_dspark
    assert drafter.target_layer_ids == (7, 23, 51, 67, 83)
    assert drafter.target_feature_size == 5 * config.hidden_size
