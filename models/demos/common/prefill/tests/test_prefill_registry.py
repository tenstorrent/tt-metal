# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host-only regression checks for explicit prefill selection and lazy adapter imports."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from models.demos.common.prefill.adapter import ADAPTER_PATHS, get_adapter, selected_adapter, validate_manifest_model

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


@pytest.mark.parametrize(
    "model,first_stage,planes,relay,payload,small_l1,verify",
    [
        ("mistral_large_4", 35, 1, False, 6144, 5696, False),
        ("mistral_5_flash", 26, 3, True, 7232, 12288, True),
    ],
)
def test_two_stage_profile(model, first_stage, planes, relay, payload, small_l1, verify, monkeypatch):
    """Independent pins for both single-Galaxy Mistral adapters."""
    from models.demos.common.prefill.runners.runner_utils import compute_layer_split

    manifest = DEMOS / f"deepseek_v3_d_p/tt/runners/manifests/{model}_4x4.json"
    counts = json.loads(manifest.read_text())["env"]["PREFILL_PP_LAYER_COUNTS"]
    monkeypatch.setenv("PREFILL_PP_LAYER_COUNTS", counts)
    adapter = get_adapter(model)
    depth = adapter.model_config.NUM_LAYERS
    assert compute_layer_split(depth, 2, adapter.layer_split_boundaries(depth)) == [
        (0, first_stage),
        (first_stage, depth - first_stage),
    ]
    assert adapter.pipeline_activation_planes(first_stage) == planes
    assert adapter.d2d_relay_default is relay
    assert adapter.verify_layer_completions is verify
    assert adapter.fabric_payload_size() == payload and adapter.l1_small_size == small_l1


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
