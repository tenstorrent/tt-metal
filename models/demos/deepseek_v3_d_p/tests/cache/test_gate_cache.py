# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0


import shutil
from pathlib import Path

import pytest
import torch

from models.demos.deepseek_v3_d_p.tests.fabric_profiles import fabric2d_device_params
from models.demos.deepseek_v3_d_p.tt.moe.init_helpers import create_gate_weights
from models.demos.deepseek_v3_d_p.tt.moe.tt_moe_gate_prefill import (
    TtMoEGateConfig,
    TtMoEGatePrefill,
    centre_gate_bias,
)
from models.demos.deepseek_v3_d_p.utils.fast_cache_checker import init_checker, report_and_clear
from models.demos.deepseek_v3_d_p.utils.test_utils import adjust_shapes_for_testing

CACHE_DIR = Path("/tmp/DS_PREFILL_gate")


@pytest.fixture(autouse=True)
def cleanup_cache():
    """Clean cache before each test."""
    if CACHE_DIR.exists():
        shutil.rmtree(CACHE_DIR)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    yield
    report_and_clear()


@pytest.mark.parametrize(
    "mesh_device, device_params",
    [
        pytest.param(
            (2, 2),
            fabric2d_device_params(),
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(2, 2), topology="mesh-2x2"),
            id="fabric2d-2x2",
        ),
        pytest.param(
            (8, 4),
            fabric2d_device_params(),
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(8, 4), topology="mesh-8x4"),
            id="fabric2d-8x4",
        ),
    ],
    indirect=["mesh_device", "device_params"],
)
def test_gate_bias_centered_cache(mesh_device, device_params, expect_error):
    """MOE_GATE_BIAS_CENTERED: the bias is cached as bf16(bias - mean) under its own name, the completeness check
    follows the flag, and a cache-only load refuses an uncentred-only cache instead of dumping a placeholder."""
    torch.manual_seed(42)
    config = TtMoEGateConfig(bias_centered=True)
    adjust_shapes_for_testing(config, mesh_device)
    gate_w = create_gate_weights(config.n_routed_experts, config.dim)["weight"]
    # GLM-5.3-like: a large offset with a small spread, which bf16 collapses unless centred.
    bias = 34.0 + 0.14 * torch.randn(config.n_routed_experts, dtype=torch.float32)
    assert bias.to(torch.bfloat16).unique().numel() < 16

    # An uncentred-only cache is incomplete for a centred model, and a cache-only load refuses it.
    legacy_config = TtMoEGateConfig(bias_centered=False)
    adjust_shapes_for_testing(legacy_config, mesh_device)
    TtMoEGatePrefill.build_ttnn_cache(gate_w, bias, legacy_config, mesh_device, CACHE_DIR, "gate")
    init_checker(CACHE_DIR)
    assert TtMoEGatePrefill.check_cache_complete(CACHE_DIR, "gate", bias_centered=False)
    assert not TtMoEGatePrefill.check_cache_complete(CACHE_DIR, "gate", bias_centered=True)
    with expect_error(FileNotFoundError, "mean-centred"):
        TtMoEGatePrefill(config, mesh_device, weight_cache_path=CACHE_DIR, cache_name_prefix="gate")
    assert not list(CACHE_DIR.glob("gate.e_score_correction_bias_centered*")), "refused load must not dump a file"

    TtMoEGatePrefill.build_ttnn_cache(gate_w, bias, config, mesh_device, CACHE_DIR, "gate")
    init_checker(CACHE_DIR)
    assert TtMoEGatePrefill.check_cache_complete(CACHE_DIR, "gate", bias_centered=True)

    loaded = TtMoEGatePrefill._convert_and_cache_gate_weights(
        None, None, config, mesh_device, CACHE_DIR, "gate", device=mesh_device
    )["torch_bias"].reshape(-1)
    expected = centre_gate_bias(bias).to(torch.bfloat16)
    assert torch.equal(loaded.to(torch.bfloat16), expected), "cached bias is not bf16(bias - mean(bias))"
    assert expected.unique().numel() > 4 * bias.to(torch.bfloat16).unique().numel()
    # Same expert ranking as the fp32 bias wherever bf16 can separate it.
    order = torch.argsort(bias, descending=True)
    assert (loaded[order][:-1] >= loaded[order][1:]).all(), "centred bf16 bias reorders experts"


def test_centre_gate_bias_host():
    """Host-only: centring keeps the fp32 ranking exactly and gives bf16 far more distinct values (no device)."""
    torch.manual_seed(0)
    bias = 34.0 + 0.14 * torch.randn(256, dtype=torch.float32)  # GLM-5.3 layer-3 like: large offset, small spread
    centred = centre_gate_bias(bias)
    assert centred.dtype == torch.float32
    assert abs(centred.mean().item()) < 1e-5
    # A constant shift: identical top-k, and identical full order, in fp32.
    assert torch.equal(torch.topk(centred, 8).indices, torch.topk(bias, 8).indices)
    assert torch.equal(torch.argsort(centred), torch.argsort(bias))
    assert torch.allclose(centred - bias, torch.full_like(bias, -bias.mean().item()), atol=1e-5)
    # bf16 collapses the uncentred bias to a handful of values; centred it keeps ~1e-3 resolution.
    assert bias.to(torch.bfloat16).unique().numel() < 16
    assert centred.to(torch.bfloat16).unique().numel() > 4 * bias.to(torch.bfloat16).unique().numel()
