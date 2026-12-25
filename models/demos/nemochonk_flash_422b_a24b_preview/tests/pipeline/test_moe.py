# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Measure all F1 MoEs through the Blaze loader on both physical 4×4 stages together."""

import os
from pathlib import Path

import pytest
import torch

import ttnn
from models.demos.common.prefill.runners import prefill_runner as runner
from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block_ffn import release_blocks
from models.demos.deepseek_v3_d_p.utils.smbus_telemetry import require_high_power
from models.demos.nemochonk_flash_422b_a24b_preview.reference.config import load_config, moe_layers
from models.demos.nemochonk_flash_422b_a24b_preview.reference.model import NemoChonkReference
from models.demos.nemochonk_flash_422b_a24b_preview.scripts.block_inputs import load_inputs
from models.demos.nemochonk_flash_422b_a24b_preview.scripts.qualify_blocks import serving_moe_inputs
from models.demos.nemochonk_flash_422b_a24b_preview.tests.perf.block_limits import check_budgets
from models.demos.nemochonk_flash_422b_a24b_preview.tests.perf.measure_block import measure_moe_case, record_block
from models.demos.nemochonk_flash_422b_a24b_preview.tt.model_config import FlashConfig
from models.demos.nemochonk_flash_422b_a24b_preview.tt.moe import FlashMoE
from models.demos.nemochonk_flash_422b_a24b_preview.tt.routed_source import serving_conversion, trial_source
from models.demos.nemochonk_flash_422b_a24b_preview.tt.stage import CHUNK, FlashStage
from models.demos.nemochonk_flash_422b_a24b_preview.tt.weight_cache import claim_routed_cache
from tt_py_test_utils_common.realtime_profiler_utils import require_realtime_profiler


def _measure_layer(mesh, stage, root, layer, mode, groups, results, failures):
    ref = NemoChonkReference({"paths.hf": str(root), "reference.weight_dtype": "bfloat16"}, layers=[layer])
    try:
        folder = runner.ADAPTER.weight_cache_path(tuple(mesh.shape), runner.SP_AXIS)
        if folder is not None:
            folder = claim_routed_cache(folder, ref.ckpt, mesh.arch())
        moe = FlashMoE(
            mesh,
            layer,
            ref.w[layer],
            cache_path=folder,
            combine_landing=stage.combine_landing,
            pin_two_experts=stage.pin_two_experts(routed_bf8=False),
            routed_conversion=mode,
            balance_experts=os.environ.get("M5_MOE_BALANCE", str(int(stage.balance_experts(mode)))) == "1",
        )
        block = moe._block(CHUNK, 1)
        moe._weights(block)
        assert not moe.options.routed_bf8 and not moe.options.up_residual_experts
        layout = moe._routed_layout(block)
        assert layout["down_ksplit"] == 8 and not layout.get("down_residual_k_blocks")
        for path, starts, manifest in groups:
            for start in starts:
                v, source = load_inputs(path, root, layer, start)
                assert source == manifest["records"][f"{start}-L{layer}"]
                # Keep loading, packing and the wait for the other rank outside the timers.
                ttnn.synchronize_device(mesh)
                ttnn.distributed_context_barrier()
                row = measure_moe_case(
                    mesh,
                    moe,
                    layer,
                    start,
                    source,
                    runner._FABRIC_PAYLOAD_SIZE,
                    v["shortcut"],
                    v["ffn_norm"],
                    v["router"],
                    v["shared_out"] + v["routed_out"],
                    packed=None,
                    conversion=mode or "plain",
                )
                row.update(serving_conversion=mode or "plain", relay_requested=runner.D2D_RELAY)
                misses = []
                record_block(row, results, misses)
                failures.extend((layer, *miss) for miss in misses)
    finally:
        ref.ckpt.close()


# A cold run converts and uploads 18 complete expert layers per rank.
@pytest.mark.timeout(7200)
@torch.inference_mode()
def test_serving_moe(monkeypatch):
    assert runner.ADAPTER.name == "mistral_5_flash"
    assert runner.NUM_USERS == 16 and runner.FORWARD_CHUNKS == 1
    assert runner._FABRIC_PAYLOAD_SIZE == FlashConfig.FABRIC_PAYLOAD_SIZE
    assert runner.D2D_RELAY and not FlashConfig.ROUTED_BF8
    assert os.getenv("MOE_PERF_BARRIER", "1") == "1"
    assert not trial_source(os.environ), "Run the serving test without references that override the weight source"
    mode = serving_conversion(os.environ)
    assert mode in (None, "projected")
    root = Path(os.environ["M5_CHECKPOINT"])
    cfg = load_config(root)
    groups = serving_moe_inputs(cfg, root, os.environ)
    if not ttnn.distributed_context_is_initialized():
        ttnn.init_distributed_context()
    assert int(ttnn.distributed_context_get_size()) == 2
    rank = int(ttnn.distributed_context_get_rank())
    layers = moe_layers(cfg, rank)
    assert len(layers) == len(moe_layers(cfg, 1 - rank)) == 18
    stage = FlashStage.build(cfg, rank, forward_chunks=1, users=16)
    monkeypatch.setattr(runner, "_TRACE_REGION_SIZE", 256 << 20)
    results, failures = [], []
    with runner._runner_mesh(rank, 2) as mesh:
        require_high_power("Flash serving MoE")
        require_realtime_profiler("Flash serving MoE")
        try:
            for layer in layers:
                _measure_layer(mesh, stage, root, layer, mode, groups, results, failures)
            ttnn.distributed_context_barrier()
        finally:
            release_blocks(mesh)
    assert len(results) == len(layers) * 4
    if failures:
        print(f"Flash MoE rank={rank} original checkpoint misses {failures}", flush=True)
    check_budgets(results)
    assert not failures, failures
