# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Run Blaze reference MoEs on the same 4×4 stage as Flash, with F1 and F4."""

import pytest

import ttnn
from models.demos.deepseek_v3_d_p.tests.moe_block.test_moe_block_models import BlockCase, _parametrize, _setup
from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block_ffn import release_blocks
from models.demos.nemochonk_flash_422b_a24b_preview.tests.perf.measure_moe import measure_moe


@_parametrize(
    [
        BlockCase(model, "4x4", 2560 * width, chunks=tuple((s, 0, 2560) for s in range(width)) if width > 1 else None)
        for model in ("glm53", "mistral_large_4_stage", "kimi_k3_1")
        for width in (1, 4)
    ]
)
@pytest.mark.timeout(1200)
def test_comparison(case, mesh_device, device_params):
    try:
        run = _setup(case, mesh_device)
        ttnn.deallocate(run())
        eager, timings, other, output = measure_moe(run, mesh_device)
        print(
            "Flash match",
            case.model,
            case.chunk,
            eager,
            timings,
            sum(timings.values()) / 1000,
            "other_us_per_replay",
            other,
        )
        ttnn.deallocate(output)
    finally:
        release_blocks(mesh_device)
