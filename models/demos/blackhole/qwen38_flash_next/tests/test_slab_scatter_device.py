# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The residual write of a prefill slab from the devices' partial sums (ttnn/fused/slab_scatter) against torch, call after call.

Run: QWEN38_FUSED_DEVICE_TEST=1 pytest <this file> -s"""

import os
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.common.utility_functions import run_for_blackhole
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS, HIDDEN_SIZE, upload
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import slab_scatter

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1",
    reason="a device test: set QWEN38_FUSED_DEVICE_TEST=1 on a held four-chip line (the no-device sets are masked)",
)


def _sharded(mesh, host, dim, dtype, memory=ttnn.DRAM_MEMORY_CONFIG):
    mapper = ttnn.ShardTensor2dMesh(mesh, mesh_shape=MESH_SHAPE, dims=(None, dim))
    return ttnn.from_torch(
        host.to(torch.bfloat16),
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=memory,
        mesh_mapper=mapper,
    )


@run_for_blackhole()
@pytest.mark.timeout(600)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
def test_write_partial(mesh_device):
    mesh = mesh_device
    if not slab_scatter.prepare(mesh):
        pytest.skip("needs four devices with two links between neighbours")
    generator = torch.Generator().manual_seed(1)
    random = lambda *shape: torch.randn(*shape, generator=generator).to(torch.bfloat16)
    dram, l1 = ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG
    for rows, dtype, memory, limit in (
        (8192, ttnn.bfloat8_b, dram, 0.009), (2048, ttnn.bfloat8_b, l1, 0.009), (2048, ttnn.bfloat16, dram, 0.004), (512, ttnn.bfloat8_b, l1, 0.009),
    ):  # fmt: skip
        parts, residual, coef = random(4, 1, rows, HIDDEN_SIZE), random(1, 4, rows, HIDDEN_SIZE), random(1, 4, rows, 1)
        inputs = (
            _sharded(mesh, residual, 3, ttnn.bfloat16, memory),
            _sharded(mesh, parts, 0, dtype),
            upload(mesh, coef, ttnn.bfloat16),
        )
        want = residual.float() + parts.float().sum(0, keepdim=True) * coef.float()
        calls, started = 21, time.perf_counter()
        for call in range(calls):
            out = slab_scatter.write_partial(*inputs, memory_config=memory)
            if call in (0, 1, calls - 1):
                got = torch.cat([ttnn.to_torch(t).float() for t in ttnn.get_device_tensors(out)], dim=-1)
                error = [((g - w).norm() / w.norm()).item() for g, w in zip(got.split(640, -1), want.split(640, -1))]
                logger.info(f"SLAB scatter {rows} rows {dtype} call {call}: errors {[round(e, 5) for e in error]}")
                assert max(error) < limit
            if call == 1:
                started = time.perf_counter()
            ttnn.deallocate(out)
        ttnn.synchronize_device(mesh)
        logger.info(
            f"SLAB scatter {rows} rows {dtype}: {(time.perf_counter() - started) * 1e3 / (calls - 2):.3f} ms a call"
        )
        for tensor in inputs:
            ttnn.deallocate(tensor)
