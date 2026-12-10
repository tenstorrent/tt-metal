# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The fused distributed group norm at the shapes the FLUX.2 VAE decoder norms
for a 1024x1024 image: 32 groups and a fused SiLU, the rows split over the 4
devices of mesh axis 1 of a 2x4 mesh. Each shape runs once to build its
program, then `GN_BENCH_REPEATS` (default 20) calls on that warm program.

It gives the median wall time per call and, with the device profiler on
(TT_METAL_DEVICE_PROFILER, TT_METAL_PROFILER_MID_RUN_DUMP and
TT_METAL_PROFILER_CPP_POST_PROCESS), the median device kernel time per call,
the slowest chip's. It uses only the module API that predates the runtime-size
group norm, so the same file times the op before and after it.
"""

from __future__ import annotations

import os
import time

import pytest
import torch
from loguru import logger

import ttnn

from ...layers.normalization import DistributedGroupNorm
from ...parallel.manager import CCLManager
from ...utils.test import line_params

SHAPES = [(128, 512), (256, 512), (512, 512), (512, 256), (1024, 256), (1024, 128)]


@pytest.mark.parametrize(("mesh_device", "device_params"), [[(2, 4), line_params]], indirect=True, ids=["2x4"])
@pytest.mark.parametrize(("side", "channels"), SHAPES, ids=[f"{s}x{s}x{c}" for s, c in SHAPES])
def test_groupnorm_bench_flux2(mesh_device: ttnn.MeshDevice, side: int, channels: int) -> None:
    repeats = int(os.environ.get("GN_BENCH_REPEATS", 20))
    axis = 1
    ccl = CCLManager(mesh_device, num_links=1, topology=ttnn.Topology.Linear)
    torch.manual_seed(0)
    ref = torch.nn.GroupNorm(32, channels, eps=1e-6)
    torch.nn.init.normal_(ref.weight)
    torch.nn.init.normal_(ref.bias)
    norm = DistributedGroupNorm.from_torch(
        ref, mesh_device=mesh_device, cluster_axis=axis, ccl_manager=ccl, activation_fn="silu"
    )
    x = ttnn.from_torch(
        torch.randn(1, side, side, channels),
        device=mesh_device,
        layout=ttnn.TILE_LAYOUT,
        dtype=ttnn.bfloat16,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=[None, 1]),
    )

    profiling = os.environ.get("TT_METAL_DEVICE_PROFILER") == "1"
    norm.forward(x)
    ttnn.synchronize_device(mesh_device)
    if profiling:
        ttnn.ReadDeviceProfiler(mesh_device)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        norm.forward(x)
        ttnn.synchronize_device(mesh_device)
        times.append((time.perf_counter() - t0) * 1e3)
    wall = sorted(times)[len(times) // 2]
    device = ""
    if profiling:
        ttnn.ReadDeviceProfiler(mesh_device)
        per_chip = [
            [
                p.program_analyses_results["DEVICE KERNEL DURATION [ns]"].duration
                for p in sorted(programs, key=lambda p: p.program_execution_uid.runtime_id)
            ]
            for programs in ttnn.get_latest_programs_perf_data().values()
        ]
        per_call = len(per_chip[0]) // repeats
        assert per_call >= 1 and all(len(c) == per_call * repeats for c in per_chip), [len(c) for c in per_chip]
        calls = sorted(max(sum(c[i * per_call : (i + 1) * per_call]) for c in per_chip) / 1e6 for i in range(repeats))
        device = f", device {calls[len(calls) // 2]:.3f} ms ({per_call} programs per call)"
    logger.info(
        f"FLUX2_GN_BENCH {side}x{side}x{channels} rows/dev {side // tuple(mesh_device.shape)[axis]}: "
        f"wall {wall:.3f} ms{device}"
    )
