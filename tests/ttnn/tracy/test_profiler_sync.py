# SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import os
import subprocess
import sys

import pytest
import torch
from loguru import logger

import ttnn


def test_with_ops(device):
    torch.manual_seed(0)

    m = 1024
    k = 1024
    n = 1024
    torch_a = torch.randn((m, k), dtype=torch.bfloat16)
    torch_b = torch.randn((k, n), dtype=torch.bfloat16)
    a = ttnn.from_torch(torch_a, layout=ttnn.TILE_LAYOUT, device=device)
    b = ttnn.from_torch(torch_b, layout=ttnn.TILE_LAYOUT, device=device)

    output = a @ b
    output = a @ b

    output = ttnn.to_layout(output, ttnn.ROW_MAJOR_LAYOUT)

    a = ttnn.from_torch(torch_a)
    b = ttnn.from_torch(torch_b)

    a = ttnn.to_device(a, device, memory_config=ttnn.L1_MEMORY_CONFIG)
    b = ttnn.to_device(b, device, memory_config=ttnn.L1_MEMORY_CONFIG)

    a = ttnn.to_layout(a, ttnn.TILE_LAYOUT)
    b = ttnn.to_layout(b, ttnn.TILE_LAYOUT)

    output = ttnn.matmul(a, b, memory_config=ttnn.L1_MEMORY_CONFIG, core_grid=ttnn.CoreGrid(y=8, x=8))

    output = ttnn.matmul(a, b, memory_config=ttnn.L1_MEMORY_CONFIG, core_grid=ttnn.CoreGrid(y=8, x=8))


def test_mesh_device(
    mesh_device,
):
    logger.debug("Testing Mesh Device")


@pytest.mark.skipif(not os.environ.get("TT_METAL_SIMULATOR"), reason="Requires ttsim")
def test_profiler_sync_acknowledges_samples(tmp_path):
    if ttnn.get_arch_name() == "quasar":
        pytest.skip("Host-device profiler sync is unsupported on Quasar")
    if ttnn.get_arch_name() == "blackhole":
        pytest.skip(
            "BRISC reports done before its profiler flush ends. On the Blackhole simulator the host then rewrites "
            "the control buffer mid-flush and BRISC issues a zero-length NoC write, which the simulator rejects (#68436)"
        )

    env = {
        **os.environ,
        "TT_METAL_SLOW_DISPATCH_MODE": "1",
        "TT_METAL_DEVICE_PROFILER": "1",
        "TT_METAL_PROFILER_SYNC": "1",
        "TT_METAL_PROFILER_DIR": str(tmp_path),
    }
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import ttnn; mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1)); ttnn.close_mesh_device(mesh)",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    samples = (tmp_path / ".logs" / "sync_device_info.csv").read_text().splitlines()
    assert len(samples) == 1 + 2 * 249
