# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Device-perf bench for g6_split: the perf-flagged production case only (BB-22).

Run under the profiler:
    scripts/run_safe_pytest.sh --profile --no-py-zones \
        tests/ttnn/unit_tests/operations/g6_split/test_g6_split_perf_bench.py
then read DEVICE KERNEL DURATION [ns] of the GenericOpDeviceOperation row.
Roofline: 15.89 MB read + 15.89 MB write of DRAM.
"""

import pytest
import torch

import ttnn
from ttnn.operations.g6_split import g6_split


@pytest.mark.parametrize(
    "shape,split_size,dim",
    [((1, 1, 32, 248320), 62080, 3), ((1, 1, 32, 248320), 248320, 3)],
    ids=["prod", "prod_k1"],
)
def test_g6_split_perf(device, shape, split_size, dim):
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=torch.float32).to(torch.bfloat16)
    x_tt = ttnn.from_torch(
        x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    for _ in range(3):
        out = g6_split(x_tt, split_size, dim=dim)
    ttnn.synchronize_device(device)
    ref = torch.split(x, split_size, dim)
    for piece, r in zip(out, ref):
        assert torch.equal(ttnn.to_torch(piece).view(torch.int16), r.contiguous().view(torch.int16))
