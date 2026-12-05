# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Device-perf bench for g6_chunk: the production cases > 32 tiles only (BB-22, perf_rules).

Run under the profiler:
    scripts/run_safe_pytest.sh --profile --no-py-zones \
        tests/ttnn/unit_tests/operations/g6_chunk/test_g6_chunk_perf_bench.py
then read DEVICE KERNEL DURATION [ns] of the GenericOpDeviceOperation rows (3 calls per case).
Roofline (c1, the flagged case): 18.87 MB read + 18.87 MB written of DRAM.
"""

import pytest
import torch

import ttnn
from ttnn.operations.g6_chunk import g6_chunk


@pytest.mark.parametrize(
    "shape,chunks,dim",
    [((1, 1, 512, 18432), 2, -1), ((1, 1, 2048, 18432), 2, -1), ((1, 1, 32, 2560), 2, -1)],
    ids=["c1_flagged", "c2", "c3"],
)
def test_g6_chunk_perf(device, shape, chunks, dim):
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=torch.float32).to(torch.bfloat16)
    x_tt = ttnn.from_torch(
        x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    for _ in range(3):
        out = g6_chunk(x_tt, chunks, dim=dim)
    ttnn.synchronize_device(device)
    ref = torch.chunk(x, chunks, dim)
    for piece, r in zip(out, ref):
        assert torch.equal(ttnn.to_torch(piece).view(torch.int16), r.contiguous().view(torch.int16))
