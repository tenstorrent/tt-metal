# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Perf bench for relu2_expert_ffn (no accuracy gate — run under --profile; correctness lives in the
acceptance test and the golden suite). Cases = the golden perf cases + two diagnostic loads."""

import pytest
import torch
import ttnn

from ttnn.operations.relu2_expert_ffn import relu2_expert_ffn

N = 16
CASES = {
    "typical1600": (1536, 7168, [96, 112, 64, 180, 75, 101, 140, 88, 59, 130, 97, 110, 85, 120, 70, 73]),
    "hot4000": (1536, 7168, [1500, 80, 0, 220, 75, 400, 140, 88, 9, 130, 97, 610, 85, 320, 176, 70]),
    "weights_only": (1536, 7168, [32] * 16),
    "single2048": (1536, 7168, [2048] + [0] * 15),
}


def _offs(counts):
    offs, o = [], 0
    for c in counts:
        offs.append(o)
        o += -(-c // 32) * 32
    return offs, max(o, 32)


@pytest.mark.parametrize("case", list(CASES))
def test_perf(device, case):
    L, I, counts = CASES[case]
    offs, R = _offs(counts)
    torch.manual_seed(0)
    x = ttnn.from_torch(torch.randn(R, L).bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    w1 = [
        ttnn.from_torch(torch.randn(L, I) / L**0.5, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device)
        for _ in range(N)
    ]
    w2 = [
        ttnn.from_torch(torch.randn(I, L) / I**0.5, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device)
        for _ in range(N)
    ]
    to = ttnn.from_torch(torch.tensor(offs, dtype=torch.int32), dtype=ttnn.uint32, device=device)
    tc = ttnn.from_torch(torch.tensor(counts, dtype=torch.int32), dtype=ttnn.uint32, device=device)
    for _ in range(2):
        out = relu2_expert_ffn(x, to, tc, w1, w2)
    ttnn.synchronize_device(device)
    assert out.shape[0] == R
