# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""A/B of gen_fill against stock ttnn.fill (Refinement 2 perf gate).

Run under `scripts/run_safe_pytest.sh --profile --no-py-zones`. Each case makes CALLS calls of
gen_fill (GenericOpDeviceOperation rows) then CALLS calls of ttnn.fill on the same input, in
that order, so the profiler CSV rows map back by position. Results are checked bit for bit
against each other, so the file is also a correctness test.
"""

import pytest
import torch
import ttnn

from ttnn.operations.gen_fill import gen_fill

CALLS = 3

# (shape, dtype, layout, fill_value, use_output_tensor): the six production calls (output form),
# then the ttnn unit-test call shapes and two larger new-path shapes (functional form).
CASES = [
    ((512,), ttnn.float32, ttnn.TILE_LAYOUT, 1.0, True),
    ((256,), ttnn.float32, ttnn.TILE_LAYOUT, 1.0, True),
    ((1,), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT, 0, True),
    ((196,), ttnn.float32, ttnn.TILE_LAYOUT, 1.0, True),
    ((185,), ttnn.float32, ttnn.TILE_LAYOUT, 1.0, True),
    ((207,), ttnn.float32, ttnn.TILE_LAYOUT, 1.0, True),
    ((1, 2), ttnn.int32, ttnn.TILE_LAYOUT, 7, False),
    ((64, 128), ttnn.int32, ttnn.TILE_LAYOUT, 7, False),
    ((64, 64), ttnn.float32, ttnn.TILE_LAYOUT, 0.5, False),
    ((256, 256), ttnn.float32, ttnn.TILE_LAYOUT, 0.5, False),
    ((1, 1, 256, 256), ttnn.bfloat16, ttnn.TILE_LAYOUT, 0.5, False),
    ((8, 1024, 1024), ttnn.bfloat16, ttnn.TILE_LAYOUT, 0.5, False),
    ((2048, 2048), ttnn.float32, ttnn.TILE_LAYOUT, 0.5, False),
    ((64, 1000), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, 0.5, False),
]


def _bits(t):
    t = ttnn.to_torch(t)
    return (
        t.view(torch.int32) if t.dtype == torch.float32 else (t.view(torch.int16) if t.dtype == torch.bfloat16 else t)
    )


@pytest.mark.parametrize("case", CASES, ids=lambda c: f"{c[1]}-{'x'.join(map(str, c[0]))}-{c[2]}")
def test_ab_stock(device, case):
    shape, dtype, layout, value, use_out = case
    torch_dtype = torch.int32 if dtype == ttnn.int32 else torch.float32
    x = ttnn.from_torch(torch.zeros(shape, dtype=torch_dtype), dtype=dtype, layout=layout, device=device)
    out = ttnn.from_torch(torch.zeros(shape, dtype=torch_dtype), dtype=dtype, layout=layout, device=device)
    kwargs = {"output_tensor": out} if use_out else {}
    for _ in range(CALLS):
        got = gen_fill(x, value, **kwargs)
    ttnn.synchronize_device(device)
    for _ in range(CALLS):
        want = ttnn.fill(x, value)
    assert torch.equal(_bits(got), _bits(want))
