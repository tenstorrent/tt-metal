# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Device-time probe of the stick_copy (ROW_MAJOR) path, run under --profile: interleaved arms of
STICK_BLOCK_BYTES_CAP plus stock ttnn.slice in one session. Every g6_slice arm is checked bit-exact."""

import importlib

import pytest
import torch
import ttnn

from ttnn.operations.g6_slice import g6_slice

g6_module = importlib.import_module("ttnn.operations.g6_slice.g6_slice")

# (id, shape, starts, ends) -- production ROW_MAJOR bf16 cases (scenarios.py) plus a short-stick case
CASES = [
    ("c714_5120B_sticks", (16, 4096, 2560), [15, 0, 0], [16, 4096, 2560]),
    ("c713_3_rows", (16, 4096, 2560), [0, 4093, 0], [16, 4096, 2560]),
    ("short_64B_sticks", (64, 4096, 64), [0, 0, 32], [64, 4096, 64]),
]


@pytest.mark.parametrize("arm", ["cap4K", "cap8K", "cap16K", "cap32K", "cap64K", "capL1", "stock"])
@pytest.mark.parametrize("shape, starts, ends", [pytest.param(*c[1:], id=c[0]) for c in CASES])
def test_stick_perf(device, monkeypatch, shape, starts, ends, arm):
    caps = {"cap4K": 4096, "cap8K": 8192, "cap16K": 16384, "cap32K": 32768, "cap64K": 65536, "capL1": None}
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=torch.bfloat16)
    x_dev = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    if arm == "stock":
        out = ttnn.slice(x_dev, starts, ends)
    else:
        monkeypatch.setattr(g6_module, "STICK_BLOCK_BYTES_CAP", caps[arm])
        out = g6_slice(x_dev, starts, ends)
    expected = x[tuple(slice(b, e) for b, e in zip(starts, ends))]
    assert torch.equal(ttnn.to_torch(out).view(torch.int16), expected.contiguous().view(torch.int16))
