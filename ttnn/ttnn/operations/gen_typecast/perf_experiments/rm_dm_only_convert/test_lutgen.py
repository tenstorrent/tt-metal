# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Build the bf16 -> uint8 LUT by running the CURRENT gen_typecast (R2 ROW_MAJOR path) over all 65536 bf16 bit
patterns; cross-check that a second RM width and the TILE path give the same function. Saves lut_bf16_u8.bin."""
import os

import importlib as _importlib_t

torch = _importlib_t.import_module("torch")  # experiment bench, not ttnn package code
import ttnn

from ttnn.operations.gen_typecast import gen_typecast

HERE = os.path.dirname(__file__)


def all_patterns():
    return torch.arange(65536, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)


def run(device, x, shape, layout):
    n = 1
    for s in shape:
        n *= s
    pad = torch.zeros(n, dtype=torch.bfloat16)
    pad[: x.numel()] = x
    t = ttnn.from_torch(
        pad.reshape(shape), dtype=ttnn.bfloat16, layout=layout, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    o = gen_typecast(t, ttnn.uint8)
    return ttnn.to_torch(o).reshape(-1)[: x.numel()].to(torch.uint8)


def test_lutgen(device):
    x = all_patterns()
    # round-trip check: the bit patterns survive from_torch/to_torch
    t = ttnn.from_torch(
        x.reshape(1, 21845 + 1, 3)[..., :] if False else x.reshape(256, 256),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
    )
    back = ttnn.to_torch(t).reshape(-1).view(torch.int16)
    assert torch.equal(back, x.view(torch.int16)), "bf16 bit patterns not preserved by from_torch"
    lut = run(device, x, (1, 21846, 3), ttnn.ROW_MAJOR_LAYOUT)
    lut2 = run(device, x, (256, 256), ttnn.ROW_MAJOR_LAYOUT)
    lut3 = run(device, x, (256, 256), ttnn.TILE_LAYOUT)
    print("LUTGEN rm_w3_vs_rm_w256", torch.equal(lut, lut2), "rm_vs_tile", torch.equal(lut, lut3))
    lut.numpy().tofile(os.path.join(HERE, "lut_bf16_u8.bin"))
    print("LUTGEN nonzero", int((lut != 0).sum()))
