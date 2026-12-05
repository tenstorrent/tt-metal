# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Bit-exact check of the dev_unit_balance descriptor (both orders, chunked and whole-page units)."""

import importlib.util
import os
from pathlib import Path

import pytest
import ttnn

g6mod = importlib.import_module("ttnn.operations.g6_ones.g6_ones")

_spec = importlib.util.spec_from_file_location(
    "dub_program_descriptor", Path(__file__).parent / "dub_program_descriptor.py"
)
dub = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dub)

SHAPES = [
    (1, 1, 1, 5120),  # c3
    (1, 512, 3072),  # c2
    (1, 1, 32, 128),  # c1
    (1, 1, 1024),  # c4 (1 page in RM)
    (1, 1, 1, 32),
    (2, 3, 33, 70),
    (1, 7, 65, 1000),
    (1, 1, 1, 7),
]
DTYPES = [ttnn.bfloat16, ttnn.float32, ttnn.uint32]
LAYOUTS = [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT]
TORCH = {ttnn.bfloat16: "bfloat16", ttnn.float32: "float32", ttnn.uint32: "int32"}


@pytest.mark.parametrize("order", [0, 1, 2, 3, 4, 5])
@pytest.mark.parametrize("chunk", ["512", "page"])
def test_dub_bit_exact(device, order, chunk, monkeypatch):
    import torch  # local: no global torch import under ttnn/

    monkeypatch.setenv("DUB_ORDER", str(order))
    monkeypatch.setenv("DUB_CHUNK", chunk)
    monkeypatch.setattr(g6mod, "get_program_descriptor", dub.get_program_descriptor)
    for shape in SHAPES:
        for dtype in DTYPES:
            for layout in LAYOUTS:
                # dirty the allocator region first so stale ones cannot pass
                junk = ttnn.from_torch(
                    torch.full(shape, 7, dtype=getattr(torch, TORCH[dtype])), dtype=dtype, layout=layout, device=device
                )
                ttnn.deallocate(junk)
                out = g6mod.g6_ones(list(shape), dtype=dtype, layout=layout, device=device)
                got = ttnn.to_torch(out)
                ref = torch.ones(shape, dtype=getattr(torch, TORCH[dtype]))
                assert tuple(got.shape) == tuple(shape)
                assert torch.equal(
                    got.to(ref.dtype), ref
                ), f"mismatch {shape} {dtype} {layout} order={order} chunk={chunk}"
                ttnn.deallocate(out)
