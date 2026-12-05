# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 1 knob sweep for g6_chunk (bit-exact check on every variant).

Each variant overrides the host knobs in g6_chunk_program_descriptor for 3 calls, then
restores them. Under `scripts/run_safe_pytest.sh --profile --no-py-zones` the
GenericOpDeviceOperation rows come out in test order, 3 per variant.
Variant id: b<BLOCK_TILES>_d<CB_DEPTH_BLOCKS>_s<BANK_STAGGER>_w<WRITE_BLOCK_ROTATE>_r<READER_NOC>_w<WRITER_NOC>.
G6_SWEEP="b:d:s:w[:rnoc:wnoc]" (noc 0/1 or '-' for default) overrides the variant list.
"""

import importlib
import os

import pytest
import torch

import ttnn
from ttnn.operations.g6_chunk import g6_chunk

op_mod = importlib.import_module("ttnn.operations.g6_chunk.g6_chunk")
pd = importlib.import_module("ttnn.operations.g6_chunk.g6_chunk_program_descriptor")

CASES = {
    "c1": ((1, 1, 512, 18432), 2, -1),
    "c1_dimm2": ((1, 1, 512, 18432), 2, -2),
    "c2": ((1, 1, 2048, 18432), 2, -1),
    "c3": ((1, 1, 32, 2560), 2, -1),
    "r3_odd": ((3, 96, 320), 3, 1),
}


def _variants():
    env = os.environ.get("G6_SWEEP")
    if env:
        out = []
        for v in env.split(","):
            b, d, s, w, *nocs = v.split(":")
            rn, wn = (nocs + ["-", "-"])[:2]
            nn = lambda n: None if n == "-" else f"NOC_{n}"
            out.append((int(b), int(d), bool(int(s)), int(w), nn(rn), nn(wn)))
        return out
    return [
        (16, 2, False, 0, None, None),
        (16, 2, True, 0, None, None),
        (16, 2, False, 8, None, None),
        (16, 2, True, 4, None, None),
        (42, 2, True, 0, None, None),
        (16, 2, False, 0, "NOC_1", "NOC_0"),
    ]


def _cases():
    env = os.environ.get("G6_CASES", "c1,c1_dimm2,c3,r3_odd")
    return env.split(",")


@pytest.mark.parametrize("case", _cases())
@pytest.mark.parametrize("knobs", _variants(), ids=lambda k: f"b{k[0]}_d{k[1]}_s{int(k[2])}_w{k[3]}_r{k[4]}_w{k[5]}")
def test_g6_chunk_sweep(device, knobs, case):
    shape, chunks, dim = CASES[case]
    names = ("BLOCK_TILES", "CB_DEPTH_BLOCKS", "BANK_STAGGER", "WRITE_BLOCK_ROTATE", "READER_NOC", "WRITER_NOC")
    saved = [getattr(pd, n) for n in names]
    for n, v in zip(names, knobs):
        setattr(pd, n, v)
    op_mod._PROGRAM_CACHE.clear()
    try:
        torch.manual_seed(0)
        x = torch.randn(shape, dtype=torch.float32).to(torch.bfloat16)
        x_tt = ttnn.from_torch(
            x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        for _ in range(3):
            out = g6_chunk(x_tt, chunks, dim=dim)
        ttnn.synchronize_device(device)
        ref = torch.chunk(x, chunks, dim)
        assert len(out) == len(ref)
        for piece, r in zip(out, ref):
            assert torch.equal(ttnn.to_torch(piece).view(torch.int16), r.contiguous().view(torch.int16))
    finally:
        for n, v in zip(names, saved):
            setattr(pd, n, v)
        op_mod._PROGRAM_CACHE.clear()


@pytest.mark.parametrize("case", ["c1", "c2", "c3"])
def test_stock_chunk_incumbent(device, case):
    shape, chunks, dim = CASES[case]
    x = torch.randn(shape, dtype=torch.float32).to(torch.bfloat16)
    x_tt = ttnn.from_torch(
        x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    for _ in range(3):
        ttnn.chunk(x_tt, chunks, dim)
    ttnn.synchronize_device(device)
