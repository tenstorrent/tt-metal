# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""g6_triu host-knob sweep (Refinement 1). One call per variant, bit-exact checked; run under
`run_safe_pytest.sh --profile` and read DEVICE KERNEL DURATION rows in test order to rank variants.
Variants are generated from G6_SWEEP env (default: a small smoke set)."""

import itertools
import os

import pytest
import torch
import ttnn

from ttnn.operations.g6_triu import g6_triu
from ttnn.operations.g6_triu import g6_triu_program_descriptor as pd

SHAPES = {
    "c3": ((1, 1, 32, 32), 0),
    "c1": ((1, 1, 512, 512), 1),
    "c4": ((1, 1, 512, 512), 0),
    "c2": ((1, 1, 2048, 2048), 1),
    "z512": ((1, 1, 512, 512), 512),  # all-zero output: write-only stream (R3 bank stagger)
    "k512": ((1, 1, 512, 512), -512),  # all-keep output: pure memcpy chain
}


def _variants():
    spec = os.environ.get("G6_SWEEP", "smoke")
    if spec == "smoke":
        return [
            ("c1", 1, "cyclic", None, 2, 0, 0, "reader", 0, 0),
            ("c1", 2, "contiguous", None, 2, 2, 2, "owner", 1, 0),
        ]
    cases = spec.split(",")
    out = []
    for case in cases:
        for mt, asg, blk, depth, rz, rnz, em, bs in itertools.product(
            [int(v) for v in os.environ.get("G6_MT", "1,2,4,8").split(",")],
            os.environ.get("G6_ASG", "cyclic,contiguous").split(","),
            [None if v == "None" else int(v) for v in os.environ.get("G6_BLK", "None").split(",")],
            [int(v) for v in os.environ.get("G6_DEPTH", "2").split(",")],
            [int(v) for v in os.environ.get("G6_RZ", "0").split(",")],  # R2 reader zero-write share (/SHARE_DEN)
            [int(v) for v in os.environ.get("G6_RNZ", "0").split(",")],  # R2 reader keep/edge-write share
            os.environ.get("G6_EM", "reader").split(","),  # R2 edge-mask placement
            [int(v) for v in os.environ.get("G6_BS", "0").split(",")],  # R3 bank-staggered walk start
        ):
            out.append((case, mt, asg, blk, depth, rz, rnz, em, bs))
    reps = int(os.environ.get("G6_REP", "1"))
    return [v + (r,) for r in range(reps) for v in out]


@pytest.mark.parametrize("case,min_tiles,assignment,block,depth,rz,rnz,em,bs,rep", _variants())
def test_sweep(case, min_tiles, assignment, block, depth, rz, rnz, em, bs, rep, device, monkeypatch):
    monkeypatch.setattr(pd, "BANK_STAGGER", bool(bs))
    monkeypatch.setattr(pd, "READER_ZERO_SHARE", rz)
    monkeypatch.setattr(pd, "READER_NZ_SHARE", rnz)
    monkeypatch.setattr(pd, "EDGE_MASK_RISC", em)
    monkeypatch.setattr(pd, "MIN_TILES_PER_CORE", min_tiles)
    monkeypatch.setattr(pd, "CORE_ASSIGNMENT", assignment)
    monkeypatch.setattr(pd, "BLOCK_TILES_REQUEST", block)
    monkeypatch.setattr(pd, "CB_DEPTH_BLOCKS", depth)
    shape, diagonal = SHAPES[case]
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=torch.float32).to(torch.bfloat16)
    x_dev = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    out = ttnn.to_torch(g6_triu(x_dev, diagonal))
    assert torch.equal(out.view(torch.int16), torch.triu(x, diagonal).view(torch.int16))
