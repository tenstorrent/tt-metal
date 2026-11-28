# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 3 perf levers (trid_double_issue, bank_stagger, noc_placement): bit-exact on every arm, and a
same-session interleaved A/B under `--profile` (one CSV row per call, in parametrization order).

G6_R3_CASES / G6_R3_ARMS (comma-separated ids) narrow the sweep; G6_R3_REPS repeats the arm cycle.
"""

import importlib
import os

import pytest
import torch
import ttnn

from ttnn.operations.g6_slice import describe_plan, g6_slice

g6_module = importlib.import_module("ttnn.operations.g6_slice.g6_slice")

# (id, shape, starts, ends, layout, memory_config)
CASES = [
    ("c703", (16, 4096, 8704), [0, 0, 4352], [16, 4096, 8704], "tile", "dram"),
    ("c795", (8, 4096, 8704), [0, 0, 4352], [8, 4096, 8704], "tile", "dram"),
    ("c730", (16, 4096, 4160), [0, 0, 4096], [16, 4096, 4108], "tile", "dram"),
    ("c587", (16, 4096, 1280), [0, 4095, 0], [16, 4096, 1280], "tile", "dram"),
    ("c1175", (1, 1, 16, 62080), [0, 0, 15, 0], [1, 1, 16, 62080], "tile", "dram"),
    ("c1112", (16, 1024, 4160), [0, 0, 0], [16, 1024, 2560], "tile", "dram"),
    ("rows_in_tile", (4, 1024, 4096), [0, 7, 0], [4, 1000, 4096], "tile", "dram"),
    ("c714_rm", (1, 4096, 5120), [0, 0, 2560], [1, 4096, 5120], "rm", "dram"),
    ("rm_realign", (2, 2048, 1024), [0, 0, 4], [2, 2048, 900], "rm", "dram"),
    ("l1_tile", (1, 1024, 2048), [0, 0, 1024], [1, 1024, 2048], "tile", "l1"),
]

ARMS = {
    "base": {},
    "trid2": {"READ_TRIDS": 2},
    "trid3": {"READ_TRIDS": 3},
    "trid4": {"READ_TRIDS": 4},
    "stagger1": {"BANK_STAGGER_STRIDE": 1},
    "stagger5": {"BANK_STAGGER_STRIDE": 5},
    "colwise": {"SPLIT_ROW_WISE": False},
    "swapnoc": {"SWAP_NOCS": True},
    "trid3_stagger1": {"READ_TRIDS": 3, "BANK_STAGGER_STRIDE": 1},
}


def _select(env, ids):
    want = os.environ.get(env)
    return [i for i in ids if not want or i in want.split(",")]


def _params():
    reps = int(os.environ.get("G6_R3_REPS", "1"))
    params = []
    for case in CASES:
        if case[0] not in _select("G6_R3_CASES", [c[0] for c in CASES]):
            continue
        for rep in range(reps):
            for arm in _select("G6_R3_ARMS", list(ARMS)):
                params.append(pytest.param(case, arm, id=f"{case[0]}-{arm}-r{rep}"))
    return params


@pytest.mark.parametrize("case, arm", _params())
def test_g6_slice_r3_lever(device, monkeypatch, case, arm):
    _, shape, starts, ends, layout, mem = case
    for attr, value in ARMS[arm].items():
        monkeypatch.setattr(g6_module, attr, value)
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=torch.bfloat16)
    x_dev = ttnn.from_torch(
        x,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT if layout == "tile" else ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG if mem == "dram" else ttnn.L1_MEMORY_CONFIG,
    )
    plan = describe_plan(x_dev, starts, ends)
    print(
        f"PLAN {arm} regime={plan['regime']} block={plan['block_pages']} depth={plan['cb_depth']} "
        f"trids={plan.get('read_trids')} blocks={plan['num_blocks_max']}"
    )
    out = g6_slice(x_dev, starts, ends)
    expected = x[tuple(slice(b, e) for b, e in zip(starts, ends))]
    actual = ttnn.to_torch(out)
    assert torch.equal(actual.view(torch.int16), expected.contiguous().view(torch.int16))
