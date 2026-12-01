# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 5 perf lever (bank_affinity, + same-bank coalescing): bit-exact on every regime the
lever reaches, and a same-session interleaved A/B under `--profile` (one CSV row per call, in
parametrization order).

G6_R5_CASES / G6_R5_ARMS (comma-separated ids) narrow the sweep; G6_R5_REPS repeats the arm cycle.
"""

import importlib
import os

import pytest
import torch
import ttnn

from ttnn.operations.g6_slice import describe_plan, g6_slice

g6_module = importlib.import_module("ttnn.operations.g6_slice.g6_slice")

# (id, shape, starts, ends, dtype)  — all TILE, DRAM interleaved
CASES = [
    ("c703", (16, 4096, 8704), [0, 0, 4352], [16, 4096, 8704], ttnn.bfloat16),
    ("c795", (8, 4096, 8704), [0, 0, 4352], [8, 4096, 8704], ttnn.bfloat16),
    ("c730", (16, 4096, 4160), [0, 0, 4096], [16, 4096, 4108], ttnn.bfloat16),
    ("c587", (16, 4096, 1280), [0, 4095, 0], [16, 4096, 1280], ttnn.bfloat16),
    ("c1112", (16, 1024, 4160), [0, 0, 0], [16, 1024, 2560], ttnn.bfloat16),
    ("rows_in_tile", (4, 1024, 4096), [0, 7, 0], [4, 1000, 4096], ttnn.bfloat16),
    ("col_realign", (2, 512, 2048), [0, 0, 5], [2, 512, 1900], ttnn.bfloat16),
    # ragged: 3 x 23 x 13 = 897 output pages, not a multiple of the bank count
    ("ragged_odd", (3, 800, 1000), [0, 32, 64], [3, 768, 480], ttnn.bfloat16),
    ("f32_pages", (4, 512, 2048), [0, 0, 1024], [4, 512, 2048], ttnn.float32),
    ("bfp8_pages", (4, 512, 2048), [0, 0, 1024], [4, 512, 2048], ttnn.bfloat8_b),
    ("bfp8_rows", (2, 512, 1024), [0, 3, 0], [2, 500, 1024], ttnn.bfloat8_b),
]

ARMS = {
    "base": {},
    "affine": {"BANK_AFFINITY": True},
    "affine_coal": {"BANK_AFFINITY": True, "AFFINE_COALESCE": True},
    "affine_grouped": {"BANK_AFFINITY": True, "AFFINE_SPREAD_CORES": False},
    "affine_trid3": {"BANK_AFFINITY": True, "READ_TRIDS": 3},
    "affine_depth4": {"BANK_AFFINITY": True, "CB_DEPTH": 4},
    "affine_block8": {"BANK_AFFINITY": True, "BLOCK_PAGES_CAP": 8, "CB_DEPTH": 8},
}

TORCH_DTYPE = {ttnn.bfloat16: torch.bfloat16, ttnn.float32: torch.float32, ttnn.bfloat8_b: torch.float32}


# Without G6_R5_CASES / G6_R5_ARMS the sweep is the correctness net: the large perf shapes and the
# measurement-only arms (deeper CB, trids, smaller blocks, grouped cores) run only when named.
PERF_ONLY_CASES = ("c703", "c795")
DEFAULT_ARMS = ("base", "affine", "affine_coal")


def _select(env, ids, default):
    want = os.environ.get(env)
    return [i for i in ids if (i in want.split(",") if want else i in default)]


def _params():
    reps = int(os.environ.get("G6_R5_REPS", "1"))
    params = []
    for case in CASES:
        ids = [c[0] for c in CASES]
        if case[0] not in _select("G6_R5_CASES", ids, [i for i in ids if i not in PERF_ONLY_CASES]):
            continue
        for rep in range(reps):
            for arm in _select("G6_R5_ARMS", list(ARMS), DEFAULT_ARMS):
                params.append(pytest.param(case, arm, id=f"{case[0]}-{arm}-r{rep}"))
    return params


@pytest.mark.parametrize("case, arm", _params())
def test_g6_slice_r5_affinity(device, monkeypatch, case, arm):
    _, shape, starts, ends, dtype = case
    for attr, value in ARMS[arm].items():
        monkeypatch.setattr(g6_module, attr, value)
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=TORCH_DTYPE[dtype])
    x_dev = ttnn.from_torch(
        x, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    if dtype == ttnn.bfloat8_b:
        x = ttnn.to_torch(x_dev)  # the quantized input is the reference
    plan = describe_plan(x_dev, starts, ends)
    print(f"PLAN {arm} regime={plan['regime']} block={plan['block_pages']} stride={plan['page_stride']}")
    if arm != "base":
        assert plan["page_stride"] > 1, "bank_affinity did not engage"
    out = g6_slice(x_dev, starts, ends)
    expected = x[tuple(slice(b, e) for b, e in zip(starts, ends))].contiguous()
    actual = ttnn.to_torch(out)
    assert actual.shape == expected.shape
    if dtype == ttnn.bfloat16:
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    elif dtype == ttnn.float32:
        assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
    else:
        assert torch.equal(actual, expected)
