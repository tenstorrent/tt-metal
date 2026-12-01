# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 1 — ROW_MAJOR layout (`stick_copy`): layout matrix + stick-path cases, all bit-exact.

The matrix crosses TILE->TILE and ROW_MAJOR->ROW_MAJOR (the only pairs: out keeps x's layout) with
aligned / H-non-aligned / W-non-aligned selections. The stick cases pin what stick_copy must do:
read only the selected bytes of a stick at any byte begin (realign when it is not 16-B aligned),
several blocks per core, short and long sticks.
float32 joins the matrix with Refinement 4 (dtype declaration); block formats have no ROW_MAJOR form.
"""

import importlib

import pytest
import torch
import ttnn

from ttnn.operations.g6_slice import describe_plan, g6_slice

g6_module = importlib.import_module("ttnn.operations.g6_slice.g6_slice")


def _run(device, shape, starts, ends, layout, dtype=ttnn.bfloat16):
    torch.manual_seed(7)
    torch_x = torch.randn(shape, dtype=torch.float32).to(torch.bfloat16)
    x = ttnn.from_torch(torch_x, dtype=dtype, layout=layout, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    out = g6_slice(x, list(starts), list(ends))
    expected = torch_x[tuple(slice(b, e) for b, e in zip(starts, ends))]
    assert out.layout == layout
    assert out.dtype == dtype
    assert out.memory_config() == x.memory_config()
    assert tuple(out.shape) == tuple(expected.shape)
    actual = ttnn.to_torch(out)
    diff = actual.contiguous().view(torch.int16) != expected.contiguous().view(torch.int16)
    if bool(diff.any()):
        first = tuple(int(i) for i in diff.nonzero()[0])
        pytest.fail(f"{int(diff.sum())} of {diff.numel()} elements differ bitwise, first at {first}")
    return x


MATRIX = {
    "32x32_aligned_small": ((1, 1, 64, 64), (0, 0, 32, 32), (1, 1, 64, 64)),
    "32x64_aligned": ((1, 1, 64, 128), (0, 0, 0, 64), (1, 1, 32, 128)),
    "64x128_aligned": ((2, 1, 128, 256), (1, 0, 64, 0), (2, 1, 128, 128)),
    "256x512_aligned_large": ((1, 2, 512, 1024), (0, 1, 0, 512), (1, 2, 256, 1024)),
    "32x48_W_non_aligned": ((1, 1, 64, 96), (0, 0, 0, 16), (1, 1, 32, 64)),
    "48x32_H_non_aligned": ((1, 1, 96, 64), (0, 0, 5, 0), (1, 1, 53, 32)),
    "48x48_both_non_aligned": ((1, 1, 96, 96), (0, 0, 7, 9), (1, 1, 55, 57)),
    "96x80_both_non_aligned_large": ((3, 2, 130, 200), (1, 0, 3, 40), (3, 2, 99, 120)),
}


@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT], ids=["tile_to_tile", "rm_to_rm"])
@pytest.mark.parametrize("case", MATRIX.keys())
def test_g6_slice_layout_matrix(device, case, layout):
    shape, starts, ends = MATRIX[case]
    _run(device, shape, starts, ends, layout)


# Stick-path cases: (shape, starts, ends). Byte begin = starts[-1] * 2.
STICK_CASES = {
    "c713_last_rows": ((16, 4096, 2560), (0, 4093, 0), (16, 4096, 2560)),
    "c714_last_batch": ((16, 4096, 2560), (15, 0, 0), (16, 4096, 2560)),
    "begin_64B_aligned": ((4, 40, 256), (0, 0, 64), (4, 40, 192)),
    "begin_16B_not_64B": ((4, 40, 256), (1, 3, 8), (4, 37, 200)),
    "begin_odd_elem_realign": ((2, 33, 100), (0, 1, 3), (2, 30, 50)),
    "begin_odd_len_realign": ((2, 33, 100), (1, 0, 11), (2, 33, 12)),
    "short_10_elem_sticks": ((8, 300, 10), (2, 5, 0), (8, 300, 10)),
    "long_8700_elem_sticks": ((2, 40, 8704), (0, 3, 4), (2, 40, 8704)),
    "rank2": ((300, 70), (17, 5), (290, 69)),
    "rank4_lead_dims": ((3, 4, 21, 48), (1, 1, 2, 6), (3, 3, 20, 40)),
}


@pytest.mark.parametrize("case", STICK_CASES.keys())
def test_g6_slice_stick_copy(device, case):
    shape, starts, ends = STICK_CASES[case]
    x = _run(device, shape, starts, ends, ttnn.ROW_MAJOR_LAYOUT)
    assert describe_plan(x, list(starts), list(ends))["regime"] == "stick_copy"


@pytest.mark.parametrize("cap_bytes", [128, 1024])
def test_stick_copy_several_blocks_per_core(device, monkeypatch, cap_bytes):
    monkeypatch.setattr(g6_module, "STICK_BLOCK_BYTES_CAP", cap_bytes)
    shape, starts, ends = (4, 300, 72), (0, 1, 3), (4, 300, 70)
    x = _run(device, shape, starts, ends, ttnn.ROW_MAJOR_LAYOUT)
    plan = describe_plan(x, list(starts), list(ends))
    assert plan["num_blocks_max"] > 1 and plan["cb_depth"] == 2


def test_stick_copy_spreads_over_full_grid(device):
    shape, starts, ends = (16, 4096, 2560), (15, 0, 0), (16, 4096, 2560)
    torch_x = torch.zeros(shape, dtype=torch.bfloat16)
    x = ttnn.from_torch(torch_x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    grid = device.compute_with_storage_grid_size()
    assert describe_plan(x, list(starts), list(ends))["num_cores"] == grid.x * grid.y
