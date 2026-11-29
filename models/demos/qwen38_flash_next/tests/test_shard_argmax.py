# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The shard argmax (tt/shard_argmax.py, TEN-152: the chain depth's greedy ids from two programs and one all_gather)
against the greedy merge it replaces: host tests of the kernels' arithmetic (shard_argmax.emulate), no device. The
device run is test_galaxy_mtp's chain tests with QWEN38_CHAIN_SHARD_ARGMAX=1."""

import pytest
import torch

from models.demos.qwen38_flash_next.tt.fused import program as fp
from models.demos.qwen38_flash_next.tt.model import greedy_merge_host
from models.demos.qwen38_flash_next.tt.shard_argmax import (
    INT32_MAX,
    core_split,
    emulate,
    order_values,
    row_split,
    stage_tile_stride,
)

PART = 62080  # Qwen3.8-Flash-Next's vocabulary part per chip: 248,320 / 4
CHIPS = 4


def _device_merge_of(logits, part):
    """The ids of today's path: per chip the first argmax of its part and the value there (_greedy_device), merged over
    the row's chips (greedy_merge_host: the same ids as the device merge, test_spec_device_feedback)."""
    rows = logits.shape[0]
    parts = logits.reshape(rows, CHIPS, part)
    idx = parts.argmax(dim=-1)  # torch: the first index of the maximum (as ttnn.argmax on the row-major logits)
    val = parts.gather(-1, idx[..., None])[..., 0]
    return greedy_merge_host(idx[None], val[None], part)[0]


def _lowest_max(logits):
    return (logits == logits.max(dim=-1, keepdim=True).values).float().argmax(dim=-1)


@pytest.mark.parametrize("rows", [4, 16, 32])
@pytest.mark.parametrize("grid, max_cores", [((12, 10), None), ((11, 10), None), ((12, 10), 7), ((8, 1), None)])
def test_the_emulated_kernels_give_the_merged_greedy_ids(rows, grid, max_cores):
    gen = torch.Generator().manual_seed(rows)
    logits = torch.randn(rows, CHIPS * PART, generator=gen) * 4
    want = _device_merge_of(logits, PART)
    got = emulate(logits, PART, grid=grid, max_cores=max_cores)
    assert torch.equal(got, want) and torch.equal(got, _lowest_max(logits))


def test_ties_go_to_the_lowest_id_across_cores_and_chips():
    """Equal maxima inside a core, across cores of a grid row, across grid rows and across chips: the lowest id."""
    rows = 8
    logits = torch.full((rows, CHIPS * PART), -3.0)
    places = [
        [5, 6],  # one core
        [100, 33 * 32 + 1],  # two cores of a grid row
        [7 * 32, 13 * 12 * 32 + 3],  # two grid rows
        [PART + 2, 2 * PART + 1],  # two chips
        [3 * PART - 1, 3 * PART],  # the last id of chip 2, the first of chip 3
        [PART - 1, 4 * PART - 1],  # the last column of a part (a partial last core)
        [0, 4 * PART - 1],
        [2 * PART, 2 * PART + 31],
    ]
    for r, cols in enumerate(places):
        logits[r, cols] = 7.25
    want = torch.tensor([min(c) for c in places])
    assert torch.equal(emulate(logits, PART), want)
    assert torch.equal(_device_merge_of(logits, PART), want)


def test_negative_rows_signed_zeros_and_infinities():
    """All-negative rows (the order value of a negative fp32 is -|bits|), +0 against -0 (equal: the first wins), and
    infinities."""
    rows = 4
    logits = -torch.rand(rows, CHIPS * PART, generator=torch.Generator().manual_seed(9)) - 1.0
    logits[0, 1234] = -0.5  # the maximum of an all-negative row
    logits[1, 2 * PART + 5] = -0.0
    logits[1, 3 * PART + 7] = 0.0  # equal to -0: the first (lower id) wins
    logits[2, PART + 9] = float("inf")
    logits[2, 3 * PART] = float("inf")
    logits[3, :] = float("-inf")
    logits[3, 77] = -1e30
    want = torch.tensor([1234, 2 * PART + 5, PART + 9, 77])
    assert torch.equal(emulate(logits, PART), want)
    assert torch.equal(_device_merge_of(logits, PART), want)


def test_order_values_rank_as_the_floats_and_a_positive_nan_wins():
    values = torch.tensor([float("-inf"), -2.0, -1.0, -0.0, 0.0, 1e-38, 1.0, 3.0e38, float("inf")])
    o = order_values(values)
    assert torch.equal(o[1:] >= o[:-1], torch.ones(len(values) - 1, dtype=torch.bool))
    assert int(o[3]) == int(o[4]) == 0  # -0 == +0
    assert int(order_values(torch.tensor([float("nan")]))[0]) == INT32_MAX


def test_the_work_split_and_staging_match_the_kernels():
    """Every core has tiles; the halves split the rows; one tile's staging stride (local.cpp TILE_STRIDE)."""
    wt = PART // 32  # 1940 column tiles
    n, tpc = core_split(wt, 120)
    assert (n, tpc) == (115, 17) and (n - 1) * tpc < wt <= n * tpc
    assert row_split(4) == [(0, 2), (2, 4)] and row_split(1) == [(0, 1), (1, 1)]
    # rows 0-1 of fp32: a face row is 64 B (the read alignment), so 2 face rows of faces 0 and 1
    assert stage_tile_stride(0, 2, 4) == 2 * 2 * 64
    assert stage_tile_stride(0, 2, 2) == 2 * 64  # bf16: 32 B face rows, read as one aligned 64 B pair per face
    assert stage_tile_stride(0, 16, 4) == 2 * 16 * 64
    assert stage_tile_stride(16, 32, 4) == 2 * 16 * 64


def test_the_kernel_sources_are_in_the_tree():
    for name in ("local.cpp", "pick.cpp"):
        assert fp.kernel_source("shard_argmax", name).endswith(f"shard_argmax/{name}")
