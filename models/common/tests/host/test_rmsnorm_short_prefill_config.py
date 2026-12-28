# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Host-only checks of RMSNorm's short-prefill block-shard config against the device grid.

The shard grid is cols x rows cores with rows = seq / 32; it must fit the device's compute grid, or allocating
the sharded input fails (a 2x1 grid has no core (0, 1)). No device is opened: the input only needs a shape and
a device that reports its grid.
"""

from types import SimpleNamespace

import pytest

import ttnn
from models.common.rmsnorm import RMSNorm


def _fake_input(seq, dim, grid_x, grid_y):
    device = SimpleNamespace(compute_with_storage_grid_size=lambda: ttnn.CoreCoord(grid_x, grid_y))
    return SimpleNamespace(shape=(1, 1, seq, dim), device=lambda: device)


def _shard_grid_end(mem_config):
    end = mem_config.shard_spec.grid.bounding_box().end
    return end.x, end.y


@pytest.mark.parametrize(
    "seq, dim, grid, expected_end",
    [
        (128, 2048, (8, 4), (7, 3)),  # 4 rows fit exactly
        (128, 2048, (13, 10), (7, 3)),
        (32, 2048, (2, 1), (1, 0)),  # 1 row fits a 1-row grid
        (128, 2048, (2, 1), None),  # 4 rows on a 1-row grid
        (96, 2048, (8, 2), None),  # 3 rows on a 2-row grid
    ],
)
def test_short_prefill_block_config_fits_grid(seq, dim, grid, expected_end):
    norm = object.__new__(RMSNorm)  # the config builder needs no weights or device
    config = norm._build_short_prefill_block_config(_fake_input(seq, dim, *grid))
    if expected_end is None:
        assert config is None
        return
    mem_config, _ = config
    assert _shard_grid_end(mem_config) == expected_end


@pytest.mark.parametrize("users", [2, 4, 8])
def test_batched_short_prefill_keeps_the_single_prompt_width_split(users):
    # Batched prefill flattens its users into one row dimension. With rows_per_user the batch gets the width split
    # one prompt gets, so each row is normed to the same bits alone and batched; without it a tall input still
    # takes the interleaved norm.
    norm = object.__new__(RMSNorm)
    _, alone = norm._build_short_prefill_block_config(_fake_input(128, 2048, 13, 10))
    _, batched = norm._build_short_prefill_block_config(_fake_input(users * 128, 2048, 13, 10), rows_per_user=128)
    assert batched.block_w == alone.block_w
    assert batched.compute_with_storage_grid_size.x == alone.compute_with_storage_grid_size.x
    assert batched.block_h * batched.compute_with_storage_grid_size.y == users * 4
    assert norm._build_short_prefill_block_config(_fake_input(users * 128, 2048, 13, 10)) is None


@pytest.mark.parametrize("users, dim, fits", [(16, 2048, True), (32, 2048, False), (8, 4096, True), (16, 4096, False)])
def test_batched_short_prefill_falls_back_when_the_block_overflows_l1(users, dim, fits):
    norm = object.__new__(RMSNorm)
    config = norm._build_short_prefill_block_config(_fake_input(users * 128, dim, 13, 10), rows_per_user=128)
    assert (config is not None) is fits


@pytest.mark.parametrize("users", [8, 16, 32])
@pytest.mark.parametrize("dim", [2048, 4096])
def test_tall_batched_short_prefill_is_normed_in_chunks_with_the_single_prompt_width_split(users, dim):
    norm = object.__new__(RMSNorm)
    _, alone = norm._build_short_prefill_block_config(_fake_input(128, dim, 13, 10))
    plan = norm._build_short_prefill_block_plan(_fake_input(users * 128, dim, 13, 10), rows_per_user=128)
    assert plan is not None
    starts = [start for start, _, _ in plan]
    assert starts == [0] + [sum(rows for _, rows, _ in plan[:i]) for i in range(1, len(plan))]
    assert sum(rows for _, rows, _ in plan) == users * 128
    for _, _, (_, config) in plan:
        assert config.block_w == alone.block_w
        assert config.compute_with_storage_grid_size.x == alone.compute_with_storage_grid_size.x
        assert config.block_h * config.block_w <= RMSNorm.MAX_SHORT_PREFILL_BLOCK_TILES
