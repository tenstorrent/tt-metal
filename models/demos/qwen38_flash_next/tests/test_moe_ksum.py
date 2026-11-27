# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""tt/fused/moe_ksum.py without a device: the selector's index scheme, the row tiles, the support check and the
switch. The device checks are in test_galaxy_moe.py (test_fused_ksum_*)."""

from types import SimpleNamespace

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.tt import run_config as rc
from models.demos.qwen38_flash_next.tt.fused import moe_ksum


@pytest.mark.parametrize("n", [1, 4, 32])
def test_the_selector_matmul_is_the_weighted_sum_over_k(n):
    k, hidden = 10, 64
    g = torch.Generator().manual_seed(0)
    combined = torch.randn(k, 1, n, hidden, generator=g)
    weights = torch.rand(n, k, generator=g)
    flat = torch.zeros(moe_ksum.row_tiles(k, n) * 32, hidden)
    flat[: k * n] = combined.reshape(k * n, hidden)  # row j * N + t is page j * N + t of the combine output
    expected = torch.einsum("tj,jth->th", weights, combined[:, 0])
    torch.testing.assert_close(moe_ksum.selector_reference(weights) @ flat, expected)


@pytest.mark.parametrize("k, n, tiles", [(10, 1, 1), (10, 3, 1), (10, 4, 2), (10, 32, 10), (8, 4, 1)])
def test_row_tiles_cover_the_flattened_rows(k, n, tiles):
    assert moe_ksum.row_tiles(k, n) == tiles


@pytest.mark.parametrize(
    "columns, wanted, cores, block",
    [
        (80, 1, 130, 1),
        (80, 4, 130, 4),
        (80, 8, 130, 8),
        (80, 3, 130, 2),
        (80, 7, 130, 5),
        (80, 1, 64, 2),
        (80, 0, 130, 1),
    ],
)
def test_columns_per_core_splits_the_columns_evenly(columns, wanted, cores, block):
    got = moe_ksum.columns_per_core(columns, wanted, cores)
    assert got == block and columns % got == 0 and columns // got <= cores


def _t(shape, layout, dtype=ttnn.bfloat16):
    return SimpleNamespace(shape=shape, layout=layout, dtype=dtype)


RM, TILE = ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT


@pytest.mark.parametrize(
    "combined, weights, ok",
    [
        (_t((10, 1, 4, 2560), RM), _t((1, 1, 4, 10), TILE), True),
        (_t((10, 1, 32, 2560), RM), _t((1, 1, 32, 10), TILE), True),
        (_t((10, 1, 33, 2560), RM), _t((1, 1, 33, 10), TILE), False),  # more than one tile row of tokens
        (_t((10, 1, 4, 2560), TILE), _t((1, 1, 4, 10), TILE), False),  # the combine output is row-major
        (_t((10, 1, 4, 2560), RM), _t((1, 1, 4, 10), RM), False),  # the weights are TILE
        (_t((10, 1, 4, 2560), RM, ttnn.float32), _t((1, 1, 4, 10), TILE), False),
        (_t((10, 1, 4, 2550), RM), _t((1, 1, 4, 10), TILE), False),  # not whole tile columns
        (_t((10, 1, 4, 2560), RM), _t((1, 1, 4, 8), TILE), False),  # weights for another k
    ],
)
def test_the_fused_ksum_takes_only_its_operands(combined, weights, ok):
    assert moe_ksum.supports(combined, weights) is ok


def test_the_kernels_exist():
    for source in moe_ksum.KERNELS.values():
        assert (moe_ksum.fp.REPO_ROOT / source).is_file()


def test_the_switch_is_on_by_default_and_reaches_the_moe_args():
    assert rc.MOE_FUSED_KSUM_ENV in rc.SWITCH_ENVS
    assert rc.RunConfig.from_env({}).moe_fused_ksum is True
    args = SimpleNamespace()
    rc.RunConfig.from_env({rc.MOE_FUSED_KSUM_ENV: "0"}).apply_to_args(args)
    assert args.moe_fused_ksum is False
