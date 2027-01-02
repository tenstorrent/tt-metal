# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

import pytest

import ttnn

from ...utils import matmul

M, K, N = 32 * 1003, 32 * 9, 32 * 11


@pytest.fixture
def exact_row():
    matmul.agmm_shape_configs[(M, K, N, 4)] = ((8, 5), (2, 3, 4, (1, 2)), 7)
    yield
    del matmul.agmm_shape_configs[(M, K, N, 4)]


def test_agmm_shape_row_overrides_resolution(exact_row) -> None:
    grid, config, workers = matmul.get_agmm_config(
        M, K, N, full_grid=ttnn.CoreCoord(12, 10), cluster_size=4, num_links=2, core_grid=ttnn.CoreCoord(12, 9)
    )

    blocks = config.M_block_size, config.K_block_size, config.N_block_size, config.subblock_h, config.subblock_w
    assert ((grid.x, grid.y), blocks, workers) == ((8, 5), (2, 3, 4, 1, 2), 4)
    assert matmul.agmm_shape_buffers(M, K, N, 4) == 7
    assert matmul.agmm_shape_buffers(M, K, N, 2) is None
