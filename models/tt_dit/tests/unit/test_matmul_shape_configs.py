# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

import pytest

import ttnn

from ...utils import matmul

M, K, N = 32 * 1003, 32 * 9, 32 * 11


@pytest.fixture
def exact_rows():
    yield
    matmul.agmm_shape_configs.pop((M, K, N, 4), None)
    matmul.matmul_shape_configs.pop((M, K, N, 8, 8), None)


def _blocks(config):
    return config.M_block_size, config.K_block_size, config.N_block_size, config.subblock_h, config.subblock_w


def test_exact_shape_rows_override_every_other_resolution(exact_rows) -> None:
    matmul.register_shape_configs(
        agmm={(M, K, N, 4): ((8, 5), (2, 3, 4, (1, 2)), 7)}, matmul={(M, K, N, 8, 8): (1, 3, 5, (1, 1))}
    )

    config = matmul.get_matmul_config(M, K, N, ttnn.CoreCoord(8, 8), default_block_size=(4, 4, 4))
    grid, agmm_config, workers = matmul.get_agmm_config(
        M, K, N, full_grid=ttnn.CoreCoord(12, 10), cluster_size=4, num_links=2, core_grid=ttnn.CoreCoord(12, 9)
    )

    assert _blocks(config) == (1, 3, 5, 1, 1)
    assert ((grid.x, grid.y), _blocks(agmm_config), workers) == ((8, 5), (2, 3, 4, 1, 2), 4)
    assert matmul.agmm_shape_buffers(M, K, N, 4) == 7
    assert matmul.agmm_shape_buffers(M, K, N, 2) is None
