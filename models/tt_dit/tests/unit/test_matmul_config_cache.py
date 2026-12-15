# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

import math

import pytest

import ttnn

from ...utils import matmul

_UNTABLED = (32 * 1001, 32 * 7, 32 * 5)


@pytest.fixture
def untabled_shape():
    yield _UNTABLED
    matmul.grid_88_configs.pop(_UNTABLED, None)
    matmul._clear_config_caches()


def _blocks(config):
    return config.M_block_size, config.K_block_size, config.N_block_size, config.subblock_h, config.subblock_w


def test_matmul_config_is_resolved_once_and_copied(untabled_shape) -> None:
    grid = ttnn.CoreCoord(8, 8)
    first = matmul.get_matmul_config(*untabled_shape, grid, default_block_size=[4, 4, 4])
    expected = _blocks(first)
    first.K_block_size = 1
    hits = matmul._resolve_matmul_config.cache_info().hits

    second = matmul.get_matmul_config(*untabled_shape, ttnn.CoreCoord(8, 8), default_block_size=(4, 4, 4))

    assert matmul._resolve_matmul_config.cache_info().hits == hits + 1
    assert _blocks(second) == expected


def test_agmm_config_is_copied() -> None:
    kwargs = dict(full_grid=ttnn.CoreCoord(12, 10), cluster_size=4, num_links=2, core_grid=ttnn.CoreCoord(12, 9))
    _, first, workers = matmul.get_agmm_config(4096, 3072, 9216, **kwargs)
    expected = _blocks(first)
    first.M_block_size = 99

    grid, second, second_workers = matmul.get_agmm_config(4096, 3072, 9216, **kwargs)

    assert _blocks(second) == expected
    assert (grid.x, grid.y, second_workers) == (12, 9, workers)


def test_register_fused_mmrs_configs_clears_the_cache(untabled_shape) -> None:
    grid = ttnn.CoreCoord(8, 9)
    first = matmul.FusedMMRSConfig(ttnn.CoreCoord(8, 7), 8, 8, 8, 2, 2, None, 1)
    second = matmul.FusedMMRSConfig(ttnn.CoreCoord(8, 7), 4, 4, 4, 1, 1, None, 1)
    try:
        matmul.register_fused_mmrs_configs({grid: {untabled_shape: first}})
        assert matmul._resolve_fused_mmrs_config(*untabled_shape, grid, log=False) == first
        matmul.register_fused_mmrs_configs({grid: {untabled_shape: second}})
        assert matmul._resolve_fused_mmrs_config(*untabled_shape, grid, log=False) == second
    finally:
        matmul.fused_mmrs_configs[grid].pop(untabled_shape, None)


def test_registering_an_unchanged_row_keeps_the_cache(untabled_shape) -> None:
    grid = ttnn.CoreCoord(8, 9)
    row = matmul.FusedMMRSConfig(ttnn.CoreCoord(8, 7), 8, 8, 8, 2, 2, None, 1)
    try:
        matmul.register_fused_mmrs_configs({grid: {untabled_shape: row}})
        matmul._resolve_fused_mmrs_config(*untabled_shape, grid, log=False)
        cached = matmul._resolve_fused_mmrs_config.cache_info().currsize
        matmul.register_fused_mmrs_configs({grid: {untabled_shape: row}})  # as MiniMax-H3 does before each fused call
        assert matmul._resolve_fused_mmrs_config.cache_info().currsize == cached
    finally:
        matmul.fused_mmrs_configs[grid].pop(untabled_shape, None)


def test_register_matmul_configs_clears_the_cache(untabled_shape) -> None:
    grid = ttnn.CoreCoord(8, 8)
    matmul.get_matmul_config(*untabled_shape, grid)

    matmul.register_matmul_configs({"8x8": {untabled_shape: (1, 7, 5, (1, 1))}})

    assert _blocks(matmul.get_matmul_config(*untabled_shape, grid)) == (1, 7, 5, 1, 1)


def test_register_matmul_configs_refuses_an_unknown_grid_key_before_changing_a_table(
    untabled_shape, expect_error
) -> None:
    grid = ttnn.CoreCoord(8, 8)
    before = _blocks(matmul.get_matmul_config(*untabled_shape, grid))
    row = {untabled_shape: (1, 7, 5, (1, 1))}

    with expect_error(ValueError, "Unknown grid key 'bogus'"):
        matmul.register_matmul_configs({"8x8": row, "bogus": {}})
    assert untabled_shape not in matmul.grid_88_configs
    assert _blocks(matmul.get_matmul_config(*untabled_shape, grid)) == before

    matmul.register_matmul_configs({"8x8": row})
    assert _blocks(matmul.get_matmul_config(*untabled_shape, grid)) == (1, 7, 5, 1, 1)


_EXACT = (32 * 1003, 32 * 9, 32 * 11)


@pytest.fixture
def exact_shape():
    yield _EXACT
    for table in (matmul.matmul_shape_configs, matmul.agmm_shape_configs):
        for key in [key for key in table if key[:3] == _EXACT]:
            del table[key]
    matmul._clear_config_caches()


def _agmm(M, K, N, cluster_size=4):
    grid, config, workers = matmul.get_agmm_config(
        M,
        K,
        N,
        full_grid=ttnn.CoreCoord(12, 10),
        cluster_size=cluster_size,
        num_links=2,
        core_grid=ttnn.CoreCoord(12, 9),
    )
    return (grid.x, grid.y), _blocks(config), workers


def test_shape_tables_change_only_their_exact_shape(exact_shape) -> None:
    M, K, N = exact_shape
    grid = ttnn.CoreCoord(8, 8)
    shapes = [(M, K, N), (M + 32, K, N)]
    matmul_before = [_blocks(matmul.get_matmul_config(*shape, grid)) for shape in shapes]
    agmm_before = [_agmm(*shape) for shape in shapes]

    matmul.register_shape_configs(
        agmm={(M, K, N, 8): ((6, 5), (2, 3, 4, (1, 2)), 3)}, matmul={(M, K, N, 12, 9): (2, 3, 4, (1, 2))}
    )

    assert [_blocks(matmul.get_matmul_config(*shape, grid)) for shape in shapes] == matmul_before
    assert [_agmm(*shape) for shape in shapes] == agmm_before
    assert matmul.agmm_shape_buffers(M, K, N, 4, ttnn.CoreCoord(6, 5)) is None


def test_use_shape_table_false_skips_the_matmul_rows(exact_shape) -> None:
    M, K, N = exact_shape
    grid = ttnn.CoreCoord(8, 8)
    before = _blocks(matmul.get_matmul_config(M, K, N, grid, use_shape_table=False))

    matmul.register_shape_configs(matmul={(M, K, N, 8, 8): (1, 3, 5, (1, 1))})

    assert _blocks(matmul.get_matmul_config(M, K, N, grid)) == (1, 3, 5, 1, 1)
    assert _blocks(matmul.get_matmul_config(M, K, N, grid, use_shape_table=False)) == before


def test_exact_shape_rows_override_every_other_resolution(exact_shape) -> None:
    M, K, N = exact_shape
    matmul.get_matmul_config(M, K, N, ttnn.CoreCoord(8, 8), default_block_size=(4, 4, 4))
    _agmm(M, K, N)

    # an (8, 5) grid tells the transposed workers (grid x / links = 4) from the others (grid y / links = 3)
    matmul.register_shape_configs(
        agmm={(M, K, N, 4): ((8, 5), (2, 3, 4, (1, 2)), 7)}, matmul={(M, K, N, 8, 8): (1, 3, 5, (1, 1))}
    )

    config = matmul.get_matmul_config(M, K, N, ttnn.CoreCoord(8, 8), default_block_size=(4, 4, 4))
    assert _blocks(config) == (1, 3, 5, 1, 1)
    assert _agmm(M, K, N) == ((8, 5), (2, 3, 4, 1, 2), 4)
    assert matmul.agmm_shape_buffers(M, K, N, 4, ttnn.CoreCoord(8, 5)) == 7
    assert matmul.agmm_shape_buffers(M, K, N, 4, ttnn.CoreCoord(12, 9)) is None  # the call ran on another grid


def test_exact_agmm_row_of_a_tall_output_keeps_the_grid_untransposed(exact_shape) -> None:
    M, K, N = exact_shape
    try:
        matmul.register_shape_configs(agmm={(N, K, M, 4): ((8, 5), (2, 3, 4, (1, 2)), 7)})
        grid, config, workers = matmul.get_agmm_config(
            N, K, M, full_grid=ttnn.CoreCoord(12, 10), cluster_size=4, num_links=2, force_transpose=False
        )
    finally:
        del matmul.agmm_shape_configs[(N, K, M, 4)]
        matmul._clear_config_caches()
    assert ((grid.x, grid.y), _blocks(config), workers) == ((8, 5), (2, 3, 4, 1, 2), 3)


@pytest.mark.parametrize(("num_links", "row_used"), [(2, True), (4, False)])
def test_exact_agmm_row_applies_only_at_link_counts_its_senders_split_into(exact_shape, num_links, row_used) -> None:
    # 9 sender rows split into 2 groups of 5, but 4 links would get 3 groups of 3: the call resolves its own grid then.
    M, K, N = exact_shape
    try:
        matmul.register_shape_configs(agmm={(N, K, M, 4): ((7, 9), (2, 3, 4, (1, 2)), 7)})
        grid, _, workers = matmul.get_agmm_config(
            N, K, M, full_grid=ttnn.CoreCoord(8, 9), cluster_size=4, num_links=num_links, force_transpose=False
        )
    finally:
        del matmul.agmm_shape_configs[(N, K, M, 4)]
        matmul._clear_config_caches()
    assert ((grid.x, grid.y) == (7, 9)) == row_used
    assert math.ceil(grid.y / workers) == num_links


@pytest.mark.parametrize(
    ("full_grid", "transposed"),
    [
        pytest.param((8, 9), True, id="blackhole_row_on_wormhole"),
        pytest.param((12, 10), False, id="over_the_mux_column"),
    ],
)
def test_exact_agmm_row_outside_the_worker_grid_is_not_used(exact_shape, full_grid, transposed: bool) -> None:
    M, K, N = exact_shape if transposed else (exact_shape[2], exact_shape[1], exact_shape[0])
    try:
        matmul.register_shape_configs(agmm={(M, K, N, 4): ((12, 9), (2, 3, 4, (1, 2)), 7)})
        grid, _, workers = matmul.get_agmm_config(
            M, K, N, full_grid=ttnn.CoreCoord(*full_grid), cluster_size=4, num_links=1, force_transpose=False
        )
    finally:
        del matmul.agmm_shape_configs[(M, K, N, 4)]
        matmul._clear_config_caches()
    limit = matmul.agmm_worker_grid(ttnn.CoreCoord(*full_grid), transposed)
    assert (grid.x, grid.y) != (12, 9) and grid.x <= limit.x and grid.y <= limit.y
