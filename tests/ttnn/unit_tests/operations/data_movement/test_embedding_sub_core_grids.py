# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import ttnn
from tt_py_test_utils_common.utility_functions import skip_for_slow_dispatch, torch_random
from tests.ttnn.utils_for_testing import assert_equal, assert_with_pcc


def _last_two_columns(device):
    grid = device.compute_with_storage_grid_size()
    return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(grid.x - 2, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))})


# Two ranges with a gap: the work split has to move from one range to the next.
def _two_columns_apart(device):
    grid = device.compute_with_storage_grid_size()
    return ttnn.CoreRangeSet(
        [
            ttnn.CoreRange(ttnn.CoreCoord(grid.x - 3, 0), ttnn.CoreCoord(grid.x - 3, grid.y - 1)),
            ttnn.CoreRange(ttnn.CoreCoord(grid.x - 1, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1)),
        ]
    )


# 24 cores on 8 rows, 30 on 10. Every embedding factory splits its work unevenly over these, unlike over two
# columns of 8 rows.
def _three_columns_apart(device):
    grid = device.compute_with_storage_grid_size()
    return ttnn.CoreRangeSet(
        [
            ttnn.CoreRange(ttnn.CoreCoord(x, 0), ttnn.CoreCoord(x, grid.y - 1))
            for x in (grid.x - 5, grid.x - 3, grid.x - 1)
        ]
    )


_CORE_SETS = pytest.mark.parametrize(
    "core_set",
    [_last_two_columns, _two_columns_apart, _three_columns_apart],
    ids=["last_two_columns", "two_columns_apart", "three_columns_apart"],
)


def _first_cores(num_cores):
    return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(num_cores - 1, 0))})


def _load_only(device, cores):
    # The manager's only sub-device is `cores`, so Metal refuses any kernel placed elsewhere.
    manager = device.create_sub_device_manager([ttnn.SubDevice([cores])], 0)
    device.load_sub_device_manager(manager)
    return manager


def _unload(device, manager):
    device.clear_loaded_sub_device_manager()
    device.remove_sub_device_manager(manager)


def _expect_refusal(device, expect_error, cores, message, call):
    # Under the manager, a program launched outside `cores` before the refusal fails with another message.
    manager = _load_only(device, cores)
    try:
        with expect_error(RuntimeError, message):
            call()
    finally:
        _unload(device, manager)


# The first four cases take one program factory each; the rest add the conversions around them. tile_weight
# untilizes the table in front of the fused factory, padded_tile_weight (1000 rows) untilizes it with unpadding,
# and runtime_rows_tile_weight with the native untilize. tilized_indices_tile_output tilizes the row-major output.
# A 250-wide table takes the row-major factory, then tilize_with_val_padding; bfloat8_b_output adds the
# typecast, which zeroes the padding of a clone.
@pytest.mark.parametrize(
    "index_layout, weight_layout, layout, runtime_rows, vocabulary_size, hidden_embedding_dim, dtype",
    [
        (ttnn.ROW_MAJOR_LAYOUT, ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT, False, 1024, 256, None),
        (ttnn.ROW_MAJOR_LAYOUT, ttnn.ROW_MAJOR_LAYOUT, ttnn.ROW_MAJOR_LAYOUT, False, 1024, 256, None),
        (ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT, ttnn.ROW_MAJOR_LAYOUT, False, 1024, 256, None),
        (ttnn.ROW_MAJOR_LAYOUT, ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT, True, 1024, 256, None),
        (ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT, None, False, 1024, 256, None),
        (ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT, None, False, 1000, 256, None),
        (ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT, None, True, 1024, 256, None),
        (ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT, False, 1024, 256, None),
        (ttnn.ROW_MAJOR_LAYOUT, ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT, False, 1024, 250, None),
        (ttnn.ROW_MAJOR_LAYOUT, ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT, False, 1024, 250, ttnn.bfloat8_b),
    ],
    ids=[
        "fused",
        "row_major",
        "tilized_indices",
        "runtime_rows",
        "tile_weight",
        "padded_tile_weight",
        "runtime_rows_tile_weight",
        "tilized_indices_tile_output",
        "row_major_tile_output",
        "bfloat8_b_output",
    ],
)
@_CORE_SETS
@skip_for_slow_dispatch()
def test_embedding_sub_core_grids(
    device, index_layout, weight_layout, layout, runtime_rows, vocabulary_size, hidden_embedding_dim, dtype, core_set
):
    torch.manual_seed(0)
    # 4 x 512 indices are 64 tile rows and 2048 rows: without placement the op takes more cores than any of the
    # core sets holds.
    batch_size, sentence_size = 4, 512
    cores = core_set(device)

    def make_inputs():
        indices = torch.randint(0, vocabulary_size, (batch_size, sentence_size))
        weights = torch_random((vocabulary_size, hidden_embedding_dim), -0.1, 0.1, dtype=torch.bfloat16)
        tt_indices = ttnn.from_torch(indices, dtype=ttnn.uint32, layout=index_layout, device=device)
        tt_weights = ttnn.from_torch(weights, dtype=ttnn.bfloat16, layout=weight_layout, device=device)
        return torch.nn.functional.embedding(indices, weights), tt_indices, tt_weights

    def run(tt_indices, tt_weights, sub_core_grids=None):
        output = ttnn.embedding(
            tt_indices,
            tt_weights,
            layout=layout,
            dtype=dtype,
            runtime_rows=runtime_rows,
            sub_core_grids=sub_core_grids,
        )
        return ttnn.to_torch(output)

    # bfloat8_b rounds the output.
    def check(expected, actual):
        if dtype is None:
            assert_equal(expected, actual)
        else:
            assert_with_pcc(expected, actual, 0.999)

    # No manager, no placement: the op runs on its default cores.
    expected, tt_indices, tt_weights = make_inputs()
    check(expected, run(tt_indices, tt_weights))

    # Inputs are made before the manager loads: their device-side conversion would run outside the cores.
    inputs = [make_inputs() for _ in range(2)]
    manager = _load_only(device, cores)
    try:
        for call, (expected, tt_indices, tt_weights) in enumerate(inputs):
            entries = device.num_program_cache_entries()
            check(expected, run(tt_indices, tt_weights, cores))
            # The placement is part of the program cache key, and the second call hits it.
            if call == 0:
                assert device.num_program_cache_entries() > entries
            else:
                assert device.num_program_cache_entries() == entries
    finally:
        _unload(device, manager)


@_CORE_SETS
@skip_for_slow_dispatch()
def test_embedding_bw_sub_core_grids(device, core_set):
    torch.manual_seed(0)
    # 2048 wide is 64 tile columns: without placement the op takes more cores than any of the core sets holds.
    batch_size, sentence_size, num_embeddings, embedding_dim = 2, 64, 96, 2048
    cores = core_set(device)

    def make_inputs():
        indices = torch.randint(0, num_embeddings, (batch_size, sentence_size))
        # Small integers keep the accumulated gradient exact in bfloat16.
        grad = torch.randint(-2, 3, (1, 1, batch_size * sentence_size, embedding_dim)).to(torch.bfloat16)
        expected = torch.zeros(num_embeddings, embedding_dim)
        expected.index_add_(0, indices.flatten(), grad.reshape(-1, embedding_dim).float())
        tt_indices = ttnn.from_torch(indices, dtype=ttnn.uint32, device=device)
        tt_weights = ttnn.from_torch(
            torch.zeros(num_embeddings, embedding_dim), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
        )
        tt_grad = ttnn.from_torch(grad, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
        expected = expected.reshape(1, 1, num_embeddings, embedding_dim).to(torch.bfloat16)
        return expected, tt_indices, tt_weights, tt_grad

    def run(tt_indices, tt_weights, tt_grad, sub_core_grids=None):
        output = ttnn.embedding_bw(tt_indices, tt_weights, tt_grad, dtype=ttnn.bfloat16, sub_core_grids=sub_core_grids)
        return ttnn.to_torch(output)

    # No manager, no placement: the op runs on its default cores.
    expected, *tensors = make_inputs()
    assert_equal(expected, run(*tensors))

    # Inputs are made before the manager loads: their device-side conversion would run outside the cores.
    inputs = [make_inputs() for _ in range(2)]
    manager = _load_only(device, cores)
    try:
        for call, (expected, *tensors) in enumerate(inputs):
            entries = device.num_program_cache_entries()
            assert_equal(expected, run(*tensors, sub_core_grids=cores))
            # The placement is part of the program cache key, and the second call hits it.
            if call == 0:
                assert device.num_program_cache_entries() > entries
            else:
                assert device.num_program_cache_entries() == entries
    finally:
        _unload(device, manager)


def _height_sharded_l1(num_cores, shard_shape):
    return ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(_first_cores(num_cores), shard_shape, ttnn.ShardOrientation.ROW_MAJOR),
    )


def _width_sharded_index(device):
    sharded = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(_first_cores(8), [1, 32], ttnn.ShardOrientation.ROW_MAJOR),
    )
    return ttnn.from_torch(torch.randint(0, 64, (1, 256)), dtype=ttnn.uint32, device=device, memory_config=sharded)


# A sharded output places the work on its shard grid, on cores outside sub_core_grids here.
@skip_for_slow_dispatch()
def test_embedding_sub_core_grids_rejects_sharded_output(device, expect_error):
    cores = _last_two_columns(device)
    sharded = _height_sharded_l1(4, (64, 64))
    indices = ttnn.from_torch(torch.randint(0, 200, (2, 128)), dtype=ttnn.uint32, device=device)
    weights = ttnn.from_torch(torch.randn(200, 64, dtype=torch.bfloat16), dtype=ttnn.bfloat16, device=device)
    output = ttnn.from_torch(
        torch.zeros(2, 1, 128, 64, dtype=torch.bfloat16), dtype=ttnn.bfloat16, device=device, memory_config=sharded
    )
    message = "Embedding with sub_core_grids does not support a sharded output"
    _expect_refusal(
        device,
        expect_error,
        cores,
        message,
        lambda: ttnn.embedding(
            indices, weights, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=sharded, sub_core_grids=cores
        ),
    )
    _expect_refusal(
        device,
        expect_error,
        cores,
        message,
        lambda: ttnn.embedding(
            indices, weights, layout=ttnn.ROW_MAJOR_LAYOUT, output_tensor=output, sub_core_grids=cores
        ),
    )


@skip_for_slow_dispatch()
def test_embedding_sub_core_grids_rejects_sharded_inputs(device, expect_error):
    cores = _last_two_columns(device)
    indices = ttnn.from_torch(torch.randint(0, 64, (1, 256)), dtype=ttnn.uint32, device=device)
    weights = ttnn.from_torch(torch.randn(256, 64, dtype=torch.bfloat16), dtype=ttnn.bfloat16, device=device)
    sharded_indices = _width_sharded_index(device)
    sharded_weights = ttnn.from_torch(
        torch.randn(256, 64, dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        device=device,
        memory_config=_height_sharded_l1(4, (64, 64)),
    )
    message = "Embedding with sub_core_grids does not support sharded inputs"
    _expect_refusal(
        device,
        expect_error,
        cores,
        message,
        lambda: ttnn.embedding(sharded_indices, weights, layout=ttnn.ROW_MAJOR_LAYOUT, sub_core_grids=cores),
    )
    _expect_refusal(
        device,
        expect_error,
        cores,
        message,
        lambda: ttnn.embedding(indices, sharded_weights, layout=ttnn.ROW_MAJOR_LAYOUT, sub_core_grids=cores),
    )


@skip_for_slow_dispatch()
def test_embedding_bw_sub_core_grids_rejects_sharded_index(device, expect_error):
    cores = _last_two_columns(device)
    index = _width_sharded_index(device)
    weights = ttnn.from_torch(torch.randn(64, 64), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    grad = ttnn.from_torch(torch.randn(1, 1, 256, 64), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    _expect_refusal(
        device,
        expect_error,
        cores,
        "Embedding b/w with sub_core_grids does not support a sharded index tensor",
        lambda: ttnn.embedding_bw(index, weights, grad, dtype=ttnn.bfloat16, sub_core_grids=cores),
    )


@skip_for_slow_dispatch()
def test_embedding_sub_core_grids_rejects_empty(device, expect_error):
    cores = _last_two_columns(device)
    empty = ttnn.CoreRangeSet([])
    indices = ttnn.from_torch(torch.randint(0, 64, (1, 256)), dtype=ttnn.uint32, device=device)
    weights = ttnn.from_torch(torch.randn(64, 64, dtype=torch.bfloat16), dtype=ttnn.bfloat16, device=device)
    tile_weights = ttnn.from_torch(torch.randn(64, 64), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    grad = ttnn.from_torch(torch.randn(1, 1, 256, 64), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    _expect_refusal(
        device,
        expect_error,
        cores,
        "Embedding sub_core_grids must not be empty",
        lambda: ttnn.embedding(indices, weights, layout=ttnn.ROW_MAJOR_LAYOUT, sub_core_grids=empty),
    )
    # Refused before the table untilize, which would fail with its own message.
    _expect_refusal(
        device,
        expect_error,
        cores,
        "Embedding sub_core_grids must not be empty",
        lambda: ttnn.embedding(indices, tile_weights, sub_core_grids=empty),
    )
    _expect_refusal(
        device,
        expect_error,
        cores,
        "Embedding b/w sub_core_grids must not be empty",
        lambda: ttnn.embedding_bw(indices, tile_weights, grad, dtype=ttnn.bfloat16, sub_core_grids=empty),
    )
