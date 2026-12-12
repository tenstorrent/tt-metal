# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from functools import partial

import pytest
import torch
import ttnn
from tt_py_test_utils_common.utility_functions import divup, torch_random

from tests.tt_eager.python_api_testing.sweep_tests.generation_funcs import (
    gen_func_with_cast_tt,
)
from tests.ttnn.nightly.unit_tests.operations.eltwise.backward.utility_funcs import (
    compare_pcc,
)
from tests.ttnn.utils_for_testing import assert_with_pcc, assert_with_ulp

pytestmark = pytest.mark.use_module_device


def rand_bf16_gen(shape, device, *, min=0, max=1, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    pt = torch.rand(shape, dtype=torch.bfloat16) * (max - min) + min
    tt = ttnn.from_torch(pt, device=device, layout=ttnn.TILE_LAYOUT, memory_config=memory_config)
    return pt, tt


@pytest.mark.parametrize(
    "a_shape, b_shape",
    [
        [[1, 71, 7, 7], [1]],
        [[1, 71, 7, 7], [7, 7]],
        [[920, 1, 256], [256]],
        [[4, 12, 64, 64], [12, 1, 1]],
        [[4, 16, 64, 64], [16, 1, 1]],
        [[64, 3, 64, 64], [3, 1, 1]],
        [[64, 4, 64, 64], [4, 1, 1]],
        [[16, 6, 64, 64], [6, 1, 1]],
        [[16, 8, 64, 64], [8, 1, 1]],
        [[16, 1], [1, 1, 32]],
        [[2, 4, 12, 64, 64], [12, 1, 1]],
        [[12, 1, 1], [2, 4, 12, 64, 64]],
        [[2, 3, 3, 4, 32], [3, 3, 4, 32]],
        [[5, 2, 3, 3, 4, 32], [5, 1, 3, 3, 4, 32]],
    ],
)
def test_unequal_ranks(a_shape, b_shape, device):
    torch.manual_seed(0)

    torch_input_tensor_a, input_tensor_a = rand_bf16_gen(a_shape, device)
    torch_input_tensor_b, input_tensor_b = rand_bf16_gen(b_shape, device)

    torch_output_tensor = torch_input_tensor_a + torch_input_tensor_b

    output_tensor = ttnn.add(input_tensor_a, input_tensor_b, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    output_tensor = ttnn.to_torch(output_tensor)

    assert output_tensor.shape == torch_output_tensor.shape
    assert ttnn.pearson_correlation_coefficient(torch_output_tensor, output_tensor) >= 0.99988


@pytest.mark.parametrize(
    "a, b, c_golden",
    [
        ([], [], []),
        ([1], [2], [3]),
        ([1], [], []),
        ([], [1], []),
        ([1, 2], [3], [4, 5]),
        ([1], [2, 3], [3, 4]),
        ([1, 2], [3, 4], [4, 6]),
    ],
)
@pytest.mark.parametrize(
    "memory_config_a, memory_config_b",
    [
        (ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG),
        (ttnn.L1_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG),
        (ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG),
        (ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG),
    ],
)
def test_01_volume_tensors(device, a, b, c_golden, memory_config_a, memory_config_b):
    a = torch.BFloat16Tensor(a)
    b = torch.BFloat16Tensor(b)
    assert torch.add(a, b).tolist() == c_golden

    ttnn_a = ttnn.from_torch(a, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config_a)
    ttnn_b = ttnn.from_torch(b, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config_b)
    ttnn_c = ttnn.add(ttnn_a, ttnn_b)
    c = ttnn.to_torch(ttnn_c).reshape((-1))

    assert c.tolist() == c_golden


@pytest.mark.parametrize(
    "a_shape, b_shape",
    [
        [[3, 4, 8, 6, 32, 64, 32], [1, 1, 8, 6, 32, 64, 32]],
        [[1, 2, 3, 3, 4, 32, 32], [5, 1, 3, 3, 4, 32, 32]],
    ],
)
def test_binary_invalid_rank(device, a_shape, b_shape, expect_error):
    torch.manual_seed(0)
    pt_a, tt_a = rand_bf16_gen(a_shape, device)
    pt_b, tt_b = rand_bf16_gen(b_shape, device)

    with expect_error(RuntimeError, "Broadcasting rule violation for rank"):
        ttnn.add(tt_a, tt_b)


height_sharded_memory_config = ttnn.create_sharded_memory_config(
    # [320, 128], # 7 cores
    # core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 6))}),
    [160, 128],  # 14 cores
    # [128, 160],
    # config 1 single rectangle start from 0, 0
    # core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (1, 6))}),
    # config 2 single rectangle not start from 0, 0
    # core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((1, 0), (2, 6))}),
    # config 3 two grids any
    core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((1, 0), (1, 6)), ttnn.CoreRange((3, 0), (3, 6))}),
    # [32, 128] should work with 70 cores
    # [64, 128], # 35 cores
    # core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (4, 6))}),
    strategy=ttnn.ShardStrategy.HEIGHT,
    orientation=ttnn.ShardOrientation.ROW_MAJOR,
    use_height_and_width_as_shard_shape=True,
)

# width sharding is not good for large and tall (w is small) tensors
# because each core may ends up with a large tensor as well, then out of L1 space
width_sharded_memory_config = ttnn.create_sharded_memory_config(
    # [2240, 64],
    # core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 1))}),
    # [2240, 32],
    [32, 2240],
    # core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 3))}),
    # core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((1, 0), (1, 3))}),
    # core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 1)), ttnn.CoreRange((2, 2), (2, 3))}),
    core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((2, 2), (2, 3)), ttnn.CoreRange((0, 0), (0, 1))}),
    strategy=ttnn.ShardStrategy.WIDTH,
    orientation=ttnn.ShardOrientation.COL_MAJOR,
    use_height_and_width_as_shard_shape=True,
)

block_sharded_memory_config = ttnn.create_sharded_memory_config(
    # [320, 64], # 128 / 64 = 2, core grid is 2x6
    # core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (1, 6))}),
    # following is better, more cores
    # [320, 32],  # 128 / 32 = 4, core grid is 4x7
    # core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (3, 6))}),
    [32, 320],
    core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (6, 3))}),
    # core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((1, 0), (4, 6))}),
    # [160, 32] will not work, because it needs core grid 4x14
    strategy=ttnn.ShardStrategy.BLOCK,
    orientation=ttnn.ShardOrientation.COL_MAJOR,
    use_height_and_width_as_shard_shape=True,
)


@pytest.mark.parametrize(
    "a_shape, b_shape",
    ((torch.Size([5, 7, 64, 128]), torch.Size([5, 7, 64, 128])),),
)
@pytest.mark.parametrize(
    "a_config, b_config, out_config",
    [
        [ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG],
        [ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG, height_sharded_memory_config],
        [ttnn.DRAM_MEMORY_CONFIG, height_sharded_memory_config, ttnn.DRAM_MEMORY_CONFIG],
        [ttnn.DRAM_MEMORY_CONFIG, height_sharded_memory_config, height_sharded_memory_config],
        [height_sharded_memory_config, ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG],
        [height_sharded_memory_config, ttnn.DRAM_MEMORY_CONFIG, height_sharded_memory_config],
        [height_sharded_memory_config, height_sharded_memory_config, ttnn.DRAM_MEMORY_CONFIG],
        [height_sharded_memory_config, height_sharded_memory_config, height_sharded_memory_config],
        [ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG, width_sharded_memory_config],
        [ttnn.DRAM_MEMORY_CONFIG, width_sharded_memory_config, ttnn.DRAM_MEMORY_CONFIG],
        [ttnn.DRAM_MEMORY_CONFIG, width_sharded_memory_config, width_sharded_memory_config],
        [width_sharded_memory_config, ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG],
        [width_sharded_memory_config, ttnn.DRAM_MEMORY_CONFIG, width_sharded_memory_config],
        [width_sharded_memory_config, width_sharded_memory_config, ttnn.DRAM_MEMORY_CONFIG],
        [width_sharded_memory_config, width_sharded_memory_config, width_sharded_memory_config],
        [ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG, block_sharded_memory_config],
        [ttnn.DRAM_MEMORY_CONFIG, block_sharded_memory_config, ttnn.DRAM_MEMORY_CONFIG],
        [ttnn.DRAM_MEMORY_CONFIG, block_sharded_memory_config, block_sharded_memory_config],
        [block_sharded_memory_config, ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG],
        [block_sharded_memory_config, ttnn.DRAM_MEMORY_CONFIG, block_sharded_memory_config],
        [block_sharded_memory_config, block_sharded_memory_config, ttnn.DRAM_MEMORY_CONFIG],
        [block_sharded_memory_config, block_sharded_memory_config, block_sharded_memory_config],
    ],
)
@pytest.mark.parametrize(
    "dtype_pt, dtype_tt",
    (
        [torch.bfloat16, ttnn.bfloat16],
        # works, but time consuming
        # [torch.float32, ttnn.float32],
        [torch.bfloat16, ttnn.bfloat8_b],
        [torch.bfloat16, ttnn.bfloat4_b],
    ),
)
def test_binary_sharded_bcast_no_identical(
    a_shape, b_shape, a_config, b_config, out_config, dtype_pt, dtype_tt, device
):
    torch.manual_seed(0)
    a_pt = gen_func_with_cast_tt(partial(torch_random, low=-100, high=100, dtype=dtype_pt), dtype_tt)(a_shape)
    b_pt = gen_func_with_cast_tt(partial(torch_random, low=-100, high=100, dtype=dtype_pt), dtype_tt)(b_shape)

    a_tt = ttnn.from_torch(
        a_pt,
        dtype=dtype_tt,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=a_config,
    )
    b_tt = ttnn.from_torch(
        b_pt,
        dtype=dtype_tt,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=b_config,
    )

    out_pt = torch.add(a_pt, b_pt)
    out_tt = ttnn.add(a_tt, b_tt, memory_config=out_config)
    if dtype_tt == ttnn.bfloat4_b:
        assert_with_pcc(ttnn.to_torch(out_tt), out_pt, 0.993)
    else:
        assert_with_pcc(ttnn.to_torch(out_tt), out_pt)

    # no memory config
    out_tt = ttnn.add(a_tt, b_tt)
    if dtype_tt == ttnn.bfloat4_b:
        assert_with_pcc(ttnn.to_torch(out_tt), out_pt, 0.993)
    else:
        assert_with_pcc(ttnn.to_torch(out_tt), out_pt)


@pytest.mark.parametrize(
    "a_shape, b_shape",
    (
        (torch.Size([5, 7, 64, 128]), torch.Size([5, 7, 64, 128])),
        (torch.Size([64 * 5 * 7, 127]), torch.Size([64 * 5 * 7, 127])),
    ),
)
@pytest.mark.parametrize(
    "memory_lay_out",
    [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT],
)
@pytest.mark.parametrize(
    "sharded_core_grid",
    (
        ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (1, 6))}),
        ttnn.CoreRangeSet({ttnn.CoreRange((1, 0), (2, 6))}),
        ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 6)), ttnn.CoreRange((1, 0), (1, 6))}),
        ttnn.CoreRangeSet({ttnn.CoreRange((1, 0), (1, 6)), ttnn.CoreRange((3, 0), (3, 6))}),
    ),
)
def test_binary_sharded_row_major_layout(device, a_shape, b_shape, sharded_core_grid, memory_lay_out):
    torch.manual_seed(0)
    sharded_config = ttnn.create_sharded_memory_config(
        [160, 128],  # 14 cores
        core_grid=sharded_core_grid,
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )
    a_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=torch.bfloat16), ttnn.bfloat16)(a_shape)
    b_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=torch.bfloat16), ttnn.bfloat16)(b_shape)

    a_tt = ttnn.from_torch(
        a_pt,
        dtype=ttnn.bfloat16,
        device=device,
        layout=memory_lay_out,
        memory_config=sharded_config,
    )
    b_tt = ttnn.from_torch(
        b_pt,
        dtype=ttnn.bfloat16,
        device=device,
        layout=memory_lay_out,
        memory_config=sharded_config,
    )

    out_pt = torch.add(a_pt, b_pt)

    out_tt_interleaved = ttnn.add(a_tt, b_tt)
    out_tt_interleaved = ttnn.to_torch(out_tt_interleaved)
    assert ttnn.pearson_correlation_coefficient(out_tt_interleaved, out_pt) >= 0.99988

    out_tt_sharded = ttnn.add(a_tt, b_tt, memory_config=sharded_config)
    out_tt_sharded = ttnn.to_torch(out_tt_sharded)
    assert ttnn.pearson_correlation_coefficient(out_tt_sharded, out_pt) >= 0.99988


@pytest.mark.parametrize(
    "a_shape, b_shape",
    (
        (torch.Size([5, 3, 128, 64]), torch.Size([1, 3, 128, 1])),
        (torch.Size([5, 3, 128, 64]), torch.Size([1, 3, 1, 64])),
        (torch.Size([5, 3, 32, 32]), torch.Size([1, 1, 1, 1])),
        (torch.Size([1, 71, 7, 7]), torch.Size([7, 7])),
        (torch.Size([920, 1, 256]), torch.Size([256])),
        (torch.Size([4, 12, 64, 64]), torch.Size([12, 1, 1])),
    ),
)
@pytest.mark.parametrize(
    "input_dtype, pcc",
    (
        (ttnn.bfloat4_b, 0.97),
        (ttnn.bfloat8_b, 0.999),
    ),
)
@pytest.mark.parametrize("ttnn_fn", ["add", "sub", "mul"])
def test_bf4b_bf8b(a_shape, b_shape, input_dtype, pcc, ttnn_fn, device):
    torch.manual_seed(0)

    torch_input_tensor_a, input_tensor_a = rand_bf16_gen(a_shape, device, min=-1e3, max=1e3)
    torch_input_tensor_b, input_tensor_b = rand_bf16_gen(b_shape, device, min=-1e3, max=1e3)
    ttnn_op = getattr(ttnn, ttnn_fn)
    input_tensor_a = ttnn.from_torch(
        torch_input_tensor_a,
        dtype=input_dtype,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    input_tensor_b = ttnn.from_torch(
        torch_input_tensor_b,
        dtype=input_dtype,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    torch_input_tensor_a = ttnn.to_torch(input_tensor_a)
    torch_input_tensor_b = ttnn.to_torch(input_tensor_b)

    golden_function = ttnn.get_golden_function(ttnn_op)
    torch_output_tensor = golden_function(torch_input_tensor_a, torch_input_tensor_b)

    output_tensor = ttnn.to_torch(ttnn_op(input_tensor_a, input_tensor_b))
    assert output_tensor.shape == torch_output_tensor.shape
    assert ttnn.pearson_correlation_coefficient(torch_output_tensor, output_tensor) >= pcc


@pytest.mark.parametrize(
    "dtype_pt, dtype_tt",
    ([torch.bfloat16, ttnn.bfloat16], [torch.bfloat16, ttnn.bfloat8_b], [torch.bfloat16, ttnn.bfloat4_b]),
)
def test_binary_sharded_bcast_w_height(device, dtype_pt, dtype_tt):
    torch.manual_seed(0)
    a_shape = torch.Size([5, 7, 2 * 32, 4 * 32])
    b_shape = torch.Size([5, 7, 2 * 32, 1])

    a_sharded_config = ttnn.create_sharded_memory_config(
        [10 * 32, 4 * 32],
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 6))}),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    b_sharded_config = ttnn.create_sharded_memory_config(
        [2 * 5 * 32, 32],
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 6))}),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    input_combinations = (
        (ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG, a_sharded_config),
        (ttnn.DRAM_MEMORY_CONFIG, b_sharded_config, ttnn.DRAM_MEMORY_CONFIG),
        (ttnn.DRAM_MEMORY_CONFIG, b_sharded_config, a_sharded_config),
        (a_sharded_config, ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG),
        (a_sharded_config, ttnn.DRAM_MEMORY_CONFIG, a_sharded_config),
        (a_sharded_config, b_sharded_config, ttnn.DRAM_MEMORY_CONFIG),
        (a_sharded_config, b_sharded_config, a_sharded_config),
    )

    for a_config, b_config, out_config in input_combinations:
        a_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(a_shape)
        b_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(b_shape)

        a_tt = ttnn.from_torch(
            a_pt,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=a_config,
        )
        b_tt = ttnn.from_torch(
            b_pt,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=b_config,
        )

        out_pt = torch.add(a_pt, b_pt)
        out_tt_sharded = ttnn.add(a_tt, b_tt, memory_config=out_config)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        if dtype_tt == ttnn.bfloat4_b:
            assert_with_pcc(out_tt_sharded, out_pt, 0.99)
        else:
            assert_with_pcc(out_tt_sharded, out_pt)

        out_tt_sharded = ttnn.add(a_tt, b_tt)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        if dtype_tt == ttnn.bfloat4_b:
            assert_with_pcc(out_tt_sharded, out_pt, 0.99)
        else:
            assert_with_pcc(out_tt_sharded, out_pt)


@pytest.mark.parametrize(
    "dtype_pt, dtype_tt",
    ([torch.bfloat16, ttnn.bfloat16],),
)
def test_binary_sharded_bcast_w_height_c(device, dtype_pt, dtype_tt):
    torch.manual_seed(0)
    a_shape = torch.Size([5, 7, 2 * 32, 4 * 32])
    b_shape = torch.Size([5, 1, 2 * 32, 1])

    a_sharded_config = ttnn.create_sharded_memory_config(
        [7 * 2 * 32, 4 * 32],
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 4))}),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    b_sharded_config = ttnn.create_sharded_memory_config(
        [2 * 32, 32],
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 4))}),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    input_combinations = (
        (ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG, a_sharded_config),
        (ttnn.DRAM_MEMORY_CONFIG, b_sharded_config, ttnn.DRAM_MEMORY_CONFIG),
        (ttnn.DRAM_MEMORY_CONFIG, b_sharded_config, a_sharded_config),
        (a_sharded_config, ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG),
        (a_sharded_config, ttnn.DRAM_MEMORY_CONFIG, a_sharded_config),
        (a_sharded_config, b_sharded_config, ttnn.DRAM_MEMORY_CONFIG),
        (a_sharded_config, b_sharded_config, a_sharded_config),
    )

    for a_config, b_config, out_config in input_combinations:
        a_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(a_shape)
        b_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(b_shape)

        a_tt = ttnn.from_torch(
            a_pt,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=a_config,
        )
        b_tt = ttnn.from_torch(
            b_pt,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=b_config,
        )

        out_pt = torch.add(a_pt, b_pt)
        out_tt_sharded = ttnn.add(a_tt, b_tt, memory_config=out_config)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        assert_with_pcc(out_tt_sharded, out_pt)

        out_tt_sharded = ttnn.add(a_tt, b_tt)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        assert_with_pcc(out_tt_sharded, out_pt)


@pytest.mark.parametrize(
    "dtype_pt, dtype_tt",
    ([torch.bfloat16, ttnn.bfloat16],),
)
def test_binary_sharded_bcast_w_height_n(device, dtype_pt, dtype_tt):
    torch.manual_seed(0)
    a_shape = torch.Size([5, 7, 2 * 32, 4 * 32])
    b_shape = torch.Size([1, 7, 2 * 32, 1])

    a_sharded_config = ttnn.create_sharded_memory_config(
        [10 * 32, 4 * 32],
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 6))}),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    b_sharded_config = ttnn.create_sharded_memory_config(
        [2 * 32, 32],
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 6))}),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    input_combinations = (
        (ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG, a_sharded_config),
        (ttnn.DRAM_MEMORY_CONFIG, b_sharded_config, ttnn.DRAM_MEMORY_CONFIG),
        (ttnn.DRAM_MEMORY_CONFIG, b_sharded_config, a_sharded_config),
        (a_sharded_config, ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG),
        (a_sharded_config, ttnn.DRAM_MEMORY_CONFIG, a_sharded_config),
        (a_sharded_config, b_sharded_config, ttnn.DRAM_MEMORY_CONFIG),
        (a_sharded_config, b_sharded_config, a_sharded_config),
    )

    for a_config, b_config, out_config in input_combinations:
        a_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(a_shape)
        b_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(b_shape)

        a_tt = ttnn.from_torch(
            a_pt,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=a_config,
        )
        b_tt = ttnn.from_torch(
            b_pt,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=b_config,
        )

        out_pt = torch.add(a_pt, b_pt)
        out_tt_sharded = ttnn.add(a_tt, b_tt, memory_config=out_config)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        assert_with_pcc(out_tt_sharded, out_pt)

        out_tt_sharded = ttnn.add(a_tt, b_tt)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        assert_with_pcc(out_tt_sharded, out_pt)


@pytest.mark.parametrize(
    "dtype_pt, dtype_tt",
    (
        [torch.bfloat16, ttnn.bfloat16],
        [torch.bfloat16, ttnn.bfloat8_b],
        [torch.bfloat16, ttnn.bfloat4_b],
    ),
)
def test_binary_sharded_bcast_h_height(device, dtype_pt, dtype_tt):
    torch.manual_seed(0)
    a_shape = torch.Size([2, 7, 32 * 2, 4 * 32])
    b_shape = torch.Size([1, 7, 1, 4 * 32])

    a_sharded_config = ttnn.create_sharded_memory_config(
        [2 * 32 * 2, 4 * 32],
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 6))}),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    b_sharded_config = ttnn.create_sharded_memory_config(
        [1 * 32, 4 * 32],
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 6))}),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    input_combinations = (
        (ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG, a_sharded_config),
        (ttnn.DRAM_MEMORY_CONFIG, b_sharded_config, ttnn.DRAM_MEMORY_CONFIG),
        (ttnn.DRAM_MEMORY_CONFIG, b_sharded_config, a_sharded_config),
        (a_sharded_config, ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG),
        (a_sharded_config, ttnn.DRAM_MEMORY_CONFIG, a_sharded_config),
        (a_sharded_config, b_sharded_config, ttnn.DRAM_MEMORY_CONFIG),
        (a_sharded_config, b_sharded_config, a_sharded_config),
    )

    for a_config, b_config, out_config in input_combinations:
        a_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(a_shape)
        b_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(b_shape)

        a_tt = ttnn.from_torch(
            a_pt,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=a_config,
        )
        b_tt = ttnn.from_torch(
            b_pt,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=b_config,
        )

        out_pt = torch.add(a_pt, b_pt)
        out_tt_sharded = ttnn.add(a_tt, b_tt, memory_config=out_config)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        if dtype_tt == ttnn.bfloat4_b:
            assert_with_pcc(out_tt_sharded, out_pt, 0.99)
        else:
            assert_with_pcc(out_tt_sharded, out_pt)

        out_pt = torch.add(a_pt, b_pt)
        out_tt_sharded = ttnn.add(a_tt, b_tt)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        if dtype_tt == ttnn.bfloat4_b:
            assert_with_pcc(out_tt_sharded, out_pt, 0.99)
        else:
            assert_with_pcc(out_tt_sharded, out_pt)


@pytest.mark.parametrize(
    "dtype_pt, dtype_tt",
    (
        [torch.bfloat16, ttnn.bfloat16],
        [torch.bfloat16, ttnn.bfloat8_b],
        [torch.bfloat16, ttnn.bfloat4_b],
    ),
)
def test_binary_sharded_bcast_scalar_height(device, dtype_pt, dtype_tt):
    torch.manual_seed(0)
    a_shape = torch.Size([2, 7, 2 * 32, 4 * 32])
    b_shape = torch.Size([1, 7, 1, 1])

    a_sharded_config = ttnn.create_sharded_memory_config(
        [2 * 32 * 2, 4 * 32],
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 6))}),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    b_sharded_config = ttnn.create_sharded_memory_config(
        [1 * 32, 32],
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 6))}),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    input_combinations = (
        (ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG, a_sharded_config),
        (ttnn.DRAM_MEMORY_CONFIG, b_sharded_config, ttnn.DRAM_MEMORY_CONFIG),
        (ttnn.DRAM_MEMORY_CONFIG, b_sharded_config, a_sharded_config),
        (a_sharded_config, ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG),
        (a_sharded_config, ttnn.DRAM_MEMORY_CONFIG, a_sharded_config),
        (a_sharded_config, b_sharded_config, ttnn.DRAM_MEMORY_CONFIG),
        (a_sharded_config, b_sharded_config, a_sharded_config),
    )

    for a_config, b_config, out_config in input_combinations:
        a_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(a_shape)
        b_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(b_shape)

        a_tt = ttnn.from_torch(
            a_pt,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=a_config,
        )
        b_tt = ttnn.from_torch(
            b_pt,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=b_config,
        )

        out_pt = torch.add(a_pt, b_pt)
        out_tt_sharded = ttnn.add(a_tt, b_tt, memory_config=out_config)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        if dtype_tt == ttnn.bfloat4_b:
            assert_with_pcc(out_tt_sharded, out_pt, 0.99)
        else:
            assert_with_pcc(out_tt_sharded, out_pt)

        out_pt = torch.add(a_pt, b_pt)
        out_tt_sharded = ttnn.add(a_tt, b_tt)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        if dtype_tt == ttnn.bfloat4_b:
            assert_with_pcc(out_tt_sharded, out_pt, 0.99)
        else:
            assert_with_pcc(out_tt_sharded, out_pt)


@pytest.mark.parametrize(
    "dtype_pt, dtype_tt",
    ([torch.bfloat16, ttnn.bfloat16],),
)
def test_binary_sharded_bcast_hw_mixed_height(device, dtype_pt, dtype_tt):
    torch.manual_seed(0)
    a_shape = torch.Size([2, 7, 2 * 32, 1])
    b_shape = torch.Size([1, 7, 1, 4 * 32])

    a_sharded_config = ttnn.create_sharded_memory_config(
        [2 * 32 * 2, 32],
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 6))}),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    b_sharded_config = ttnn.create_sharded_memory_config(
        [1 * 32, 4 * 32],
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 6))}),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    input_combinations = (
        (ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG),
        (ttnn.DRAM_MEMORY_CONFIG, b_sharded_config),
        (a_sharded_config, ttnn.DRAM_MEMORY_CONFIG),
        (a_sharded_config, b_sharded_config),
    )

    for src_config, dst_config in input_combinations:
        a_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(a_shape)
        b_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(b_shape)

        a_tt = ttnn.from_torch(
            a_pt,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=src_config,
        )
        b_tt = ttnn.from_torch(
            b_pt,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=dst_config,
        )

        out_pt = torch.add(a_pt, b_pt)
        out_tt_sharded = ttnn.add(a_tt, b_tt, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        assert_with_pcc(out_pt, out_tt_sharded)

        out_pt = torch.add(a_pt, b_pt)
        out_tt_sharded = ttnn.add(a_tt, b_tt)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        assert_with_pcc(out_pt, out_tt_sharded)


@pytest.mark.parametrize(
    "dtype_pt, dtype_tt",
    ([torch.bfloat16, ttnn.bfloat16],),
)
def test_binary_sharded_bcast_w_width(device, dtype_pt, dtype_tt):
    torch.manual_seed(0)
    a_shape = torch.Size([1, 2, 2 * 32, 40 * 32])
    b_shape = torch.Size([1, 1, 2 * 32, 1])

    a_sharded_config = ttnn.create_sharded_memory_config(
        [32 * 2 * 2, 10 * 32],
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 3))}),
        strategy=ttnn.ShardStrategy.WIDTH,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    b_sharded_config = ttnn.create_sharded_memory_config(
        [32 * 2 * 1, 32],
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 0))}),
        strategy=ttnn.ShardStrategy.WIDTH,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    input_combinations = (
        (ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG, a_sharded_config),
        (ttnn.DRAM_MEMORY_CONFIG, b_sharded_config, ttnn.DRAM_MEMORY_CONFIG),
        (ttnn.DRAM_MEMORY_CONFIG, b_sharded_config, a_sharded_config),
        (a_sharded_config, ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG),
        (a_sharded_config, ttnn.DRAM_MEMORY_CONFIG, a_sharded_config),
        (a_sharded_config, b_sharded_config, ttnn.DRAM_MEMORY_CONFIG),
        (a_sharded_config, b_sharded_config, a_sharded_config),
    )

    for a_config, b_config, out_config in input_combinations:
        a_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(a_shape)
        b_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(b_shape)

        a_tt = ttnn.from_torch(
            a_pt,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=a_config,
        )
        b_tt = ttnn.from_torch(
            b_pt,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=b_config,
        )

        out_pt = torch.add(a_pt, b_pt)
        out_tt_sharded = ttnn.add(a_tt, b_tt, memory_config=out_config)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        assert_with_pcc(out_tt_sharded, out_pt)

        out_pt = torch.add(a_pt, b_pt)
        out_tt_sharded = ttnn.add(a_tt, b_tt)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        assert_with_pcc(out_pt, out_tt_sharded)


@pytest.mark.parametrize(
    "dtype_pt, dtype_tt",
    ([torch.bfloat16, ttnn.bfloat16],),
)
def test_binary_sharded_bcast_h_width(device, dtype_pt, dtype_tt):
    torch.manual_seed(0)
    a_shape = torch.Size([2, 1, 64, 7 * 32])
    b_shape = torch.Size([1, 1, 1, 7 * 32])

    a_sharded_config = ttnn.create_sharded_memory_config(
        [2 * 1 * 64, 32],
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 6))}),
        strategy=ttnn.ShardStrategy.WIDTH,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    b_sharded_config = ttnn.create_sharded_memory_config(
        [1 * 32, 32],
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 6))}),
        strategy=ttnn.ShardStrategy.WIDTH,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    input_combinations = (
        (ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG, a_sharded_config),
        (ttnn.DRAM_MEMORY_CONFIG, b_sharded_config, ttnn.DRAM_MEMORY_CONFIG),
        (ttnn.DRAM_MEMORY_CONFIG, b_sharded_config, a_sharded_config),
        (a_sharded_config, ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG),
        (a_sharded_config, ttnn.DRAM_MEMORY_CONFIG, a_sharded_config),
        (a_sharded_config, b_sharded_config, ttnn.DRAM_MEMORY_CONFIG),
        (a_sharded_config, b_sharded_config, a_sharded_config),
    )

    for a_config, b_config, out_config in input_combinations:
        a_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(a_shape)
        b_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(b_shape)

        a_tt = ttnn.from_torch(
            a_pt,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=a_config,
        )
        b_tt = ttnn.from_torch(
            b_pt,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=b_config,
        )

        out_pt = torch.add(a_pt, b_pt)
        out_tt_sharded = ttnn.add(a_tt, b_tt, memory_config=out_config)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        assert_with_pcc(out_pt, out_tt_sharded)

        out_pt = torch.add(a_pt, b_pt)
        out_tt_sharded = ttnn.add(a_tt, b_tt)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        assert_with_pcc(out_pt, out_tt_sharded)


@pytest.mark.parametrize(
    "dtype_pt, dtype_tt",
    ([torch.bfloat16, ttnn.bfloat16],),
)
def test_binary_sharded_bcast_scalar_width(device, dtype_pt, dtype_tt):
    torch.manual_seed(0)
    a_shape = torch.Size([2, 1, 64, 7 * 32])
    b_shape = torch.Size([1, 1, 1, 1])

    a_sharded_config = ttnn.create_sharded_memory_config(
        [2 * 1 * 64, 32],
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 6))}),
        strategy=ttnn.ShardStrategy.WIDTH,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    b_sharded_config = ttnn.create_sharded_memory_config(
        [1 * 32, 32],
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 0))}),
        strategy=ttnn.ShardStrategy.WIDTH,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    input_combinations = (
        (ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG, a_sharded_config),
        (ttnn.DRAM_MEMORY_CONFIG, b_sharded_config, ttnn.DRAM_MEMORY_CONFIG),
        (ttnn.DRAM_MEMORY_CONFIG, b_sharded_config, a_sharded_config),
        (a_sharded_config, ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG),
        (a_sharded_config, ttnn.DRAM_MEMORY_CONFIG, a_sharded_config),
        (a_sharded_config, b_sharded_config, ttnn.DRAM_MEMORY_CONFIG),
        (a_sharded_config, b_sharded_config, a_sharded_config),
    )

    for a_config, b_config, out_config in input_combinations:
        a_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(a_shape)
        b_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(b_shape)

        a_tt = ttnn.from_torch(
            a_pt,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=a_config,
        )
        b_tt = ttnn.from_torch(
            b_pt,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=b_config,
        )

        out_pt = torch.add(a_pt, b_pt)
        out_tt_sharded = ttnn.add(a_tt, b_tt, memory_config=out_config)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        assert_with_pcc(out_pt, out_tt_sharded)

        out_pt = torch.add(a_pt, b_pt)
        out_tt_sharded = ttnn.add(a_tt, b_tt)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        assert_with_pcc(out_pt, out_tt_sharded)


@pytest.mark.parametrize(
    "dtype_pt, dtype_tt",
    ([torch.bfloat16, ttnn.bfloat16],),
)
@pytest.mark.parametrize(
    "sub_core_grids",
    (
        None,
        ttnn.CoreRangeSet(
            {
                ttnn.CoreRange(ttnn.CoreCoord(1, 0), ttnn.CoreCoord(3, 6)),
                ttnn.CoreRange(ttnn.CoreCoord(5, 0), ttnn.CoreCoord(6, 6)),
            }
        ),
    ),
)
def test_binary_sharded_bcast_hw_mixed_width(device, dtype_pt, dtype_tt, sub_core_grids):
    torch.manual_seed(0)
    a_shape = torch.Size([2, 1, 1, 7 * 32])
    b_shape = torch.Size([1, 1, 2 * 32, 1])

    a_sharded_config = ttnn.create_sharded_memory_config(
        [2 * 1 * 32, 32],
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 6))}),
        strategy=ttnn.ShardStrategy.WIDTH,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    b_sharded_config = ttnn.create_sharded_memory_config(
        [2 * 32, 32],
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 0))}),
        strategy=ttnn.ShardStrategy.WIDTH,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    input_combinations = (
        (ttnn.DRAM_MEMORY_CONFIG, b_sharded_config),
        (a_sharded_config, ttnn.DRAM_MEMORY_CONFIG),
        (a_sharded_config, b_sharded_config),
    )

    for src_config, dst_config in input_combinations:
        a_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(a_shape)
        b_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(b_shape)

        a_tt = ttnn.from_torch(
            a_pt,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=src_config,
        )
        b_tt = ttnn.from_torch(
            b_pt,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=dst_config,
        )

        out_pt = torch.add(a_pt, b_pt)
        out_tt_sharded = ttnn.add(a_tt, b_tt, memory_config=ttnn.DRAM_MEMORY_CONFIG, sub_core_grids=sub_core_grids)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        assert_with_pcc(out_pt, out_tt_sharded)

        out_pt = torch.add(a_pt, b_pt)
        out_tt_sharded = ttnn.add(a_tt, b_tt, sub_core_grids=sub_core_grids)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        assert_with_pcc(out_pt, out_tt_sharded)


@pytest.mark.parametrize(
    "dtype_pt, dtype_tt",
    (
        [torch.bfloat16, ttnn.bfloat16],
        [torch.float32, ttnn.float32],
    ),
)
@pytest.mark.parametrize(
    "nb, nc, nh, nw",
    (
        # binary shapes
        (1, 1, 32, 128 * 1024),
    ),
)
def test_binary_subcoregrid(dtype_pt, dtype_tt, nb, nc, nh, nw, device):
    """Test binary operations with sub_core_grids parameter"""
    torch.manual_seed(10)
    shape = [nb, nc, nh, nw]
    inp_a = torch.rand(*shape).to(dtype_pt)
    inp_b = torch.rand(*shape).to(dtype_pt)

    a = ttnn.from_torch(inp_a.reshape(shape), dtype=dtype_tt, layout=ttnn.TILE_LAYOUT, device=device)

    b = ttnn.from_torch(inp_b.reshape(shape), dtype=dtype_tt, layout=ttnn.TILE_LAYOUT, device=device)
    out_mem_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1)

    out_tt = ttnn.gt(
        a,
        1,
        memory_config=out_mem_config,
        sub_core_grids=ttnn.CoreRangeSet(
            {
                ttnn.CoreRange(ttnn.CoreCoord(1, 0), ttnn.CoreCoord(3, 6)),
                ttnn.CoreRange(ttnn.CoreCoord(5, 0), ttnn.CoreCoord(6, 6)),
            }
        ),
    )
    out = ttnn.to_torch(out_tt)
    expected = torch.gt(inp_a, 1)
    assert_with_pcc(out, expected)

    out_tt = ttnn.div(
        a,
        2,
        memory_config=out_mem_config,
        sub_core_grids=ttnn.CoreRangeSet(
            {
                ttnn.CoreRange(ttnn.CoreCoord(1, 0), ttnn.CoreCoord(3, 6)),
                ttnn.CoreRange(ttnn.CoreCoord(5, 0), ttnn.CoreCoord(6, 6)),
            }
        ),
    )
    out = ttnn.to_torch(out_tt)
    expected = torch.div(inp_a, 2)
    assert_with_pcc(out, expected)

    out_tt = ttnn.multiply(
        a,
        b,
        memory_config=out_mem_config,
        sub_core_grids=ttnn.CoreRangeSet(
            {
                ttnn.CoreRange(ttnn.CoreCoord(1, 0), ttnn.CoreCoord(3, 6)),
                ttnn.CoreRange(ttnn.CoreCoord(5, 0), ttnn.CoreCoord(6, 6)),
            }
        ),
    )
    out = ttnn.to_torch(out_tt)
    expected = torch.multiply(inp_a, inp_b)
    assert_with_pcc(out, expected)

    out_tt = ttnn.add(
        a,
        b,
        memory_config=out_mem_config,
        sub_core_grids=ttnn.CoreRangeSet(
            {
                ttnn.CoreRange(ttnn.CoreCoord(1, 0), ttnn.CoreCoord(3, 6)),
                ttnn.CoreRange(ttnn.CoreCoord(5, 0), ttnn.CoreCoord(6, 6)),
            }
        ),
    )
    out = ttnn.to_torch(out_tt)
    expected = torch.add(inp_a, inp_b)
    assert_with_pcc(out, expected)


@pytest.mark.parametrize(
    "a_shape, b_shape",
    ((torch.Size([1, 5, 7, 2, 35]), torch.Size([1, 5, 7, 2, 35])),),
)
@pytest.mark.parametrize(
    "shard_type, shard_size, core_range",
    (
        [ttnn.ShardStrategy.HEIGHT, [32, 64], ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (4, 6))})],
        [ttnn.ShardStrategy.WIDTH, [35 * 32, 32], ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 1))})],
        [ttnn.ShardStrategy.BLOCK, [32 * 5, 32], ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (1, 6))})],
    ),
)
def test_binary_sharded_small_tile(a_shape, b_shape, shard_type, shard_size, core_range, device):
    torch.manual_seed(0)
    a_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=torch.bfloat16), ttnn.bfloat16)(a_shape)
    b_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=torch.bfloat16), ttnn.bfloat16)(b_shape)

    shard_config = ttnn.create_sharded_memory_config(
        shard_size,
        core_grid=core_range,
        strategy=shard_type,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    a_tt = ttnn.from_torch(
        a_pt,
        dtype=ttnn.bfloat16,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=shard_config,
    )
    b_tt = ttnn.from_torch(
        b_pt,
        dtype=ttnn.bfloat16,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=shard_config,
    )

    out_pt = torch.add(a_pt, b_pt)
    out_tt_sharded = ttnn.add(a_tt, b_tt, memory_config=shard_config)
    out_tt_sharded = ttnn.to_torch(out_tt_sharded)
    assert ttnn.pearson_correlation_coefficient(out_tt_sharded, out_pt) >= 0.99988


@pytest.mark.parametrize(
    "ttnn_fn",
    [
        ttnn.add,
        ttnn.sub,
        ttnn.mul,
        # ttnn.divide,
        # ttnn.rsub,
        ttnn.eq,
        ttnn.ne,
        ttnn.gt,
        ttnn.ge,
        ttnn.lt,
        # ttnn.le,
        ttnn.logical_or,
        # ttnn.logical_xor,
        ttnn.logical_and,
        # ttnn.ldexp,
        # ttnn.logaddexp,
        # ttnn.logaddexp2,
        # ttnn.squared_difference,
        # ttnn.bias_gelu,
    ],
)
@pytest.mark.parametrize(
    "a_shape, b_shape, shard_type, shard_size, core_range",
    (
        [
            torch.Size([5, 7, 2, 35]),
            torch.Size([5, 7, 2, 35]),
            ttnn.ShardStrategy.HEIGHT,
            [64, 32],
            ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (4, 6))}),
        ],
        [
            torch.Size([5, 7, 2, 35]),
            torch.Size([5, 7, 2, 35]),
            ttnn.ShardStrategy.WIDTH,
            [32, 35 * 32],
            ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 1))}),
        ],
        [
            torch.Size([5, 7, 2, 35]),
            torch.Size([5, 7, 2, 35]),
            ttnn.ShardStrategy.BLOCK,
            [32, 32 * 5],
            ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (6, 1))}),
        ],
        [
            torch.Size([1, 1, 1024, 1024]),
            torch.Size([1, 1, 1024, 1024]),
            ttnn.ShardStrategy.HEIGHT,
            [1024, 128],
            ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (7, 0))}),
        ],
        [
            torch.Size([1, 1, 1024, 1024]),
            torch.Size([1, 1, 1024, 1024]),
            ttnn.ShardStrategy.WIDTH,
            [128, 1024],
            ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (7, 0))}),
        ],
        [
            torch.Size([1, 1, 1024, 1024]),
            torch.Size([1, 1, 1024, 1024]),
            ttnn.ShardStrategy.BLOCK,
            [256, 256],
            ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (3, 3))}),
        ],
        # with broadcasting on w
        [
            torch.Size([1, 7, 32, 32]),
            torch.Size([1, 7, 32, 1]),
            ttnn.ShardStrategy.HEIGHT,
            [32, 32],
            ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (6, 0))}),
        ],
    ),
)
def test_binary_sharded_col_major(a_shape, b_shape, shard_type, shard_size, core_range, ttnn_fn, device):
    torch.manual_seed(0)
    golden_function = ttnn.get_golden_function(ttnn_fn)

    a_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=torch.bfloat16), ttnn.bfloat16)(a_shape)
    b_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=torch.bfloat16), ttnn.bfloat16)(b_shape)

    shard_config = ttnn.create_sharded_memory_config(
        shard_size,
        core_grid=core_range,
        strategy=shard_type,
        orientation=ttnn.ShardOrientation.COL_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    input_combinations = (
        (ttnn.DRAM_MEMORY_CONFIG, shard_config),
        (shard_config, ttnn.DRAM_MEMORY_CONFIG),
        (shard_config, shard_config),
        (ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG),
    )

    for src_config, dst_config in input_combinations:
        a_tt = ttnn.from_torch(
            a_pt,
            dtype=ttnn.bfloat16,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=src_config,
        )
        b_tt = ttnn.from_torch(
            b_pt,
            dtype=ttnn.bfloat16,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=dst_config,
        )

        out_pt = golden_function(a_pt, b_pt)

        out_tt_sharded = ttnn_fn(a_tt, b_tt, memory_config=shard_config)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        assert ttnn.pearson_correlation_coefficient(out_tt_sharded, out_pt) >= 0.99988

        out_tt_interleaved = ttnn_fn(a_tt, b_tt, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        out_tt_interleaved = ttnn.to_torch(out_tt_interleaved)
        assert ttnn.pearson_correlation_coefficient(out_tt_interleaved, out_pt) >= 0.99988

        out_tt_interleaved = ttnn_fn(a_tt, b_tt)
        out_tt_interleaved = ttnn.to_torch(out_tt_interleaved)
        assert ttnn.pearson_correlation_coefficient(out_tt_interleaved, out_pt) >= 0.99988


@pytest.mark.parametrize(
    "a_shape, b_shape",
    ((torch.Size([5, 7, 32, 64]), torch.Size([5, 7, 32, 64])),),
)
@pytest.mark.parametrize(
    "shard_type, core_coord",
    (
        [ttnn.ShardStrategy.HEIGHT, ttnn.CoreGrid(x=5, y=7)],  # shard [32, 64],
        [ttnn.ShardStrategy.WIDTH, ttnn.CoreGrid(x=2, y=1)],  # shard [35 * 32, 32],
        [ttnn.ShardStrategy.BLOCK, ttnn.CoreGrid(x=2, y=5)],  # shard [32 * 7, 32],
    ),
)
def test_binary_sharded_auto(a_shape, b_shape, shard_type, core_coord, device):
    torch.manual_seed(0)
    a_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=torch.bfloat16), ttnn.bfloat16)(a_shape)
    b_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=torch.bfloat16), ttnn.bfloat16)(b_shape)

    shard_config = ttnn.create_sharded_memory_config(
        a_shape,
        core_grid=core_coord,
        strategy=shard_type,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=False,
    )

    a_tt = ttnn.from_torch(
        a_pt,
        dtype=ttnn.bfloat16,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=shard_config,
    )
    b_tt = ttnn.from_torch(
        b_pt,
        dtype=ttnn.bfloat16,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=shard_config,
    )

    out_pt = torch.add(a_pt, b_pt)
    out_tt_sharded = ttnn.add(a_tt, b_tt, memory_config=shard_config)
    out_tt_sharded = ttnn.to_torch(out_tt_sharded)
    assert ttnn.pearson_correlation_coefficient(out_tt_sharded, out_pt) >= 0.99988


@pytest.mark.parametrize(
    "a_shape, b_shape",
    ((torch.Size([5, 7, 32, 96]), torch.Size([5, 7, 32, 96])),),
)
@pytest.mark.parametrize(
    "shard_type, shard_size, core_range",
    (
        [ttnn.ShardStrategy.HEIGHT, [64, 96], ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (2, 5))})],
        [ttnn.ShardStrategy.WIDTH, [35 * 32, 64], ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 1))})],
        [ttnn.ShardStrategy.BLOCK, [32 * 7, 64], ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (1, 4))})],
        [ttnn.ShardStrategy.BLOCK, [32 * 8, 32], ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (2, 4))})],
        [ttnn.ShardStrategy.BLOCK, [32 * 8, 64], ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (1, 4))})],
    ),
)
def test_binary_sharded_bcast_no_identical_uneven(a_shape, b_shape, shard_type, shard_size, core_range, device):
    torch.manual_seed(0)
    a_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=torch.bfloat16), ttnn.bfloat16)(a_shape)
    b_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=torch.bfloat16), ttnn.bfloat16)(b_shape)

    a_sharded_config = ttnn.create_sharded_memory_config(
        shard_size,
        core_grid=core_range,
        strategy=shard_type,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )
    input_combinations = (
        (ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG),
        (ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG, a_sharded_config),
        (ttnn.DRAM_MEMORY_CONFIG, a_sharded_config, ttnn.DRAM_MEMORY_CONFIG),
        (ttnn.DRAM_MEMORY_CONFIG, a_sharded_config, a_sharded_config),
        (a_sharded_config, ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG),
        (a_sharded_config, ttnn.DRAM_MEMORY_CONFIG, a_sharded_config),
        (a_sharded_config, a_sharded_config, ttnn.DRAM_MEMORY_CONFIG),
        (a_sharded_config, a_sharded_config, a_sharded_config),
    )
    for a_config, b_config, dst_config in input_combinations:
        a_tt = ttnn.from_torch(
            a_pt,
            dtype=ttnn.bfloat16,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=a_config,
        )
        b_tt = ttnn.from_torch(
            b_pt,
            dtype=ttnn.bfloat16,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=b_config,
        )

        out_pt = torch.add(a_pt, b_pt)
        out_tt_sharded = ttnn.add(a_tt, b_tt, memory_config=dst_config)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        assert ttnn.pearson_correlation_coefficient(out_tt_sharded, out_pt) >= 0.99988

        out_pt = torch.add(a_pt, b_pt)
        out_tt_sharded = ttnn.add(a_tt, b_tt)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        assert ttnn.pearson_correlation_coefficient(out_tt_sharded, out_pt) >= 0.99988


@pytest.mark.parametrize("scalar", [1.7, -0.25])
@pytest.mark.parametrize(
    "a_shape, shard_type, shard_size, core_range",
    (
        # W + HEIGHT
        [
            torch.Size([1, 40 * 32]),
            ttnn.ShardStrategy.HEIGHT,
            [32, 40 * 32],
            ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 0))}),
        ],
        # W + WIDTH
        [
            torch.Size([1, 40 * 32]),
            ttnn.ShardStrategy.WIDTH,
            [32, 10 * 32],
            ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 3))}),
        ],
        # W + BLOCK
        [
            torch.Size([1, 40 * 32]),
            ttnn.ShardStrategy.BLOCK,
            [32, 10 * 32],
            ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (3, 0))}),
        ],
        # H + HEIGHT
        [
            torch.Size([40 * 32, 1]),
            ttnn.ShardStrategy.HEIGHT,
            [10 * 32, 32],
            ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 3))}),
        ],
        # H + WIDTH
        [
            torch.Size([4 * 32, 1]),
            ttnn.ShardStrategy.WIDTH,
            [4 * 32, 32],
            ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 0))}),
        ],
        # H + BLOCK
        [
            torch.Size([40 * 32, 1]),
            ttnn.ShardStrategy.BLOCK,
            [10 * 32, 32],
            ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 3))}),
        ],
        # C + HEIGHT
        [
            torch.Size([40, 1, 1]),
            ttnn.ShardStrategy.HEIGHT,
            [10 * 32, 32],
            ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 3))}),
        ],
        # C + WIDTH
        [
            torch.Size([40, 1, 1]),
            ttnn.ShardStrategy.WIDTH,
            [40 * 32, 32],
            ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 0))}),
        ],
        # C + BLOCK
        [
            torch.Size([40, 1, 1]),
            ttnn.ShardStrategy.BLOCK,
            [10 * 32, 32],
            ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 3))}),
        ],
        # N + HEIGHT
        [
            torch.Size([40, 1, 1, 1]),
            ttnn.ShardStrategy.HEIGHT,
            [10 * 32, 32],
            ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 3))}),
        ],
        # N + WIDTH
        [
            torch.Size([40, 1, 1, 1]),
            ttnn.ShardStrategy.WIDTH,
            [40 * 32, 32],
            ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 0))}),
        ],
        # N + BLOCK
        [
            torch.Size([40, 1, 1, 1]),
            ttnn.ShardStrategy.BLOCK,
            [10 * 32, 32],
            ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 3))}),
        ],
    ),
)
@pytest.mark.parametrize(
    "dtype_pt, dtype_tt",
    ([torch.bfloat16, ttnn.bfloat16], [torch.bfloat16, ttnn.bfloat8_b], [torch.bfloat16, ttnn.bfloat4_b]),
)
def test_binary_sharded_bcast_scalar_value(
    dtype_pt, dtype_tt, scalar, a_shape, shard_type, shard_size, core_range, device
):
    torch.manual_seed(0)
    sharded_config = ttnn.create_sharded_memory_config(
        shard_size,
        core_grid=core_range,
        strategy=shard_type,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )
    input_combinations = (
        (ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG),
        (ttnn.DRAM_MEMORY_CONFIG, sharded_config),
        (sharded_config, ttnn.DRAM_MEMORY_CONFIG),
        (sharded_config, sharded_config),
    )
    for a_config, dst_config in input_combinations:
        a_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(a_shape)
        a_tt = ttnn.from_torch(
            a_pt,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=a_config,
        )

        out_pt = torch.add(a_pt, scalar)
        out_tt_sharded = ttnn.add(a_tt, scalar, memory_config=dst_config)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        if dtype_tt == ttnn.bfloat4_b:
            assert_with_pcc(out_tt_sharded, out_pt, 0.99)
        else:
            assert_with_pcc(out_tt_sharded, out_pt)

        out_tt_interleaved = ttnn.add(a_tt, scalar)
        out_tt_interleaved = ttnn.to_torch(out_tt_interleaved)
        if dtype_tt == ttnn.bfloat4_b:
            assert_with_pcc(out_tt_interleaved, out_pt, 0.99)
        else:
            assert_with_pcc(out_tt_interleaved, out_pt)


@pytest.mark.parametrize("scalar", [1.7, -0.25])
@pytest.mark.parametrize(
    "a_shape, shard_type, shard_size, core_range",
    (
        # HEIGHT
        [
            torch.Size([5, 7, 32, 96]),
            ttnn.ShardStrategy.HEIGHT,
            [64, 96],
            ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (2, 5))}),
        ],
        # WIDTH
        [
            torch.Size([1, 1, 32 * 25, 96]),
            ttnn.ShardStrategy.WIDTH,
            [32 * 25, 64],
            ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 1))}),
        ],
        # BLOCK
        [
            torch.Size([5, 7, 32, 96]),
            ttnn.ShardStrategy.BLOCK,
            [32 * 8, 64],
            ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (1, 4))}),
        ],
    ),
)
@pytest.mark.parametrize(
    "dtype_pt, dtype_tt",
    (
        [torch.bfloat16, ttnn.bfloat16],
        [torch.bfloat16, ttnn.bfloat8_b],
        [torch.bfloat16, ttnn.bfloat4_b],
    ),
)
def test_binary_sharded_bcast_scalar_value_uneven(
    dtype_pt, dtype_tt, scalar, a_shape, shard_type, shard_size, core_range, device
):
    torch.manual_seed(0)
    sharded_config = ttnn.create_sharded_memory_config(
        shard_size,
        core_grid=core_range,
        strategy=shard_type,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )
    input_combinations = (
        (ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG),
        (ttnn.DRAM_MEMORY_CONFIG, sharded_config),
        (sharded_config, ttnn.DRAM_MEMORY_CONFIG),
        (sharded_config, sharded_config),
    )
    for a_config, dst_config in input_combinations:
        a_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(a_shape)
        a_tt = ttnn.from_torch(
            a_pt,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=a_config,
        )

        out_pt = torch.add(a_pt, scalar)
        out_tt_sharded = ttnn.add(a_tt, scalar, memory_config=dst_config)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        if dtype_tt == ttnn.bfloat4_b:
            assert_with_pcc(out_tt_sharded, out_pt, 0.99)
        else:
            assert_with_pcc(out_tt_sharded, out_pt)

        out_tt_interleaved = ttnn.add(a_tt, scalar)
        out_tt_interleaved = ttnn.to_torch(out_tt_interleaved)
        if dtype_tt == ttnn.bfloat4_b:
            assert_with_pcc(out_tt_interleaved, out_pt, 0.99)
        else:
            assert_with_pcc(out_tt_interleaved, out_pt)


@pytest.mark.parametrize("scalar", [-0.25])
@pytest.mark.parametrize(
    "a_shape, shard_type, shard_size, core_range",
    (
        [
            # TODO: shape cannot be uneven shard for now
            torch.Size([64, 32]),
            ttnn.ShardStrategy.HEIGHT,
            [32, 32],
            ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 1))}),
        ],
    ),
)
def test_binary_sharded_scalar_invalid_row_major(
    scalar, a_shape, shard_type, shard_size, core_range, device, expect_error
):
    torch.manual_seed(0)
    a_sharded_config = ttnn.create_sharded_memory_config(
        shard_size,
        core_grid=core_range,
        strategy=shard_type,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    a_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=torch.bfloat16), ttnn.bfloat16)(a_shape)
    out_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=torch.bfloat16), ttnn.bfloat16)(
        a_shape
    )

    with expect_error(RuntimeError, "Optional output tensor with Row Major input is not supported"):
        a_tt = ttnn.from_torch(
            a_pt,
            dtype=ttnn.bfloat16,
            device=device,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=a_sharded_config,
        )

        out_tt = ttnn.from_torch(
            out_pt,
            dtype=ttnn.bfloat16,
            device=device,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=a_sharded_config,
        )

        tt_out = ttnn.add(a_tt, scalar, output_tensor=out_tt)
        tt_out = ttnn.to_torch(tt_out)
        assert_with_pcc(tt_out, out_pt)


@pytest.mark.parametrize("scalar", [-0.25])
@pytest.mark.parametrize(
    "a_shape, shard_type, shard_size, core_range",
    (
        [
            torch.Size([640, 32]),
            ttnn.ShardStrategy.HEIGHT,
            [320, 32],
            ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 1))}),
        ],
    ),
)
def test_binary_sharded_scalar_row_major(scalar, a_shape, shard_type, shard_size, core_range, device):
    torch.manual_seed(0)
    a_sharded_config = ttnn.create_sharded_memory_config(
        shard_size,
        core_grid=core_range,
        strategy=shard_type,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    a_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=torch.bfloat16), ttnn.bfloat16)(a_shape)
    a_tt = ttnn.from_torch(
        a_pt,
        dtype=ttnn.bfloat16,
        device=device,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=a_sharded_config,
    )
    tt_out = ttnn.add(a_tt, scalar)
    tt_out = ttnn.to_torch(tt_out)
    assert_with_pcc(tt_out, torch.add(a_pt, scalar))


@pytest.mark.parametrize("scalar", [-0.25])
@pytest.mark.parametrize(
    "a_shape, shard_type, shard_size, core_range",
    (
        [
            torch.Size([1, 1, 6400, 32]),
            ttnn.ShardStrategy.HEIGHT,
            [3200, 32],
            ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 1))}),
        ],
    ),
)
@pytest.mark.parametrize(
    "dtype_torch, dtype_ttnn",
    [
        (torch.bfloat16, ttnn.bfloat16),
        (torch.float32, ttnn.float32),
    ],
)
def test_binary_sharded_scalar_tile(
    scalar, a_shape, shard_type, shard_size, core_range, dtype_torch, dtype_ttnn, device
):
    torch.manual_seed(0)
    a_sharded_config = ttnn.create_sharded_memory_config(
        shard_size,
        core_grid=core_range,
        strategy=shard_type,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    a_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_torch), dtype_ttnn)(a_shape)
    a_tt = ttnn.from_torch(
        a_pt,
        dtype=dtype_ttnn,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=a_sharded_config,
    )
    tt_out = ttnn.add(a_tt, scalar)
    tt_out = ttnn.to_torch(tt_out)
    assert_with_pcc(tt_out, torch.add(a_pt, scalar))


class TestBinaryRowMajor:
    SHAPES = [
        pytest.param((1, 1, 32, 32), id="tile_aligned"),
        pytest.param((1, 1, 35, 35), id="non_tile_aligned"),
        pytest.param((4, 2, 17, 19), id="weird_nc_hw"),
        pytest.param((2, 3, 33, 64), id="multi_nc_multi_row"),
        pytest.param((1, 1, 3, 1025), id="wide_over_1024"),
        pytest.param((1, 1, 1025, 32), id="tall_over_1024"),
        pytest.param((1, 1, 1, 1), id="tiny"),
        pytest.param((1, 1, 1, 1024), id="width_eq_stride"),
        pytest.param((1, 1, 1, 1025), id="width_gt_stride_remainder"),
        pytest.param((1, 1, 1, 2048), id="two_full_chunks"),
        pytest.param((1, 1, 1, 2049), id="two_full_chunks_remainder"),
        pytest.param((1, 1, 1, 4096), id="extreme_row_width"),
        pytest.param((1, 1, 2, 1, 1, 3, 1025), id="rank7_weird_wide"),
        # Alignment boundary edge cases (element_size vs element_size_aligned)
        pytest.param((1, 1, 1, 2), id="w2_4bytes"),
        pytest.param((1, 1, 1, 16), id="w16_wh_dram_align"),
        pytest.param((1, 1, 1, 31), id="w31_just_under_bh_align"),
        pytest.param((1, 1, 1, 32), id="w32_exact_bh_align"),
        pytest.param((1, 1, 1, 33), id="w33_just_over_bh_align"),
        pytest.param((1, 1, 512, 3), id="many_rows_narrow_w3"),
        pytest.param((1, 1, 7, 13), id="prime_dims_7x13"),
    ]

    DTYPE_CASES = [
        pytest.param(torch.bfloat16, ttnn.bfloat16, id="bfloat16"),
        pytest.param(torch.float32, ttnn.float32, id="float32"),
        pytest.param(torch.int32, ttnn.int32, id="int32"),
        pytest.param(torch.uint32, ttnn.uint32, id="uint32"),
    ]

    BROADCAST_CASES = [
        pytest.param("native", "b", id="native"),
        pytest.param("scalar", "b", id="scalar_b"),
        pytest.param("row", "a", id="row_a"),
        pytest.param("row", "b", id="row_b"),
        pytest.param("col", "a", id="col_a"),
        pytest.param("col", "b", id="col_b"),
        pytest.param("mixed", "a", id="mixed_row_a_col_b"),
        pytest.param("mixed", "b", id="mixed_col_a_row_b"),
    ]

    MEMORY_CONFIG_CASES = [
        pytest.param(ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG, None, id="default"),
        pytest.param(ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG, id="dram_dram_dram"),
        pytest.param(ttnn.L1_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG, id="l1_l1_l1"),
        pytest.param(ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG, id="dram_l1_dram"),
        pytest.param(ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG, id="l1_dram_l1"),
    ]

    @pytest.mark.parametrize("shape", SHAPES)
    @pytest.mark.parametrize("dtype_pt,dtype_tt", DTYPE_CASES)
    @pytest.mark.parametrize("mode,bcast_on", BROADCAST_CASES)
    @pytest.mark.parametrize("a_config,b_config,out_config", MEMORY_CONFIG_CASES)
    def test_binary_row_major(self, device, shape, dtype_pt, dtype_tt, mode, bcast_on, a_config, b_config, out_config):
        torch.manual_seed(0)

        if mode == "mixed":
            row_shape = tuple(shape[:-2]) + (1, shape[-1])
            col_shape = tuple(shape[:-2]) + (shape[-2], 1)
            a_shape, b_shape = (row_shape, col_shape) if bcast_on == "a" else (col_shape, row_shape)
        else:
            if mode == "native":
                bcast_shape = tuple(shape)
            elif mode == "scalar":
                bcast_shape = (1,) * len(shape)
            elif mode == "row":
                bcast_shape = tuple(shape[:-2]) + (1, shape[-1])
            else:
                bcast_shape = tuple(shape[:-2]) + (shape[-2], 1)
            a_shape, b_shape = (bcast_shape, tuple(shape)) if bcast_on == "a" else (tuple(shape), bcast_shape)

        if dtype_pt in (torch.bfloat16, torch.float32):
            pt_a = torch.randn(a_shape, dtype=dtype_pt)
            pt_b = torch.randn(b_shape, dtype=dtype_pt)
        elif dtype_pt == torch.int32:
            pt_a = torch.randint(-1000, 1000, a_shape, dtype=dtype_pt)
            pt_b = torch.randint(-1000, 1000, b_shape, dtype=dtype_pt)
        else:
            pt_a = torch.randint(0, 1000, a_shape, dtype=torch.int64).to(torch.uint32)
            pt_b = torch.randint(0, 1000, b_shape, dtype=torch.int64).to(torch.uint32)

        tt_a = ttnn.from_torch(
            pt_a,
            dtype=dtype_tt,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
            memory_config=a_config,
        )
        tt_b = ttnn.from_torch(
            pt_b,
            dtype=dtype_tt,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
            memory_config=b_config,
        )

        add_kwargs = {}
        if out_config is not None:
            add_kwargs["memory_config"] = out_config

        with ttnn.manage_config("throw_exception_on_fallback", True):
            tt_out = ttnn.add(tt_a, tt_b, **add_kwargs)

        tt_out = ttnn.to_torch(tt_out)
        if dtype_pt == torch.uint32:
            reference = torch.add(pt_a.to(torch.int64), pt_b.to(torch.int64)).to(tt_out.dtype)
            assert torch.equal(tt_out, reference)
        elif dtype_pt == torch.int32:
            assert torch.equal(tt_out, torch.add(pt_a, pt_b))
        else:
            assert_with_pcc(tt_out, torch.add(pt_a, pt_b))

    SCALAR_SHAPES = [
        pytest.param((1, 1, 32, 32), id="tile_aligned"),
        pytest.param((1, 1, 35, 35), id="non_tile_aligned"),
        pytest.param((4, 2, 17, 19), id="weird_nc_hw"),
        pytest.param((1, 1, 1, 1), id="tiny"),
        pytest.param((1, 1, 1, 33), id="w33_just_over_bh_align"),
        pytest.param((1, 1, 512, 3), id="many_rows_narrow_w3"),
    ]

    SCALAR_DTYPE_CASES = [
        pytest.param(torch.bfloat16, ttnn.bfloat16, id="bfloat16"),
        pytest.param(torch.float32, ttnn.float32, id="float32"),
    ]

    @pytest.mark.parametrize("shape", SCALAR_SHAPES)
    @pytest.mark.parametrize("dtype_pt,dtype_tt", SCALAR_DTYPE_CASES)
    @pytest.mark.parametrize(
        "a_config",
        [
            pytest.param(ttnn.DRAM_MEMORY_CONFIG, id="dram"),
            pytest.param(ttnn.L1_MEMORY_CONFIG, id="l1"),
        ],
    )
    def test_binary_row_major_scalar(self, device, shape, dtype_pt, dtype_tt, a_config):
        torch.manual_seed(0)
        scalar_val = 2.5

        pt_a = torch.randn(shape, dtype=dtype_pt)
        tt_a = ttnn.from_torch(
            pt_a,
            dtype=dtype_tt,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
            memory_config=a_config,
        )

        with ttnn.manage_config("throw_exception_on_fallback", True):
            tt_out = ttnn.add(tt_a, scalar_val)

        tt_out = ttnn.to_torch(tt_out)
        assert_with_pcc(tt_out, torch.add(pt_a, scalar_val))


@pytest.mark.parametrize(
    "a_shape, b_shape, a_shard_size, b_shard_size, core_range",
    (
        [
            torch.Size([5, 6, 320, 2]),
            torch.Size([5, 6, 320, 1]),
            [320, 32],
            [320, 32],
            ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (4, 5))}),
        ],
        [
            torch.Size([5, 6, 320, 33]),
            torch.Size([5, 6, 320, 1]),
            [320, 64],
            [320, 32],
            ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (4, 5))}),
        ],
        [
            torch.Size([5, 6, 1, 1]),
            torch.Size([5, 6, 1, 1]),
            [32, 32],
            [32, 32],
            ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (4, 5))}),
        ],
        [
            torch.Size([5, 6, 2, 2]),
            torch.Size([5, 6, 2, 1]),
            [32, 32],
            [32, 32],
            ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (4, 5))}),
        ],
    ),
)
def test_binary_sharded_bcast_w_size(a_shape, b_shape, a_shard_size, b_shard_size, core_range, device):
    torch.manual_seed(0)
    a_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=torch.bfloat16), ttnn.bfloat16)(a_shape)
    b_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=torch.bfloat16), ttnn.bfloat16)(b_shape)

    a_shard_config = ttnn.create_sharded_memory_config(
        a_shard_size,
        core_grid=core_range,
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    b_shard_config = ttnn.create_sharded_memory_config(
        b_shard_size,
        core_grid=core_range,
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    a_tt = ttnn.from_torch(
        a_pt,
        dtype=ttnn.bfloat16,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=a_shard_config,
    )
    b_tt = ttnn.from_torch(
        b_pt,
        dtype=ttnn.bfloat16,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=b_shard_config,
    )

    out_pt = torch.add(a_pt, b_pt)
    out_tt_sharded = ttnn.add(a_tt, b_tt, memory_config=a_shard_config)
    out_tt_sharded = ttnn.to_torch(out_tt_sharded)
    assert_with_pcc(out_tt_sharded, out_pt)


@pytest.mark.parametrize(
    "dtype_pt, dtype_tt",
    ([torch.bfloat16, ttnn.bfloat16],),
)
@pytest.mark.parametrize(
    "a_shape, b_shape, shard_type, shard_size, core_range",
    (
        # for row major layout, shard shape must be divisible by tile height and width
        [
            torch.Size([64, 33]),
            torch.Size([64, 33]),
            ttnn.ShardStrategy.HEIGHT,
            [32, 33],
            ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 1))}),
        ],
    ),
)
def test_binary_sharded_invalid_row_major_layout(
    a_shape, b_shape, shard_type, shard_size, core_range, dtype_pt, dtype_tt, device, expect_error
):
    torch.manual_seed(0)
    a_sharded_config = ttnn.create_sharded_memory_config(
        shard_size,
        core_grid=core_range,
        strategy=shard_type,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    b_sharded_config = ttnn.create_sharded_memory_config(
        shard_size,
        core_grid=core_range,
        strategy=shard_type,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )
    a_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(a_shape)
    b_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(b_shape)

    with expect_error(RuntimeError, "Physical shard shape"):
        a_tt = ttnn.from_torch(
            a_pt,
            dtype=ttnn.bfloat16,
            device=device,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=a_sharded_config,
        )

        b_tt = ttnn.from_torch(
            b_pt,
            dtype=ttnn.bfloat16,
            device=device,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=b_sharded_config,
        )

        _ = ttnn.add(a_tt, b_tt, memory_config=a_sharded_config)


@pytest.mark.parametrize(
    "dtype_pt, dtype_tt",
    ([torch.bfloat16, ttnn.bfloat16],),
)
@pytest.mark.parametrize(
    "a_shape, b_shape, shard_type, shard_size, core_range",
    (
        [
            torch.Size([64, 64]),
            torch.Size([64, 64]),
            ttnn.ShardStrategy.HEIGHT,
            [32, 64],
            ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 1))}),
        ],
        [
            torch.Size([64, 32]),
            torch.Size([64, 32]),
            ttnn.ShardStrategy.HEIGHT,
            [32, 32],
            ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 1))}),
        ],
    ),
)
def test_binary_sharded_row_major_layout_mixed(
    dtype_pt, dtype_tt, a_shape, b_shape, shard_type, shard_size, core_range, device
):
    torch.manual_seed(0)
    a_sharded_config = ttnn.create_sharded_memory_config(
        shard_size,
        core_grid=core_range,
        strategy=shard_type,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    b_sharded_config = ttnn.create_sharded_memory_config(
        shard_size,
        core_grid=core_range,
        strategy=shard_type,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )
    a_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(a_shape)
    b_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(b_shape)
    a_tt = ttnn.from_torch(
        a_pt,
        dtype=dtype_tt,
        device=device,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=a_sharded_config,
    )

    b_tt = ttnn.from_torch(
        b_pt,
        dtype=dtype_tt,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=b_sharded_config,
    )
    out_pt = torch.add(a_pt, b_pt)
    out_tt_sharded = ttnn.add(a_tt, b_tt, memory_config=a_sharded_config)
    out_tt_sharded = ttnn.to_torch(out_tt_sharded)
    assert_with_pcc(out_tt_sharded, out_pt)

    out_pt = torch.add(a_pt, b_pt)
    out_tt_sharded = ttnn.add(a_tt, b_tt)
    out_tt_sharded = ttnn.to_torch(out_tt_sharded)
    assert_with_pcc(out_tt_sharded, out_pt)


@pytest.mark.parametrize(
    "a_shape, b_shape",
    [
        [[1, 1, 7, 7], [1, 1, 7, 7]],
        [[1, 1, 71, 71], [1, 1, 71, 71]],
        [[7, 71, 71, 7], [7, 71, 71, 7]],
        [[1, 1, 7, 7], [1, 71, 7, 7]],
        [[1, 71, 7, 7], [1, 1, 7, 7]],
        [[71, 1, 7, 7], [1, 1, 7, 7]],
        [[1, 1, 7, 7], [71, 1, 7, 7]],
        [[1, 1, 7, 7], [7, 71, 7, 7]],
        [[7, 71, 7, 7], [1, 1, 7, 7]],
        [[920, 1, 256], [256]],
        [[256], [920, 1, 256]],
    ],
)
def test_binary_subtile_no_bcast(a_shape, b_shape, device):
    torch.manual_seed(0)

    torch_input_tensor_a, input_tensor_a = rand_bf16_gen(a_shape, device)
    torch_input_tensor_b, input_tensor_b = rand_bf16_gen(b_shape, device)

    torch_output_tensor = torch_input_tensor_a + torch_input_tensor_b

    output_tensor = ttnn.add(input_tensor_a, input_tensor_b, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    output_tensor = ttnn.to_torch(output_tensor)

    assert output_tensor.shape == torch_output_tensor.shape
    assert ttnn.pearson_correlation_coefficient(torch_output_tensor, output_tensor) >= 0.99988


@pytest.mark.parametrize(
    "a_shape, b_shape",
    [
        [[1, 1, 320, 320], [1, 1, 1, 320]],
        [[1, 1, 1, 320], [1, 1, 320, 320]],
        [[1, 4, 320, 320], [1, 1, 1, 320]],
        [[1, 1, 1, 320], [1, 4, 320, 320]],
        [[4, 1, 320, 320], [1, 1, 1, 320]],
        [[1, 1, 1, 320], [4, 1, 320, 320]],
        [[4, 4, 320, 320], [1, 1, 1, 320]],
        [[1, 1, 1, 320], [4, 4, 320, 320]],
        [[8192, 8192], [1, 8192]],
        [[1, 8192], [8192, 8192]],
    ],
)
def test_binary_subtile_row_bcast(a_shape, b_shape, device):
    torch.manual_seed(0)

    torch_input_tensor_a, input_tensor_a = rand_bf16_gen(a_shape, device)
    torch_input_tensor_b, input_tensor_b = rand_bf16_gen(b_shape, device)

    torch_output_tensor = torch_input_tensor_a - torch_input_tensor_b

    output_tensor = ttnn.subtract(input_tensor_a, input_tensor_b, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    output_tensor = ttnn.to_torch(output_tensor)

    assert output_tensor.shape == torch_output_tensor.shape
    assert ttnn.pearson_correlation_coefficient(torch_output_tensor, output_tensor) >= 0.99988


@pytest.mark.parametrize(
    "a_shape, b_shape",
    [
        [[1, 1, 320, 1], [1, 1, 320, 320]],
        # a bcast, b no bcast
        [[1, 1, 320, 1], [1, 4, 320, 320]],
        [[1, 1, 320, 1], [4, 1, 320, 320]],
        [[1, 1, 320, 1], [4, 4, 320, 320]],
        [[4, 1, 320, 1], [1, 1, 320, 320]],
        [[1, 4, 320, 1], [1, 1, 320, 320]],
        [[4, 4, 320, 1], [1, 1, 320, 320]],
        [[1, 4, 320, 1], [4, 1, 320, 320]],
        [[4, 1, 320, 1], [1, 4, 320, 320]],
        [[4, 4, 320, 1], [4, 4, 320, 320]],
        # a no bcast, b bcast
        [[1, 1, 320, 320], [1, 4, 320, 1]],
        [[1, 1, 320, 320], [4, 1, 320, 1]],
        [[1, 1, 320, 320], [4, 4, 320, 1]],
        [[4, 1, 320, 320], [1, 1, 320, 1]],
        [[1, 4, 320, 320], [1, 1, 320, 1]],
        [[4, 4, 320, 320], [1, 1, 320, 1]],
        [[1, 4, 320, 320], [4, 1, 320, 1]],
        [[4, 1, 320, 320], [1, 4, 320, 1]],
        [[4, 4, 320, 320], [4, 4, 320, 1]],
    ],
)
def test_binary_subtile_col_bcast(a_shape, b_shape, device):
    torch.manual_seed(0)

    torch_input_tensor_a, input_tensor_a = rand_bf16_gen(a_shape, device)
    torch_input_tensor_b, input_tensor_b = rand_bf16_gen(b_shape, device)

    torch_output_tensor = torch_input_tensor_a + torch_input_tensor_b

    output_tensor = ttnn.add(input_tensor_a, input_tensor_b, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    output_tensor = ttnn.to_torch(output_tensor)

    assert output_tensor.shape == torch_output_tensor.shape
    assert_with_pcc(torch_output_tensor, output_tensor)


@pytest.mark.parametrize(
    "a_shape, b_shape",
    [
        [[1, 1, 1, 1], [1, 1, 320, 320]],
        [[1, 1, 320, 320], [1, 1, 1, 1]],
        # a scalar, b no bcast
        [[1, 1, 1, 1], [1, 4, 320, 320]],
        [[1, 1, 1, 1], [4, 1, 320, 320]],
        [[1, 1, 1, 1], [4, 4, 320, 320]],
        [[1, 4, 1, 1], [1, 1, 320, 320]],
        [[4, 1, 1, 1], [1, 1, 320, 320]],
        [[4, 4, 1, 1], [1, 1, 320, 320]],
        # # a no bast, b scalar
        [[1, 1, 320, 320], [1, 4, 1, 1]],
        [[1, 1, 320, 320], [4, 1, 1, 1]],
        [[1, 1, 320, 320], [4, 4, 1, 1]],
        [[1, 4, 320, 320], [1, 1, 1, 1]],
        [[4, 1, 320, 320], [1, 1, 1, 1]],
        [[4, 4, 320, 320], [1, 1, 1, 1]],
    ],
)
def test_binary_subtile_scalar_bcast(a_shape, b_shape, device):
    torch.manual_seed(0)

    torch_input_tensor_a, input_tensor_a = rand_bf16_gen(a_shape, device)
    torch_input_tensor_b, input_tensor_b = rand_bf16_gen(b_shape, device)

    torch_output_tensor = torch_input_tensor_a + torch_input_tensor_b

    output_tensor = ttnn.add(input_tensor_a, input_tensor_b, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    output_tensor = ttnn.to_torch(output_tensor)

    assert output_tensor.shape == torch_output_tensor.shape
    assert ttnn.pearson_correlation_coefficient(torch_output_tensor, output_tensor) >= 0.99988


@pytest.mark.parametrize(
    "a_shape, b_shape",
    [
        [[1, 1, 9600, 1], [1, 1, 1, 9600]],
        [[1, 1, 1, 9600], [1, 1, 9600, 1]],
        # a col, b row
        [[1, 1, 320, 1], [1, 4, 1, 320]],
        [[1, 1, 320, 1], [4, 1, 1, 320]],
        [[1, 1, 320, 1], [4, 4, 1, 320]],
        [[4, 1, 320, 1], [1, 1, 1, 320]],
        [[1, 4, 320, 1], [1, 1, 1, 320]],
        [[4, 4, 320, 1], [1, 1, 1, 320]],
        [[1, 4, 320, 1], [4, 1, 1, 320]],
        [[4, 1, 320, 1], [1, 4, 1, 320]],
        [[4, 4, 320, 1], [4, 4, 1, 320]],
        # a row, b col
        [[1, 1, 1, 320], [1, 4, 320, 1]],
        [[1, 1, 1, 320], [4, 1, 320, 1]],
        [[1, 1, 1, 320], [4, 4, 320, 1]],
        [[4, 1, 1, 320], [1, 1, 320, 1]],
        [[1, 4, 1, 320], [1, 1, 320, 1]],
        [[4, 4, 1, 320], [1, 1, 320, 1]],
        [[1, 4, 1, 320], [4, 1, 320, 1]],
        [[4, 1, 1, 320], [1, 4, 320, 1]],
        [[4, 4, 1, 320], [4, 4, 320, 1]],
    ],
)
def test_binary_subtile_row_b_col_a_bcast(a_shape, b_shape, device):
    torch.manual_seed(0)

    torch_input_tensor_a, input_tensor_a = rand_bf16_gen(a_shape, device)
    torch_input_tensor_b, input_tensor_b = rand_bf16_gen(b_shape, device)

    torch_output_tensor = torch_input_tensor_a - torch_input_tensor_b
    # add is non associative, so we use subtract to test the bcast because it is associative
    output_tensor = ttnn.subtract(input_tensor_a, input_tensor_b, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    output_tensor = ttnn.to_torch(output_tensor)

    assert output_tensor.shape == torch_output_tensor.shape
    assert ttnn.pearson_correlation_coefficient(torch_output_tensor, output_tensor) >= 0.99988


@pytest.mark.parametrize(
    "input_shape_a",
    [
        torch.Size([32, 32]),
        torch.Size([64, 64]),
        torch.Size([1, 1, 32, 32]),
        torch.Size([1, 1, 320, 384]),
        torch.Size([1, 3, 320, 384]),
    ],
)
@pytest.mark.parametrize("bcast_dim", [ttnn.BcastOpDim.H, ttnn.BcastOpDim.W, ttnn.BcastOpDim.HW])
@pytest.mark.parametrize("math_op", [ttnn.BcastOpMath.ADD, ttnn.BcastOpMath.SUB, ttnn.BcastOpMath.MUL])
def test_bcast(input_shape_a, device, bcast_dim, math_op):
    torch.manual_seed(0)
    input_shape_b = list(input_shape_a)

    if bcast_dim == ttnn.BcastOpDim.H or bcast_dim == ttnn.BcastOpDim.HW:
        input_shape_b[-2] = 1

    if bcast_dim == ttnn.BcastOpDim.W or bcast_dim == ttnn.BcastOpDim.HW:
        input_shape_b[-1] = 1
    a_pt = gen_func_with_cast_tt(partial(torch_random, low=-100, high=100, dtype=torch.bfloat16), ttnn.bfloat16)(
        input_shape_a
    )
    b_pt = gen_func_with_cast_tt(partial(torch_random, low=-90, high=90, dtype=torch.bfloat16), ttnn.bfloat16)(
        input_shape_b
    )

    a_tt = ttnn.from_torch(
        a_pt,
        dtype=ttnn.bfloat16,
        device=device,
        layout=ttnn.TILE_LAYOUT,
    )

    b_tt = ttnn.from_torch(
        b_pt,
        dtype=ttnn.bfloat16,
        device=device,
        layout=ttnn.TILE_LAYOUT,
    )

    output_tensor = ttnn.bcast(a_tt, b_tt, math_op, bcast_dim)

    golden_function = ttnn.get_golden_function(ttnn.bcast)
    golden_tensor = golden_function(a_pt, b_pt, math_op, bcast_dim)

    comp_pass = compare_pcc([output_tensor], [golden_tensor], 0.9999)
    assert comp_pass


def test_yolov8_add_small(device):
    tor_a = torch.tensor(
        [
            [
                [
                    [
                        1.843750000000000,
                        2.546875000000000,
                        2.968750000000000,
                        2.109375000000000,
                        2.156250000000000,
                        2.718750000000000,
                        2.000000000000000,
                        1.312500000000000,
                        1.976562500000000,
                        2.187500000000000,
                        1.468750000000000,
                        1.578125000000000,
                        1.851562500000000,
                        1.812500000000000,
                        1.648437500000000,
                        1.687500000000000,
                    ]
                ],
                [
                    [
                        1.484375000000000,
                        1.398437500000000,
                        1.570312500000000,
                        1.757812500000000,
                        2.343750000000000,
                        1.851562500000000,
                        2.359375000000000,
                        1.976562500000000,
                        1.679687500000000,
                        2.062500000000000,
                        1.000000000000000,
                        1.093750000000000,
                        0.910156250000000,
                        1.789062500000000,
                        1.882812500000000,
                        2.218750000000000,
                    ]
                ],
                [
                    [
                        36.750000000000000,
                        36.750000000000000,
                        39.250000000000000,
                        40.750000000000000,
                        41.000000000000000,
                        37.000000000000000,
                        37.250000000000000,
                        35.250000000000000,
                        36.750000000000000,
                        34.750000000000000,
                        37.500000000000000,
                        34.250000000000000,
                        37.500000000000000,
                        37.500000000000000,
                        36.500000000000000,
                        37.000000000000000,
                    ]
                ],
                [
                    [
                        0.656250000000000,
                        0.562500000000000,
                        0.476562500000000,
                        0.460937500000000,
                        0.730468750000000,
                        0.578125000000000,
                        0.679687500000000,
                        0.718750000000000,
                        0.988281250000000,
                        0.761718750000000,
                        0.765625000000000,
                        0.730468750000000,
                        0.574218750000000,
                        0.671875000000000,
                        0.777343750000000,
                        0.589843750000000,
                    ]
                ],
            ]
        ],
        dtype=torch.bfloat16,
    )

    tor_b = torch.tensor(
        [[[[-1.541992187500000]], [[-1.537109375000000]], [[-0.816894531250000]], [[-0.034881591796875]]]],
        dtype=torch.float32,
    )

    print("tor_a", tor_a.shape)
    print("tor_b", tor_b.shape)
    tor_res = torch.add(tor_a, tor_b)
    mem = ttnn.MemoryConfig(
        memory_layout=ttnn.TensorMemoryLayout.INTERLEAVED, buffer_type=ttnn.BufferType.L1, shard_spec=None
    )

    tt_a = ttnn.from_torch(tor_a, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mem)
    tt_b = ttnn.from_torch(tor_b, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mem)
    #  print("with typecast")
    #  tt_a = ttnn.typecast(tt_a, dtype=ttnn.float32)
    print("add")
    result = ttnn.add(tt_a, tt_b)

    tt_res = ttnn.to_torch(result)
    #  print("tt_res", tt_res)

    pcc = compare_pcc([result], [tor_res], 0.999)
    assert pcc


def rand_gen(shape, device, *, dtype, tt_dtype, min=0, max=1, memory_config):
    pt = torch.rand(shape, dtype=dtype) * (max - min) + min
    tt = ttnn.from_torch(pt, device=device, layout=ttnn.TILE_LAYOUT, memory_config=memory_config, dtype=tt_dtype)
    return pt, tt


@pytest.mark.parametrize(
    "dtype_pt_a, dtype_tt_a, dtype_pt_b, dtype_tt_b",
    (
        [torch.bfloat16, ttnn.bfloat16, torch.float32, ttnn.float32],
        [torch.float32, ttnn.float32, torch.bfloat16, ttnn.bfloat16],
    ),
)
def test_binary_mixed_add(dtype_pt_a, dtype_tt_a, dtype_pt_b, dtype_tt_b, device):
    torch.manual_seed(0)
    a_shape = torch.Size([1, 4, 2, 160])
    b_shape = torch.Size([1, 4, 1, 160])
    mem = ttnn.MemoryConfig(
        memory_layout=ttnn.TensorMemoryLayout.INTERLEAVED, buffer_type=ttnn.BufferType.L1, shard_spec=None
    )
    a_pt, a_tt = rand_gen(a_shape, device, dtype=dtype_pt_a, tt_dtype=dtype_tt_a, memory_config=mem)
    b_pt, b_tt = rand_gen(b_shape, device, dtype=dtype_pt_b, tt_dtype=dtype_tt_b, memory_config=mem)

    golden_fn = ttnn.get_golden_function(ttnn.add)

    out_tt = ttnn.add(a_tt, b_tt)
    out_pt = golden_fn(a_pt, b_pt)

    assert_with_pcc(out_pt, out_tt)


def test_add_1m(device):
    torch.manual_seed(0)
    a = torch.ones(1, 1) * 1_000_000
    b = torch.ones(32, 32)
    c = a + b

    ta = ttnn.from_torch(a, device=device, layout=ttnn.TILE_LAYOUT)
    tb = ttnn.from_torch(b, device=device, layout=ttnn.TILE_LAYOUT)
    tc = ttnn.add(ta, tb)

    # torch.allclose() will fail when op internally uses TF32 format
    # assert torch.allclose(c, ttnn.to_torch(tc)), f"{c} != {ttnn.to_torch(tc)}"
    assert_with_pcc(c, ttnn.to_torch(tc))


def test_add_i32(device):
    torch.manual_seed(2024)
    a = torch.cat([torch.zeros(128, dtype=torch.int32), torch.ones(128, dtype=torch.int32)])
    a = torch.reshape(a, (1, 1, 1, 256))
    b = torch.zeros((1, 1, 256, 256), dtype=torch.int32)

    torch_add = a + b

    input_tensor_a = ttnn.from_torch(a, dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=device)
    input_tensor_b = ttnn.from_torch(b, dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=device)
    output_tensor = ttnn.add(input_tensor_a, input_tensor_b)

    output_tensor = ttnn.to_torch(output_tensor)
    assert torch.equal(torch_add, output_tensor)


@pytest.mark.parametrize(
    "shapes",
    [
        [[8, 16, 32], [1, 1, 1]],
        [[8, 16, 32], [1, 1, 32]],
    ],
)
def test_sub_implicit_broadcast(device, shapes):
    torch.manual_seed(0)

    torch_input_tensor_a = torch.rand(shapes[0], dtype=torch.float32)
    torch_input_tensor_b = torch.rand(shapes[1], dtype=torch.float32)
    torch_output_tensor = torch.sub(torch_input_tensor_a, torch_input_tensor_b)

    input_tensor_a = ttnn.from_torch(
        torch_input_tensor_a,
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    input_tensor_b = ttnn.from_torch(
        torch_input_tensor_b,
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    output_tensor = ttnn.sub(input_tensor_a, input_tensor_b, dtype=ttnn.float32, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    output_tensor = ttnn.to_torch(output_tensor)

    assert_with_pcc(torch_output_tensor, output_tensor, 0.9999)


def test_small_fp32_multiply(device):
    # Scaling with 0.01 to get realistic values that appear during training.
    a = ttnn.from_torch(0.01 * torch.randn((1, 1, 2048), dtype=torch.float32), layout=ttnn.TILE_LAYOUT, device=device)
    b = ttnn.from_torch(0.01 * torch.randn((4, 32, 2048), dtype=torch.float32), layout=ttnn.TILE_LAYOUT, device=device)

    out_torch = torch.multiply(ttnn.to_torch(a), ttnn.to_torch(b))
    # print("Torch multiply result:")
    # print(out_torch)

    out = ttnn.multiply(a, b)
    # print("TTNN multiply result:")
    # print(out)

    # assert_allclose(out_torch, ttnn.to_torch(out))
    assert_with_pcc(out_torch, ttnn.to_torch(out))


block_sharded_memory_config = ttnn.create_sharded_memory_config(
    [32, 32],
    core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 1))}),
    strategy=ttnn.ShardStrategy.BLOCK,
    orientation=ttnn.ShardOrientation.ROW_MAJOR,
    use_height_and_width_as_shard_shape=True,
)


@pytest.mark.parametrize(
    "dtype_pt, dtype_tt",
    ([torch.bfloat16, ttnn.bfloat16],),
)
def test_binary_sharded_bcast_w_block(device, dtype_pt, dtype_tt):
    torch.manual_seed(0)
    a_shape = torch.Size([2, 7, 32 * 2, 4 * 32])
    b_shape = torch.Size([1, 7, 32 * 2, 1])

    a_sharded_config = ttnn.create_sharded_memory_config(
        [2 * 32 * 2, 32],
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (3, 6))}),
        strategy=ttnn.ShardStrategy.BLOCK,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    b_sharded_config = ttnn.create_sharded_memory_config(
        [32 * 2, 32],
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 6))}),
        strategy=ttnn.ShardStrategy.BLOCK,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    input_combinations = (
        (ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG, a_sharded_config),
        (ttnn.DRAM_MEMORY_CONFIG, b_sharded_config, ttnn.DRAM_MEMORY_CONFIG),
        (ttnn.DRAM_MEMORY_CONFIG, b_sharded_config, a_sharded_config),
        (a_sharded_config, ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG),
        (a_sharded_config, ttnn.DRAM_MEMORY_CONFIG, a_sharded_config),
        (a_sharded_config, b_sharded_config, ttnn.DRAM_MEMORY_CONFIG),
        (a_sharded_config, b_sharded_config, a_sharded_config),
    )

    for a_config, b_config, out_config in input_combinations:
        a_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(a_shape)
        b_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(b_shape)

        a_tt = ttnn.from_torch(
            a_pt,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=a_config,
        )
        b_tt = ttnn.from_torch(
            b_pt,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=b_config,
        )

        out_pt = torch.add(a_pt, b_pt)
        out_tt_sharded = ttnn.add(a_tt, b_tt, memory_config=out_config)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        assert_with_pcc(out_pt, out_tt_sharded)

        out_pt = torch.add(a_pt, b_pt)
        out_tt_sharded = ttnn.add(a_tt, b_tt)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        assert_with_pcc(out_pt, out_tt_sharded)

        # swap a and b
        out_pt = torch.add(b_pt, a_pt)
        out_tt_sharded = ttnn.add(b_tt, a_tt)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        assert_with_pcc(out_pt, out_tt_sharded)


@pytest.mark.parametrize(
    "dtype_pt, dtype_tt",
    ([torch.bfloat16, ttnn.bfloat16],),
)
def test_binary_sharded_bcast_h_block(device, dtype_pt, dtype_tt):
    torch.manual_seed(0)
    a_shape = torch.Size([2, 7, 32 * 2, 4 * 32])
    b_shape = torch.Size([1, 7, 1, 4 * 32])

    a_sharded_config = ttnn.create_sharded_memory_config(
        [2 * 32 * 2, 32],
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (3, 6))}),
        strategy=ttnn.ShardStrategy.BLOCK,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    b_sharded_config = ttnn.create_sharded_memory_config(
        [32, 32],
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (3, 6))}),
        strategy=ttnn.ShardStrategy.BLOCK,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    input_combinations = (
        (ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG, a_sharded_config),
        (ttnn.DRAM_MEMORY_CONFIG, b_sharded_config, ttnn.DRAM_MEMORY_CONFIG),
        (ttnn.DRAM_MEMORY_CONFIG, b_sharded_config, a_sharded_config),
        (a_sharded_config, ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG),
        (a_sharded_config, ttnn.DRAM_MEMORY_CONFIG, a_sharded_config),
        (a_sharded_config, b_sharded_config, ttnn.DRAM_MEMORY_CONFIG),
        (a_sharded_config, b_sharded_config, a_sharded_config),
    )

    for a_config, b_config, out_config in input_combinations:
        a_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(a_shape)
        b_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(b_shape)

        a_tt = ttnn.from_torch(
            a_pt,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=a_config,
        )
        b_tt = ttnn.from_torch(
            b_pt,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=b_config,
        )

        out_pt = torch.add(a_pt, b_pt)
        out_tt_sharded = ttnn.add(a_tt, b_tt, memory_config=out_config)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        assert_with_pcc(out_pt, out_tt_sharded)

        out_pt = torch.add(a_pt, b_pt)
        out_tt_sharded = ttnn.add(a_tt, b_tt)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        assert_with_pcc(out_pt, out_tt_sharded)


@pytest.mark.parametrize(
    "dtype_pt, dtype_tt",
    ([torch.bfloat16, ttnn.bfloat16],),
)
def test_binary_sharded_bcast_scalar_block(device, dtype_pt, dtype_tt):
    torch.manual_seed(0)
    a_shape = torch.Size([2, 7, 32 * 2, 4 * 32])
    b_shape = torch.Size([1, 7, 1, 1])

    a_sharded_config = ttnn.create_sharded_memory_config(
        [2 * 32 * 2, 32],
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (3, 6))}),
        strategy=ttnn.ShardStrategy.BLOCK,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    b_sharded_config = ttnn.create_sharded_memory_config(
        [32, 32],
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 6))}),
        strategy=ttnn.ShardStrategy.BLOCK,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    input_combinations = (
        (ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG, a_sharded_config),
        (ttnn.DRAM_MEMORY_CONFIG, b_sharded_config, ttnn.DRAM_MEMORY_CONFIG),
        (ttnn.DRAM_MEMORY_CONFIG, b_sharded_config, a_sharded_config),
        (a_sharded_config, ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG),
        (a_sharded_config, ttnn.DRAM_MEMORY_CONFIG, a_sharded_config),
        (a_sharded_config, b_sharded_config, ttnn.DRAM_MEMORY_CONFIG),
        (a_sharded_config, b_sharded_config, a_sharded_config),
    )

    for a_config, b_config, out_config in input_combinations:
        a_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(a_shape)
        b_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(b_shape)

        a_tt = ttnn.from_torch(
            a_pt,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=a_config,
        )
        b_tt = ttnn.from_torch(
            b_pt,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=b_config,
        )

        out_pt = torch.add(a_pt, b_pt)
        out_tt_sharded = ttnn.add(a_tt, b_tt, memory_config=out_config)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        assert_with_pcc(out_pt, out_tt_sharded)

        out_pt = torch.add(a_pt, b_pt)
        out_tt_sharded = ttnn.add(a_tt, b_tt)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        assert_with_pcc(out_pt, out_tt_sharded)


@pytest.mark.parametrize(
    "dtype_pt, dtype_tt",
    ([torch.bfloat16, ttnn.bfloat16],),
)
def test_binary_sharded_bcast_hw_mixed_block(device, dtype_pt, dtype_tt):
    torch.manual_seed(0)
    a_shape = torch.Size([2, 7, 32 * 2, 1])
    b_shape = torch.Size([1, 7, 1, 4 * 32])

    a_sharded_config = ttnn.create_sharded_memory_config(
        [2 * 32 * 2, 32],
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 6))}),
        strategy=ttnn.ShardStrategy.BLOCK,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    b_sharded_config = ttnn.create_sharded_memory_config(
        [32, 4 * 32],
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 6))}),
        strategy=ttnn.ShardStrategy.BLOCK,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    input_combinations = (
        (ttnn.DRAM_MEMORY_CONFIG, b_sharded_config),
        (a_sharded_config, ttnn.DRAM_MEMORY_CONFIG),
        (a_sharded_config, b_sharded_config),
    )

    for a_config, b_config in input_combinations:
        a_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(a_shape)
        b_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(b_shape)

        a_tt = ttnn.from_torch(
            a_pt,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=a_config,
        )
        b_tt = ttnn.from_torch(
            b_pt,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=b_config,
        )

        out_pt = torch.add(a_pt, b_pt)
        out_tt_sharded = ttnn.add(a_tt, b_tt, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        assert_with_pcc(out_pt, out_tt_sharded)

        out_pt = torch.add(b_pt, a_pt)
        out_tt_sharded = ttnn.add(b_tt, a_tt, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        assert_with_pcc(out_pt, out_tt_sharded)


height_sharded_memory_config = ttnn.create_sharded_memory_config(
    [256, 32],
    core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (7, 7))}),
    strategy=ttnn.ShardStrategy.HEIGHT,
    orientation=ttnn.ShardOrientation.ROW_MAJOR,
    use_height_and_width_as_shard_shape=True,
)


@pytest.mark.parametrize(
    "a_shape, b_shape",
    ((torch.Size([1, 1, 16384, 4]), torch.Size([])),),
)
@pytest.mark.parametrize(
    "a_config, b_config, out_config",
    [
        [ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG],
        [ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG, height_sharded_memory_config],
        [height_sharded_memory_config, ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG],
        [height_sharded_memory_config, ttnn.DRAM_MEMORY_CONFIG, height_sharded_memory_config],
    ],
)
@pytest.mark.parametrize(
    "dtype_pt, dtype_tt",
    ([torch.bfloat16, ttnn.bfloat16],),
)
def test_binary_sharded_bcast_scalar_zero_dim(
    a_shape, b_shape, a_config, b_config, out_config, dtype_pt, dtype_tt, device
):
    torch.manual_seed(0)
    a_pt = gen_func_with_cast_tt(partial(torch_random, low=-100, high=100, dtype=dtype_pt), dtype_tt)(a_shape)
    b_pt = gen_func_with_cast_tt(partial(torch_random, low=-100, high=100, dtype=dtype_pt), dtype_tt)(b_shape)

    a_tt = ttnn.from_torch(
        a_pt,
        dtype=dtype_tt,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=a_config,
    )
    b_tt = ttnn.from_torch(
        b_pt,
        dtype=dtype_tt,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=b_config,
    )

    out_pt = torch.mul(a_pt, b_pt)
    out_tt = ttnn.mul(a_tt, b_tt, memory_config=out_config)
    assert_with_pcc(ttnn.to_torch(out_tt), out_pt)

    out_pt = torch.mul(b_pt, a_pt)
    out_tt = ttnn.mul(b_tt, a_tt, memory_config=out_config)
    assert_with_pcc(ttnn.to_torch(out_tt), out_pt)


@pytest.mark.parametrize(
    "dtype_pt, dtype_tt",
    ([torch.bfloat16, ttnn.bfloat16],),
)
def test_binary_sharded_shardspec_mixed_buffer_type(dtype_pt, dtype_tt, device):
    torch.manual_seed(0)
    dram_grid_size = device.dram_grid_size()
    input_shape = (1, 1, dram_grid_size.x * dram_grid_size.y * 32, 32)

    a_pt = gen_func_with_cast_tt(partial(torch_random, low=-100, high=100, dtype=dtype_pt), dtype_tt)(input_shape)
    b_pt = gen_func_with_cast_tt(partial(torch_random, low=-100, high=100, dtype=dtype_pt), dtype_tt)(input_shape)

    shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (2, 3))})
    N, C, H, W = input_shape
    n_cores = 12
    import math

    shard_spec = ttnn.ShardSpec(
        shard_grid, [math.ceil((N * C * H) / n_cores / 32) * 32, W], ttnn.ShardOrientation.ROW_MAJOR
    )
    a_config = ttnn.MemoryConfig(ttnn.types.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard_spec)

    print("dram_grid_size:", dram_grid_size.x * dram_grid_size.y)
    dram_shard_spec = ttnn.ShardSpec(
        ttnn.CoreRangeSet(
            {ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(dram_grid_size.x - 1, dram_grid_size.y - 1))}
        ),
        [
            divup(N * C * H, (dram_grid_size.x * dram_grid_size.y)),
            W,
        ],
        ttnn.ShardOrientation.ROW_MAJOR,
    )
    b_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.DRAM, dram_shard_spec)

    a_tt = ttnn.from_torch(
        a_pt,
        dtype=dtype_tt,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=a_config,
    )
    b_tt = ttnn.from_torch(
        b_pt,
        dtype=dtype_tt,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=b_config,
    )

    out_pt = torch.mul(a_pt, b_pt)
    out_tt = ttnn.mul(a_tt, b_tt)
    assert_with_pcc(ttnn.to_torch(out_tt), out_pt)

    out_pt = torch.mul(b_pt, a_pt)
    out_tt = ttnn.mul(b_tt, a_tt)
    assert_with_pcc(ttnn.to_torch(out_tt), out_pt)


@pytest.mark.parametrize(
    "dtype_pt, dtype_tt",
    ([torch.bfloat16, ttnn.bfloat16],),
)
def test_binary_sharded_shardspec_dram(dtype_pt, dtype_tt, device):
    torch.manual_seed(0)
    dram_grid_size = device.dram_grid_size()
    input_shape = (1, 1, dram_grid_size.x * dram_grid_size.y * 32, 32)
    a_pt = gen_func_with_cast_tt(partial(torch_random, low=-100, high=100, dtype=dtype_pt), dtype_tt)(input_shape)
    b_pt = gen_func_with_cast_tt(partial(torch_random, low=-100, high=100, dtype=dtype_pt), dtype_tt)(input_shape)

    N, C, H, W = input_shape
    print("N, C, H, W:", N, C, H, W)
    dram_shard_spec = ttnn.ShardSpec(
        ttnn.CoreRangeSet(
            {ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(dram_grid_size.x - 1, dram_grid_size.y - 1))}
        ),
        [divup(N * C * H, (dram_grid_size.x * dram_grid_size.y)), W],
        ttnn.ShardOrientation.ROW_MAJOR,
    )
    a_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.DRAM, dram_shard_spec)
    b_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.DRAM, dram_shard_spec)

    a_tt = ttnn.from_torch(
        a_pt,
        dtype=dtype_tt,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=a_config,
    )
    b_tt = ttnn.from_torch(
        b_pt,
        dtype=dtype_tt,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    out_pt = torch.mul(a_pt, b_pt)
    out_tt = ttnn.mul(a_tt, b_tt)
    assert_with_pcc(ttnn.to_torch(out_tt), out_pt)


@pytest.mark.parametrize(
    "dtype_pt, dtype_tt",
    (
        [torch.bfloat16, ttnn.bfloat16],
        [torch.bfloat16, ttnn.bfloat8_b],
        [torch.bfloat16, ttnn.bfloat4_b],
    ),
)
def test_binary_sharded_bcast_w_height_uneven(device, dtype_pt, dtype_tt):
    torch.manual_seed(0)
    a_shape = torch.Size([5, 7, 2 * 32, 4 * 32])
    b_shape = torch.Size([5, 7, 2 * 32, 1])

    a_sharded_config = ttnn.create_sharded_memory_config(
        [11 * 32, 4 * 32],
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 6))}),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    b_sharded_config = ttnn.create_sharded_memory_config(
        [11 * 32, 32],
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 6))}),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    input_combinations = (
        (ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG),
        (ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG, a_sharded_config),
        (ttnn.DRAM_MEMORY_CONFIG, b_sharded_config, ttnn.DRAM_MEMORY_CONFIG),
        (ttnn.DRAM_MEMORY_CONFIG, b_sharded_config, a_sharded_config),
        (a_sharded_config, ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG),
        (a_sharded_config, ttnn.DRAM_MEMORY_CONFIG, a_sharded_config),
        (a_sharded_config, b_sharded_config, ttnn.DRAM_MEMORY_CONFIG),
        (a_sharded_config, b_sharded_config, a_sharded_config),
    )

    for a_config, b_config, out_config in input_combinations:
        a_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(a_shape)
        b_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(b_shape)

        a_tt = ttnn.from_torch(
            a_pt,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=a_config,
        )
        b_tt = ttnn.from_torch(
            b_pt,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=b_config,
        )

        out_pt = torch.add(a_pt, b_pt)
        out_tt_sharded = ttnn.add(a_tt, b_tt, memory_config=out_config)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        if dtype_tt == ttnn.bfloat4_b:
            assert_with_pcc(out_tt_sharded, out_pt, 0.99)
        else:
            assert_with_pcc(out_tt_sharded, out_pt)

        out_tt_sharded = ttnn.add(a_tt, b_tt)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        if dtype_tt == ttnn.bfloat4_b:
            assert_with_pcc(out_tt_sharded, out_pt, 0.99)
        else:
            assert_with_pcc(out_tt_sharded, out_pt)


@pytest.mark.parametrize(
    "dtype_pt, dtype_tt",
    ([torch.bfloat16, ttnn.bfloat16],),
)
def test_binary_sharded_bcast_w_width_uneven(device, dtype_pt, dtype_tt):
    torch.manual_seed(0)
    a_shape = torch.Size([1, 2, 2 * 32, 40 * 32])
    b_shape = torch.Size([1, 1, 2 * 32, 1])

    a_sharded_config = ttnn.create_sharded_memory_config(
        [32 * 2 * 2, 11 * 32],
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 3))}),
        strategy=ttnn.ShardStrategy.WIDTH,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    b_sharded_config = ttnn.create_sharded_memory_config(
        [32 * 2 * 1, 32],
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 0))}),
        strategy=ttnn.ShardStrategy.WIDTH,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    input_combinations = (
        (ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG),
        (ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG, a_sharded_config),
        (ttnn.DRAM_MEMORY_CONFIG, b_sharded_config, ttnn.DRAM_MEMORY_CONFIG),
        (ttnn.DRAM_MEMORY_CONFIG, b_sharded_config, a_sharded_config),
        (a_sharded_config, ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG),
        (a_sharded_config, ttnn.DRAM_MEMORY_CONFIG, a_sharded_config),
        (a_sharded_config, b_sharded_config, ttnn.DRAM_MEMORY_CONFIG),
        (a_sharded_config, b_sharded_config, a_sharded_config),
    )

    for a_config, b_config, out_config in input_combinations:
        a_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(a_shape)
        b_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(b_shape)

        a_tt = ttnn.from_torch(
            a_pt,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=a_config,
        )
        b_tt = ttnn.from_torch(
            b_pt,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=b_config,
        )

        out_pt = torch.add(a_pt, b_pt)
        out_tt_sharded = ttnn.add(a_tt, b_tt, memory_config=out_config)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        assert_with_pcc(out_tt_sharded, out_pt)

        out_pt = torch.add(a_pt, b_pt)
        out_tt_sharded = ttnn.add(a_tt, b_tt)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        assert_with_pcc(out_pt, out_tt_sharded)


@pytest.mark.parametrize(
    "dtype_pt, dtype_tt",
    ([torch.bfloat16, ttnn.bfloat16],),
)
def test_binary_sharded_bcast_w_block_uneven(device, dtype_pt, dtype_tt):
    torch.manual_seed(0)
    a_shape = torch.Size([2, 7, 32 * 2, 3 * 32])
    b_shape = torch.Size([1, 7, 32 * 2, 1])

    a_sharded_config = ttnn.create_sharded_memory_config(
        [3 * 32 * 2, 2 * 32],
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (1, 4))}),
        strategy=ttnn.ShardStrategy.BLOCK,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    b_sharded_config = ttnn.create_sharded_memory_config(
        [32 * 2, 32],
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 6))}),
        strategy=ttnn.ShardStrategy.BLOCK,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    input_combinations = (
        (ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG),
        (ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG, a_sharded_config),
        (ttnn.DRAM_MEMORY_CONFIG, b_sharded_config, ttnn.DRAM_MEMORY_CONFIG),
        (ttnn.DRAM_MEMORY_CONFIG, b_sharded_config, a_sharded_config),
        (a_sharded_config, ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG),
        (a_sharded_config, ttnn.DRAM_MEMORY_CONFIG, a_sharded_config),
        (a_sharded_config, b_sharded_config, ttnn.DRAM_MEMORY_CONFIG),
        (a_sharded_config, b_sharded_config, a_sharded_config),
    )

    for a_config, b_config, out_config in input_combinations:
        a_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(a_shape)
        b_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(b_shape)

        a_tt = ttnn.from_torch(
            a_pt,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=a_config,
        )
        b_tt = ttnn.from_torch(
            b_pt,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=b_config,
        )

        out_pt = torch.add(a_pt, b_pt)
        out_tt_sharded = ttnn.add(a_tt, b_tt, memory_config=out_config)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        assert_with_pcc(out_pt, out_tt_sharded)

        out_pt = torch.add(a_pt, b_pt)
        out_tt_sharded = ttnn.add(a_tt, b_tt)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        assert_with_pcc(out_pt, out_tt_sharded)

        # swap a and b
        out_pt = torch.add(b_pt, a_pt)
        out_tt_sharded = ttnn.add(b_tt, a_tt)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        assert_with_pcc(out_pt, out_tt_sharded)


@pytest.mark.parametrize(
    "dtype_pt, dtype_tt",
    (
        [torch.bfloat16, ttnn.bfloat16],
        [torch.bfloat16, ttnn.bfloat8_b],
        [torch.bfloat16, ttnn.bfloat4_b],
    ),
)
def test_binary_sharded_bcast_h_height_uneven(device, dtype_pt, dtype_tt):
    torch.manual_seed(0)
    a_shape = torch.Size([2, 7, 32 * 2, 4 * 32])
    b_shape = torch.Size([1, 7, 1, 4 * 32])

    a_sharded_config = ttnn.create_sharded_memory_config(
        [3 * 32 * 2, 4 * 32],
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 4))}),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    b_sharded_config = ttnn.create_sharded_memory_config(
        [1 * 32, 4 * 32],
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 6))}),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    input_combinations = (
        (ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG, a_sharded_config),
        (ttnn.DRAM_MEMORY_CONFIG, b_sharded_config, ttnn.DRAM_MEMORY_CONFIG),
        (ttnn.DRAM_MEMORY_CONFIG, b_sharded_config, a_sharded_config),
        (a_sharded_config, ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG),
        (a_sharded_config, ttnn.DRAM_MEMORY_CONFIG, a_sharded_config),
        (a_sharded_config, b_sharded_config, ttnn.DRAM_MEMORY_CONFIG),
        (a_sharded_config, b_sharded_config, a_sharded_config),
    )

    for a_config, b_config, out_config in input_combinations:
        a_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(a_shape)
        b_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(b_shape)

        a_tt = ttnn.from_torch(
            a_pt,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=a_config,
        )
        b_tt = ttnn.from_torch(
            b_pt,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=b_config,
        )

        out_pt = torch.add(a_pt, b_pt)
        out_tt_sharded = ttnn.add(a_tt, b_tt, memory_config=out_config)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        if dtype_tt == ttnn.bfloat4_b:
            assert_with_pcc(out_tt_sharded, out_pt, 0.99)
        else:
            assert_with_pcc(out_tt_sharded, out_pt)

        out_pt = torch.add(a_pt, b_pt)
        out_tt_sharded = ttnn.add(a_tt, b_tt)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        if dtype_tt == ttnn.bfloat4_b:
            assert_with_pcc(out_tt_sharded, out_pt, 0.99)
        else:
            assert_with_pcc(out_tt_sharded, out_pt)


@pytest.mark.parametrize(
    "dtype_pt, dtype_tt",
    ([torch.bfloat16, ttnn.bfloat16],),
)
def test_binary_sharded_bcast_h_width_uneven(device, dtype_pt, dtype_tt):
    torch.manual_seed(0)
    a_shape = torch.Size([2, 1, 64, 7 * 32])
    b_shape = torch.Size([1, 1, 1, 7 * 32])

    a_sharded_config = ttnn.create_sharded_memory_config(
        [2 * 1 * 64, 64],
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 3))}),
        strategy=ttnn.ShardStrategy.WIDTH,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    b_sharded_config = ttnn.create_sharded_memory_config(
        [1 * 32, 64],
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 3))}),
        strategy=ttnn.ShardStrategy.WIDTH,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    input_combinations = (
        (ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG, a_sharded_config),
        (ttnn.DRAM_MEMORY_CONFIG, b_sharded_config, ttnn.DRAM_MEMORY_CONFIG),
        (ttnn.DRAM_MEMORY_CONFIG, b_sharded_config, a_sharded_config),
        (a_sharded_config, ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG),
        (a_sharded_config, ttnn.DRAM_MEMORY_CONFIG, a_sharded_config),
        (a_sharded_config, b_sharded_config, ttnn.DRAM_MEMORY_CONFIG),
        (a_sharded_config, b_sharded_config, a_sharded_config),
    )

    for a_config, b_config, out_config in input_combinations:
        a_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(a_shape)
        b_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(b_shape)

        a_tt = ttnn.from_torch(
            a_pt,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=a_config,
        )
        b_tt = ttnn.from_torch(
            b_pt,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=b_config,
        )

        out_pt = torch.add(a_pt, b_pt)
        out_tt_sharded = ttnn.add(a_tt, b_tt, memory_config=out_config)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        assert_with_pcc(out_pt, out_tt_sharded)

        out_pt = torch.add(a_pt, b_pt)
        out_tt_sharded = ttnn.add(a_tt, b_tt)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        assert_with_pcc(out_pt, out_tt_sharded)


@pytest.mark.parametrize(
    "dtype_pt, dtype_tt",
    ([torch.bfloat16, ttnn.bfloat16],),
)
def test_binary_sharded_bcast_h_block_uneven(device, dtype_pt, dtype_tt):
    torch.manual_seed(0)
    a_shape = torch.Size([2, 7, 32 * 2, 5 * 32])
    b_shape = torch.Size([1, 7, 1, 5 * 32])

    a_sharded_config = ttnn.create_sharded_memory_config(
        [3 * 32 * 2, 2 * 32],
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (2, 4))}),
        strategy=ttnn.ShardStrategy.BLOCK,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    b_sharded_config = ttnn.create_sharded_memory_config(
        [32 * 2, 2 * 32],
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (3, 4))}),
        strategy=ttnn.ShardStrategy.BLOCK,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    input_combinations = (
        (ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG, a_sharded_config),
        (ttnn.DRAM_MEMORY_CONFIG, b_sharded_config, ttnn.DRAM_MEMORY_CONFIG),
        (ttnn.DRAM_MEMORY_CONFIG, b_sharded_config, a_sharded_config),
        (a_sharded_config, ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG),
        (a_sharded_config, ttnn.DRAM_MEMORY_CONFIG, a_sharded_config),
        (a_sharded_config, b_sharded_config, ttnn.DRAM_MEMORY_CONFIG),
        (a_sharded_config, b_sharded_config, a_sharded_config),
    )

    for a_config, b_config, out_config in input_combinations:
        a_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(a_shape)
        b_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(b_shape)

        a_tt = ttnn.from_torch(
            a_pt,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=a_config,
        )
        b_tt = ttnn.from_torch(
            b_pt,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=b_config,
        )

        out_pt = torch.add(a_pt, b_pt)
        out_tt_sharded = ttnn.add(a_tt, b_tt, memory_config=out_config)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        assert_with_pcc(out_pt, out_tt_sharded)

        out_pt = torch.add(a_pt, b_pt)
        out_tt_sharded = ttnn.add(a_tt, b_tt)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        assert_with_pcc(out_pt, out_tt_sharded)


@pytest.mark.parametrize(
    "dtype_pt, dtype_tt",
    (
        [torch.bfloat16, ttnn.bfloat16],
        [torch.bfloat16, ttnn.bfloat8_b],
        [torch.bfloat16, ttnn.bfloat4_b],
    ),
)
def test_binary_sharded_bcast_scalar_height_uneven(device, dtype_pt, dtype_tt):
    torch.manual_seed(0)
    a_shape = torch.Size([2, 7, 2 * 32, 4 * 32])
    b_shape = torch.Size([1, 7, 1, 1])

    a_sharded_config = ttnn.create_sharded_memory_config(
        [3 * 32 * 2, 4 * 32],
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 4))}),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    b_sharded_config = ttnn.create_sharded_memory_config(
        [2 * 32, 32],
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 3))}),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    input_combinations = (
        (ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG, a_sharded_config),
        (ttnn.DRAM_MEMORY_CONFIG, b_sharded_config, ttnn.DRAM_MEMORY_CONFIG),
        (ttnn.DRAM_MEMORY_CONFIG, b_sharded_config, a_sharded_config),
        (a_sharded_config, ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG),
        (a_sharded_config, ttnn.DRAM_MEMORY_CONFIG, a_sharded_config),
        (a_sharded_config, b_sharded_config, ttnn.DRAM_MEMORY_CONFIG),
        (a_sharded_config, b_sharded_config, a_sharded_config),
    )

    for a_config, b_config, out_config in input_combinations:
        a_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(a_shape)
        b_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(b_shape)

        a_tt = ttnn.from_torch(
            a_pt,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=a_config,
        )
        b_tt = ttnn.from_torch(
            b_pt,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=b_config,
        )

        out_pt = torch.add(a_pt, b_pt)
        out_tt_sharded = ttnn.add(a_tt, b_tt, memory_config=out_config)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        if dtype_tt == ttnn.bfloat4_b:
            assert_with_pcc(out_tt_sharded, out_pt, 0.99)
        else:
            assert_with_pcc(out_tt_sharded, out_pt)

        out_pt = torch.add(a_pt, b_pt)
        out_tt_sharded = ttnn.add(a_tt, b_tt)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        if dtype_tt == ttnn.bfloat4_b:
            assert_with_pcc(out_tt_sharded, out_pt, 0.99)
        else:
            assert_with_pcc(out_tt_sharded, out_pt)


@pytest.mark.parametrize(
    "dtype_pt, dtype_tt",
    ([torch.bfloat16, ttnn.bfloat16],),
)
def test_binary_sharded_bcast_scalar_width_uneven(device, dtype_pt, dtype_tt):
    torch.manual_seed(0)
    a_shape = torch.Size([2, 1, 64, 7 * 32])
    b_shape = torch.Size([1, 1, 1, 1])

    a_sharded_config = ttnn.create_sharded_memory_config(
        [2 * 1 * 64, 2 * 32],
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 3))}),
        strategy=ttnn.ShardStrategy.WIDTH,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    b_sharded_config = ttnn.create_sharded_memory_config(
        [1 * 32, 32],
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 0))}),
        strategy=ttnn.ShardStrategy.WIDTH,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    input_combinations = (
        (ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG, a_sharded_config),
        (ttnn.DRAM_MEMORY_CONFIG, b_sharded_config, ttnn.DRAM_MEMORY_CONFIG),
        (ttnn.DRAM_MEMORY_CONFIG, b_sharded_config, a_sharded_config),
        (a_sharded_config, ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG),
        (a_sharded_config, ttnn.DRAM_MEMORY_CONFIG, a_sharded_config),
        (a_sharded_config, b_sharded_config, ttnn.DRAM_MEMORY_CONFIG),
        (a_sharded_config, b_sharded_config, a_sharded_config),
    )

    for a_config, b_config, out_config in input_combinations:
        a_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(a_shape)
        b_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(b_shape)

        a_tt = ttnn.from_torch(
            a_pt,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=a_config,
        )
        b_tt = ttnn.from_torch(
            b_pt,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=b_config,
        )

        out_pt = torch.add(a_pt, b_pt)
        out_tt_sharded = ttnn.add(a_tt, b_tt, memory_config=out_config)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        assert_with_pcc(out_pt, out_tt_sharded)

        out_pt = torch.add(a_pt, b_pt)
        out_tt_sharded = ttnn.add(a_tt, b_tt)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        assert_with_pcc(out_pt, out_tt_sharded)


@pytest.mark.parametrize(
    "dtype_pt, dtype_tt",
    ([torch.bfloat16, ttnn.bfloat16],),
)
def test_binary_sharded_bcast_scalar_block_uneven(device, dtype_pt, dtype_tt):
    torch.manual_seed(0)
    a_shape = torch.Size([2, 7, 32 * 2, 5 * 32])
    b_shape = torch.Size([1, 7, 1, 1])

    a_sharded_config = ttnn.create_sharded_memory_config(
        [3 * 32 * 2, 2 * 32],
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (2, 4))}),
        strategy=ttnn.ShardStrategy.BLOCK,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    b_sharded_config = ttnn.create_sharded_memory_config(
        [32, 32],
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 6))}),
        strategy=ttnn.ShardStrategy.BLOCK,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    input_combinations = (
        (ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG, a_sharded_config),
        (ttnn.DRAM_MEMORY_CONFIG, b_sharded_config, ttnn.DRAM_MEMORY_CONFIG),
        (ttnn.DRAM_MEMORY_CONFIG, b_sharded_config, a_sharded_config),
        (a_sharded_config, ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG),
        (a_sharded_config, ttnn.DRAM_MEMORY_CONFIG, a_sharded_config),
        (a_sharded_config, b_sharded_config, ttnn.DRAM_MEMORY_CONFIG),
        (a_sharded_config, b_sharded_config, a_sharded_config),
    )

    for a_config, b_config, out_config in input_combinations:
        a_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(a_shape)
        b_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(b_shape)

        a_tt = ttnn.from_torch(
            a_pt,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=a_config,
        )
        b_tt = ttnn.from_torch(
            b_pt,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=b_config,
        )

        out_pt = torch.add(a_pt, b_pt)
        out_tt_sharded = ttnn.add(a_tt, b_tt, memory_config=out_config)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        assert_with_pcc(out_pt, out_tt_sharded)

        out_pt = torch.add(a_pt, b_pt)
        out_tt_sharded = ttnn.add(a_tt, b_tt)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        assert_with_pcc(out_pt, out_tt_sharded)


def rand_bf16_gen_dtype(shape, device, *, min=0, max=1, dtype, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    torch_dtype = getattr(torch, dtype)
    pt = torch.rand(shape, dtype=torch_dtype) * (max - min) + min
    tt = ttnn.from_torch(pt, device=device, layout=ttnn.TILE_LAYOUT, memory_config=memory_config)
    return pt, tt


def gen_tensor_for_dtype(shape, device, dtype_pt, dtype_tt, *, low=1, high=10, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    """Generate tensors with appropriate values for different dtypes.

    For float32, generates values with precision in the lower mantissa bits (bits 0-12)
    to properly test FP32 vs TF32 (which only has 10 mantissa bits).
    """
    if dtype_pt == torch.float32:
        # Generate values that require >10 mantissa bits (expose TF32 precision loss)
        # TF32 has only 10 mantissa bits vs FP32's 23 bits
        # Base value (uses upper mantissa bits) + delta (uses lower mantissa bits)
        base = torch.randn(shape, dtype=dtype_pt) * (high - low) + low
        # Add precision in bits 11-22 of mantissa (2^-12 to 2^-18 relative precision)
        precision_delta = torch.randn(shape, dtype=dtype_pt) * 2**-12 + torch.randn(shape, dtype=dtype_pt) * 2**-18
        pt = base + precision_delta
    elif dtype_pt == torch.bfloat16:
        pt = torch.rand(shape, dtype=dtype_pt) * (high - low) + low
    elif dtype_pt == torch.int32:
        pt = torch.randint(low=low, high=high, size=shape, dtype=dtype_pt)
    elif dtype_pt == torch.uint32:
        pt = torch.randint(low=low, high=high, size=shape, dtype=torch.int64).to(torch.uint32)
    elif dtype_pt == torch.uint16:
        pt = torch.randint(low=low, high=high, size=shape, dtype=torch.int32).to(torch.uint16)
    else:
        pt = torch.rand(shape, dtype=dtype_pt) * (high - low) + low
    tt = ttnn.from_torch(pt, dtype=dtype_tt, device=device, layout=ttnn.TILE_LAYOUT, memory_config=memory_config)
    return pt, tt


@pytest.mark.parametrize(
    "a_shape, b_shape",
    (
        # row bcast
        (torch.Size([5, 10, 640, 128]), torch.Size([5, 10, 1, 128])),
        (torch.Size([5, 10, 1, 128]), torch.Size([5, 10, 640, 128])),
        # row col mixed bcast
        (torch.Size([5, 10, 640, 1]), torch.Size([5, 10, 1, 128])),
        (torch.Size([5, 10, 1, 128]), torch.Size([5, 10, 640, 1])),
    ),
)
def test_binary_sfpu_row_bcast(a_shape, b_shape, device):
    torch.manual_seed(0)
    # make 0 exclusive for rhs of div
    min, max = (1, 0)

    ttnn_fn = ttnn.pow
    dtype = "bfloat16"
    a_pt, a_tt = rand_bf16_gen_dtype(a_shape, device, dtype=dtype)
    b_pt, b_tt = rand_bf16_gen_dtype(b_shape, device, min=min, max=max, dtype=dtype)

    out_tt = ttnn_fn(
        a_tt,
        b_tt,
    )
    golden_fn = ttnn.get_golden_function(ttnn_fn)
    golden = golden_fn(a_pt, b_pt)

    calculated = ttnn.to_torch(out_tt)
    assert_with_pcc(calculated, golden, 0.999)


@pytest.mark.parametrize(
    "dtype_pt, dtype_tt",
    (
        (torch.bfloat16, ttnn.bfloat16),
        (torch.float32, ttnn.float32),
        (torch.int32, ttnn.int32),
        (torch.uint32, ttnn.uint32),
        (torch.uint16, ttnn.uint16),
    ),
)
@pytest.mark.parametrize(
    "a_shape, b_shape",
    (
        # row bcast
        (torch.Size([5, 10, 64, 128]), torch.Size([5, 10, 1, 128])),
        (torch.Size([5, 10, 1, 128]), torch.Size([5, 10, 64, 128])),
        # row col mixed bcast
        (torch.Size([5, 10, 64, 1]), torch.Size([5, 10, 1, 128])),
        (torch.Size([5, 10, 1, 128]), torch.Size([5, 10, 64, 1])),
    ),
)
def test_binary_sfpu_row_bcast_multi_dtype(a_shape, b_shape, dtype_pt, dtype_tt, device):
    """Test binary SFPU row broadcast with multiple data types including 32-bit formats."""
    torch.manual_seed(0)

    a_pt, a_tt = gen_tensor_for_dtype(a_shape, device, dtype_pt, dtype_tt, low=1, high=10)
    b_pt, b_tt = gen_tensor_for_dtype(b_shape, device, dtype_pt, dtype_tt, low=1, high=10)

    # Use add for all types (pow doesn't work for integer types)
    out_tt = ttnn.add(a_tt, b_tt)

    # PyTorch doesn't support add for uint32/uint16, so compute golden using int64
    if dtype_pt in (torch.uint32, torch.uint16):
        golden = torch.add(a_pt.to(torch.int64), b_pt.to(torch.int64)).to(dtype_pt)
    else:
        golden = torch.add(a_pt, b_pt)

    calculated = ttnn.to_torch(out_tt)

    # For integer types, use exact comparison; for float types, use PCC
    if dtype_pt in (torch.int32, torch.uint32, torch.uint16):
        assert torch.equal(golden.to(calculated.dtype), calculated), "Integer tensors not equal"
    else:
        assert_with_pcc(calculated, golden, 0.999)


@pytest.mark.parametrize(
    "dtype_pt, dtype_tt",
    ([torch.bfloat16, ttnn.bfloat16],),
)
def test_binary_sharded_bcast_hw_mixed_output_mixed_shard_strategy_mixed_uneven(device, dtype_pt, dtype_tt):
    torch.manual_seed(0)
    a_shape = torch.Size([2, 7, 32 * 2, 1])
    b_shape = torch.Size([1, 7, 1, 4 * 32])
    out_shape = torch.Size([2, 7, 32 * 2, 4 * 32])

    a_sharded_config = ttnn.create_sharded_memory_config(
        [3 * 32 * 2, 32],
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 4))}),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    b_sharded_config = ttnn.create_sharded_memory_config(
        [7 * 32, 32],
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 3))}),
        strategy=ttnn.ShardStrategy.WIDTH,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    out_sharded_config = ttnn.create_sharded_memory_config(
        [2 * 2 * 32, 32],
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (3, 6))}),
        strategy=ttnn.ShardStrategy.BLOCK,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    input_combinations = (
        (ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG),
        (ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG, out_sharded_config),
        (ttnn.DRAM_MEMORY_CONFIG, b_sharded_config, ttnn.DRAM_MEMORY_CONFIG),
        (ttnn.DRAM_MEMORY_CONFIG, b_sharded_config, out_sharded_config),
        (a_sharded_config, ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG),
        (a_sharded_config, ttnn.DRAM_MEMORY_CONFIG, out_sharded_config),
        (a_sharded_config, b_sharded_config, ttnn.DRAM_MEMORY_CONFIG),
        (a_sharded_config, b_sharded_config, out_sharded_config),
    )

    for a_config, b_config, dst_config in input_combinations:
        a_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(a_shape)
        b_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(b_shape)
        out_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(out_shape)

        a_tt = ttnn.from_torch(
            a_pt,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=a_config,
        )
        b_tt = ttnn.from_torch(
            b_pt,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=b_config,
        )
        out_tt = ttnn.from_torch(
            out_pt,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=dst_config,
        )

        out_pt = torch.add(a_pt, b_pt)
        out_tt_sharded = ttnn.add(a_tt, b_tt, output_tensor=out_tt)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        assert_with_pcc(out_pt, out_tt_sharded)

        # swap a and b
        out_pt = torch.add(b_pt, a_pt)
        out_tt_sharded = ttnn.add(b_tt, a_tt, output_tensor=out_tt)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        assert_with_pcc(out_pt, out_tt_sharded)

        out_pt = torch.add(b_pt, a_pt)
        out_tt_sharded = ttnn.add(b_tt, a_tt)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        assert_with_pcc(out_pt, out_tt_sharded)


@pytest.mark.parametrize(
    "dtype_pt, dtype_tt",
    ([torch.bfloat16, ttnn.bfloat16],),
)
def test_binary_sharded_bcast_hw_mixed_output_mixed_shard_strategy_mixed_uneven_unaligned_shape(
    device, dtype_pt, dtype_tt
):
    torch.manual_seed(0)
    a_shape = torch.Size([2, 7, 30 * 2, 1])
    b_shape = torch.Size([1, 7, 1, 4 * 30])
    out_shape = torch.Size([2, 7, 30 * 2, 4 * 30])

    a_sharded_config = ttnn.create_sharded_memory_config(
        [3 * 32 * 2, 32],
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((1, 0), (1, 2)), ttnn.CoreRange((2, 0), (2, 1))}),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    b_sharded_config = ttnn.create_sharded_memory_config(
        [7 * 32, 32],
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((1, 0), (1, 1)), ttnn.CoreRange((2, 0), (2, 1))}),
        strategy=ttnn.ShardStrategy.WIDTH,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    out_sharded_config = ttnn.create_sharded_memory_config(
        [2 * 2 * 32, 32],
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (3, 6))}),
        strategy=ttnn.ShardStrategy.BLOCK,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    input_combinations = (
        (ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG),
        (ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG, out_sharded_config),
        (ttnn.DRAM_MEMORY_CONFIG, b_sharded_config, ttnn.DRAM_MEMORY_CONFIG),
        (ttnn.DRAM_MEMORY_CONFIG, b_sharded_config, out_sharded_config),
        (a_sharded_config, ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG),
        (a_sharded_config, ttnn.DRAM_MEMORY_CONFIG, out_sharded_config),
        (a_sharded_config, b_sharded_config, ttnn.DRAM_MEMORY_CONFIG),
        (a_sharded_config, b_sharded_config, out_sharded_config),
    )

    for a_config, b_config, dst_config in input_combinations:
        a_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(a_shape)
        b_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(b_shape)
        out_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(out_shape)

        a_tt = ttnn.from_torch(
            a_pt,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=a_config,
        )
        b_tt = ttnn.from_torch(
            b_pt,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=b_config,
        )
        out_tt = ttnn.from_torch(
            out_pt,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=dst_config,
        )

        out_pt = torch.add(a_pt, b_pt)
        out_tt_sharded = ttnn.add(a_tt, b_tt, output_tensor=out_tt)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        assert_with_pcc(out_pt, out_tt_sharded)

        out_pt = torch.add(a_pt, b_pt)
        out_tt_sharded = ttnn.add(a_tt, b_tt)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        assert_with_pcc(out_pt, out_tt_sharded)

        # swap a and b
        out_pt = torch.add(b_pt, a_pt)
        out_tt_sharded = ttnn.add(b_tt, a_tt, output_tensor=out_tt)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        assert_with_pcc(out_pt, out_tt_sharded)

        out_pt = torch.add(b_pt, a_pt)
        out_tt_sharded = ttnn.add(b_tt, a_tt)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        assert_with_pcc(out_pt, out_tt_sharded)


@pytest.mark.parametrize("input_shape", [(1, 4096, 640)])
def test_add_sharded(device, input_shape):
    torch_input_tensor_a = torch.rand(input_shape, dtype=torch.bfloat16)
    torch_input_tensor_b = torch.rand(input_shape, dtype=torch.bfloat16)
    torch_output_tensor = torch.add(torch_input_tensor_a, torch_input_tensor_b)

    sharded_mem_config = ttnn.create_sharded_memory_config(
        shape=(512, 96),
        core_grid=ttnn.CoreGrid(y=8, x=7),
        strategy=ttnn.ShardStrategy.BLOCK,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )
    input_tensor_a = ttnn.from_torch(
        torch_input_tensor_a, layout=ttnn.TILE_LAYOUT, device=device, memory_config=sharded_mem_config
    )
    input_tensor_b = ttnn.from_torch(
        torch_input_tensor_b, layout=ttnn.TILE_LAYOUT, device=device, memory_config=sharded_mem_config
    )
    output = ttnn.add(input_tensor_a, input_tensor_b)
    output = ttnn.to_torch(output)

    assert_with_pcc(torch_output_tensor, output, 0.9999)


@pytest.mark.parametrize(
    "dtype_pt, dtype_tt",
    ([torch.bfloat16, ttnn.bfloat16],),
)
def test_binary_sharded_bcast_hw_mixed_orientation_output(device, dtype_pt, dtype_tt):
    torch.manual_seed(0)
    a_shape = torch.Size([2, 7, 31 * 2, 1])
    b_shape = torch.Size([1, 7, 1, 4 * 31])
    out_shape = torch.Size([2, 7, 31 * 2, 4 * 31])

    a_sharded_config = ttnn.create_sharded_memory_config(
        [2 * 32 * 2, 32],
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((1, 0), (1, 6))}),
        strategy=ttnn.ShardStrategy.BLOCK,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    b_sharded_config = ttnn.create_sharded_memory_config(
        [4 * 32, 32],
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (6, 0))}),
        strategy=ttnn.ShardStrategy.BLOCK,
        orientation=ttnn.ShardOrientation.COL_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    out_sharded_config = ttnn.create_sharded_memory_config(
        [32, 2 * 2 * 32],
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (6, 3))}),
        strategy=ttnn.ShardStrategy.BLOCK,
        orientation=ttnn.ShardOrientation.COL_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    input_combinations = (
        (ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG),
        (ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG, out_sharded_config),
        (ttnn.DRAM_MEMORY_CONFIG, b_sharded_config, ttnn.DRAM_MEMORY_CONFIG),
        (ttnn.DRAM_MEMORY_CONFIG, b_sharded_config, out_sharded_config),
        (a_sharded_config, ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG),
        (a_sharded_config, ttnn.DRAM_MEMORY_CONFIG, out_sharded_config),
        (a_sharded_config, b_sharded_config, ttnn.DRAM_MEMORY_CONFIG),
        (a_sharded_config, b_sharded_config, out_sharded_config),
    )

    for a_config, b_config, dst_config in input_combinations:
        a_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(a_shape)
        b_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(b_shape)
        out_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(out_shape)

        a_tt = ttnn.from_torch(
            a_pt,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=a_config,
        )
        b_tt = ttnn.from_torch(
            b_pt,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=b_config,
        )
        out_tt = ttnn.from_torch(
            out_pt,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=dst_config,
        )

        out_pt = torch.add(a_pt, b_pt)
        out_tt_sharded = ttnn.add(a_tt, b_tt, output_tensor=out_tt)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        assert_with_pcc(out_pt, out_tt_sharded)

        out_pt = torch.add(a_pt, b_pt)
        out_tt_sharded = ttnn.add(a_tt, b_tt)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        assert_with_pcc(out_pt, out_tt_sharded)

        # swap a and b
        out_pt = torch.add(b_pt, a_pt)
        out_tt_sharded = ttnn.add(b_tt, a_tt, output_tensor=out_tt)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        assert_with_pcc(out_pt, out_tt_sharded)

        out_pt = torch.add(b_pt, a_pt)
        out_tt_sharded = ttnn.add(b_tt, a_tt)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        assert_with_pcc(out_pt, out_tt_sharded)


@pytest.mark.parametrize(
    "dtype_pt, dtype_tt",
    ([torch.bfloat16, ttnn.bfloat16],),
)
def test_binary_sharded_bcast_h_mixed_strategy_mixed_L1(device, dtype_pt, dtype_tt):
    torch.manual_seed(0)
    a_shape = torch.Size([2, 7, 32 * 2, 4 * 32])
    b_shape = torch.Size([1, 7, 1, 4 * 32])

    a_sharded_config = ttnn.create_sharded_memory_config(
        [2 * 32 * 2, 4 * 32],
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 6))}),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    b_sharded_config = ttnn.create_sharded_memory_config(
        [7 * 32, 32],
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 3))}),
        strategy=ttnn.ShardStrategy.WIDTH,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )
    import itertools

    input_combinations = itertools.product(
        [ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG, a_sharded_config],
        [ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG, b_sharded_config],
        [ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG, a_sharded_config],
    )
    for a_config, b_config, dst_config in input_combinations:
        a_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(a_shape)
        b_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(b_shape)

        a_tt = ttnn.from_torch(
            a_pt,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=a_config,
        )
        b_tt = ttnn.from_torch(
            b_pt,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=b_config,
        )

        out_pt = torch.add(a_pt, b_pt)
        out_tt_sharded = ttnn.add(a_tt, b_tt, memory_config=dst_config)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        assert_with_pcc(out_pt, out_tt_sharded)

        out_pt = torch.add(a_pt, b_pt)
        out_tt_sharded = ttnn.add(a_tt, b_tt)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        assert_with_pcc(out_pt, out_tt_sharded)

        # swap a and b
        out_pt = torch.add(b_pt, a_pt)
        out_tt_sharded = ttnn.add(b_tt, a_tt)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        assert_with_pcc(out_pt, out_tt_sharded)

        out_pt = torch.add(b_pt, a_pt)
        out_tt_sharded = ttnn.add(b_tt, a_tt, memory_config=dst_config)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        assert_with_pcc(out_pt, out_tt_sharded)


@pytest.mark.parametrize(
    "dtype_pt, dtype_tt",
    ([torch.bfloat16, ttnn.bfloat16],),
)
def test_binary_sharded_bcast_identical_mixed_strategy(device, dtype_pt, dtype_tt):
    torch.manual_seed(0)
    a_shape = torch.Size([2, 7, 32 * 2, 4 * 32])
    b_shape = torch.Size([2, 7, 32 * 2, 4 * 32])

    a_sharded_config = ttnn.create_sharded_memory_config(
        [2 * 32 * 2, 4 * 32],
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 6))}),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    b_sharded_config = ttnn.create_sharded_memory_config(
        [2 * 7 * 32 * 2, 32],
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 3))}),
        strategy=ttnn.ShardStrategy.WIDTH,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )
    input_combinations = (
        (ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG),
        (ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG, a_sharded_config),
        (ttnn.DRAM_MEMORY_CONFIG, b_sharded_config, ttnn.DRAM_MEMORY_CONFIG),
        (ttnn.DRAM_MEMORY_CONFIG, b_sharded_config, a_sharded_config),
        (a_sharded_config, ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG),
        (a_sharded_config, ttnn.DRAM_MEMORY_CONFIG, a_sharded_config),
        (a_sharded_config, b_sharded_config, ttnn.DRAM_MEMORY_CONFIG),
        (a_sharded_config, b_sharded_config, a_sharded_config),
    )

    for a_config, b_config, dst_config in input_combinations:
        a_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(a_shape)
        b_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(b_shape)

        a_tt = ttnn.from_torch(
            a_pt,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=a_config,
        )
        b_tt = ttnn.from_torch(
            b_pt,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=b_config,
        )

        out_pt = torch.add(a_pt, b_pt)
        out_tt_sharded = ttnn.add(a_tt, b_tt)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        assert_with_pcc(out_pt, out_tt_sharded)

        out_pt = torch.add(a_pt, b_pt)
        out_tt_sharded = ttnn.add(a_tt, b_tt, memory_config=dst_config)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        assert_with_pcc(out_pt, out_tt_sharded)

        # swap a and b
        out_pt = torch.add(b_pt, a_pt)
        out_tt_sharded = ttnn.add(b_tt, a_tt)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        assert_with_pcc(out_pt, out_tt_sharded)

        out_pt = torch.add(b_pt, a_pt)
        out_tt_sharded = ttnn.add(b_tt, a_tt, memory_config=dst_config)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        assert_with_pcc(out_pt, out_tt_sharded)


@pytest.mark.parametrize(
    "dtype_pt, dtype_tt",
    ([torch.bfloat16, ttnn.bfloat16],),
)
@pytest.mark.parametrize("scalar", [1.7, -0.25])
def test_binary_sharded_bcast_scalar_value_mixed_shard_uneven(device, dtype_pt, dtype_tt, scalar):
    torch.manual_seed(0)
    a_shape = torch.Size([2, 7, 32 * 2, 4 * 32])
    out_shape = torch.Size([2, 7, 32 * 2, 4 * 32])

    a_sharded_config = ttnn.create_sharded_memory_config(
        [3 * 32 * 2, 4 * 32],
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (0, 4))}),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    out_sharded_config = ttnn.create_sharded_memory_config(
        [2 * 2 * 32, 32],
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (3, 6))}),
        strategy=ttnn.ShardStrategy.BLOCK,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    input_combinations = (
        (ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG),
        (ttnn.DRAM_MEMORY_CONFIG, out_sharded_config),
        (a_sharded_config, ttnn.DRAM_MEMORY_CONFIG),
        (a_sharded_config, out_sharded_config),
    )

    for a_config, dst_config in input_combinations:
        a_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(a_shape)
        out_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(out_shape)

        a_tt = ttnn.from_torch(
            a_pt,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=a_config,
        )
        out_tt = ttnn.from_torch(
            out_pt,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=out_sharded_config,
        )

        out_pt = torch.add(a_pt, scalar)
        out_tt_sharded = ttnn.add(a_tt, scalar, output_tensor=out_tt)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        assert_with_pcc(out_pt, out_tt_sharded)

        out_pt = torch.add(a_pt, scalar)
        out_tt_sharded = ttnn.add(a_tt, scalar, memory_config=dst_config)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        assert_with_pcc(out_pt, out_tt_sharded)

        out_pt = torch.add(a_pt, scalar)
        out_tt_sharded = ttnn.add(a_tt, scalar)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        assert_with_pcc(out_pt, out_tt_sharded)


@pytest.mark.parametrize(
    "dtype_pt, dtype_tt",
    (
        [torch.bfloat16, ttnn.bfloat16],
        [torch.float32, ttnn.float32],
    ),
)
@pytest.mark.parametrize(
    "nb, nc, nh, nw",
    (
        # binary shapes
        (1, 1, 32, 32 * 1024),
    ),
)
@pytest.mark.parametrize(
    "ttnn_fn",
    [
        ttnn.eq_,
        ttnn.gt_,
        ttnn.lt_,
        ttnn.le_,
        ttnn.ge_,
        ttnn.ne_,
        ttnn.logical_and_,
        ttnn.logical_or_,
        ttnn.logical_xor_,
    ],
)
def test_binary_inplace_ops_with_subcore_grids(dtype_pt, dtype_tt, nb, nc, nh, nw, device, ttnn_fn):
    torch.manual_seed(10)
    shape = [nb, nc, nh, nw]
    inp_a = torch.rand(*shape).to(dtype_pt)
    inp_b = torch.rand(*shape).to(dtype_pt)

    a = ttnn.from_torch(inp_a.reshape(shape), dtype=dtype_tt, layout=ttnn.TILE_LAYOUT, device=device)

    b = ttnn.from_torch(inp_b.reshape(shape), dtype=dtype_tt, layout=ttnn.TILE_LAYOUT, device=device)

    out_tt = ttnn_fn(
        a,
        b,
        sub_core_grids=ttnn.CoreRangeSet(
            {
                ttnn.CoreRange(ttnn.CoreCoord(1, 0), ttnn.CoreCoord(3, 6)),
                ttnn.CoreRange(ttnn.CoreCoord(5, 0), ttnn.CoreCoord(6, 6)),
            }
        ),
    )
    out = ttnn.to_torch(out_tt)
    golden_fn = ttnn.get_golden_function(ttnn_fn)
    expected = golden_fn(inp_a, inp_b)
    assert torch.equal(out, expected)


@pytest.mark.parametrize(
    "dtype_pt, dtype_tt",
    (
        [torch.bfloat16, ttnn.bfloat16],
        [torch.float32, ttnn.float32],
    ),
)
@pytest.mark.parametrize(
    "nb, nc, nh, nw",
    (
        # binary shapes
        (1, 1, 32, 32 * 1024),
    ),
)
@pytest.mark.parametrize(
    "rounding_mode",
    [
        "trunc",
        "floor",
        None,
    ],
)
def test_div_composite_ops_with_subcore_grids(dtype_pt, dtype_tt, nb, nc, nh, nw, rounding_mode, device):
    torch.manual_seed(10)
    shape = [nb, nc, nh, nw]
    inp_a = torch.rand(*shape).to(dtype_pt)
    inp_b = torch.rand(*shape).to(dtype_pt)

    a = ttnn.from_torch(inp_a.reshape(shape), dtype=dtype_tt, layout=ttnn.TILE_LAYOUT, device=device)

    b = ttnn.from_torch(inp_b.reshape(shape), dtype=dtype_tt, layout=ttnn.TILE_LAYOUT, device=device)

    out_tt = ttnn.div(
        a,
        b,
        rounding_mode=rounding_mode,
        sub_core_grids=ttnn.CoreRangeSet(
            {
                ttnn.CoreRange(ttnn.CoreCoord(1, 0), ttnn.CoreCoord(3, 6)),
                ttnn.CoreRange(ttnn.CoreCoord(5, 0), ttnn.CoreCoord(6, 6)),
            }
        ),
    )
    out = ttnn.to_torch(out_tt)
    golden_fn = ttnn.get_golden_function(ttnn.div)
    expected = golden_fn(inp_a, inp_b, rounding_mode=rounding_mode)
    assert_with_pcc(out, expected)

    out_tt = ttnn.div(
        a,
        2.0,
        rounding_mode=rounding_mode,
        sub_core_grids=ttnn.CoreRangeSet(
            {
                ttnn.CoreRange(ttnn.CoreCoord(1, 0), ttnn.CoreCoord(3, 6)),
                ttnn.CoreRange(ttnn.CoreCoord(5, 0), ttnn.CoreCoord(6, 6)),
            }
        ),
    )
    out = ttnn.to_torch(out_tt)
    golden_fn = ttnn.get_golden_function(ttnn.div)
    expected = golden_fn(inp_a, 2.0, rounding_mode=rounding_mode)
    assert_with_pcc(out, expected)


@pytest.mark.parametrize(
    "dtype_pt, dtype_tt",
    (
        [torch.bfloat16, ttnn.bfloat16],
        [torch.float32, ttnn.float32],
    ),
)
@pytest.mark.parametrize(
    "nb, nc, nh, nw",
    (
        # binary shapes
        (1, 1, 32, 32 * 1024),
    ),
)
def test_remainder_composite_ops_with_subcore_grids(dtype_pt, dtype_tt, nb, nc, nh, nw, device):
    torch.manual_seed(10)
    shape = [nb, nc, nh, nw]
    inp_a = torch.rand(*shape).to(dtype_pt)
    inp_b = torch.rand(*shape).to(dtype_pt)

    a = ttnn.from_torch(inp_a.reshape(shape), dtype=dtype_tt, layout=ttnn.TILE_LAYOUT, device=device)

    b = ttnn.from_torch(inp_b.reshape(shape), dtype=dtype_tt, layout=ttnn.TILE_LAYOUT, device=device)

    out_tt = ttnn.remainder(
        a,
        b,
        sub_core_grids=ttnn.CoreRangeSet(
            {
                ttnn.CoreRange(ttnn.CoreCoord(1, 0), ttnn.CoreCoord(3, 6)),
                ttnn.CoreRange(ttnn.CoreCoord(5, 0), ttnn.CoreCoord(6, 6)),
            }
        ),
    )
    out = ttnn.to_torch(out_tt)
    golden_fn = ttnn.get_golden_function(ttnn.remainder)
    expected = golden_fn(inp_a, inp_b, device=device)
    assert_with_pcc(out, expected)

    out_tt = ttnn.remainder(
        a,
        2.0,
        sub_core_grids=ttnn.CoreRangeSet(
            {
                ttnn.CoreRange(ttnn.CoreCoord(1, 0), ttnn.CoreCoord(3, 6)),
                ttnn.CoreRange(ttnn.CoreCoord(5, 0), ttnn.CoreCoord(6, 6)),
            }
        ),
    )
    out = ttnn.to_torch(out_tt)
    golden_fn = ttnn.get_golden_function(ttnn.remainder)
    expected = golden_fn(inp_a, 2.0, device=device)
    assert_with_pcc(out, expected)


@pytest.mark.parametrize(
    "dtype_pt, dtype_tt",
    ([torch.bfloat16, ttnn.bfloat16],),
)
def test_binary_sharded_bcast_identical_sdxl(device, dtype_pt, dtype_tt):
    torch.manual_seed(0)
    a_shape = torch.Size([1, 1, 4096, 640])
    b_shape = torch.Size([1, 1, 4096, 640])

    a_sharded_config = ttnn.create_sharded_memory_config(
        [512, 128],
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (4, 7))}),
        strategy=ttnn.ShardStrategy.BLOCK,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    input_combinations = ((ttnn.L1_MEMORY_CONFIG, a_sharded_config),)

    for a_config, b_config in input_combinations:
        a_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(a_shape)
        b_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=dtype_pt), dtype_tt)(b_shape)

        a_tt = ttnn.from_torch(
            a_pt,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=a_config,
        )
        b_tt = ttnn.from_torch(
            b_pt,
            dtype=dtype_tt,
            device=device,
            layout=ttnn.TILE_LAYOUT,
            memory_config=b_config,
        )

        out_pt = torch.add(a_pt, b_pt)
        out_tt_sharded = ttnn.add(a_tt, b_tt)
        out_tt_sharded = ttnn.to_torch(out_tt_sharded)
        assert_with_pcc(out_pt, out_tt_sharded)


def test_binary_reshard(device):
    torch.manual_seed(0)
    # Create input tensors (32x8192 = 1x256 tiles)
    torch_a = torch.randn(32, 8192, dtype=torch.bfloat16)
    torch_b = torch.randn(32, 8192, dtype=torch.bfloat16)

    # Convert to TTNN tensors on device (DRAM interleaved)
    a = ttnn.from_torch(torch_a, device=device, layout=ttnn.TILE_LAYOUT)
    b = ttnn.from_torch(torch_b, device=device, layout=ttnn.TILE_LAYOUT)

    # Shard both inputs to 64 cores (8x8 grid)
    # 256 tiles / 64 cores = 4 tiles per shard
    shard_spec_64 = ttnn.ShardSpec(
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 7))}),
        (32, 128),  # shard shape: 32 rows x 128 cols (4 tiles width)
        ttnn.ShardOrientation.ROW_MAJOR,
    )
    mem_config_64 = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1, shard_spec_64)

    # Output shard spec: 32 cores (first 4 columns of 8x8 grid)
    # 256 tiles / 32 cores = 8 tiles per shard
    shard_spec_32 = ttnn.ShardSpec(
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 3))}),
        (32, 256),  # shard shape: 32 rows x 256 cols (8 tiles width)
        ttnn.ShardOrientation.ROW_MAJOR,
    )
    mem_config_32 = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1, shard_spec_32)

    expected = torch_a + torch_b
    a_sharded = ttnn.to_memory_config(a, mem_config_64)
    b_sharded = ttnn.to_memory_config(b, mem_config_64)
    result = ttnn.add(a_sharded, b_sharded, memory_config=mem_config_32)
    result = ttnn.to_torch(result)
    assert_with_pcc(expected, result)

    a_sharded = ttnn.to_memory_config(a, mem_config_32)
    b_sharded = ttnn.to_memory_config(b, mem_config_32)
    result = ttnn.add(a_sharded, b_sharded, memory_config=mem_config_64)
    result = ttnn.to_torch(result)
    assert_with_pcc(expected, result)


@pytest.mark.parametrize(
    "output_memory_config",
    [
        ttnn.L1_HEIGHT_SHARDED_MEMORY_CONFIG,
        ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
        ttnn.L1_BLOCK_SHARDED_MEMORY_CONFIG,
    ],
)
@pytest.mark.parametrize("input_shard_orientation", [ttnn.ShardOrientation.ROW_MAJOR])
def test_binary_sharded_half_mem_config(device, input_shard_orientation, output_memory_config):
    """Test binary operations with generic sharded memory configs that inherit shard spec from inputs"""
    torch.manual_seed(0)
    torch_input_a = torch.rand((32, 32, 64), dtype=torch.bfloat16)
    torch_input_b = torch.rand((32, 32, 64), dtype=torch.bfloat16)
    torch_output = torch_input_a + torch_input_b

    # Create sharded input configuration
    if output_memory_config.memory_layout == ttnn.TensorMemoryLayout.HEIGHT_SHARDED:
        shard_config = ttnn.create_sharded_memory_config(
            shape=(32, 64),
            core_grid=ttnn.CoreGrid(y=4, x=8),
            strategy=ttnn.ShardStrategy.HEIGHT,
            orientation=input_shard_orientation,
            use_height_and_width_as_shard_shape=True,
        )
    else:  # WIDTH_SHARDED or BLOCK_SHARDED
        # Use a simpler config for WIDTH_SHARDED and BLOCK_SHARDED
        shard_config = ttnn.create_sharded_memory_config(
            shape=(1024, 64),
            core_grid=ttnn.CoreGrid(y=1, x=1),
            strategy=(
                ttnn.ShardStrategy.WIDTH
                if output_memory_config.memory_layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED
                else ttnn.ShardStrategy.BLOCK
            ),
            orientation=input_shard_orientation,
            use_height_and_width_as_shard_shape=True,
        )

    input_a = ttnn.from_torch(torch_input_a, layout=ttnn.TILE_LAYOUT, memory_config=shard_config, device=device)
    input_b = ttnn.from_torch(torch_input_b, layout=ttnn.TILE_LAYOUT, memory_config=shard_config, device=device)

    # Use generic sharded memory config without explicit shard spec - should inherit from inputs
    output = ttnn.add(input_a, input_b, memory_config=output_memory_config)
    output = ttnn.to_torch(output)

    assert_with_pcc(torch_output, output)


@pytest.mark.parametrize(
    "output_memory_config",
    [
        ttnn.L1_HEIGHT_SHARDED_MEMORY_CONFIG,
        ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
    ],
)
def test_binary_sharded_half_mem_config_scalar(device, output_memory_config, scalar=3.0):
    """Test binary scalar operations with generic sharded memory configs that inherit shard spec from input"""
    torch.manual_seed(0)
    torch_input = torch.rand((32, 32, 64), dtype=torch.bfloat16)
    torch_output = scalar * torch_input

    # Create sharded input configuration with ROW_MAJOR orientation
    if output_memory_config.memory_layout == ttnn.TensorMemoryLayout.HEIGHT_SHARDED:
        shard_config = ttnn.create_sharded_memory_config(
            shape=(32, 64),
            core_grid=ttnn.CoreGrid(y=4, x=8),
            strategy=ttnn.ShardStrategy.HEIGHT,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        )
    else:  # WIDTH_SHARDED
        shard_config = ttnn.create_sharded_memory_config(
            shape=(1024, 32),
            core_grid=ttnn.CoreGrid(y=1, x=2),
            strategy=ttnn.ShardStrategy.WIDTH,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        )

    input_tensor = ttnn.from_torch(torch_input, layout=ttnn.TILE_LAYOUT, memory_config=shard_config, device=device)

    # Use generic sharded memory config without explicit shard spec - should inherit from input
    output = ttnn.mul(input_tensor, scalar, memory_config=output_memory_config)
    output = ttnn.to_torch(output)

    assert_with_pcc(torch_output, output)


def test_binary_bcast_sharded_output_half_mem_config(device):
    """Test binary broadcast with generic sharded memory config inheriting from sharded input"""
    torch.manual_seed(0)
    torch_input_a = torch.rand((2, 7, 64, 128), dtype=torch.bfloat16)
    torch_input_b = torch.rand((64, 128), dtype=torch.bfloat16)
    torch_output = torch_input_a + torch_input_b

    # Create height sharded config for input B (2 rows x 1 col grid)
    b_shard_config = ttnn.create_sharded_memory_config(
        shape=(32, 128),
        core_grid=ttnn.CoreGrid(y=2, x=1),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    input_a = ttnn.from_torch(torch_input_a, layout=ttnn.TILE_LAYOUT, device=device)
    input_b = ttnn.from_torch(torch_input_b, layout=ttnn.TILE_LAYOUT, memory_config=b_shard_config, device=device)

    # Use generic height sharded memory config - should inherit from input B
    output = ttnn.add(input_a, input_b, memory_config=ttnn.L1_HEIGHT_SHARDED_MEMORY_CONFIG)
    output = ttnn.to_torch(output)
    assert_with_pcc(torch_output, output)

    # swap a and b
    output = ttnn.add(input_b, input_a, memory_config=ttnn.L1_HEIGHT_SHARDED_MEMORY_CONFIG)
    output = ttnn.to_torch(output)
    assert_with_pcc(torch_output, output)


@pytest.mark.parametrize(
    "memory_config",
    [ttnn.L1_HEIGHT_SHARDED_MEMORY_CONFIG, ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG, ttnn.L1_BLOCK_SHARDED_MEMORY_CONFIG],
)
def test_binary_sharded_half_mem_config_interleaved(device, memory_config):
    torch.manual_seed(0)
    # Create input tensors with specified shapes
    input_shape = [1, 1, 1, 395]
    bias_shape = [395, 395]

    # Create random tensors
    torch_input = torch.randn(*input_shape, dtype=torch.bfloat16)
    torch_bias = torch.randn(*bias_shape, dtype=torch.bfloat16)

    # Convert to TTNN tensors with tile layout
    ttnn_input = ttnn.from_torch(torch_input, device=device, layout=ttnn.TILE_LAYOUT)
    ttnn_bias = ttnn.from_torch(torch_bias, device=device, layout=ttnn.TILE_LAYOUT)

    # Perform the add operation with the specified memory config
    torch_output = torch.add(torch_input, torch_bias)
    ttnn_result = ttnn.add(ttnn_input, ttnn_bias, memory_config=memory_config)
    ttnn_result = ttnn.to_torch(ttnn_result)

    assert_with_pcc(torch_output, ttnn_result)


def test_binary_sharded_output_uneven(device):
    h_dim = 544
    torch.manual_seed(0)
    width_sharded = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(
            ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 5))]),
            [h_dim, 64],
            ttnn.ShardOrientation.ROW_MAJOR,
        ),
    )

    pt_in1 = torch.randn(h_dim, 3072, dtype=torch.bfloat16)
    pt_in2 = torch.randn(h_dim, 3072, dtype=torch.bfloat16)
    tt_in1 = ttnn.from_torch(
        pt_in1, device=device, layout=ttnn.TILE_LAYOUT, memory_config=width_sharded, dtype=ttnn.bfloat16
    )
    tt_in2 = ttnn.from_torch(
        pt_in2, device=device, layout=ttnn.TILE_LAYOUT, memory_config=width_sharded, dtype=ttnn.bfloat16
    )
    block_sharded = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.BLOCK_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(
            ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 5))]),
            [96, 384],
            ttnn.ShardOrientation.ROW_MAJOR,
        ),
    )
    torch_output = torch.multiply(pt_in1, pt_in2)
    result = ttnn.multiply(tt_in1, tt_in2, memory_config=block_sharded)
    result = ttnn.to_torch(result)
    assert_with_pcc(torch_output, result)


# The native L1-sharded path aliases each sharded operand's buffer as a CB and pairs the input shard on
# each core with the output shard on the same core, with no data movement. It used to be taken whenever
# the core grids matched (tensor-tensor) or the ShardSpecs matched (tensor-scalar), so an output with a
# different layout, shard shape or orientation on the same cores came back permuted (#58467). Those
# cases now take the TensorAccessor path; the same-config control stays on the aliased path.
def _l1_sharded(layout, shard_shape, grid, orientation=ttnn.ShardOrientation.ROW_MAJOR):
    return ttnn.MemoryConfig(layout, ttnn.BufferType.L1, ttnn.ShardSpec(grid, shard_shape, orientation))


_COL_4 = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 3))})
_COL_2 = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 1))})
_GRID_2x2 = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))})

_SAME_GRID_DIFFERENT_SPEC_CASES = [
    pytest.param(
        (128, 128),
        _l1_sharded(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, [32, 128], _COL_4),
        _l1_sharded(ttnn.TensorMemoryLayout.WIDTH_SHARDED, [128, 32], _COL_4),
        id="same_grid_height_to_width",
    ),
    pytest.param(
        (64, 64),
        _l1_sharded(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, [32, 64], _GRID_2x2),
        _l1_sharded(ttnn.TensorMemoryLayout.BLOCK_SHARDED, [32, 64], _GRID_2x2),
        id="same_shard_spec_height_to_block",
    ),
    pytest.param(
        (64, 64),
        _l1_sharded(ttnn.TensorMemoryLayout.BLOCK_SHARDED, [32, 64], _GRID_2x2),
        _l1_sharded(ttnn.TensorMemoryLayout.BLOCK_SHARDED, [64, 32], _GRID_2x2),
        id="same_layout_different_shard_shape",
    ),
    pytest.param(
        (64, 64),
        _l1_sharded(ttnn.TensorMemoryLayout.BLOCK_SHARDED, [32, 32], _GRID_2x2),
        _l1_sharded(ttnn.TensorMemoryLayout.BLOCK_SHARDED, [32, 32], _GRID_2x2, ttnn.ShardOrientation.COL_MAJOR),
        id="row_major_to_col_major",
    ),
    # Same layout, grid and orientation. Only the shard height changes, so a check that ignores shard shape
    # would still alias these and return the height-96 rows in the height-128 slots.
    pytest.param(
        (192, 128),
        _l1_sharded(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, [96, 128], _COL_2),
        _l1_sharded(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, [128, 128], _COL_2),
        id="same_layout_different_shard_shape",
    ),
    pytest.param(
        (128, 128),
        _l1_sharded(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, [32, 128], _COL_4),
        _l1_sharded(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, [32, 128], _COL_4),
        id="same_config_control",
    ),
]


@pytest.mark.parametrize("shape, in_mc, out_mc", _SAME_GRID_DIFFERENT_SPEC_CASES)
@pytest.mark.parametrize("scalar_b", [False, True], ids=["tensor_tensor", "tensor_scalar"])
def test_binary_sharded_same_grid_different_spec(device, shape, in_mc, out_mc, scalar_b):
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=torch.bfloat16)
    tx = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=in_mc)
    if scalar_b:
        out = ttnn.add(tx, 1.5, memory_config=out_mc)
        golden = x + 1.5
    else:
        y = torch.randn(shape, dtype=torch.bfloat16)
        ty = ttnn.from_torch(y, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=in_mc)
        out = ttnn.add(tx, ty, memory_config=out_mc)
        golden = x + y
    assert out.memory_config() == out_mc
    assert_with_ulp(expected_result=golden, actual_result=ttnn.to_torch(out), ulp_threshold=2)


# Same defect through a preallocated output: its memory config, not the inputs', decides the layout.
@pytest.mark.parametrize("shape, in_mc, out_mc", _SAME_GRID_DIFFERENT_SPEC_CASES)
def test_binary_sharded_same_grid_different_spec_output_tensor(device, shape, in_mc, out_mc):
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=torch.bfloat16)
    y = torch.randn(shape, dtype=torch.bfloat16)
    tx = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=in_mc)
    ty = ttnn.from_torch(y, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=in_mc)
    out = ttnn.from_torch(
        torch.zeros(shape, dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=out_mc,
    )
    ttnn.add(tx, ty, output_tensor=out)
    assert out.memory_config() == out_mc
    assert_with_ulp(expected_result=x + y, actual_result=ttnn.to_torch(out), ulp_threshold=2)


# A sharded input with an interleaved L1 output must not alias the output buffer as a CB.
def test_binary_sharded_input_interleaved_l1_output(device):
    torch.manual_seed(0)
    shape = (128, 128)
    in_mc = _l1_sharded(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, [32, 128], _COL_4)
    x = torch.randn(shape, dtype=torch.bfloat16)
    y = torch.randn(shape, dtype=torch.bfloat16)
    tx = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=in_mc)
    ty = ttnn.from_torch(y, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=in_mc)
    out = ttnn.add(tx, ty, memory_config=ttnn.L1_MEMORY_CONFIG)
    assert out.memory_config() == ttnn.L1_MEMORY_CONFIG
    assert_with_ulp(expected_result=x + y, actual_result=ttnn.to_torch(out), ulp_threshold=2)


def test_multiply_bfloat8_b_bcast_scalarsharded(device):
    """
    Test case reproducing the ttnn.multiply PCC failure from SD model.
    When multiplying two bfloat8_b tensors with HEIGHT_SHARDED memory,
    when broadcasting (1,1,1,1) -> shape

    This test reproduces the issue from:
    models/demos/vision/generative/stable_diffusion/wormhole/tt/ttnn_functional_cross_attention.py:385
    """
    torch.manual_seed(42)

    # Configuration from SD model for seq_len=64 case
    key_len = 96  # 77 actual + padding to 96 for tile alignment
    dim_head = 160  # For seq_len=64
    tiles_per_shard = 1  # From SD model calculation

    # Input 1: mm_slice (output of matmul Q @ K^T in attention)
    # Shape after slicing: portion of the full attention scores
    mm_slice_shape = (1, 1, tiles_per_shard * 32, key_len)

    # Create random tensor mimicking attention scores after Q @ K^T
    torch_mm_slice = torch.randn(mm_slice_shape, dtype=torch.bfloat16) * 5.0  # Realistic range

    # Input 2: scale tensor (1/sqrt(dim_head))
    scale_value = 1.0 / torch.sqrt(torch.tensor(dim_head))
    torch_scale = torch.ones((1, 1, 1, 1), dtype=torch.bfloat16) * scale_value

    # Create HEIGHT_SHARDED memory config (as in SD model)
    height_sharded_config = ttnn.create_sharded_memory_config(
        shape=(tiles_per_shard * 32, key_len),
        core_grid=ttnn.CoreGrid(y=1, x=1),  # Single core for this test
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    # Convert to TTNN tensors with bfloat8_b (as in model)
    ttnn_mm_slice = ttnn.from_torch(
        torch_mm_slice,
        dtype=ttnn.bfloat8_b,  # Critical: using bfloat8_b
        layout=ttnn.TILE_LAYOUT,
        memory_config=height_sharded_config,
        device=device,
    )

    ttnn_scale = ttnn.from_torch(
        torch_scale, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device  # Critical: using bfloat8_b
    )

    # Golden reference
    torch_output = torch_mm_slice * scale_value

    ttnn_result = ttnn.multiply(
        ttnn_mm_slice,
        ttnn_scale,  # Tensor multiply (not scalar)
        memory_config=height_sharded_config,
        fast_and_approximate_mode=True,  # As used in SD model
    )
    ttnn_result = ttnn.to_torch(ttnn_result)
    assert_with_pcc(torch_output, ttnn_result, pcc=0.998)


@pytest.mark.parametrize(
    "a_shape, shard_shape",
    [
        # [[1, 1, 1024, 1024], [16, 1024]],
        [[1, 1, 4096, 4096], [64, 4096]],
    ],
)
def test_binary_mul_scalar_bcast_height_sharded_sd_regression(device, a_shape, shard_shape):
    """Regression test for stable diffusion MUL scalar broadcast on height-sharded BF8_B tensors.

    Extracted from profiling test_unet_2d_condition_model_512x512 where BinaryNgDeviceOperation
    MUL with SubtileBroadcastType::SCALAR_B was ~2x slower than the old BinaryDeviceOperation.
    Config: in0 height-sharded BF8_B on 8x8 grid, in1 scalar in DRAM, output height-sharded.
    """
    torch.manual_seed(0)

    b_shape = [1, 1, 1, 1]

    a_sharded_config = ttnn.create_sharded_memory_config(
        shard_shape,
        core_grid=ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (7, 7))}),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    a_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=torch.float), ttnn.bfloat8_b)(a_shape)
    b_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=torch.float), ttnn.bfloat8_b)(b_shape)

    a_tt = ttnn.from_torch(
        a_pt,
        dtype=ttnn.bfloat8_b,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=a_sharded_config,
    )
    b_tt = ttnn.from_torch(
        b_pt,
        dtype=ttnn.bfloat8_b,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    out_pt = torch.mul(a_pt, b_pt)
    out_tt = ttnn.multiply(a_tt, b_tt, memory_config=a_sharded_config)
    out_tt = ttnn.to_torch(out_tt)
    assert_with_pcc(out_pt, out_tt)


@pytest.mark.parametrize(
    "batch_size, height, width, channels, shard_strategy, shard_layout, grid_size",
    [
        # Layer 1: 56x56, 256 channels, HEIGHT_SHARDED on 8x7 (uneven)
        (16, 56, 56, 256, ttnn.ShardStrategy.HEIGHT, ttnn.TensorMemoryLayout.HEIGHT_SHARDED, (8, 7)),
    ],
)
def test_resnet50_residual_add_bfloat8b_sharded(
    device, batch_size, height, width, channels, shard_strategy, shard_layout, grid_size
):
    torch.manual_seed(0)

    shape = [batch_size, channels, height, width]
    grid_h, grid_w = grid_size
    padded_h = divup(height, 32) * 32
    padded_w = divup(width, 32) * 32
    if shard_strategy == ttnn.ShardStrategy.HEIGHT:
        num_cores = grid_h * grid_w
        total_height = batch_size * channels * padded_h
        shard_height = divup(total_height // 32, num_cores) * 32
        shard_width = padded_w

    core_grid = ttnn.CoreRangeSet({ttnn.CoreRange((0, 0), (grid_h - 1, grid_w - 1))})
    sharded_config = ttnn.create_sharded_memory_config(
        [shard_height, shard_width],
        core_grid=core_grid,
        strategy=shard_strategy,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )

    a_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=torch.float), ttnn.bfloat8_b)(shape)
    b_pt = gen_func_with_cast_tt(partial(torch_random, low=-50, high=50, dtype=torch.float), ttnn.bfloat8_b)(shape)

    a_tt = ttnn.from_torch(
        a_pt,
        dtype=ttnn.bfloat8_b,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=sharded_config,
    )
    b_tt = ttnn.from_torch(
        b_pt,
        dtype=ttnn.bfloat8_b,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=sharded_config,
    )

    out_pt = torch.relu(torch.add(a_pt, b_pt))

    out_tt = ttnn.add(
        a_tt,
        b_tt,
        activations=[ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU)],
        memory_config=sharded_config,
    )
    out_tt = ttnn.to_torch(out_tt)
    assert_with_pcc(out_pt, out_tt, pcc=0.998)


# Specless sharded output must shrink CoreRangeSet to populated shard count.
from tests.ttnn.unit_tests.operations.eltwise.specless_shard_test_utils import (
    assert_binary_shrink_h_or_w as _assert_binary_shrink_h_or_w,
)
from tests.ttnn.unit_tests.operations.eltwise.specless_shard_test_utils import (
    binary_add as _binary_add,
)


def test_binary_specless_sharded_output_grid_shrinks_height(device):
    """HEIGHT_SHARDED no-spec output: shape=(2,2,32,64) TILE → tensor_h=128, shard_h=32 → 4 populated cores."""
    shape = (2, 2, 32, 64)
    torch.manual_seed(0)
    a = torch.rand(shape, dtype=torch.bfloat16)
    b = torch.rand(shape, dtype=torch.bfloat16)
    out_mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1)
    result = _binary_add(a, b, device, out_mc)
    _assert_binary_shrink_h_or_w(device, result.memory_config(), n_used=4)
    assert_with_ulp(expected_result=torch.add(a, b), actual_result=ttnn.to_torch(result))


def test_binary_specless_sharded_output_grid_shrinks_width(device):
    """WIDTH_SHARDED no-spec output: shape=(1,1,32,128) TILE → tensor_w=128, shard_w=32 → 4 populated cores."""
    shape = (1, 1, 32, 128)
    torch.manual_seed(0)
    a = torch.rand(shape, dtype=torch.bfloat16)
    b = torch.rand(shape, dtype=torch.bfloat16)
    out_mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1)
    result = _binary_add(a, b, device, out_mc)
    _assert_binary_shrink_h_or_w(device, result.memory_config(), n_used=4)
    assert_with_ulp(expected_result=torch.add(a, b), actual_result=ttnn.to_torch(result))


def test_binary_specless_sharded_output_grid_shrinks_block(device):
    """BLOCK_SHARDED no-spec output: 64x96 TILE → n_h=2, n_w=3 → asymmetric 3x2 rectangle pins h↔grid.y, w↔grid.x."""
    shape = (1, 1, 64, 96)
    compute_grid = device.compute_with_storage_grid_size()
    if compute_grid.x < 3 or compute_grid.y < 2:
        pytest.skip("Device grid too small for 3x2 BLOCK shrink test")
    torch.manual_seed(0)
    a = torch.rand(shape, dtype=torch.bfloat16)
    b = torch.rand(shape, dtype=torch.bfloat16)
    out_mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.BLOCK_SHARDED, ttnn.BufferType.L1)
    result = _binary_add(a, b, device, out_mc)
    grid = result.memory_config().shard_spec.grid
    assert grid.num_cores() == 6, f"Expected 3x2 = 6 populated cores, got {grid.num_cores()}"
    expected = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(2, 1))})
    assert grid == expected, f"Expected rectangular BLOCK grid {expected}, got {grid}"
    assert_with_ulp(expected_result=torch.add(a, b), actual_result=ttnn.to_torch(result))


def test_binary_specless_sharded_output_grid_multi_range_height(device):
    """HEIGHT_SHARDED multi-range: shape=(1,1,1088,64) → n_used=34, non-rectangular on WH/BH."""
    shape = (1, 1, 1088, 64)
    n_used = 34
    compute_grid = device.compute_with_storage_grid_size()
    if compute_grid.x * compute_grid.y < n_used:
        pytest.skip(f"Device grid too small (need ≥{n_used} cores, have {compute_grid.x * compute_grid.y})")
    torch.manual_seed(0)
    a = torch.rand(shape, dtype=torch.bfloat16)
    b = torch.rand(shape, dtype=torch.bfloat16)
    out_mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1)
    result = _binary_add(a, b, device, out_mc)
    grid = result.memory_config().shard_spec.grid
    assert grid.num_cores() == n_used, f"Expected {n_used} populated cores, got {grid.num_cores()}"
    assert len(grid.ranges()) > 1, f"Expected multi-range CoreRangeSet, got single range {grid}"
    assert_with_ulp(expected_result=torch.add(a, b), actual_result=ttnn.to_torch(result))


@pytest.mark.parametrize(
    "shape, layout",
    [
        ((1, 1, 0, 64), ttnn.TensorMemoryLayout.HEIGHT_SHARDED),
        ((1, 1, 32, 0), ttnn.TensorMemoryLayout.WIDTH_SHARDED),
    ],
    ids=["height_sharded_zero_h", "width_sharded_zero_w"],
)
def test_binary_specless_sharded_output_zero_volume(device, shape, layout):
    """Zero-vol mirror cases: HEIGHT+zero-h and WIDTH+zero-w return well-formed sharded specs; skip_launch absorbs."""
    a = torch.empty(shape, dtype=torch.bfloat16)
    b = torch.empty(shape, dtype=torch.bfloat16)
    out_mc = ttnn.MemoryConfig(layout, ttnn.BufferType.L1)
    result = _binary_add(a, b, device, out_mc)
    result_mc = result.memory_config()
    assert result_mc.memory_layout == layout
    assert result_mc.shard_spec is not None, "guard must produce a sharded spec, not fall back to interleaved"
    result_torch = ttnn.to_torch(result)
    assert result_torch.numel() == 0, f"Expected zero-volume result, got shape {result_torch.shape}"


@pytest.mark.parametrize(
    "op",
    [
        lambda a, b: ttnn.add(a, b),
        lambda a, b: ttnn.add(
            a, b, memory_config=ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1)
        ),
        lambda a, b: ttnn.relu(a),
        lambda a, b: ttnn.typecast(a, ttnn.float32),
    ],
    ids=["add", "add_height_sharded", "relu", "typecast"],
)
def test_zero_volume_op_skips_launch(device, op):
    device.disable_and_clear_program_cache()
    device.enable_program_cache()
    shape = (1, 1, 0, 64)
    a = ttnn.from_torch(torch.empty(shape, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device)
    b = ttnn.from_torch(torch.empty(shape, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device)
    entries_before = device.num_program_cache_entries()
    result = op(a, b)
    assert device.num_program_cache_entries() == entries_before, "zero-volume op must not build or launch a program"
    assert ttnn.to_torch(result).numel() == 0


@pytest.mark.parametrize("out_shape", [(1, 1, 0, 32), (1, 1, 32, 0), (1, 0, 32, 32)])
def test_zero_volume_output_tensor_still_validated(device, out_shape, expect_error):
    a = ttnn.from_torch(torch.rand((1, 1, 32, 32), dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device)
    b = ttnn.from_torch(torch.rand((1, 1, 32, 32), dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device)
    c = ttnn.from_torch(torch.empty(out_shape, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device)
    with expect_error(RuntimeError, "does not match the broadcasted output shape"):
        ttnn.add(a, b, output_tensor=c)


@pytest.mark.parametrize(
    "shape, layout",
    [
        ((1, 1, 32, 0), ttnn.TensorMemoryLayout.HEIGHT_SHARDED),
        ((1, 1, 0, 64), ttnn.TensorMemoryLayout.WIDTH_SHARDED),
        ((1, 1, 0, 64), ttnn.TensorMemoryLayout.BLOCK_SHARDED),
        ((1, 1, 32, 0), ttnn.TensorMemoryLayout.BLOCK_SHARDED),
    ],
    ids=["height_zero_w_crossover", "width_zero_h_crossover", "block_zero_h", "block_zero_w"],
)
def test_binary_specless_sharded_output_zero_volume_crossover_fatal(device, expect_error, shape, layout):
    """Crossover + BLOCK+zero: no non-sharded extent stays positive against physical=0 → synth guard FATALs."""
    a = torch.empty(shape, dtype=torch.bfloat16)
    b = torch.empty(shape, dtype=torch.bfloat16)
    out_mc = ttnn.MemoryConfig(layout, ttnn.BufferType.L1)
    with expect_error(RuntimeError, "zero-volume specless-sharded is only representable"):
        _binary_add(a, b, device, out_mc)


def test_binary_specless_sharded_output_row_major_row_granular_shrink(device):
    """Both inputs RM → output_layout=RM → is_tile=false; is_tile=false shrinks at row granularity, not tile."""
    shape = (2, 2, 32, 64)
    torch.manual_seed(0)
    a = torch.rand(shape, dtype=torch.bfloat16)
    b = torch.rand(shape, dtype=torch.bfloat16)
    tt_a = ttnn.from_torch(a, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    tt_b = ttnn.from_torch(b, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    out_mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1)
    result = ttnn.add(tt_a, tt_b, memory_config=out_mc)
    compute_grid = device.compute_with_storage_grid_size()
    total = compute_grid.x * compute_grid.y
    padded_h = 2 * 2 * 32
    shard_h = -(-padded_h // total)
    expected_cores = min(-(-padded_h // shard_h), total)
    grid = result.memory_config().shard_spec.grid
    assert (
        grid.num_cores() == expected_cores
    ), f"expected {expected_cores} cores on {total}-core grid, got {grid.num_cores()}"
    assert list(result.memory_config().shard_spec.shape) == [shard_h, 64], (
        f"is_tile=false pins shard shape at row granularity; expected [{shard_h}, 64], "
        f"got {list(result.memory_config().shard_spec.shape)}"
    )
    assert_with_ulp(expected_result=torch.add(a, b), actual_result=ttnn.to_torch(result))


def test_binary_specless_sharded_output_tensor_scalar(device):
    """TS overload reaches synthesizer via compute_output_specs only (mem_config_actual is never rewritten)."""
    shape = (2, 2, 32, 64)
    torch.manual_seed(0)
    a = torch.rand(shape, dtype=torch.bfloat16)
    tt_a = ttnn.from_torch(a, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    out_mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1)
    result = ttnn.add(tt_a, 3.0, memory_config=out_mc)
    _assert_binary_shrink_h_or_w(device, result.memory_config(), n_used=4)
    assert_with_ulp(expected_result=torch.add(a, 3.0), actual_result=ttnn.to_torch(result))


@pytest.mark.parametrize(
    "shape, memory_layout, sharded_axis",
    [
        ((1, 1, 64, 80), ttnn.TensorMemoryLayout.HEIGHT_SHARDED, "w"),
        ((1, 1, 80, 64), ttnn.TensorMemoryLayout.WIDTH_SHARDED, "h"),
    ],
    ids=["height_sharded_unaligned_w", "width_sharded_unaligned_h"],
)
def test_binary_specless_sharded_output_mixed_layout_aligns_non_sharded_axis(
    device, shape, memory_layout, sharded_axis
):
    """A=RM, B=TILE → output_layout=TILE with padded_out_shape from A (align=1); non-sharded axis must be tile-padded."""
    torch.manual_seed(0)
    a = torch.rand(shape, dtype=torch.bfloat16)
    b = torch.rand(shape, dtype=torch.bfloat16)
    tt_a = ttnn.from_torch(a, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    tt_b = ttnn.from_torch(b, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    out_mc = ttnn.MemoryConfig(memory_layout, ttnn.BufferType.L1)
    result = ttnn.add(tt_a, tt_b, memory_config=out_mc)
    shard_h, shard_w = result.memory_config().shard_spec.shape
    if sharded_axis == "w":
        assert shard_w % ttnn.TILE_SIZE == 0, f"HEIGHT_SHARDED shard_w={shard_w} must be tile-aligned"
    else:
        assert shard_h % ttnn.TILE_SIZE == 0, f"WIDTH_SHARDED shard_h={shard_h} must be tile-aligned"
    assert_with_ulp(expected_result=torch.add(a, b), actual_result=ttnn.to_torch(result))


@pytest.mark.parametrize(
    "layout_a, layout_b", [(ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT), (ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT)]
)
def test_binary_mixed_layout_keeps_sub_core_grids(layout_a, layout_b, device):
    """The layout conversion a mixed-layout binary op launches must receive the caller's sub_core_grids too."""
    torch.manual_seed(0)
    torch_a = torch.rand(64, 128, dtype=torch.bfloat16)
    torch_b = torch.rand(64, 128, dtype=torch.bfloat16)
    a = ttnn.from_torch(torch_a, layout=layout_a, device=device)
    b = ttnn.from_torch(torch_b, layout=layout_b, device=device)
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(1, 1), ttnn.CoreCoord(4, 4))])

    ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NORMAL)
    try:
        out = ttnn.add(a, b, sub_core_grids=grid)
    finally:
        graph = ttnn.graph.end_graph_capture()
    device_ops = [
        node
        for node in graph
        if node.get("node_type") == "function_start"
        and node.get("params", {}).get("name", "").endswith("DeviceOperation")
    ]
    assert len(device_ops) >= 2
    for node in device_ops:
        assert "<CoreRangeSet>" in str(node.get("arguments")), node["params"]["name"]
    assert_with_pcc(torch_a + torch_b, ttnn.to_torch(out), 0.9999)


def test_binary_sharded_row_major_with_sub_core_grids(device):
    """Sharded row-major inputs are tilized and untilized in place; a sub_core_grids argument must not break that."""
    torch.manual_seed(0)
    shard_grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))])
    memory_config = ttnn.create_sharded_memory_config(
        (32, 64),
        core_grid=shard_grid,
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )
    torch_a = torch.rand(128, 64, dtype=torch.bfloat16)
    torch_b = torch.rand(128, 64, dtype=torch.bfloat16)
    a = ttnn.from_torch(torch_a, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=memory_config)
    b = ttnn.from_torch(torch_b, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=memory_config)
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(4, 4))])

    out = ttnn.add(a, b, sub_core_grids=grid)

    assert_with_pcc(torch_a + torch_b, ttnn.to_torch(out), 0.9999)


def _num_cores_and_dram_banks(device):
    grid = device.compute_with_storage_grid_size()
    dram_grid = device.dram_grid_size()
    return grid.x * grid.y, dram_grid.x * dram_grid.y


@pytest.mark.parametrize(
    "bank_multiple, plus, extra_tiles",
    [
        (0, 1, 0),
        (0, 2, 0),
        (1, -1, 0),
        (1, 0, 0),
        (1, 1, 0),
        (2, 0, 0),
        (4, 0, 0),
        (4, 0, "half_cores"),
        (4, 0, 7),
    ],
)
@pytest.mark.parametrize("op_name", ["add", "subtract", "multiply"])
def test_binary_ng_no_bcast_interleaved_rotated_start(device, bank_multiple, plus, extra_tiles, op_name):
    """Interleaved no-broadcast binary_ng starts each core's tile range on a different DRAM bank and wraps to the
    head of the range at the end. Every tile must still be written exactly once with the right value, including
    ranges shorter than the bank count and the shorter ranges of the second core group."""
    cores, banks = _num_cores_and_dram_banks(device)
    per_core = bank_multiple * banks + plus
    extra = cores // 2 if extra_tiles == "half_cores" else extra_tiles
    total_tiles = cores * per_core + extra
    shape = (1, 1, 32, 32 * total_tiles)

    torch.manual_seed(0)
    torch_a = torch.randint(-1000, 1000, shape, dtype=torch.int32)
    torch_b = torch.randint(-1000, 1000, shape, dtype=torch.int32)
    a = ttnn.from_torch(
        torch_a, dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    b = ttnn.from_torch(
        torch_b, dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    golden = {"add": torch.add, "subtract": torch.sub, "multiply": torch.mul}[op_name](torch_a, torch_b)

    assert torch.equal(ttnn.to_torch(getattr(ttnn, op_name)(a, b)), golden)


@pytest.mark.parametrize(
    "a_shape, b_shape",
    [
        [[2, 3, 128, 1536], [1, 3, 128, 1536]],
        [[2, 3, 128, 1536], [2, 1, 128, 1536]],
        [[4, 96, 384], [4, 96, 384]],
    ],
)
def test_binary_ng_no_bcast_interleaved_rotated_start_outer_dims(device, a_shape, b_shape):
    """The rotated start lands mid-row and mid-batch, so the reader has to rebuild the operand page offsets (including
    outer-dim broadcasts of b) from an arbitrary tile id."""
    torch.manual_seed(0)
    torch_a = torch.randint(-1000, 1000, a_shape, dtype=torch.int32)
    torch_b = torch.randint(-1000, 1000, b_shape, dtype=torch.int32)
    a = ttnn.from_torch(torch_a, dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=device)
    b = ttnn.from_torch(torch_b, dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=device)

    assert torch.equal(ttnn.to_torch(ttnn.add(a, b)), torch_a + torch_b)


@pytest.mark.requires_grid_size((5, 5))
def test_binary_ng_no_bcast_interleaved_rotated_start_sub_core_grids(device):
    torch.manual_seed(0)
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(1, 1), ttnn.CoreCoord(4, 4))])
    _, banks = _num_cores_and_dram_banks(device)
    shape = (1, 1, 32 * 16, 32 * 4 * banks)
    torch_a = torch.randint(-1000, 1000, shape, dtype=torch.int32)
    torch_b = torch.randint(-1000, 1000, shape, dtype=torch.int32)
    a = ttnn.from_torch(torch_a, dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=device)
    b = ttnn.from_torch(torch_b, dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=device)

    assert torch.equal(ttnn.to_torch(ttnn.add(a, b, sub_core_grids=grid)), torch_a + torch_b)


def test_binary_ng_no_bcast_interleaved_bfloat16_rotated_start(device):
    torch.manual_seed(0)
    cores, banks = _num_cores_and_dram_banks(device)
    shape = (1, 1, 32 * cores, 32 * 4 * banks)
    torch_a = torch.rand(shape, dtype=torch.bfloat16)
    torch_b = torch.rand(shape, dtype=torch.bfloat16)
    a = ttnn.from_torch(torch_a, layout=ttnn.TILE_LAYOUT, device=device)
    b = ttnn.from_torch(torch_b, layout=ttnn.TILE_LAYOUT, device=device)

    assert_with_pcc(torch_a + torch_b, ttnn.to_torch(ttnn.add(a, b)), 0.9999)


@pytest.mark.skip_post_commit  # wall-clock perf guard; run in perf/nightly, not fast post-commit
def test_binary_ng_no_bcast_interleaved_bank_aliased_ranges_bandwidth(device):
    """With one tile row of 4 * banks tiles per core, every core's range used to start on the same DRAM bank, so all
    cores read and wrote one bank at a time. Throughput must match a range one tile longer (no aliasing) instead of
    dropping by about a quarter (Wormhole N150: 155 vs 212 GB/s before the per-core start rotation)."""
    import time

    cores, banks = _num_cores_and_dram_banks(device)

    def _bytes_per_us(tiles_per_core, reps=50):
        shape = (1, 1, 32 * cores, 32 * tiles_per_core)
        a = ttnn.from_torch(torch.rand(shape, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device)
        b = ttnn.from_torch(torch.rand(shape, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device)
        out = ttnn.add(a, b)  # compile and allocate once
        ttnn.synchronize_device(device)
        best = float("inf")
        for _ in range(5):
            t0 = time.perf_counter()
            for _ in range(reps):
                ttnn.add(a, b, output_tensor=out)
            ttnn.synchronize_device(device)
            best = min(best, (time.perf_counter() - t0) * 1e6 / reps)
        for t in (a, b, out):
            ttnn.deallocate(t)
        return 3 * cores * tiles_per_core * 32 * 32 * 2 / best

    aliased = _bytes_per_us(4 * banks)
    control = _bytes_per_us(4 * banks + 1)
    assert aliased >= 0.85 * control, (
        f"add with {4 * banks} tiles per core reaches {aliased / 1e3:.0f} GB/s vs {control / 1e3:.0f} GB/s with "
        f"{4 * banks + 1}: every core's tile range starts on the same DRAM bank"
    )


@pytest.mark.parametrize("shape", [(1, 1, 64, 96), (2, 3, 96, 160)])
@pytest.mark.parametrize(
    "ttnn_op, full_dtype, row_side",
    [
        (ttnn.logaddexp, ttnn.bfloat16, "b"),
        (ttnn.logaddexp, ttnn.bfloat16, "a"),
        (ttnn.logaddexp2, ttnn.bfloat16, "b"),
        (ttnn.ldexp, ttnn.bfloat16, "b"),
        (ttnn.add, ttnn.float32, "b"),
    ],
    ids=["logaddexp_row_b", "logaddexp_row_a", "logaddexp2_row_b", "ldexp_row_b", "add_fp32_bf16_row_b"],
)
def test_binary_bf16_row_bcast_software_fill(ttnn_op, full_dtype, row_side, shape, device):
    """A bfloat16 row operand that does not take the LLK broadcast (exp-family ops, mixed dtypes) is
    replicated in the reader by fill_tile_with_first_row_bfloat16. The result must be bit-identical to
    the same op run on the operand expanded on the host."""
    torch.manual_seed(0)
    row_shape = shape[:-2] + (1, shape[-1])
    full_pt = torch.empty(shape).uniform_(-4, 4)
    row_pt = torch.empty(row_shape).uniform_(-4, 4)

    def to_device(t, dtype):
        return ttnn.from_torch(
            t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )

    full_tt = to_device(full_pt, full_dtype)

    def run(row_operand):
        args = (row_operand, full_tt) if row_side == "a" else (full_tt, row_operand)
        return ttnn.to_torch(ttnn_op(*args))

    broadcast = run(to_device(row_pt, ttnn.bfloat16))
    materialized = run(to_device(row_pt.expand(shape).contiguous(), ttnn.bfloat16))
    assert torch.equal(broadcast, materialized)
