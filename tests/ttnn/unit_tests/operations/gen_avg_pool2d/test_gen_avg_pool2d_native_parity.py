# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Refinement 7 repro: the native-parity gaps tt-metal's own avg-pool tests found with the swap plugin.

Legacy pad_to_tile row-major inputs to the global pool, a height shard spec that over-covers the rows,
and the native refusals (exception type and text) for a zero batch, a zero adaptive output size and
non-uniform adaptive windows. Mirrors tests/ttnn/unit_tests/operations/pool/test_global_avg_pool2d.py,
test_avgpool2d.py and test_adaptive_pool2d.py, calling the gen_ entries directly.
"""
import pytest
import torch

import ttnn
from tests.ttnn.utils_for_testing import assert_with_pcc
from ttnn.operations.gen_avg_pool2d import gen_adaptive_avg_pool2d, gen_avg_pool2d, gen_global_avg_pool2d


def _nearest_32(x):
    return -(-x // 32) * 32


@pytest.mark.parametrize(
    "act_shape",
    ([1, 7, 7, 2048], [1, 1, 32, 64], [1, 1, 16, 128], [1, 2, 31, 56], [2, 1, 16, 128], [4, 2, 17, 64]),
    ids=["resnet50_unpadded", "rm_dense_aligned", "rm_dense_unaligned", "h2_w31_c56", "b2_h1_w16", "b4_h2_w17"],
)
def test_global_legacy_pad_to_tile(act_shape, device):
    """A row-major host tensor padded with pad_to_tile: the padded shape is above the logical one."""
    torch.manual_seed(0)
    act = torch.randn(act_shape, dtype=torch.bfloat16).float()
    ttact = ttnn.Tensor(act, ttnn.bfloat16)
    padded = [act_shape[0], act_shape[1], _nearest_32(act_shape[2]), _nearest_32(act_shape[3])]
    if act_shape != padded:
        ttact = ttact.pad_to_tile(0.0)
    ttact = ttact.to(device)

    out = ttnn.to_torch(gen_global_avg_pool2d(ttact)).float()
    out = torch.permute(out, (0, 3, 1, 2))
    golden = torch.nn.AdaptiveAvgPool2d((1, 1))(torch.permute(act, (0, 3, 1, 2)))
    assert_with_pcc(golden, out)
    torch.testing.assert_close(out, golden, atol=2e-2, rtol=0)


@pytest.mark.parametrize("fill", ["ones", "random"])
def test_global_height_shard_over_covers_rows(device, fill):
    """49 rows of 2048 channels in two 32-row shards: the second shard holds 17 logical rows."""
    batch, nhw, channels, num_cores, shard_height = 1, 49, 2048, 2, 32
    logical_shape = [batch, 1, nhw, channels]
    torch.manual_seed(0)
    torch_input = (torch.ones if fill == "ones" else torch.randn)(logical_shape, dtype=torch.bfloat16)
    shard_mem_config = ttnn.create_sharded_memory_config(
        shape=(shard_height, channels),
        core_grid=ttnn.CoreGrid(y=1, x=num_cores),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )
    tt_input = ttnn.from_torch(
        torch_input, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=shard_mem_config
    )
    tt_output = ttnn.to_torch(gen_global_avg_pool2d(tt_input)).float()
    assert list(tt_output.shape) == [batch, 1, 1, channels]
    if fill == "ones":
        torch.testing.assert_close(tt_output, torch.ones_like(tt_output), atol=1e-2, rtol=0)
    else:
        assert_with_pcc(torch.mean(torch_input.float(), dim=2, keepdim=True), tt_output, 0.999)


def test_zero_batch_refused(device, expect_error):
    x = ttnn.from_torch(torch.randn(1, 1, 64, 32, dtype=torch.bfloat16), layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    with expect_error(RuntimeError, "Batch size must be greater than 0"):
        gen_avg_pool2d(
            input_tensor=x,
            batch_size=0,
            input_h=8,
            input_w=8,
            channels=32,
            kernel_size=[8, 8],
            stride=[1, 1],
            padding=[0, 0],
        )


@pytest.mark.parametrize("output_size", [(0, 4), (4, 0)], ids=["zero_h", "zero_w"])
def test_adaptive_zero_output_size_refused(device, expect_error, output_size):
    x = ttnn.from_torch(torch.randn(1, 1, 64, 32).bfloat16(), layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    with expect_error(RuntimeError, "Adaptive pool output_size must be non-zero"):
        gen_adaptive_avg_pool2d(
            input_tensor=x, batch_size=1, input_h=8, input_w=8, channels=32, output_size=output_size
        )


@pytest.mark.parametrize("input_hw, output_hw", [(6, 4), (10, 4)])
def test_adaptive_non_uniform_windows_refused(device, expect_error, input_hw, output_hw):
    x = ttnn.from_torch(
        torch.randn(1, 1, input_hw * input_hw, 32, dtype=torch.bfloat16), layout=ttnn.ROW_MAJOR_LAYOUT, device=device
    )
    with expect_error(RuntimeError, "do not produce uniform pooling behavior"):
        gen_adaptive_avg_pool2d(
            input_tensor=x,
            batch_size=1,
            input_h=input_hw,
            input_w=input_hw,
            channels=32,
            output_size=[output_hw, output_hw],
        )


def _pad_to_tile_device(act, device):
    t = ttnn.Tensor(act, ttnn.bfloat16)
    s = list(act.shape)
    if s[-2] % 32 or s[-1] % 32:
        t = t.pad_to_tile(0.0)
    return t.to(device)


@pytest.mark.parametrize(
    "nhwc, kernel, stride, padding",
    [
        ([1, 7, 7, 2048], (3, 3), (2, 2), (1, 1)),
        ([2, 5, 17, 56], (2, 2), (2, 2), (0, 0)),
        ([1, 9, 30, 64], (3, 3), (1, 1), (1, 1)),
        ([3, 4, 13, 40], (2, 3), (1, 2), (1, 1)),
    ],
    ids=["c2048_k3s2p1", "c56_k2s2", "w30_k3s1p1", "c40_k2x3"],
)
def test_avg_pool2d_legacy_pad_to_tile(device, nhwc, kernel, stride, padding):
    """avg_pool2d on a pad_to_tile RM [N, H, W, C] input: rows are padded-W pages apart."""
    torch.manual_seed(0)
    N, H, W, C = nhwc
    act = torch.randn(nhwc, dtype=torch.bfloat16).float()
    out = gen_avg_pool2d(_pad_to_tile_device(act, device), N, H, W, C, list(kernel), list(stride), list(padding))
    golden = torch.nn.functional.avg_pool2d(act.permute(0, 3, 1, 2), kernel, stride, padding)
    Ho, Wo = golden.shape[-2:]
    out = ttnn.to_torch(out).float().reshape(N, Ho, Wo, C).permute(0, 3, 1, 2)
    assert_with_pcc(golden, out, 0.999)
    torch.testing.assert_close(out, golden, atol=3e-2, rtol=0)


@pytest.mark.parametrize("nhwc, out_hw", [([1, 6, 30, 64], (3, 5)), ([2, 4, 16, 56], (2, 4))], ids=["w30", "c56"])
def test_adaptive_legacy_pad_to_tile(device, nhwc, out_hw):
    torch.manual_seed(0)
    N, H, W, C = nhwc
    act = torch.randn(nhwc, dtype=torch.bfloat16).float()
    out = gen_adaptive_avg_pool2d(_pad_to_tile_device(act, device), N, H, W, C, list(out_hw))
    golden = torch.nn.functional.adaptive_avg_pool2d(act.permute(0, 3, 1, 2), out_hw)
    out = ttnn.to_torch(out).float().reshape(N, out_hw[0], out_hw[1], C).permute(0, 3, 1, 2)
    assert_with_pcc(golden, out, 0.999)
    torch.testing.assert_close(out, golden, atol=3e-2, rtol=0)
