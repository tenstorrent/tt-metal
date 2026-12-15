# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

# moreh_group_norm's forward test cases, run on ttnn.group_norm. Unsupported cases skip with their issue.

import pytest
import torch
import torch.nn.functional as F

import ttnn

C_NOT_TILE_ALIGNED = "C must be a multiple of 32: https://github.com/tenstorrent/tt-metal/issues/43826"

pytestmark = pytest.mark.use_module_device


def torch_mean_rstd(x, num_groups, eps=1e-5):
    """Mean and rstd as moreh's torch_group_norm computes them, each [N, num_groups]."""
    x_view = x.view(x.shape[0], num_groups, -1)
    mean = x_view.mean(dim=-1, keepdim=True)
    rstd = (((x_view - mean) ** 2).mean(dim=-1) + eps).rsqrt()
    return mean.squeeze(-1), rstd


def run_group_norm(x, num_groups, device, gamma=None, beta=None, **kwargs):
    """Runs ttnn.group_norm on an [N, C, H, W] torch tensor and returns the result as [N, C, H, W]."""
    N, C, H, W = x.shape
    grid = ttnn.determine_expected_group_norm_dram_grid_size(
        device=device, num_channels=C, num_groups=num_groups, input_nhw=N * H * W, num_batches=N
    )
    weight = bias = None
    if gamma is not None:
        weight, bias = ttnn.dram_group_norm_params_from_torch(
            [gamma, beta], C, num_groups, device, core_grid=grid, return_mask=False
        )
    tt_input = ttnn.from_torch(
        x.permute(0, 2, 3, 1).reshape(N, 1, H * W, C), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
    )
    tt_output = ttnn.group_norm(
        tt_input,
        num_groups=num_groups,
        epsilon=1e-5,
        weight=weight,
        bias=bias,
        core_grid=grid,
        inplace=False,
        **kwargs,
    )
    return ttnn.to_torch(tt_output).float().reshape(N, H, W, C).permute(0, 3, 1, 2)


@pytest.mark.parametrize("C, num_groups", [(4, 1), (4, 2), (4, 4)])
@pytest.mark.parametrize("H, W", [(23, 23), (512, 512)])
@pytest.mark.parametrize("affine", [True, False])
@pytest.mark.parametrize("compute_mean_rstd", [True, False])
def test_group_norm_moreh_cases(C, num_groups, H, W, affine, compute_mean_rstd, device):
    if C % ttnn.TILE_SIZE:
        pytest.skip(C_NOT_TILE_ALIGNED)
    torch.manual_seed(2024)
    N = 2
    x = torch.empty(N, C, H, W).uniform_(-2, 2).bfloat16().float()
    gamma = torch.empty(C).uniform_(-2, 2) if affine else None
    beta = torch.empty(C).uniform_(-2, 2) if affine else None

    expected = F.group_norm(x, num_groups, gamma, beta, eps=1e-5)
    # With core_grid given, num_out_blocks defaults to 1, which overflows L1 at 512x512.
    num_out_blocks = 32 if H * W >= 512 * 512 else -1
    # Like the moreh test: preallocate mean/rstd and pass them to the op.
    mean_rstd = {}
    if compute_mean_rstd:
        mean_rstd = {
            name: ttnn.from_torch(
                torch.empty(1, 1, N, num_groups), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
            )
            for name in ("mean", "rstd")
        }
    actual = run_group_norm(x, num_groups, device, gamma, beta, num_out_blocks=num_out_blocks, **mean_rstd)

    # Same tolerances as the moreh test.
    tolerance = 0.13 if (C, num_groups) == (4, 1) and H == 512 and affine else 0.1
    assert torch.allclose(actual, expected, rtol=tolerance, atol=tolerance)
    if compute_mean_rstd:
        for name, expected_stat in zip(("mean", "rstd"), torch_mean_rstd(x, num_groups)):
            actual_stat = ttnn.to_torch(mean_rstd[name]).float().reshape(N, num_groups)
            assert torch.allclose(actual_stat, expected_stat, rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize("N, C, num_groups, H, W", [(2, 8, 4, 32, 32), (1, 32, 8, 64, 64)])
@pytest.mark.parametrize(
    "memory_configs",
    [
        [ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG],
        [ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG],
        [ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG],
        [ttnn.L1_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG],
    ],
    ids=[
        "out_dram_mean_l1_rstd_l1",
        "out_l1_mean_dram_rstd_dram",
        "out_dram_mean_l1_rstd_dram",
        "out_l1_mean_l1_rstd_dram",
    ],
)
def test_group_norm_mean_rstd_memory_config(N, C, num_groups, H, W, memory_configs, device):
    if C % ttnn.TILE_SIZE:
        pytest.skip(C_NOT_TILE_ALIGNED)
    torch.manual_seed(2024)
    memory_config, mean_memory_config, rstd_memory_config = memory_configs
    x = torch.randn(N, C, H, W, dtype=torch.bfloat16).float()

    # ttnn.group_norm fills preallocated mean/rstd, in place of moreh's mean/rstd_memory_config.
    mean, rstd = (
        ttnn.from_torch(
            torch.empty(1, 1, N, num_groups),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=config,
        )
        for config in (mean_memory_config, rstd_memory_config)
    )
    tt_input = ttnn.from_torch(
        x.permute(0, 2, 3, 1).reshape(N, 1, H * W, C), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
    )
    output = ttnn.group_norm(
        tt_input, num_groups=num_groups, epsilon=1e-5, inplace=False, memory_config=memory_config, mean=mean, rstd=rstd
    )

    assert output.memory_config().buffer_type == memory_config.buffer_type
    assert mean.memory_config().buffer_type == mean_memory_config.buffer_type
    assert rstd.memory_config().buffer_type == rstd_memory_config.buffer_type
    for actual_stat, expected_stat in zip((mean, rstd), torch_mean_rstd(x, num_groups)):
        actual_stat = ttnn.to_torch(actual_stat).float().reshape(N, num_groups)
        assert torch.allclose(actual_stat, expected_stat, rtol=0.1, atol=0.1)


@pytest.mark.parametrize("offset", [50.0, 500.0])
def test_group_norm_mean_far_from_zero(offset, device):
    if device.arch() == ttnn.device.Arch.QUASAR:
        pytest.skip("group_norm with use_welford=True is not supported on Quasar")
    torch.manual_seed(0)
    N, C, H, W, num_groups = 2, 32, 64, 64, 8
    x = (torch.randn(N, C, H, W) + offset).bfloat16().float()

    expected = F.group_norm(x.double(), num_groups, eps=1e-5)
    # Welford: the default mode's group mean is inexact, so it fails here (#53846).
    actual = run_group_norm(x, num_groups, device, use_welford=True)

    assert torch.allclose(actual.double(), expected, rtol=0.05, atol=0.05)


def test_group_norm_num_groups_zero(device, expect_error):
    tt_input = ttnn.from_torch(
        torch.randn(2, 1, 32 * 32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
    )
    with expect_error(RuntimeError, "num_groups must be greater than 0"):
        ttnn.group_norm(tt_input, num_groups=0, epsilon=1e-5, inplace=False)
