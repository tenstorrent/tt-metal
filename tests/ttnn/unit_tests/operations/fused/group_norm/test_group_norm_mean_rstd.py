# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""
The optional mean / rstd outputs of ttnn.group_norm (main's #68189 contract) on the planned op.

  * values: mean and rstd, each alone or both, bf16 and fp32, over the mcast / no-mcast shapes the contract was
    written against; the stats also come back when none are passed and return_mean_rstd is set.
  * the normalized output is bit-identical with and without the stats, and matches torch.
  * validation: the messages the op raises, and the cases it deliberately accepts (use_welford=True, a sharded input,
    which falls back to DRAM for the stats).
  * program cache: a second call with new mean / rstd tensors reuses the entry.
"""

import pytest
import torch

import ttnn

from tests.ttnn.unit_tests.operations.fused.group_norm.group_norm_test_utils import (
    height_shard_geometry,
    shard_config,
)
from tests.ttnn.utils_for_testing import assert_numeric_metrics

pytestmark = pytest.mark.use_module_device


# (N, C, H, W, num_groups, outputs): main's cases, which reached its mcast / no-mcast factories on an 8x8 grid.
GROUP_NORM_MEAN_RSTD_CASES = [
    (2, 32, 32, 32, 8, ("mean", "rstd")),  # mcast
    (1, 256, 64, 64, 32, ("mean", "rstd")),  # mcast, a batch split across cores
    (1, 2048, 32, 32, 64, ("mean", "rstd")),  # mcast, mean/rstd span two tile columns
    (8, 256, 32, 32, 32, ("mean", "rstd")),  # no-mcast
    (9, 256, 32, 32, 32, ("mean", "rstd")),  # no-mcast, uneven second core group
    (40, 64, 32, 32, 8, ("mean", "rstd")),  # no-mcast, mean/rstd span two tile rows
    (2, 32, 32, 32, 8, ("mean",)),  # mean only
    (2, 32, 32, 32, 8, ("rstd",)),  # rstd only
    (2, 32, 32, 32, 8, ()),  # none passed: return_mean_rstd creates and returns both
]


@pytest.mark.parametrize("N, C, H, W, num_groups, outputs", GROUP_NORM_MEAN_RSTD_CASES)
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32], ids=["bf16", "fp32"])
def test_group_norm_mean_rstd(device, N, C, H, W, num_groups, dtype, outputs):
    torch.manual_seed(0)
    x = torch.randn(N, C, H, W).bfloat16().float()
    grouped = x.reshape(N, num_groups, -1)
    expected = {"mean": grouped.mean(-1), "rstd": torch.rsqrt(grouped.var(-1, unbiased=False) + 1e-5)}

    # Mean in L1, rstd in DRAM; both start at 7.0 so an unwritten value fails.
    memory_configs = {"mean": ttnn.L1_MEMORY_CONFIG, "rstd": ttnn.DRAM_MEMORY_CONFIG}
    stats = {
        name: ttnn.from_torch(
            torch.full((1, 1, N, num_groups), 7.0),
            dtype=dtype,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=memory_configs[name],
        )
        for name in outputs
    }
    tt_input = ttnn.from_torch(
        x.permute(0, 2, 3, 1).reshape(N, 1, H * W, C), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device
    )
    result = ttnn.group_norm(
        tt_input,
        num_groups=num_groups,
        epsilon=1e-5,
        inplace=False,
        return_mean_rstd=not outputs,
        **stats,
    )
    if not outputs:
        # Created in the input's memory config (DRAM here).
        _, stats["mean"], stats["rstd"] = result
        memory_configs = {"mean": ttnn.DRAM_MEMORY_CONFIG, "rstd": ttnn.DRAM_MEMORY_CONFIG}

    for name, actual in stats.items():
        assert actual.memory_config() == memory_configs[name]
        actual_values = ttnn.to_torch(actual).float().reshape(N, num_groups)
        assert torch.allclose(actual_values, expected[name], rtol=0.05, atol=0.02)


@pytest.mark.parametrize(
    "N, C, H, W, num_groups", [case[:5] for case in GROUP_NORM_MEAN_RSTD_CASES if case[5] == ("mean", "rstd")]
)
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32], ids=["bf16", "fp32"])
def test_group_norm_mean_rstd_output(device, N, C, H, W, num_groups, dtype):
    # Requesting mean/rstd adds a stat copy between groups in the compute kernel. The normalized output must be
    # bit-identical to a run without them, and match torch at the interleaved tile-reduction tolerances.
    torch.manual_seed(0)
    x = torch.randn(N, C, H, W)  # not rounded to bf16, so the fp32 case gets fp32 inputs
    expected = torch.nn.functional.group_norm(x, num_groups, eps=1e-5).permute(0, 2, 3, 1).reshape(N, 1, H * W, C)

    def run(**stats):
        tt_input = ttnn.from_torch(
            x.permute(0, 2, 3, 1).reshape(N, 1, H * W, C), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device
        )
        output = ttnn.group_norm(
            tt_input,
            num_groups=num_groups,
            epsilon=1e-5,
            inplace=False,
            **stats,
        )
        return ttnn.to_torch(output).float()

    stats = {
        name: ttnn.from_torch(torch.zeros(1, 1, N, num_groups), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)
        for name in ("mean", "rstd")
    }
    with_stats = run(**stats)
    assert torch.equal(with_stats, run())  # the stat copy must not change the output

    # Same bounds main's test_group_norm_interleaved_all_config uses for the tile-reduction path.
    rtol, atol, frobenius_threshold = (0.01, 0.10, 0.03) if dtype == ttnn.bfloat16 else (0.008, 0.03, 0.01)
    assert_numeric_metrics(
        expected, with_stats, pcc_threshold=0.999, rtol=rtol, atol=atol, frobenius_threshold=frobenius_threshold
    )


@pytest.mark.parametrize(
    "input_dtype, mean_dtype, message",
    [
        (ttnn.bfloat16, ttnn.float32, "in the input dtype"),
        (ttnn.bfloat8_b, ttnn.bfloat16, "need a bfloat16 or float32 input"),
    ],
    ids=["dtype_mismatch", "bfloat8_b_input"],
)
def test_group_norm_mean_rstd_rejected(device, expect_error, input_dtype, mean_dtype, message):
    tt_input = ttnn.from_torch(
        torch.randn(2, 1, 32 * 32, 32), dtype=input_dtype, layout=ttnn.TILE_LAYOUT, device=device
    )
    mean = ttnn.from_torch(torch.zeros(1, 1, 2, 8), dtype=mean_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    with expect_error(RuntimeError, message):
        ttnn.group_norm(tt_input, num_groups=8, epsilon=1e-5, inplace=False, mean=mean)


def _stats_expected(x, num_groups):
    """mean / rstd of x (N, C, H, W) per (batch, group), as torch computes them."""
    grouped = x.reshape(x.shape[0], num_groups, -1)
    return {"mean": grouped.mean(-1), "rstd": torch.rsqrt(grouped.var(-1, unbiased=False) + 1e-5)}


def test_group_norm_mean_rstd_use_welford_accepted(device):
    # main raised for use_welford=True with mean / rstd; the planned op computes the same statistics on either flag.
    torch.manual_seed(0)
    N, C, H, W, num_groups = 2, 32, 32, 32, 8
    x = torch.randn(N, C, H, W).bfloat16().float()
    expected = _stats_expected(x, num_groups)

    results = {}
    for use_welford in (False, True):
        stats = {
            name: ttnn.from_torch(
                torch.full((1, 1, N, num_groups), 7.0), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
            )
            for name in ("mean", "rstd")
        }
        tt_input = ttnn.from_torch(
            x.permute(0, 2, 3, 1).reshape(N, 1, H * W, C), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
        )
        ttnn.group_norm(tt_input, num_groups=num_groups, epsilon=1e-5, inplace=False, use_welford=use_welford, **stats)
        results[use_welford] = {
            name: ttnn.to_torch(actual).float().reshape(N, num_groups) for name, actual in stats.items()
        }

    for name in ("mean", "rstd"):
        assert torch.allclose(results[True][name], results[False][name], rtol=0.05, atol=0.02)
        assert torch.allclose(results[True][name], expected[name], rtol=0.05, atol=0.02)


def test_group_norm_mean_rstd_sharded_input_accepted(device):
    # main raised for a sharded input with mean / rstd; the planned op takes the DRAM fallback for the statistics.
    torch.manual_seed(0)
    N, C, H, W, num_groups = 3, 64, 8, 8, 4
    x = torch.randn(N, C, H, W).bfloat16().float()
    expected = _stats_expected(x, num_groups)

    shape, grid = (N, 1, H * W, C), (2, 1)
    mem = shard_config(
        height_shard_geometry(shape, grid, ttnn.TILE_LAYOUT),
        grid,
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        layout=ttnn.TILE_LAYOUT,
        dtype=ttnn.bfloat16,
        device=device,
    )
    tt_input = ttnn.from_torch(
        x.permute(0, 2, 3, 1).reshape(shape),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=mem,
    )
    assert tt_input.is_sharded()
    stats = {
        name: ttnn.from_torch(
            torch.full((1, 1, N, num_groups), 7.0), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
        )
        for name in ("mean", "rstd")
    }
    ttnn.group_norm(tt_input, num_groups=num_groups, epsilon=1e-5, inplace=False, **stats)
    for name, actual in stats.items():
        actual_values = ttnn.to_torch(actual).float().reshape(N, num_groups)
        assert torch.allclose(actual_values, expected[name], rtol=0.05, atol=0.02)


def test_group_norm_mean_rstd_program_cache(device):
    torch.manual_seed(0)
    N, C, H, W, num_groups = 2, 32, 32, 32, 8
    x = torch.randn(N, C, H, W).bfloat16().float()
    grouped = x.reshape(N, num_groups, -1)
    rstd = torch.rsqrt(grouped.var(-1, unbiased=False) + 1e-5)
    # The second call hits the program cache with new mean/rstd tensors; -x negates the mean, keeps the rstd.
    for sign in (1, -1):
        stats = {
            name: ttnn.from_torch(
                torch.full((1, 1, N, num_groups), 7.0), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
            )
            for name in ("mean", "rstd")
        }
        tt_input = ttnn.from_torch(
            (sign * x).permute(0, 2, 3, 1).reshape(N, 1, H * W, C),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
        )
        ttnn.group_norm(tt_input, num_groups=num_groups, epsilon=1e-5, inplace=False, **stats)
        if sign == 1:
            cache_entries = device.num_program_cache_entries()
        expected = {"mean": sign * grouped.mean(-1), "rstd": rstd}
        for name, actual in stats.items():
            actual_values = ttnn.to_torch(actual).float().reshape(N, num_groups)
            assert torch.allclose(actual_values, expected[name], rtol=0.05, atol=0.02)
    assert device.num_program_cache_entries() == cache_entries
