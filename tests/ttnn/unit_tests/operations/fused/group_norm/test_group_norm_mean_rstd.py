# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""
Optional mean / rstd outputs of ttnn.group_norm.

  * values: mean and rstd, each alone or both, bf16 and fp32, across single/multi-tile stats (including N > 32,
    G > 32, and slices crossing a 32-column tile boundary), ROW_MAJOR / unaligned / affine / L1 / output_tensor,
    and return_mean_rstd=True (creating omitted stats).
  * normalized output is bit-identical with and without stats export, and matches torch.
  * validation: invalid dtypes, shapes, layouts, placements, empty inputs, and aliasing (including cache-hit
    mean == rstd and cross-operand aliasing), plus accepted use_welford=True and sharded-fallback paths (including
    sharded + output_tensor + stats).
  * program cache & trace capture: second calls reuse entries with distinct addresses, stats variants key separate
    entries, and trace capture/replay writes stats without compiling inside capture.
"""

import pytest
import torch

import ttnn

from tests.ttnn.unit_tests.operations.fused.group_norm.group_norm_test_utils import (
    block_shard_memory_config,
    group_norm_plan,
    height_shard_geometry,
    shard_config,
)
from tests.ttnn.utils_for_testing import assert_numeric_metrics
from tt_py_test_utils_common.utility_functions import skip_for_slow_dispatch

pytestmark = pytest.mark.use_module_device({"trace_region_size": 16 * 1024 * 1024})


def _stats_expected(x, num_groups, eps=1e-5):
    """Per-(batch, group) mean and rstd of x (N, C, H, W)."""
    grouped = x.float().reshape(x.shape[0], num_groups, -1)
    return {"mean": grouped.mean(-1), "rstd": torch.rsqrt(grouped.var(-1, unbiased=False) + eps)}


def _stats_tol(dtype):
    return (0.05, 0.02) if dtype == ttnn.bfloat16 else (1e-3, 1e-3)


# (N, C, H, W, num_groups, outputs): single- and multi-core units, multi-tile rows (N > 32) and columns (G > 32),
# cross-tile column slices (N=40, G=48, C=192), single-stat exports, and return_mean_rstd allocation.
GROUP_NORM_MEAN_RSTD_CASES = [
    (2, 32, 32, 32, 8, ("mean", "rstd")),
    (1, 256, 64, 64, 32, ("mean", "rstd")),
    (1, 2048, 32, 32, 64, ("mean", "rstd")),  # G > 32 (two tile columns)
    (8, 256, 32, 32, 32, ("mean", "rstd")),
    (9, 256, 32, 32, 32, ("mean", "rstd")),  # uneven core split
    (40, 64, 32, 32, 8, ("mean", "rstd")),  # N > 32 (two tile rows)
    (40, 192, 8, 8, 48, ("mean", "rstd")),  # N > 32, G > 32, and g0 % 32 + lanes > 32
    (2, 32, 32, 32, 8, ("mean",)),  # mean only
    (2, 32, 32, 32, 8, ("rstd",)),  # rstd only
    (2, 32, 32, 32, 8, ()),  # return_mean_rstd creates and returns both
]


@pytest.mark.parametrize("N, C, H, W, num_groups, outputs", GROUP_NORM_MEAN_RSTD_CASES)
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32], ids=["bf16", "fp32"])
def test_group_norm_mean_rstd(device, N, C, H, W, num_groups, dtype, outputs):
    torch.manual_seed(0)
    x = torch.randn(N, C, H, W)
    if dtype == ttnn.bfloat16:
        x = x.bfloat16().float()
    expected = _stats_expected(x, num_groups)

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

    rtol, atol = _stats_tol(dtype)
    for name, actual in stats.items():
        assert actual.memory_config() == memory_configs[name]
        actual_values = ttnn.to_torch(actual).float().reshape(N, num_groups)
        assert torch.allclose(actual_values, expected[name], rtol=rtol, atol=atol)


def test_group_norm_mean_rstd_rm_unaligned_affine_l1_and_partial_return(device):
    """Covers ROW_MAJOR unaligned HW, affine weight/bias, output_tensor, L1 input/output, and half-preallocated
    return_mean_rstd=True."""
    torch.manual_seed(0)
    N, HW, C, num_groups = 3, 45, 96, 6
    x_nhwc = torch.randn(N, 1, HW, C).bfloat16().float()
    x_nchw = x_nhwc.permute(0, 3, 1, 2)
    w = torch.randn(C).bfloat16().float()
    b = torch.randn(C).bfloat16().float()
    expected_out = torch.nn.functional.group_norm(x_nchw, num_groups, w, b, eps=1e-5).permute(0, 2, 3, 1)
    expected_stats = _stats_expected(x_nchw, num_groups)

    tt_in = ttnn.from_torch(
        x_nhwc, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.L1_MEMORY_CONFIG
    )
    tt_w = ttnn.from_torch(w.reshape(1, 1, 1, C), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    tt_b = ttnn.from_torch(b.reshape(1, 1, 1, C), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    tt_out = ttnn.from_torch(
        torch.zeros(N, 1, HW, C),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    # Preallocate mean only; return_mean_rstd=True creates rstd in the input's memory config (L1).
    tt_mean = ttnn.from_torch(
        torch.full((1, 1, N, num_groups), 7.0),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    assert group_norm_plan(
        tt_in, num_groups, weight=tt_w, bias=tt_b, memory_config=ttnn.L1_MEMORY_CONFIG, inplace=False, mean=tt_mean
    )["stats"]

    out, got_mean, got_rstd = ttnn.group_norm(
        tt_in,
        num_groups=num_groups,
        epsilon=1e-5,
        weight=tt_w,
        bias=tt_b,
        memory_config=ttnn.L1_MEMORY_CONFIG,
        inplace=False,
        output_layout=ttnn.TILE_LAYOUT,
        mean=tt_mean,
        return_mean_rstd=True,
        output_tensor=tt_out,
    )
    assert out.buffer_address() == tt_out.buffer_address()
    assert got_mean.buffer_address() == tt_mean.buffer_address()
    assert got_rstd.memory_config() == ttnn.L1_MEMORY_CONFIG

    assert_numeric_metrics(
        expected_out, ttnn.to_torch(out).float(), pcc_threshold=0.999, rtol=0.02, atol=0.10, frobenius_threshold=0.03
    )
    rtol, atol = _stats_tol(ttnn.bfloat16)
    assert torch.allclose(
        ttnn.to_torch(got_mean).float().reshape(N, num_groups), expected_stats["mean"], rtol=rtol, atol=atol
    )
    assert torch.allclose(
        ttnn.to_torch(got_rstd).float().reshape(N, num_groups), expected_stats["rstd"], rtol=rtol, atol=atol
    )


@pytest.mark.parametrize(
    "N, C, H, W, num_groups", [case[:5] for case in GROUP_NORM_MEAN_RSTD_CASES if case[5] == ("mean", "rstd")]
)
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32], ids=["bf16", "fp32"])
def test_group_norm_mean_rstd_output(device, N, C, H, W, num_groups, dtype):
    # Packing [mean, rstd] into dfb::stats_export before dfb::stats_out must not change the normalized output.
    torch.manual_seed(0)
    x = torch.randn(N, C, H, W)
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
    assert torch.equal(with_stats, run())

    rtol, atol, frobenius_threshold = (0.01, 0.10, 0.03) if dtype == ttnn.bfloat16 else (0.008, 0.03, 0.01)
    assert_numeric_metrics(
        expected, with_stats, pcc_threshold=0.999, rtol=rtol, atol=atol, frobenius_threshold=frobenius_threshold
    )


@pytest.mark.parametrize(
    "input_dtype, stat_name, stat_dtype, message",
    [
        (ttnn.bfloat16, "mean", ttnn.float32, "in the input dtype"),
        (ttnn.bfloat16, "rstd", ttnn.float32, "in the input dtype"),
        (ttnn.bfloat8_b, "mean", ttnn.bfloat16, "need a bfloat16 or float32 input"),
    ],
    ids=["mean_dtype_mismatch", "rstd_dtype_mismatch", "bfloat8_b_input"],
)
def test_group_norm_mean_rstd_rejected(device, expect_error, input_dtype, stat_name, stat_dtype, message):
    tt_input = ttnn.from_torch(
        torch.randn(2, 1, 32 * 32, 32), dtype=input_dtype, layout=ttnn.TILE_LAYOUT, device=device
    )
    stat = ttnn.from_torch(torch.zeros(1, 1, 2, 8), dtype=stat_dtype, layout=ttnn.TILE_LAYOUT, device=device)
    with expect_error(RuntimeError, message):
        ttnn.group_norm(tt_input, num_groups=8, epsilon=1e-5, inplace=False, **{stat_name: stat})


def test_group_norm_mean_rstd_validation_and_aliasing(device, expect_error):
    tt_in = ttnn.from_torch(torch.randn(2, 1, 32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    valid_mean = ttnn.from_torch(torch.zeros(1, 1, 2, 8), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    valid_rstd = ttnn.from_torch(torch.zeros(1, 1, 2, 8), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    # bfloat8_b with return_mean_rstd=True must fail before launch.
    tt_bf8 = ttnn.from_torch(torch.randn(2, 1, 32, 32), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device)
    with expect_error(RuntimeError, "need a bfloat16 or float32 input"):
        ttnn.group_norm(tt_bf8, num_groups=8, epsilon=1e-5, inplace=False, return_mean_rstd=True)

    # Wrong shape, ROW_MAJOR layout, sharded, host, and deallocated stats.
    bad_shape = ttnn.from_torch(torch.zeros(1, 1, 2, 4), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    with expect_error(RuntimeError, "interleaved TILE tensors"):
        ttnn.group_norm(tt_in, num_groups=8, epsilon=1e-5, inplace=False, mean=bad_shape)

    bad_rm = ttnn.from_torch(torch.zeros(1, 1, 2, 8), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    with expect_error(RuntimeError, "interleaved TILE tensors"):
        ttnn.group_norm(tt_in, num_groups=8, epsilon=1e-5, inplace=False, mean=bad_rm)

    sharded_stat_mem = shard_config(
        (32, 32),
        (1, 1),
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        layout=ttnn.TILE_LAYOUT,
        dtype=ttnn.bfloat16,
        device=device,
    )
    bad_sharded = ttnn.from_torch(
        torch.zeros(1, 1, 2, 8),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=sharded_stat_mem,
    )
    with expect_error(RuntimeError, "interleaved TILE tensors"):
        ttnn.group_norm(tt_in, num_groups=8, epsilon=1e-5, inplace=False, mean=bad_sharded)

    host_stat = ttnn.from_torch(torch.zeros(1, 1, 2, 8), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    with expect_error(RuntimeError, "device tensor"):
        ttnn.group_norm(tt_in, num_groups=8, epsilon=1e-5, inplace=False, mean=host_stat)

    dealloc_stat = ttnn.from_torch(torch.zeros(1, 1, 2, 8), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    dealloc_stat.deallocate()
    with expect_error(RuntimeError, "not allocated"):
        ttnn.group_norm(tt_in, num_groups=8, epsilon=1e-5, inplace=False, mean=dealloc_stat)

    # Aliasing: mean == rstd on a cache miss, and again on a cache hit after warming with distinct tensors.
    with expect_error(RuntimeError, "different tensors"):
        ttnn.group_norm(tt_in, num_groups=8, epsilon=1e-5, inplace=False, mean=valid_mean, rstd=valid_mean)
    ttnn.group_norm(tt_in, num_groups=8, epsilon=1e-5, inplace=False, mean=valid_mean, rstd=valid_rstd)
    with expect_error(RuntimeError, "different tensors"):
        ttnn.group_norm(tt_in, num_groups=8, epsilon=1e-5, inplace=False, mean=valid_mean, rstd=valid_mean)
    with expect_error(RuntimeError, "not allocated"):
        ttnn.group_norm(tt_in, num_groups=8, epsilon=1e-5, inplace=False, mean=dealloc_stat, rstd=valid_rstd)

    # Cross-operand aliasing: mean sharing memory with input or output_tensor (shape [1, 1, 1, 32], G=32).
    tt_1x32 = ttnn.from_torch(torch.randn(1, 1, 1, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    tt_out_1x32 = ttnn.from_torch(torch.zeros(1, 1, 1, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    with expect_error(RuntimeError, "input's memory"):
        ttnn.group_norm(tt_1x32, num_groups=32, epsilon=1e-5, inplace=False, mean=tt_1x32)
    with expect_error(RuntimeError, "output_tensor's memory"):
        ttnn.group_norm(
            tt_1x32, num_groups=32, epsilon=1e-5, inplace=False, mean=tt_out_1x32, output_tensor=tt_out_1x32
        )

    # Zero-volume input and deallocated input with return_mean_rstd=True.
    tt_empty = ttnn.from_torch(torch.empty(0, 1, 32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    with expect_error(RuntimeError, "empty input"):
        ttnn.group_norm(tt_empty, num_groups=8, epsilon=1e-5, inplace=False, mean=valid_mean)
    with expect_error(RuntimeError, "empty input"):
        ttnn.group_norm(tt_empty, num_groups=8, epsilon=1e-5, inplace=False, return_mean_rstd=True)

    tt_dealloc_in = ttnn.from_torch(
        torch.randn(2, 1, 32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
    )
    tt_dealloc_in.deallocate()
    with expect_error(ValueError, "allocated device tensor"):
        ttnn.group_norm(tt_dealloc_in, num_groups=8, epsilon=1e-5, inplace=False, return_mean_rstd=True)
    with expect_error(ValueError, "allocated device tensor"):
        ttnn.group_norm(tt_dealloc_in, num_groups=8, epsilon=1e-5, inplace=False)


def test_group_norm_mean_rstd_use_welford_accepted(device):
    # use_welford is ignored; mean/rstd match regardless of the flag.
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
        assert torch.equal(results[True][name], results[False][name])
        assert torch.allclose(results[True][name], expected[name], rtol=0.05, atol=0.02)


@pytest.mark.parametrize("mode", ["out_of_place", "output_tensor", "return_mean_rstd", "inplace", "block_rm"])
def test_group_norm_mean_rstd_sharded_input_accepted(device, mode):
    # Sharded inputs with mean / rstd take the DRAM interleaved fallback and restore the sharded output.
    torch.manual_seed(0)
    if mode == "block_rm":
        N, C, H, W, num_groups = 2, 128, 8, 8, 8
        layout = ttnn.ROW_MAJOR_LAYOUT
        shape = (N, 1, H * W, C)
        mem = block_shard_memory_config(shape, (2, 2), layout=layout, dtype=ttnn.bfloat16, device=device)
    else:
        N, C, H, W, num_groups = 3, 64, 8, 8, 4
        layout = ttnn.TILE_LAYOUT
        shape, grid = (N, 1, H * W, C), (2, 1)
        mem = shard_config(
            height_shard_geometry(shape, grid, layout),
            grid,
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            layout=layout,
            dtype=ttnn.bfloat16,
            device=device,
        )

    x = torch.randn(N, C, H, W).bfloat16().float()
    expected_out = torch.nn.functional.group_norm(x, num_groups, eps=1e-5).permute(0, 2, 3, 1).reshape(shape)
    expected_stats = _stats_expected(x, num_groups)

    tt_input = ttnn.from_torch(
        x.permute(0, 2, 3, 1).reshape(shape),
        dtype=ttnn.bfloat16,
        layout=layout,
        device=device,
        memory_config=mem,
    )
    assert tt_input.is_sharded()

    kwargs = {"inplace": mode == "inplace"}
    if mode == "output_tensor":
        tt_out = ttnn.from_torch(
            torch.zeros(shape), dtype=ttnn.bfloat16, layout=layout, device=device, memory_config=mem
        )
        kwargs["output_tensor"] = tt_out

    if mode == "return_mean_rstd":
        out, got_mean, got_rstd = ttnn.group_norm(
            tt_input, num_groups=num_groups, epsilon=1e-5, return_mean_rstd=True, **kwargs
        )
        assert got_mean.memory_config() == ttnn.DRAM_MEMORY_CONFIG
        assert got_rstd.memory_config() == ttnn.DRAM_MEMORY_CONFIG
        stats = {"mean": got_mean, "rstd": got_rstd}
    else:
        stats = {
            name: ttnn.from_torch(
                torch.full((1, 1, N, num_groups), 7.0), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
            )
            for name in ("mean", "rstd")
        }
        out = ttnn.group_norm(tt_input, num_groups=num_groups, epsilon=1e-5, **kwargs, **stats)

    assert out.memory_config() == mem
    assert out.layout == layout
    if mode == "inplace":
        assert out.buffer_address() == tt_input.buffer_address()
    elif mode == "output_tensor":
        assert out.buffer_address() == tt_out.buffer_address()

    assert_numeric_metrics(
        expected_out, ttnn.to_torch(out).float(), pcc_threshold=0.999, rtol=0.02, atol=0.10, frobenius_threshold=0.03
    )
    for name, actual in stats.items():
        actual_values = ttnn.to_torch(actual).float().reshape(N, num_groups)
        assert torch.allclose(actual_values, expected_stats[name], rtol=0.05, atol=0.02)


def test_group_norm_mean_rstd_program_cache(device):
    device.clear_program_cache()
    torch.manual_seed(0)
    N, C, H, W, num_groups = 2, 32, 32, 32, 8
    x = torch.randn(N, C, H, W).bfloat16().float()
    grouped = x.reshape(N, num_groups, -1)
    rstd = torch.rsqrt(grouped.var(-1, unbiased=False) + 1e-5)

    # Keep call 1's tensors alive with a spacer so call 2 lands on distinct buffer addresses and hits the cache.
    held = []
    cache_entries = None
    for sign in (1, -1):
        stats = {
            name: ttnn.from_torch(
                torch.full((1, 1, N, num_groups), 7.0), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
            )
            for name in ("mean", "rstd")
        }
        x_s = sign * x
        tt_input = ttnn.from_torch(
            x_s.permute(0, 2, 3, 1).reshape(N, 1, H * W, C),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
        )
        out = ttnn.group_norm(tt_input, num_groups=num_groups, epsilon=1e-5, inplace=False, **stats)
        if sign == 1:
            cache_entries = device.num_program_cache_entries()
            spacer = ttnn.from_torch(
                torch.zeros(1, 1, 32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
            )
            held.extend([tt_input, out, stats["mean"], stats["rstd"], spacer])
        expected_out = (
            torch.nn.functional.group_norm(x_s, num_groups, eps=1e-5).permute(0, 2, 3, 1).reshape(N, 1, H * W, C)
        )
        assert_numeric_metrics(
            expected_out,
            ttnn.to_torch(out).float(),
            pcc_threshold=0.999,
            rtol=0.02,
            atol=0.10,
            frobenius_threshold=0.03,
        )
        expected = {"mean": sign * grouped.mean(-1), "rstd": rstd}
        for name, actual in stats.items():
            actual_values = ttnn.to_torch(actual).float().reshape(N, num_groups)
            assert torch.allclose(actual_values, expected[name], rtol=0.05, atol=0.02)
    assert device.num_program_cache_entries() == cache_entries

    # Each distinct stats presence / placement configuration compiles its own cache entry.
    tt_in = held[0]
    counts = [cache_entries]
    for stats_kwargs in (
        {},
        {
            "mean": ttnn.from_torch(
                torch.zeros(1, 1, N, num_groups), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
            )
        },
        {
            "rstd": ttnn.from_torch(
                torch.zeros(1, 1, N, num_groups), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
            )
        },
        {
            "mean": ttnn.from_torch(
                torch.zeros(1, 1, N, num_groups),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=ttnn.L1_MEMORY_CONFIG,
            ),
            "rstd": ttnn.from_torch(
                torch.zeros(1, 1, N, num_groups),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            ),
        },
    ):
        ttnn.group_norm(tt_in, num_groups=num_groups, epsilon=1e-5, inplace=False, **stats_kwargs)
        counts.append(device.num_program_cache_entries())
    assert counts == [counts[0] + i for i in range(len(counts))]


@skip_for_slow_dispatch()
def test_group_norm_mean_rstd_trace_capture(device):
    torch.manual_seed(0)
    N, C, H, W, num_groups = 2, 32, 32, 32, 8
    x1 = torch.randn(N, C, H, W).bfloat16().float()
    x2 = (torch.randn(N, C, H, W) * 2.0 + 3.0).bfloat16().float()

    tt_in = ttnn.from_torch(
        x1.permute(0, 2, 3, 1).reshape(N, 1, H * W, C), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
    )
    tt_mean = ttnn.from_torch(
        torch.full((1, 1, N, num_groups), 7.0), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
    )
    tt_rstd = ttnn.from_torch(
        torch.full((1, 1, N, num_groups), 7.0), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
    )
    tt_out = ttnn.from_torch(torch.zeros(N, 1, H * W, C), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    # Warm up outside trace capture, then capture and replay with updated input data.
    ttnn.group_norm(
        tt_in, num_groups=num_groups, epsilon=1e-5, inplace=False, mean=tt_mean, rstd=tt_rstd, output_tensor=tt_out
    )
    before_capture = device.num_program_cache_entries()

    tid = ttnn.begin_trace_capture(device, cq_id=0)
    ttnn.group_norm(
        tt_in, num_groups=num_groups, epsilon=1e-5, inplace=False, mean=tt_mean, rstd=tt_rstd, output_tensor=tt_out
    )
    ttnn.end_trace_capture(device, tid, cq_id=0)
    assert device.num_program_cache_entries() == before_capture

    try:
        tt_x2_host = ttnn.from_torch(
            x2.permute(0, 2, 3, 1).reshape(N, 1, H * W, C), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT
        )
        ttnn.copy_host_to_device_tensor(tt_x2_host, tt_in)
        ttnn.execute_trace(device, tid, cq_id=0, blocking=True)
    finally:
        ttnn.release_trace(device, tid)

    expected_out = torch.nn.functional.group_norm(x2, num_groups, eps=1e-5).permute(0, 2, 3, 1).reshape(N, 1, H * W, C)
    expected_stats = _stats_expected(x2, num_groups)
    assert_numeric_metrics(
        expected_out, ttnn.to_torch(tt_out).float(), pcc_threshold=0.999, rtol=0.02, atol=0.10, frobenius_threshold=0.03
    )
    assert torch.allclose(
        ttnn.to_torch(tt_mean).float().reshape(N, num_groups), expected_stats["mean"], rtol=0.05, atol=0.02
    )
    assert torch.allclose(
        ttnn.to_torch(tt_rstd).float().reshape(N, num_groups), expected_stats["rstd"], rtol=0.05, atol=0.02
    )
