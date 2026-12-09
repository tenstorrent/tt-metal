# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Fused bias of a matmul whose weight is DRAM width-sharded, in four bias memory layouts.

The in1 readers that read a DRAM width-sharded weight by bank (the DRAM-sharded config and the 2D
multicast config, which ttnn.linear with core_grid and no program config also takes on Blackhole)
used to read the fused bias by bank too, whatever its layout. That is right only for a bias sharded
in DRAM exactly like the weight. With any other bias - DRAM interleaved, which is what ttnn.from_torch
gives by default - most output tiles got another tile's bias, or data past the end of the bias, with
no error. An L1 interleaved bias was read past its buffer (past the end of L1 in these tests).

Two things kept that out of sight, and both shape these tests:

- With one weight tile per bank the by-bank read happens to fetch the right tile of an interleaved
  bias, so every case here has more than one weight tile per bank.
- The matmul term dwarfs a unit-variance bias, so a whole-output PCC against torch still passes with
  most bias tiles wrong. Here the activation is zero, which makes the output the bias itself, and it
  is compared for equality: any wrong, missing or stale tile shows up.
"""

import math

import pytest
import torch

import ttnn
from tt_py_test_utils_common.utility_functions import comp_pcc, is_blackhole

TILE = 32

BIAS_LAYOUTS = [
    "dram_interleaved",  # ttnn.from_torch's default
    "l1_interleaved",
    "dram_sharded_like_weight",  # the one layout the by-bank read is right for
    "dram_sharded_wider",  # DRAM width-sharded, but twice the weight's tiles per bank
]


def _dram_width_sharded(device, shard_height, shard_width):
    banks = device.dram_grid_size().x
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(banks - 1, 0))})
    return ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.DRAM,
        ttnn.ShardSpec(grid, (shard_height, shard_width), ttnn.ShardOrientation.ROW_MAJOR),
    )


def _bias_memory_config(device, layout, weight_shard_width):
    if layout == "dram_interleaved":
        return ttnn.DRAM_MEMORY_CONFIG
    if layout == "l1_interleaved":
        return ttnn.L1_MEMORY_CONFIG
    if layout == "dram_sharded_like_weight":
        return _dram_width_sharded(device, TILE, weight_shard_width)
    if layout == "dram_sharded_wider":
        return _dram_width_sharded(device, TILE, 2 * weight_shard_width)
    raise ValueError(layout)


def _operands(device, k, n, bias_layout, weight_shard_width, zero_activation, m=TILE):
    """The activation and the bias as torch tensors, plus the weight and the bias on the device."""
    torch.manual_seed(0)
    x = torch.zeros(1, 1, m, k) if zero_activation else torch.randn(1, 1, m, k)
    w = torch.randn(1, 1, k, n)
    # As large as the matmul term, so a misplaced bias tile also sinks the random-activation check.
    bias = (torch.randn(1, 1, 1, n) * math.sqrt(k)).bfloat16().float()
    w_tt = ttnn.from_torch(
        w,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=_dram_width_sharded(device, k, weight_shard_width),
    )
    bias_tt = ttnn.from_torch(
        bias,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=_bias_memory_config(device, bias_layout, weight_shard_width),
    )
    return x, bias, w_tt, bias_tt


def _check(out, x_tt, w_tt, bias, zero_activation):
    m, n = out.shape
    assert torch.isfinite(out).all()
    if zero_activation:
        expected = bias.reshape(1, n).expand(m, n)
        wrong_tiles = [
            col // TILE
            for col in range(0, n, TILE)
            if not torch.equal(out[:, col : col + TILE], expected[:, col : col + TILE])
        ]
        assert (
            not wrong_tiles
        ), f"bias is wrong in {len(wrong_tiles)} of {math.ceil(n / TILE)} tile columns: {wrong_tiles}"
    else:
        # reference from the operands as they sit on the device
        ref = ttnn.to_torch(x_tt).float().reshape(m, -1) @ ttnn.to_torch(w_tt).float().reshape(-1, n) + bias.reshape(
            1, n
        )
        passed, pcc = comp_pcc(ref, out, 0.999)
        assert passed, pcc


def _run_dram_sharded(device, k, n, storage_cores, workers_per_bank, bias_layout, zero_activation, multicore_pipeline):
    """MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig: the decode matmul. in0 and the output are
    width-sharded in L1 over storage_cores cores; one reader core (or workers_per_bank of them) per DRAM bank."""
    banks = device.dram_grid_size().x
    # Multi-reader kernels split each bank's shard evenly, so the layout is padded to banks * readers.
    lcm = TILE * banks * workers_per_bank
    weight_shard_width = math.ceil(n / lcm) * lcm // banks
    assert weight_shard_width > TILE, "these cases need more than one weight tile per bank"
    x, bias, w_tt, bias_tt = _operands(device, k, n, bias_layout, weight_shard_width, zero_activation)

    grid = ttnn.num_cores_to_corerangeset(storage_cores, device.compute_with_storage_grid_size(), row_wise=True)

    def l1_width_sharded(width):
        return ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(grid, (TILE, width), ttnn.ShardOrientation.ROW_MAJOR),
        )

    x_tt = ttnn.from_torch(
        x,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=l1_width_sharded(k // storage_cores),
    )
    out = ttnn.linear(
        x_tt,
        w_tt,
        bias=bias_tt,
        program_config=ttnn.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig(
            in0_block_w=k // TILE // storage_cores,
            per_core_M=1,
            per_core_N=n // TILE // storage_cores,
            fused_activation=None,
            num_workers_per_dram_bank=workers_per_bank,
            use_multicore_pipeline=multicore_pipeline,
        ),
        memory_config=l1_width_sharded(n // storage_cores),
        dtype=ttnn.bfloat16,
        compute_kernel_config=ttnn.init_device_compute_kernel_config(
            device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        ),
    )
    _check(ttnn.to_torch(out).float().reshape(TILE, n), x_tt, w_tt, bias, zero_activation)
    return bias_tt.buffer_address()


# Readers per DRAM bank, K, N, activation/output storage cores. N = 1024 fills the banks of an 8-bank Blackhole
# exactly with one or two readers per bank; with three readers, and on Wormhole's 12 banks, the last banks end in
# padding tiles. N = 800 (25 tiles) leaves padding on both.
DRAM_SHARDED_CASES = [
    pytest.param(1, 512, 1024, 16, id="one-reader-n1024"),
    pytest.param(1, 480, 800, 5, id="one-reader-n800-padded-banks"),
    pytest.param(2, 512, 1024, 16, id="two-readers-n1024"),
    pytest.param(3, 512, 1024, 16, id="three-readers-n1024"),
]


@pytest.mark.parametrize("zero_activation", [True, False], ids=["bias-only", "random-activation"])
@pytest.mark.parametrize("bias_layout", BIAS_LAYOUTS)
@pytest.mark.parametrize("workers_per_bank, k, n, storage_cores", DRAM_SHARDED_CASES)
def test_dram_sharded_fused_bias_layout(device, workers_per_bank, k, n, storage_cores, bias_layout, zero_activation):
    if workers_per_bank > 1 and not is_blackhole():
        pytest.skip("Several readers per DRAM bank are Blackhole-only")
    _run_dram_sharded(device, k, n, storage_cores, workers_per_bank, bias_layout, zero_activation, False)


@pytest.mark.parametrize("bias_layout", BIAS_LAYOUTS)
def test_dram_sharded_fused_bias_layout_multicore_opt_in(device, bias_layout):
    """use_multicore_pipeline with a bias falls back to the single-reader program, split readers included."""
    if not is_blackhole():
        pytest.skip("Several readers per DRAM bank are Blackhole-only")
    _run_dram_sharded(device, 512, 1024, 16, 2, bias_layout, True, True)


def _run_mcast_2d(device, m, k, n, grid_x, in0_block_w, bias_layout, zero_activation):
    """MatmulMultiCoreReuseMultiCastProgramConfig with a DRAM width-sharded weight: the top row of the
    grid reads the weight, each node from the bank or banks that hold its per_core_N columns."""
    banks = device.dram_grid_size().x
    weight_shard_width = math.ceil(n / (TILE * banks)) * TILE
    assert weight_shard_width > TILE, "these cases need more than one weight tile per bank"
    x, bias, w_tt, bias_tt = _operands(device, k, n, bias_layout, weight_shard_width, zero_activation, m=m)
    x_tt = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    per_core_N = math.ceil(n / TILE / grid_x)
    out = ttnn.linear(
        x_tt,
        w_tt,
        bias=bias_tt,
        program_config=ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
            compute_with_storage_grid_size=(grid_x, 1),
            in0_block_w=in0_block_w,
            out_subblock_h=1,
            out_subblock_w=math.gcd(per_core_N, 4),
            per_core_M=m // TILE,
            per_core_N=per_core_N,
            transpose_mcast=False,
            fused_activation=None,
        ),
    )
    _check(ttnn.to_torch(out).float().reshape(m, n), x_tt, w_tt, bias, zero_activation)
    return bias_tt.buffer_address()


@pytest.mark.parametrize("zero_activation", [True, False], ids=["bias-only", "random-activation"])
@pytest.mark.parametrize("bias_layout", BIAS_LAYOUTS)
@pytest.mark.parametrize(
    "n, grid_x",
    [
        pytest.param(1024, 8, id="n1024-8-nodes"),  # 4 tiles per node
        pytest.param(1024, 5, id="n1024-5-nodes"),  # 7 tiles per node: nodes straddle banks, the last one is padded
        pytest.param(800, 4, id="n800-4-nodes"),  # 25 tiles: padded banks and a padded last node
    ],
)
def test_mcast_2d_dram_sharded_weight_fused_bias_layout(device, n, grid_x, bias_layout, zero_activation):
    if grid_x > device.compute_with_storage_grid_size().x:
        pytest.skip("grid_x larger than the device compute grid")
    # Two tile rows, so the one-row bias is broadcast over more than one output tile row.
    _run_mcast_2d(device, 64, 256, n, grid_x, 4, bias_layout, zero_activation)


@pytest.mark.parametrize("zero_activation", [True, False], ids=["bias-only", "random-activation"])
@pytest.mark.parametrize("bias_layout", BIAS_LAYOUTS)
def test_core_grid_dram_sharded_weight_fused_bias_layout(device, bias_layout, zero_activation):
    """ttnn.linear with core_grid and no program config, three weight tiles per bank."""
    if not is_blackhole():
        # Unrelated to the bias: it happens with every bias layout, and on main too.
        pytest.skip(
            "On Wormhole, without a program config, this weight gets a program that needs it in L1, which fails "
            "validation; the explicit 2D config covers the same reader there"
        )
    m, k = 128, 64
    weight_shard_width = 3 * TILE
    n = weight_shard_width * device.dram_grid_size().x
    x, bias, w_tt, bias_tt = _operands(device, k, n, bias_layout, weight_shard_width, zero_activation, m=m)
    x_tt = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    out = ttnn.linear(x_tt, w_tt, bias=bias_tt, core_grid=ttnn.CoreGrid(y=2, x=4))
    _check(ttnn.to_torch(out).float().reshape(m, n), x_tt, w_tt, bias, zero_activation)


@pytest.mark.parametrize("config", ["dram_sharded", "mcast_2d"])
def test_fused_bias_by_page_id_program_cache_hit(device, config):
    """A second identical call is a program cache hit with the bias at another address: the bias read by page id must
    follow the bias buffer, not an address kept from the first call."""

    def run():
        if config == "dram_sharded":
            return _run_dram_sharded(device, 512, 1024, 16, 1, "dram_interleaved", True, False)
        return _run_mcast_2d(device, 64, 256, 1024, 5, 4, "dram_interleaved", True)

    first_bias_address = run()
    cache_entries = device.num_program_cache_entries()
    # Takes the start of the DRAM the first call freed, so the second call's tensors are allocated elsewhere.
    spacer = ttnn.from_torch(
        torch.zeros(1, 1, TILE, 7 * TILE),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    second_bias_address = run()
    assert device.num_program_cache_entries() == cache_entries, "the second call should hit the program cache"
    assert second_bias_address != first_bias_address, "the second call's bias should be at another address"
    ttnn.deallocate(spacer)
