# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig through ttnn.experimental.quasar.matmul / linear.

Sized from the device's DRAM bank count: one in0 L1 width shard and one in1 DRAM width shard per bank, with several K
blocks per shard so the multicast and the partials reload run more than once. Runs on Quasar and on WH/BH.
"""

import pytest
import torch
import ttnn

from tests.ttnn.utils_for_testing import assert_with_pcc

pytestmark = pytest.mark.use_module_device

qsr = ttnn._ttnn.operations.experimental.quasar
TILE = 32
K_TILES_PER_BANK = 4
N_TILES_PER_BANK = 2


def _worker_cores(device, num_banks):
    """The first num_banks compute cores in row-major order: full rows plus a partial last row."""
    grid_x = device.compute_with_storage_grid_size().x
    ranges = set()
    if num_banks // grid_x > 0:
        ranges.add(ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid_x - 1, num_banks // grid_x - 1)))
    if num_banks % grid_x > 0:
        ranges.add(
            ttnn.CoreRange(
                ttnn.CoreCoord(0, num_banks // grid_x), ttnn.CoreCoord(num_banks % grid_x - 1, num_banks // grid_x)
            )
        )
    return ttnn.CoreRangeSet(ranges)


def _width_sharded(grid, buffer_type, shard_shape):
    return ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        buffer_type,
        ttnn.ShardSpec(grid, shard_shape, ttnn.ShardOrientation.ROW_MAJOR),
    )


def run_dram_sharded(
    device,
    in0_block_w,
    *,
    fp32_dest_acc_en=False,
    packer_l1_acc=False,
    bias=False,
    fused_activation=None,
    torch_activation=torch.relu,
    in1_dtype=ttnn.bfloat16,
    out_dtype=ttnn.bfloat16,
    nonnegative=False,
):
    """Returns (output, golden) as float64 torch tensors."""
    num_banks = device.dram_grid_size().x
    grid = device.compute_with_storage_grid_size()
    if num_banks > grid.x * grid.y:
        pytest.skip(f"needs one worker core per DRAM bank: {num_banks} banks, {grid.x}x{grid.y} grid")
    M = TILE
    K = K_TILES_PER_BANK * TILE * num_banks
    N = N_TILES_PER_BANK * TILE * num_banks
    dram_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(num_banks - 1, 0))})

    torch.manual_seed(0)
    rand = torch.rand if nonnegative else torch.randn
    a = rand(1, 1, M, K)
    b = rand(1, 1, K, N)
    a_t = ttnn.from_torch(
        a,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=_width_sharded(_worker_cores(device, num_banks), ttnn.BufferType.L1, [M, K // num_banks]),
    )
    b_t = ttnn.from_torch(
        b,
        dtype=in1_dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=_width_sharded(dram_grid, ttnn.BufferType.DRAM, [K, N // num_banks]),
    )
    golden = ttnn.to_torch(a_t).double() @ ttnn.to_torch(b_t).double()

    program_config = qsr.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig(
        in0_block_w=in0_block_w,
        per_core_M=M // TILE,
        per_core_N=N_TILES_PER_BANK,
        fused_activation=fused_activation,
    )
    kwargs = dict(
        program_config=program_config,
        memory_config=ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1),
        dtype=out_dtype,
        compute_kernel_config=ttnn.init_device_compute_kernel_config(
            device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=fp32_dest_acc_en,
            packer_l1_acc=packer_l1_acc,
        ),
    )
    if bias:
        # One bias row, broadcast down every output row, width-sharded over the DRAM banks like the weight.
        bias_row = torch.randn(1, 1, 1, N)
        bias_t = ttnn.from_torch(
            bias_row,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=_width_sharded(dram_grid, ttnn.BufferType.DRAM, [TILE, N // num_banks]),
        )
        golden = golden + ttnn.to_torch(bias_t)[..., :1, :].double()
        out = ttnn.experimental.quasar.linear(a_t, b_t, bias=bias_t, **kwargs)
    else:
        out = ttnn.experimental.quasar.matmul(a_t, b_t, **kwargs)
    if fused_activation is not None:
        golden = torch_activation(golden)
    return ttnn.to_torch(out).double(), golden


@pytest.mark.parametrize("in0_block_w", [1, K_TILES_PER_BANK], ids=["block_per_tile", "block_per_shard"])
def test_dram_sharded(device, in0_block_w):
    out, golden = run_dram_sharded(device, in0_block_w)
    assert_with_pcc(golden, out, 0.999)


def test_dram_sharded_fused_bias_relu(device):
    out, golden = run_dram_sharded(device, 1, bias=True, fused_activation=ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU))
    assert_with_pcc(golden, out, 0.999)


@pytest.mark.parametrize("packer_l1_acc", [False, True], ids=["reload_every_K_block", "packer_l1_acc"])
@pytest.mark.parametrize("bias", [False, True], ids=["no_bias", "bias"])
def test_dram_sharded_fp32_partials_over_K_blocks(device, packer_l1_acc, bias):
    """fp32 accumulation over one K block per tile. Without a bias the partials reload to DEST losslessly (on
    Quasar under a DEST loan); with one they reload through SrcA as TF32 (#67010), so the bound is looser.
    Non-negative inputs keep the largest output on the scale of its terms, so the TF32 loss stands out from fp32
    accumulation (BH: 9e-5 lossless, 7e-4 TF32 with packer L1 acc, 7e-3 without; WH: 1.2e-2 without)."""
    out, golden = run_dram_sharded(
        device,
        1,
        fp32_dest_acc_en=True,
        packer_l1_acc=packer_l1_acc,
        bias=bias,
        out_dtype=ttnn.float32,
        nonnegative=True,
    )
    max_err = (out - golden).abs().max().item() / golden.abs().max().item()
    assert max_err < (2e-2 if bias else 2e-4), f"max error {max_err:.3g} of the largest output"


@pytest.mark.parametrize("bias", [False, True], ids=["no_bias", "bias"])
def test_dram_sharded_sfpu_activation(device, expect_error, bias):
    """SFPU activations run on WH/BH; Quasar only has the packer RELU."""
    activation = ttnn.UnaryWithParam(ttnn.UnaryOpType.SILU)
    if device.arch() == ttnn.device.Arch.QUASAR:
        with expect_error(RuntimeError, "only supports RELU"):
            run_dram_sharded(device, 1, bias=bias, fused_activation=activation)
        return
    out, golden = run_dram_sharded(
        device, 1, bias=bias, fused_activation=activation, torch_activation=torch.nn.functional.silu
    )
    assert_with_pcc(golden, out, 0.999)
