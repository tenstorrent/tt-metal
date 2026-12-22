# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

import torch

import ttnn


def upload_projection(device, weight: torch.Tensor, *, dtype=ttnn.bfloat16) -> ttnn.Tensor:
    """Transpose [out, in] for matmul, preserving leading group dimensions."""
    if dtype == ttnn.bfloat8_b:
        # Quantize once from the decoded checkpoint, without a BF16 intermediate.
        weight = weight.float()
    return ttnn.from_torch(weight.mT.contiguous(), dtype=dtype, device=device, layout=ttnn.TILE_LAYOUT)


def projection_compute_config(*, weight_dtype=ttnn.bfloat16):
    return ttnn.types.BlackholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi2 if weight_dtype == ttnn.bfloat8_b else ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )


def input_projection_160(columns: int):
    """Five token tile rows. Each core computes one row and one output subblock."""
    return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=(11, 10),
        in0_block_w=16,
        out_subblock_h=1,
        out_subblock_w=columns,
        per_core_M=1,
        per_core_N=columns,
        transpose_mcast=False,
        fuse_batch=False,
    )


def upload_banked_projection(device, weight: torch.Tensor) -> ttnn.Tensor:
    """Pack decoded WQ-B, Engram or grouped WO-A in the native banked_projection tile order."""
    if weight.shape not in ((32768, 1280), (25600, 6144), (1, 8, 1024, 4096)):
        raise ValueError("Expected WQ-B, Engram or grouped WO-A")
    groups = 1 if weight.ndim == 2 else 8
    lanes = 11 if groups == 1 else 10
    n, k = weight.shape[-2:]
    # Split N across eight banks (one entire group per bank for WO-A).
    # Every worker gets a contiguous run in K-major order, wide workers first.
    per_bank = n * groups // (8 * 32)
    widths = [per_bank // lanes + (i < per_bank % lanes) for i in range(lanes)]
    tiles = weight.mT.reshape(groups, k // 32, 32, 8 // groups, per_bank, 32).permute(0, 3, 1, 4, 2, 5)
    runs = [part.reshape(8, -1, 32) for part in torch.split(tiles, widths, dim=3)]
    host = torch.cat(runs, dim=1).transpose(0, 1).reshape(-1, 256)
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 0))})
    config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.DRAM,
        ttnn.ShardSpec(grid, (host.shape[0], 32), ttnn.ShardOrientation.ROW_MAJOR),
    )
    # Convert before sharding so BFP8_B shared exponents match the original TILE upload.
    return ttnn.from_torch(host.float(), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT).to(device, config)
